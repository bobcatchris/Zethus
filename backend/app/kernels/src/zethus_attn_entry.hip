// The two attention code objects of the HIP plugin, built as one device image per architecture (zethus_attn_<arch>.co).
//
// Which sources: the matrix core's lane layout differs between the two RDNA generations, so there are two source pairs and the compiler's own
// architecture macro picks one. gfx11 (gfx1100, the RX 7900 XTX the kernels were written and measured on) takes veda_sparse_rdna3.hip and
// flash_rdna3.hip; gfx12 (gfx1201, the RX 9070 XT) takes veda_sparse_rdna4.hip and flash_rdna4.hip, which keep the structure and the arithmetic
// and change the operand and accumulator layout (see their headers). The names below say rdna3; they apply to the gfx12 pair alike.
//
// Why this file exists
//   veda_sparse_rdna3.hip and flash_rdna3.hip were written and measured as extensions (their own host entry points,
//   hipLaunchKernelGGL, a compiled module per file). The plugin does not link amdhip64: it embeds a raw ELF code
//   object and launches kernels by name through HipContext (hipModuleLoadData / hipModuleGetFunction /
//   hipModuleLaunchKernel). A code object can only be launched through kernels with C linkage and a plain symbol
//   name, so this translation unit includes both sources and gives their kernels those names:
//
//     veda_sparse_rdna3.hip  v_transpose_kernel, veda_fwd_kernel   ->  zethus_veda_v_transpose_bf16,
//                                                                     zethus_veda_fwd_bf16
//     flash_rdna3.hip        v_transpose_kernel<L2>, fa_fwd_kernel<BN, L2>
//                                                                  ->  zethus_flash_v_transpose_bf16,
//                                                                     zethus_flash_fwd_bf16
//     flash_rdna4.hip only   v_transpose_kernel_d64<L2>, fa_fwd_kernel_d64<BN, L2>   (heads of 64, ABI 1.17)
//                                                                  ->  zethus_flash_v_transpose_d64_bf16,
//                                                                     zethus_flash_fwd_d64_bf16
//
//   The Veda kernels are not templates and do not have to be touched: their own definitions become the entry points
//   (`extern "C"` in place of the HIP header's `__global__` keyword). The flash kernels are templates, and a template
//   cannot have C linkage, so they become forced-inline device functions and two small kernels call them with the
//   configuration the measurements used (BN = 32, L2 = the architecture's accumulator map). The bodies are the sources' own bytes: nothing here
//   changes an arithmetic operation, and the compiled Veda forward still takes 220 VGPRs with no spill (the test
//   checks that from the code object's metadata).
//
//   The sources are included inside namespaces so their file-scope constants (TILE, BN, K_STRIDE, ...) and helpers
//   (wmma_bf16, lds_frag, f32_to_bf16-shaped rounding helpers) cannot collide; both files define a `TILE` and a
//   `v_transpose_kernel`. The system headers they include are already open at the top of this file, so nothing is
//   included inside a namespace.
//
// Must be compiled with -ffp-contract=off and -O3: the backend's default contraction fuses the score's scale
// multiply and the maximal-value subtraction into one fma where it helps register allocation, and that changes the
// bits the discrete tile selection of the next layer and step is taken from. native/backends/hip/CMakeLists.txt
// passes both. Never include this file (or the two kernel sources) into zethus_ops_kernels.hip: the operation code
// object is built without -ffp-contract=off, and one code object per source is what keeps this file's flags its own.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "zethus_attn_args.h"
#include "zethus/backend/attn.hpp"

// The architecture's source pair and the dense kernel's accumulator map (FA_L2: 1 = gfx11's row 2*i + half, 0 = gfx12's row i + 8*half).
#if defined(__GFX12__)
#define ZETHUS_ATTN_VEDA_SOURCE "veda_sparse_rdna4.hip"
#define ZETHUS_ATTN_FLASH_SOURCE "flash_rdna4.hip"
#define ZETHUS_ATTN_FLASH_L2 0
// Only the gfx12 source has the kernel for heads of 64; an image built from the gfx11 pair has no such entry point (the plugin answers it as
// unsupported, see ZETHUS_HIP_FLASH_NARROW in native/backends/hip/CMakeLists.txt).
#define ZETHUS_ATTN_FLASH_NARROW 1
#elif defined(__GFX11__)
#define ZETHUS_ATTN_VEDA_SOURCE "veda_sparse_rdna3.hip"
#define ZETHUS_ATTN_FLASH_SOURCE "flash_rdna3.hip"
#define ZETHUS_ATTN_FLASH_L2 1
#else
#error "the attention kernels are written for the RDNA3 (gfx11) and RDNA4 (gfx12) matrix cores"
#endif

// ---------------------------------------------------------------------------------------------------------------
// The Veda block-sparse attention. Its two kernels become the entry points.
// ---------------------------------------------------------------------------------------------------------------
namespace zethus::attn::veda_source {

#undef __global__
#define __global__ extern "C" __attribute__((global))
#define v_transpose_kernel zethus_veda_v_transpose_bf16
#define veda_fwd_kernel zethus_veda_fwd_bf16
#include ZETHUS_ATTN_VEDA_SOURCE
#undef veda_fwd_kernel
#undef v_transpose_kernel

// The launch contract (zethus_attn_args.h) is the same one these kernels are written for, or the host's grids and
// shared-memory size would be wrong in a way no device check could catch.
static_assert(TILE == zethus::attn::kVedaTile, "zethus_attn_args.h: the Veda tile size drifted from the kernel");
static_assert(MAX_LIST == zethus::attn::kVedaMaxList, "zethus_attn_args.h: the kept-tile bound drifted from the kernel");
static_assert(BN == zethus::attn::kVedaBlockN, "zethus_attn_args.h: the Veda softmax block drifted from the kernel");
static_assert(MAX_DESC == zethus::attn::kVedaMaxDesc, "zethus_attn_args.h: the descriptor bound drifted from the kernel");
static_assert(K_STRIDE == zethus::attn::kVedaKStride, "zethus_attn_args.h: the K row stride drifted from the kernel");
static_assert(V_STRIDE == zethus::attn::kVedaVStride, "zethus_attn_args.h: the V^T row stride drifted from the kernel");
static_assert(K_BUF == zethus::attn::kVedaKBuf && V_BUF == zethus::attn::kVedaVBuf, "zethus_attn_args.h: a buffer size drifted");

}  // namespace zethus::attn::veda_source

// ---------------------------------------------------------------------------------------------------------------
// The dense flash forward. Its templated kernels become device functions and the entry points call them with the
// measured configuration. The source's own host launcher is not part of a code object: its launch macro is
// neutralised while the file is included (the device-only compile would otherwise try to launch a device function
// from host code).
// ---------------------------------------------------------------------------------------------------------------
namespace zethus::attn::flash_source {

#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(...) ((void)0)
#undef __global__
#define __global__ __attribute__((device)) __forceinline__
#undef __launch_bounds__
#define __launch_bounds__(...)
#define amdgpu_waves_per_eu(...)
#define v_transpose_kernel zethus_flash_v_transpose_body
#define fa_fwd_kernel zethus_flash_fwd_body
#if defined(ZETHUS_ATTN_FLASH_NARROW)
#define v_transpose_kernel_d64 zethus_flash_v_transpose_d64_body
#define fa_fwd_kernel_d64 zethus_flash_fwd_d64_body
#endif
#include ZETHUS_ATTN_FLASH_SOURCE
#if defined(ZETHUS_ATTN_FLASH_NARROW)
#undef fa_fwd_kernel_d64
#undef v_transpose_kernel_d64
#endif
#undef fa_fwd_kernel
#undef v_transpose_kernel
#undef amdgpu_waves_per_eu
#undef __launch_bounds__

static_assert(FA_BN == zethus::attn::kFlashBlockN, "zethus_attn_args.h: the flash key block drifted from the kernel");
static_assert(FA_L2 == ZETHUS_ATTN_FLASH_L2, "the flash kernel's accumulator map must be the one of the architecture this image is built for");
#if defined(ZETHUS_ATTN_FLASH_NARROW)
// The shared memory the host asks for is the one the kernels' LDS layouts need, for either head width.
static_assert(fa_smem_bytes<FA_BN, 128>() == zethus::attn::flash_shared_bytes(), "zethus_attn_args.h: the heads-of-128 flash shared memory drifted from the kernel");
static_assert(fa_smem_bytes<FA_BN, 64>() == zethus::attn::flash_narrow_shared_bytes(), "zethus_attn_args.h: the heads-of-64 flash shared memory drifted from the kernel");
#endif

}  // namespace zethus::attn::flash_source

// ---------------------------------------------------------------------------------------------------------------
// The flash entry points. The launch-bounds attributes the templated kernels lost when they became device
// functions are carried by the kernels that inline them, so the register budget the measurements were taken with
// is the one the compiler allocates for.
// ---------------------------------------------------------------------------------------------------------------
#undef __global__
#define __global__ __attribute__((global))
#undef __launch_bounds__
#define __launch_bounds__(...) select_impl_(__VA_ARGS__, launch_bounds_impl1, launch_bounds_impl0, )(__VA_ARGS__)

extern "C" __global__ __launch_bounds__(zethus::attn::kThreads) void zethus_flash_v_transpose_bf16(
    const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt, int H, int Sk, int Sk_pad, int64_t sv_b, int64_t sv_m, int64_t sv_h) {
  zethus::attn::flash_source::zethus_flash_v_transpose_body<ZETHUS_ATTN_FLASH_L2>(V, Vt, H, Sk, Sk_pad, sv_b, sv_m, sv_h);
}

extern "C" __global__ __launch_bounds__(zethus::attn::kThreads, 1) void zethus_flash_fwd_bf16(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt, uint16_t* __restrict__ O, int H,
    int Sq, int Sk, int Sk_pad, int HG, int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h, int64_t so_b,
    int64_t so_m, int64_t so_h, float c) {
  zethus::attn::flash_source::zethus_flash_fwd_body<32, ZETHUS_ATTN_FLASH_L2>(Q, K, Vt, O, H, Sq, Sk, Sk_pad, HG, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b,
                                                           so_m, so_h, c);
}

#if defined(ZETHUS_ATTN_FLASH_NARROW)
// Heads of 64 (ABI 1.17): the same two kernels at half the head width, under the same launch bounds. The arguments are the 128-wide kernels' own; the
// strides are in elements of a 64-wide head.
extern "C" __global__ __launch_bounds__(zethus::attn::kThreads) void zethus_flash_v_transpose_d64_bf16(
    const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt, int H, int Sk, int Sk_pad, int64_t sv_b, int64_t sv_m, int64_t sv_h) {
  zethus::attn::flash_source::zethus_flash_v_transpose_d64_body<ZETHUS_ATTN_FLASH_L2>(V, Vt, H, Sk, Sk_pad, sv_b, sv_m, sv_h);
}

extern "C" __global__ __launch_bounds__(zethus::attn::kThreads, 1) void zethus_flash_fwd_d64_bf16(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt, uint16_t* __restrict__ O, int H,
    int Sq, int Sk, int Sk_pad, int HG, int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h, int64_t so_b,
    int64_t so_m, int64_t so_h, float c) {
  zethus::attn::flash_source::zethus_flash_fwd_d64_body<32, ZETHUS_ATTN_FLASH_L2>(Q, K, Vt, O, H, Sq, Sk, Sk_pad, HG, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h,
                                                                                  so_b, so_m, so_h, c);
}
#endif
