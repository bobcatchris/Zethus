// What the HIP plugin lists, in the order it lists it. Each runner lives in its own source file next to the
// repository's other native kernels (backend/app/kernels/src):
//
//   zethus_gemm_rocblas.cpp, zethus_gemm_hipblas.cpp   the two GEMM implementations (an unnamed request takes
//                                                      rocBLAS first)
//   zethus_ops_hip.cpp                                 the ABI 1.1 operations, launched from the device code in
//                                                      zethus_ops_kernels.hip
#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "zethus/backend/adapter.hpp"

namespace zethus::hip {

// rocblas_gemm_ex / rocblas_gemm_strided_batched_ex.
std::unique_ptr<backend::GemmRunner> make_rocblas_gemm_runner();

// hipblasGemmEx_v2 / hipblasGemmStridedBatchedEx_v2 (hipBLAS 2.x, hipDataType interface).
std::unique_ptr<backend::GemmRunner> make_hipblas_gemm_runner();

// The operations of ABI 1.1 as GPU kernels: float32 and bfloat16 storage, float32 arithmetic. A request the kernels
// do not cover (float16, a tensor beyond 32-bit indexing) is Unsupported and says why; nothing is substituted.
std::unique_ptr<backend::OpRunner> make_hip_op_runner();

// The plugin's one operation runner: the two attention operations of ABI 1.4 (zethus_attn_hip.cpp) first, then the
// operations above. The attention kernels are their own code object (attn_device_images below).
std::unique_ptr<backend::OpRunner> make_hip_op_runner_with_attention();

// The plugin's actual runner: the ABI 1.5 tile-order operations (zethus_veda_hip.cpp), then the attention ones, then the
// operation code object's. HipBackend::op_runner() returns this one.
std::unique_ptr<backend::OpRunner> make_hip_op_runner_all();

// One compiled image of the plugin's own device code, for one GPU architecture ("gfx1100"). The build compiles
// zethus_ops_kernels.hip once per architecture in ZETHUS_HIP_OFFLOAD_ARCH and embeds the bytes; nothing reads
// them until a context asks for a kernel.
struct DeviceImage {
  const char* architecture;
  const unsigned char* data;
  std::size_t size;
};

// Defined by the source the build generates (native/backends/hip/cmake/embed_device_images.cmake).
std::span<const DeviceImage> ops_device_images() noexcept;

// The attention kernels (veda_sparse_rdna3.hip and flash_rdna3.hip for gfx11, veda_sparse_rdna4.hip and flash_rdna4.hip for
// gfx12, through zethus_attn_entry.hip), compiled with -ffp-contract=off into their own code object per architecture. A separate image on purpose: the operation code
// object above is built with the default contraction, and a fused score multiply changes the kernels' bits.
std::span<const DeviceImage> attn_device_images() noexcept;

// The Veda tile-order kernels (zethus_veda_kernels.hip): GATHER_TILES, SCATTER_TILES and TRIP_POOL of ABI 1.5, their own
// code object because they are their own module of the Veda work.
std::span<const DeviceImage> veda_device_images() noexcept;

// The W4A8 decode kernel (zethus_w4a8_kernels.hip): its own code object per architecture, like the attention and Veda
// ones, because the decode is integer rounding and shares no flag or measurement with them. Reached through the
// dispatch table (zethus/hip/dispatch.hpp) rather than looked up by a name built at the call site.
std::span<const DeviceImage> w4a8_device_images() noexcept;

// The NVFP4 decode kernel (zethus_nvfp4_kernels.hip): its own code object per architecture.
std::span<const DeviceImage> nvfp4_device_images() noexcept;

}  // namespace zethus::hip

