// The ABI 1.1 to 1.3 operations (and 1.6's DEQUANT_INT8, 1.9's ROTATE_QUANT_INT8 and DEQUANT_ACC, 1.11's HEAD_ROPE, 1.12's SWIGLU_ACC, 1.13's VSA_SELECT,
// 1.14's CONVERT_ROWS, 1.15's DEQUANT_Q6_K) of the CUDA backend plugin (native/backends/cuda): the runner that maps an operation
// request onto the kernels in zethus_ops_kernels.cu (and zethus_conv_kernels.cuh, which it includes) and enqueues them
// on the context's stream.
//
// This is the CUDA port of zethus_ops_hip.cpp (the HIP plugin's runner), as separate code: the same planning, the same kernel names, argument
// lists and launch geometry (the kernels are the port of the HIP ones, and the geometry is the one they are written for).
//
// The definitions of the operations, their buffers and their aliasing rules are in zethus/abi/backend.h; the plugin
// adapter has already validated the descriptor, checked every buffer extent and enforced the aliasing rule before
// run() is called. What this file decides is only what the kernels cover:
//
//   - activations and vectors stored as F32 or BF16, each independently; arithmetic is float32 and every output
//     element is rounded once to the output type. F16 is not implemented and is Unsupported, not converted.
//   - 32-bit indexing: a request with a tensor of more than 2^31 - 1 elements is Unsupported, not split.
//   - one launch per operation, no host synchronisation: the work is enqueued on the context's stream and a failure
//     of the work itself is reported by the next synchronize or download, as the ABI says.
//   - WHAT IS CLAIMED. Every operation that has a kernel in the device image is answered, and each is held by a device test that ran it on a
//     real NVIDIA GPU: the shared conformance cases (ZT_CONFORMANCE_OP_DEVICE_CASES, in cuda_gpu_test) for ABI 1.1 to 1.3 and DEQUANT_INT8, and the
//     per-operation tests cuda_row_norm_test, cuda_head_rope_test, cuda_swiglu_acc_test, cuda_vsa_select_test, cuda_convert_rows_test,
//     cuda_w8a8_test (ROTATE_QUANT_INT8 and DEQUANT_ACC) and cuda_dequant_q6_k_test. CONV and CONV_TRANSPOSE have two kernels: the float32
//     tile kernels for every geometry and type the ABI allows, and, for bf16 activations, filter and bias with per-group channel counts that are
//     multiples of 8 and aligned buffers, the matrix-core kernels (conv_uses_matrix_cores; ZETHUS_CONV_KERNEL=float32 selects the first). Both
//     are held by cuda_gpu_test's conformance cases, the second also by cuda_conv_mma_test (a sweep against a double-precision oracle) and, as
//     graphs, by the cuda_ltx25_*_test golden tests. What a pass means is bounded by its receipt
//     (outputs/receipts): that device, driver, toolkit and binary, nothing else. The seven operations with no kernel yet (attention and the
//     tile-order operations) are Unsupported, by name.
//
// The kernels are looked up by name in the device image the build embedded (CudaContext::kernel); the names are
// zethus_<operation>_<activation>_<vector type>, spelled f32 or bf16, and an operation that takes no vector uses f32
// in the last position (ADD and DEPTH_TO_SPACE are of that kind; CONV's "vector type" is the type of its filter and
// bias). SOFTMAX_ROWS with OUTPUT_AUX is zethus_softmax_rows_<activation>_to_<output type>. This file computes those
// names and never a mangled one.
//
// CONV and DEPTH_TO_SPACE take their launch arguments as one struct (zethus_conv_args.h) and run on a grid worked out
// here: CONV one block per tile of 64 output positions by 64 output channels of one group. Everything the ABI allows
// runs (strides, dilations, groups, padding); what the kernels cannot index is refused in plan().
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "zethus/backend/ops.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_conv_args.h"

namespace zethus::cuda {
namespace {

using backend::OpKind;
using backend::OpOperands;
using backend::OpProblem;

// The block size zethus_ops_kernels.cu is written for (kThreads there). Row operations launch one block per row.
constexpr std::uint32_t kThreads = 256;
// A grid-stride kernel is correct for any grid of at least one block; the cap only keeps the launch modest.
constexpr std::uint64_t kMaxBlocks = std::uint64_t{1} << 20;

// ROW_NORM of a row of at most kRowNormWaveCols columns runs as zethus_row_norm_wave_*: one group of 32 lanes a row, kRowNormRowsPerBlock rows a
// block, instead of one 256-thread block a row. The same sum in the same tree, so the same bits (cuda_row_norm_test.cpp holds the pair to it, to the
// bit, at every width from 1 to 5376 columns); what changes is the cost: the q/k norm of FastH3 (1.17 million rows of 128 columns a call) took 4.2 ms
// with a block a row on the HIP plugin, five times the time its data needs; the wave kernel does it in 0.78 ms on the RTX 5070 Ti (766 GB/s).
constexpr std::int64_t kRowNormWaveCols = 256;
constexpr std::uint64_t kRowNormRowsPerBlock = kThreads / 32;

// ZETHUS_ROW_NORM_KERNEL=block takes the block-a-row kernel at every width, as a diagnostic (what a step costs with each; the bits are the same
// either way). Read once, when the first operation runs.
bool row_norm_wave_allowed() {
  static const bool allowed = [] {
    const char* text = std::getenv("ZETHUS_ROW_NORM_KERNEL");
    return text == nullptr || std::string(text) != "block";
  }();
  return allowed;
}

bool row_norm_uses_wave(const OpProblem& p) { return p.cols <= kRowNormWaveCols && row_norm_wave_allowed(); }

// The kernels carry their own copies of the row-norm flag bits (they cannot include the ABI header).
static_assert(ZETHUS_ROWNORM_RMS == (1u << 0) && ZETHUS_ROWNORM_WEIGHT == (1u << 1) && ZETHUS_ROWNORM_SCALE == (1u << 2) &&
                  ZETHUS_ROWNORM_SHIFT == (1u << 3) && ZETHUS_ROWNORM_SCALE_PLUS_ONE == (1u << 4) && ZETHUS_ROWNORM_SILU == (1u << 5) &&
                  ZETHUS_HEAD_ROPE_NORM == (1u << 0) && ZETHUS_CONVERT_AFFINE == (1u << 0),
              "zethus_ops_kernels.cu mirrors these flag values");
// ... and VSA_SELECT's limits (kSelectMaxRegions and kSelectMaxTiles there: the regions of its table and the tiles whose keys fit its shared memory).
static_assert(ZETHUS_VSA_SELECT_MAX_REGIONS == 8u && ZETHUS_VSA_SELECT_MAX_TILES == 1024u, "zethus_ops_kernels.cu mirrors these limits");

// HEAD_ROPE holds a head's row in registers, a lane to 4 or 8 channels (zethus_ops_kernels.cu: kSlots), so a head of up to 256 channels runs; a
// wider one is Unsupported, not split. One group of 32 lanes a (token, head) row, as the narrow row norm: eight rows a block.
constexpr std::int64_t kHeadRopeMaxHeadDim = 256;

// The tile CONV computes per block (kConvTileM and kConvTileN in zethus_conv_kernels.cuh).
constexpr std::uint64_t kConvTileM = 64;
constexpr std::uint64_t kConvTileN = 64;
// The tile of the matrix-core CONV and CONV_TRANSPOSE (kMmaTileM and kMmaTileN there).
constexpr std::uint64_t kConvMmaTileM = 128;
constexpr std::uint64_t kConvMmaTileN = 128;

// CONV and CONV_TRANSPOSE run on the tensor cores (zethus_conv_mma_bf16_bf16 and its transposed twin) when the request is the shape the video
// decoder and the upscaler send: bf16 activations, filter and bias; every group with a multiple of 8 input and of 8 output channels, so that a
// 16-byte piece of a row is whole; x and the filter 16-byte aligned and y 4-byte aligned (the kernel loads with cp.async and stores bf16 pairs).
// Anything else runs the float32 kernels, which take every geometry and every pair of types. The matrix cores add the products in another order
// than the float32 kernels do (the ABI leaves the order to the backend), so the two can differ in the last bit of a float32 sum.
//
// ZETHUS_CONV_KERNEL=float32 runs the float32 kernels for every request, as a diagnostic (what a decode costs with each, and how far the
// results are apart). Read at every call: it is a getenv, nothing next to a convolution.
bool conv_uses_matrix_cores(const OpProblem& p, const OpOperands& o) {
  if (p.kind != OpKind::Conv && p.kind != OpKind::ConvTranspose) return false;
  if (p.dtype != DType::BF16 || p.aux_dtype != DType::BF16) return false;
  const backend::OpGeometry& g = p.geometry;
  if ((g.channels_in / g.groups) % 8 != 0 || (g.channels_out / g.groups) % 8 != 0) return false;
  if (reinterpret_cast<std::uintptr_t>(o.ptr[0]) % 16 != 0 || reinterpret_cast<std::uintptr_t>(o.ptr[2]) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(o.ptr[1]) % 4 != 0) {
    return false;
  }
  const char* text = std::getenv("ZETHUS_CONV_KERNEL");
  return text == nullptr || std::string(text) != "float32";
}

// A depthwise CONV or CONV_TRANSPOSE (groups == channels in == channels out: one channel per group) runs its own kernel, one thread to an output element
// (zethus_conv_depthwise_* and zethus_conv_transpose_depthwise_*, zethus_conv_kernels.cuh): the tiled kernels give every group a 64 x 64 tile of which one
// column is real, which is a hundredth of the card's rate on a vocoder's anti-aliasing filters. It sums the taps in the order the tiled kernels do, so the
// bytes it returns are theirs (cuda_conv_depthwise_test). ZETHUS_CONV_DEPTHWISE=off runs the tiled kernels for these requests, as the diagnostic and the
// reference; read at every call, a getenv next to a convolution.
bool conv_is_depthwise(const OpProblem& p) {
  if (p.kind != OpKind::Conv && p.kind != OpKind::ConvTranspose) return false;
  const backend::OpGeometry& g = p.geometry;
  if (g.groups != g.channels_in || g.groups != g.channels_out) return false;
  const char* text = std::getenv("ZETHUS_CONV_DEPTHWISE");
  return text == nullptr || std::string(text) != "off";
}

// ROTATE_QUANT_INT8 keeps the rotated row in shared memory: the narrow entry point holds up to kQuantNarrowCols columns, the wide one up to
// kQuantWideCols (zethus_ops_kernels.cu); a wider row is Unsupported, not split.
constexpr std::int64_t kQuantNarrowCols = 8192;
constexpr std::int64_t kQuantWideCols = 16384;
// The wide entry point takes its shared memory dynamically (51,200 bytes is past the 48 KB a static allocation may have on NVIDIA hardware): the
// rotated row (kQuantWideCols bf16 values), the exchange (16 groups of 16 threads x 17 floats) and the reduction scratch (kThreads floats), as
// zethus_ops_kernels.cu carves them.
constexpr std::uint32_t kRotateQuantWideSharedBytes = static_cast<std::uint32_t>(kQuantWideCols) * 2u + 16u * 16u * 17u * 4u + kThreads * 4u;
static_assert(kRotateQuantWideSharedBytes == 51200u, "zethus_ops_kernels.cu carves exactly these bytes out of the dynamic shared memory");

// The kinds whose kernels are not in zethus_ops_kernels.cu: attention and the tile-order operations. (HIP builds them as their own code objects; the
// CUDA plugin has none yet.)
bool has_kernel(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::FlashAttn:
    case OpKind::VedaSparseAttn:
    case OpKind::GatherTiles:
    case OpKind::ScatterTiles:
    case OpKind::ScatterGated:
    case OpKind::TripPool:
    case OpKind::TileScores:
    case OpKind::GemmNvfp4: return false;  // GEMM_NVFP4 is cuBLASLt's (zethus_nvfp4_cuda.cpp)
    default: return true;
  }
}

const char* storage_name(DType type) noexcept {
  switch (type) {
    case DType::F32: return "f32";
    case DType::BF16: return "bf16";
    default: return nullptr;
  }
}

// The vector type in a kernel name: the aux type when the request uses vectors, f32 otherwise.
const char* vector_name(const OpProblem& p) noexcept {
  return backend::op_uses_aux(p.kind, p.flags) ? storage_name(p.aux_dtype) : "f32";
}

std::string kernel_name(const OpProblem& p, bool matrix_cores = false, bool depthwise = false) {
  const char* activation = storage_name(p.dtype);
  switch (p.kind) {
    case OpKind::RowNorm:
      if (row_norm_uses_wave(p)) return strf("zethus_row_norm_wave_%s_%s", activation, vector_name(p));
      return strf("zethus_row_norm_%s_%s", activation, vector_name(p));
    case OpKind::BiasAdd: return strf("zethus_bias_add_%s_%s", activation, vector_name(p));
    case OpKind::GeluTanh: return strf("zethus_gelu_tanh_%s_f32", activation);
    case OpKind::SoftmaxRows:
      // With OUTPUT_AUX the second type is the type of y, not a vector: the kernel is named for both types.
      if (p.has(ZETHUS_SOFTMAX_OUTPUT_AUX)) return strf("zethus_softmax_rows_%s_to_%s", activation, storage_name(p.aux_dtype));
      return strf("zethus_softmax_rows_%s_f32", activation);
    case OpKind::HeadsSplit: return strf("zethus_heads_split_%s_%s", activation, vector_name(p));
    case OpKind::HeadsMerge: return strf("zethus_heads_merge_%s_%s", activation, vector_name(p));
    case OpKind::GatedResidual: return strf("zethus_gated_residual_%s_%s", activation, vector_name(p));
    case OpKind::Add: return strf("zethus_add_%s_f32", activation);
    case OpKind::DepthToSpace: return strf("zethus_depth_to_space_%s_f32", activation);
    case OpKind::Conv:
      if (depthwise) return strf("zethus_conv_depthwise_%s_%s", activation, vector_name(p));
      return matrix_cores ? std::string("zethus_conv_mma_bf16_bf16") : strf("zethus_conv_%s_%s", activation, vector_name(p));
    case OpKind::ConvTranspose:
      if (depthwise) return strf("zethus_conv_transpose_depthwise_%s_%s", activation, vector_name(p));
      return matrix_cores ? std::string("zethus_conv_transpose_mma_bf16_bf16") : strf("zethus_conv_transpose_%s_%s", activation, vector_name(p));
    case OpKind::Snake: return strf("zethus_snake_%s_%s", activation, vector_name(p));
    case OpKind::Clamp: return strf("zethus_clamp_%s_f32", activation);
    case OpKind::Mul: return strf("zethus_mul_%s_f32", activation);
    case OpKind::Sqrt: return strf("zethus_sqrt_%s_f32", activation);
    case OpKind::Log: return strf("zethus_log_%s_f32", activation);
    case OpKind::DequantInt8: return strf("zethus_dequant_int8_%s_f32", activation);  // the scales are F32, the result `activation`
    case OpKind::DequantQ6K: return strf("zethus_dequant_q6_k_%s_f32", activation);    // ABI 1.15: the scales are inside the blocks, the result `activation`
    case OpKind::DequantNvfp4: return strf("zethus_dequant_nvfp4_%s_f32", activation);  // ABI 1.18: bytes in, the result `activation`
    case OpKind::DequantW4a8: return "zethus_dequant_w4a8";  // ABI 1.20: bytes and floats in, int8 out: no activation type in the name
    case OpKind::QuantNvfp4: return strf("zethus_quant_nvfp4_%s_f32", activation);      // ABI 1.19: the activation in, bytes out (four launches: see run())
    case OpKind::DequantAcc: return strf("zethus_dequant_acc_%s_f32", activation);    // ABI 1.9: the scales are F32, the result `activation`
    case OpKind::SwigluAcc: return strf("zethus_swiglu_acc_%s_f32", activation);      // ABI 1.12: the same
    case OpKind::VsaSelect: return "zethus_vsa_select_f32";                            // ABI 1.13: F32 scores and I32 tables, one kernel
    case OpKind::ConvertRows:                                                          // ABI 1.14: named for the source's type and the result's
      return strf("zethus_convert_rows_%s_to_%s", storage_name(p.aux_dtype), activation);
    case OpKind::HeadRope: return strf("zethus_head_rope_%s_%s", activation, vector_name(p));  // ABI 1.11: the vector is the norm's weight
    case OpKind::RotateQuantInt8:
      // ABI 1.9: bf16 in, float32 scales; the entry point is chosen by the row's width (the shared memory it holds)
      return strf("zethus_rotate_quant_int8_bf16_f32%s", p.cols > kQuantNarrowCols ? "_wide" : "");
    case OpKind::FlashAttn:
    case OpKind::VedaSparseAttn:
    case OpKind::GatherTiles:
    case OpKind::ScatterTiles:
    case OpKind::ScatterGated:
    case OpKind::TripPool:
    case OpKind::TileScores:
    case OpKind::GemmNvfp4: break;  // the attention and Veda code objects, and cuBLASLt, name their own kernels
  }
  return {};
}

std::uint32_t u32(std::int64_t value) noexcept { return static_cast<std::uint32_t>(value); }  // plan() checked the range

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) noexcept { return (a + b - 1) / b; }

std::uint32_t blocks_for(std::uint64_t elements) noexcept {
  const std::uint64_t needed = (elements + kThreads - 1) / kThreads;
  return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(needed, 1, kMaxBlocks));
}

// Every kernel argument is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(CudaContext& ctx, CUfunction function, std::uint32_t blocks, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, blocks, kThreads, params);
}

// The same with dynamic shared memory (the wide ROTATE_QUANT_INT8).
template <class... Args>
Status enqueue_shared(CudaContext& ctx, CUfunction function, std::uint32_t blocks, std::uint32_t shared_bytes, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, blocks, 1, 1, kThreads, shared_bytes, params);
}

class CudaOpRunner final : public backend::OpRunner {
 public:
  Status supports(const OpProblem& p) const override {
    auto planned = plan(p);
    if (!planned) return std::move(planned).take_error();
    if (p.kind == OpKind::Q4KGemv) return make_error(Errc::Unsupported, "the CUDA backend has no Q4_K_GEMV kernel");
    if (p.kind == OpKind::Q6KGemv) return make_error(Errc::Unsupported, "the CUDA backend has no Q6_K_GEMV kernel");
    if (p.kind == OpKind::Q4KGemm) return make_error(Errc::Unsupported, "the CUDA backend has no Q4_K_GEMM kernel");
    if (p.kind == OpKind::Q6KGemm) return make_error(Errc::Unsupported, "the CUDA backend has no Q6_K_GEMM kernel");
    if (p.kind == OpKind::SiluMul) return make_error(Errc::Unsupported, "the CUDA backend has no SILU_MUL kernel");
    if (p.kind == OpKind::QwenGdnConv) return make_error(Errc::Unsupported, "the CUDA backend has no QWEN_GDN_CONV kernel");
    if (p.kind == OpKind::QwenGdnHeads) return make_error(Errc::Unsupported, "the CUDA backend has no QWEN_GDN_HEADS kernel");
    if (p.kind == OpKind::QwenAttnPrep) return make_error(Errc::Unsupported, "the CUDA backend has no QWEN_ATTN_PREP kernel");
    if (p.kind == OpKind::QwenAttnCore) return make_error(Errc::Unsupported, "the CUDA backend has no QWEN_ATTN_CORE kernel");
    if (p.kind == OpKind::F32Gemm) return make_error(Errc::Unsupported, "the CUDA backend has no F32_GEMM kernel");
    if (p.kind == OpKind::Q4KGemvSplit) return make_error(Errc::Unsupported, "the CUDA backend has no Q4_K_GEMV_SPLIT kernel");
    if (p.kind == OpKind::Q6KGemvSplit) return make_error(Errc::Unsupported, "the CUDA backend has no Q6_K_GEMV_SPLIT kernel");
    return {};
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    auto planned = plan(p);  // the adapter asked already; a direct caller might not have
    if (!planned) return std::move(planned).take_error();
    if (o.count != planned.value().size()) {
      return make_error(Errc::Internal, strf("%s: %zu operands were passed, the operation takes %zu", describe_op_text(p).c_str(),
                                             o.count, planned.value().size()));
    }

    auto& ctx = static_cast<CudaContext&>(base);
    const bool matrix_cores = conv_uses_matrix_cores(p, o);
    const bool depthwise = conv_is_depthwise(p);
    auto function = ctx.kernel(ops_device_images(), kernel_name(p, matrix_cores, depthwise));
    if (!function) return std::move(function).take_error();

    const std::uint32_t rows = static_cast<std::uint32_t>(p.rows);
    const std::uint32_t cols = static_cast<std::uint32_t>(p.cols);
    const std::uint32_t heads = static_cast<std::uint32_t>(p.heads);
    const std::uint32_t head_dim = static_cast<std::uint32_t>(p.head_dim);
    const std::uint32_t elements = rows * cols;  // fits: plan() checked every tensor against 2^31 - 1 elements
    const void* none = nullptr;

    switch (p.kind) {
      case OpKind::RowNorm: {
        std::size_t next = 2;
        const void* weight = none;
        const void* scale = none;
        const void* shift = none;
        if (p.has(ZETHUS_ROWNORM_WEIGHT)) weight = o.ptr[next++];
        if (p.has(ZETHUS_ROWNORM_SCALE)) scale = o.ptr[next++];
        if (p.has(ZETHUS_ROWNORM_SHIFT)) shift = o.ptr[next++];
        const std::uint32_t flags = p.flags;
        if (row_norm_uses_wave(p)) {  // the wave kernel takes the number of rows too: its last block may be partly empty
          const auto blocks = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, ceil_div(rows, kRowNormRowsPerBlock)));
          return enqueue(ctx, function.value(), blocks, static_cast<const void*>(o.ptr[0]), o.ptr[1], weight, scale, shift, cols, rows, p.eps,
                         flags);
        }
        return enqueue(ctx, function.value(), rows, static_cast<const void*>(o.ptr[0]), o.ptr[1], weight, scale, shift, cols, p.eps,
                       flags);
      }
      case OpKind::BiasAdd:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1],
                       static_cast<const void*>(o.ptr[2]), elements, cols);
      case OpKind::GeluTanh:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1], elements);
      case OpKind::SoftmaxRows:
        return enqueue(ctx, function.value(), rows, static_cast<const void*>(o.ptr[0]), o.ptr[1], cols);
      case OpKind::HeadsSplit: {
        const bool rope = p.has(ZETHUS_HEADS_SPLIT_ROPE);
        const void* cos_table = rope ? o.ptr[2] : none;
        const void* sin_table = rope ? o.ptr[3] : none;
        const std::uint32_t rotate = rope ? 1u : 0u;
        return enqueue(ctx, function.value(), blocks_for(std::uint64_t{rows} * heads * head_dim), static_cast<const void*>(o.ptr[0]),
                       o.ptr[1], cos_table, sin_table, rows, heads, head_dim, rotate);
      }
      case OpKind::HeadsMerge: {
        const bool gated = p.has(ZETHUS_HEADS_MERGE_GATE);
        const void* gate = gated ? o.ptr[2] : none;
        const std::uint32_t gate_on = gated ? 1u : 0u;
        return enqueue(ctx, function.value(), blocks_for(std::uint64_t{rows} * heads * head_dim), static_cast<const void*>(o.ptr[0]),
                       o.ptr[1], gate, rows, heads, head_dim, gate_on, p.scalar);
      }
      case OpKind::GatedResidual:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), o.ptr[3], elements, cols);
      case OpKind::Add:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], elements);
      case OpKind::DepthToSpace: {
        const backend::OpGeometry& g = p.geometry;
        ZethusShuffleArgs args{};
        args.x = o.ptr[0];
        args.y = o.ptr[1];
        args.count = u32(g.out_extent[0] * g.out_extent[1] * g.out_extent[2] * g.channels_out);
        args.extent1 = u32(g.extent[1]);
        args.extent2 = u32(g.extent[2]);
        args.out1 = u32(g.out_extent[1]);
        args.out2 = u32(g.out_extent[2]);
        args.cin = u32(g.channels_in);
        args.cout = u32(g.channels_out);
        args.block0 = u32(g.stride[0]);
        args.block1 = u32(g.stride[1]);
        args.block2 = u32(g.stride[2]);
        args.drop = p.has(ZETHUS_DEPTH_TO_SPACE_DROP_FIRST) ? 1u : 0u;
        args.width_first = p.has(ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST) ? 1u : 0u;
        return enqueue(ctx, function.value(), blocks_for(args.count), args);
      }
      case OpKind::Conv: {
        const backend::OpGeometry& g = p.geometry;
        ZethusConvArgs args{};
        args.x = o.ptr[0];
        args.y = o.ptr[1];
        args.weight = o.ptr[2];
        args.bias = p.has(ZETHUS_CONV_BIAS) ? o.ptr[3] : nullptr;
        for (int axis = 0; axis < 3; ++axis) {
          args.extent[axis] = u32(g.extent[axis]);
          args.out_extent[axis] = u32(g.out_extent[axis]);
          args.kernel[axis] = u32(g.kernel[axis]);
          args.stride[axis] = u32(g.stride[axis]);
          args.dilation[axis] = u32(g.dilation[axis]);
          args.pad_before[axis] = u32(g.pad_before[axis]);
        }
        args.replicate = (p.has(ZETHUS_CONV_REPLICATE_AXIS0) ? 1u : 0u) | (p.has(ZETHUS_CONV_REPLICATE_AXIS1) ? 2u : 0u) |
                         (p.has(ZETHUS_CONV_REPLICATE_AXIS2) ? 4u : 0u);
        args.cin = u32(g.channels_in);
        args.cout = u32(g.channels_out);
        args.groups = u32(g.groups);
        args.cin_group = u32(g.channels_in / g.groups);
        args.cout_group = u32(g.channels_out / g.groups);
        args.positions = u32(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
        args.tiles_m = static_cast<std::uint32_t>(ceil_div(args.positions, matrix_cores ? kConvMmaTileM : kConvTileM));
        args.tiles_n = static_cast<std::uint32_t>(ceil_div(args.cout_group, matrix_cores ? kConvMmaTileN : kConvTileN));
        // A depthwise kernel takes a thread to an output element (plan() checked that y has fewer than 2^31 elements) and loops over the grid.
        if (depthwise) return enqueue(ctx, function.value(), blocks_for(std::uint64_t{args.positions} * args.cout), args);
        const std::uint64_t blocks = std::uint64_t{args.tiles_m} * args.tiles_n * args.groups;  // plan() checked it fits
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(blocks), args);
      }
      case OpKind::ConvTranspose: {
        const backend::OpGeometry& g = p.geometry;
        ZethusConvArgs args{};
        args.x = o.ptr[0];
        args.y = o.ptr[1];
        args.weight = o.ptr[2];
        args.bias = p.has(ZETHUS_CONV_TRANSPOSE_BIAS) ? o.ptr[3] : nullptr;
        for (int axis = 0; axis < 3; ++axis) {
          args.extent[axis] = u32(g.extent[axis]);
          args.out_extent[axis] = u32(g.out_extent[axis]);
          args.kernel[axis] = u32(g.kernel[axis]);
          args.stride[axis] = u32(g.stride[axis]);
          args.dilation[axis] = u32(g.dilation[axis]);
          args.pad_before[axis] = u32(g.pad_before[axis]);
        }
        args.replicate = (p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0) ? 1u : 0u) |
                         (p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1) ? 2u : 0u) |
                         (p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2) ? 4u : 0u);
        args.cin = u32(g.channels_in);
        args.cout = u32(g.channels_out);
        args.groups = u32(g.groups);
        args.cin_group = u32(g.channels_in / g.groups);
        args.cout_group = u32(g.channels_out / g.groups);
        args.positions = u32(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
        args.tiles_m = static_cast<std::uint32_t>(ceil_div(args.positions, matrix_cores ? kConvMmaTileM : kConvTileM));
        args.tiles_n = static_cast<std::uint32_t>(ceil_div(args.cout_group, matrix_cores ? kConvMmaTileN : kConvTileN));
        // A depthwise kernel takes a thread to an output element (plan() checked that y has fewer than 2^31 elements) and loops over the grid.
        if (depthwise) return enqueue(ctx, function.value(), blocks_for(std::uint64_t{args.positions} * args.cout), args);
        const std::uint64_t blocks = std::uint64_t{args.tiles_m} * args.tiles_n * args.groups;  // plan() checked it fits
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(blocks), args);
      }
      case OpKind::Snake:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1],
                       static_cast<const void*>(o.ptr[2]), static_cast<const void*>(o.ptr[3]), elements, cols);
      case OpKind::Clamp:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1], elements, p.eps,
                       p.scalar);
      case OpKind::Mul:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), o.ptr[2], elements);
      case OpKind::Sqrt:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1], elements);
      case OpKind::Log:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1], elements);
      case OpKind::DequantInt8:
        // q, scale, out: one block per row (the kernel steps through the rows when there are more of them than the cap)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, kMaxBlocks)),
                       static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]), o.ptr[2], rows, cols);
      case OpKind::DequantQ6K:
        // blocks, out: a thread takes four outputs when the result's address allows a quad store, one otherwise (the
        // kernel's grid-stride loop covers the rest either way)
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 4)), static_cast<const void*>(o.ptr[0]), o.ptr[1], rows,
                       cols);
      case OpKind::DequantNvfp4:
        // packed, scales, out, and the tensor scale: a thread takes four outputs when the result's address allows a quad store, one otherwise (the
        // kernel's grid-stride loop covers the rest either way)
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 4)), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), o.ptr[2], rows, cols, p.scalar);
      case OpKind::QuantNvfp4: {
        // in, packed, scales, alpha: four launches on the stream (begin, amax, quantize, finish; see zethus_ops_kernels.cu). The amax pass takes a grid
        // of a few thousand blocks at most, so the atomics that gather the maximum are a few thousand; the quantize pass is a thread to a byte of the
        // swizzled scale storage.
        const std::string amax_name = strf("zethus_quant_nvfp4_amax_%s", storage_name(p.dtype));
        auto begin = ctx.kernel(ops_device_images(), "zethus_quant_nvfp4_begin");
        if (!begin) return std::move(begin).take_error();
        auto amax = ctx.kernel(ops_device_images(), amax_name);
        if (!amax) return std::move(amax).take_error();
        auto finish = ctx.kernel(ops_device_images(), "zethus_quant_nvfp4_finish");
        if (!finish) return std::move(finish).take_error();
        void* alpha = o.ptr[3];
        void* begin_params[] = {static_cast<void*>(&alpha)};
        if (Status st = ctx.launch(begin.value(), 1, 1, 1, 1, 0, begin_params); !st.ok()) return st;
        constexpr std::uint64_t kAmaxMaxBlocks = 4096;
        const std::uint32_t amax_blocks = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(ceil_div(elements, std::uint64_t{kThreads} * 4), 1, kAmaxMaxBlocks));
        if (Status st = enqueue(ctx, amax.value(), amax_blocks, static_cast<const void*>(o.ptr[0]), alpha, elements); !st.ok()) return st;
        const std::uint64_t scale_bytes = ceil_div(rows, 128) * ceil_div(cols, 64) * 512;
        if (Status st = enqueue(ctx, function.value(), blocks_for(scale_bytes), static_cast<const void*>(o.ptr[0]), o.ptr[1], o.ptr[2],
                                static_cast<const void*>(alpha), rows, cols);
            !st.ok()) {
          return st;
        }
        const float tensor_scale = p.scalar;
        void* finish_params[] = {static_cast<void*>(&alpha), const_cast<float*>(&tensor_scale)};
        return ctx.launch(finish.value(), 1, 1, 1, 1, 0, finish_params);
      }
      case OpKind::DequantW4a8:
        // packed, scales, codebook, out: a thread takes a group of 16 values (its 8 bytes of indices, its scale byte and its 16 outputs); the kernel's
        // grid-stride loop covers the rest
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 16)), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), o.ptr[3], rows, cols);
      case OpKind::DequantAcc:
        // acc, row_scale, col_scale, out: one block per row, as DEQUANT_INT8
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, kMaxBlocks)),
                       static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), o.ptr[3],
                       rows, cols);
      case OpKind::SwigluAcc:
        // gate_acc, value_acc, row_scale, gate_scale, value_scale, out: a thread takes four columns (one when the tensors are not 16-byte aligned or
        // the width is not a multiple of 4; the kernel's grid-stride loop covers the rest)
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 4)), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), static_cast<const void*>(o.ptr[3]),
                       static_cast<const void*>(o.ptr[4]), o.ptr[5], rows, cols);
      case OpKind::VsaSelect: {
        // scores, regions, index: one block a (head, video query tile) row (the kernel steps through the rows when there are more of them than the cap).
        // cols is the tiles, and the prefix tiles are the ones before the video's.
        const std::uint32_t video = u32(p.tiles.video_tiles);
        const std::uint64_t select_rows = std::uint64_t{heads} * video;
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::clamp<std::uint64_t>(select_rows, 1, kMaxBlocks)),
                       static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]), o.ptr[2], heads, cols, cols - video);
      }
      case OpKind::ConvertRows: {
        // src, dst, [factor, shift]: a thread takes four columns (one when the tensors are not 16-byte aligned or the width is not a multiple of 4;
        // the kernel's grid-stride loop covers the rest)
        const bool affine = p.has(ZETHUS_CONVERT_AFFINE);
        const void* factor = affine ? o.ptr[2] : none;
        const void* shift = affine ? o.ptr[3] : none;
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 4)), static_cast<const void*>(o.ptr[0]), o.ptr[1], factor, shift, rows,
                       cols, p.flags);
      }
      case OpKind::RotateQuantInt8: {
        // x, q, scale: one block per row (the kernel steps through the rows when there are more of them than the cap). The wide entry point takes
        // its shared memory dynamically.
        const auto blocks = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, kMaxBlocks));
        if (p.cols > kQuantNarrowCols) {
          return enqueue_shared(ctx, function.value(), blocks, kRotateQuantWideSharedBytes, static_cast<const void*>(o.ptr[0]), o.ptr[1], o.ptr[2],
                                rows, cols);
        }
        return enqueue(ctx, function.value(), blocks, static_cast<const void*>(o.ptr[0]), o.ptr[1], o.ptr[2], rows, cols);
      }
      case OpKind::HeadRope: {
        // x, y, [weight], cos, sin: a 32-lane group a (token, head) row, eight rows a block; the kernel takes the number of rows (the last block may be
        // partly empty). plan() checked that tokens * heads * head_dim fits in 32 bits, which bounds the row count.
        std::size_t next = 2;
        const void* weight = p.has(ZETHUS_HEAD_ROPE_NORM) ? o.ptr[next++] : none;
        const void* cos_table = o.ptr[next++];
        const void* sin_table = o.ptr[next++];
        const auto head_rows = static_cast<std::uint32_t>(std::uint64_t{rows} * heads);
        const auto blocks = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, ceil_div(head_rows, kRowNormRowsPerBlock)));
        return enqueue(ctx, function.value(), blocks, static_cast<const void*>(o.ptr[0]), o.ptr[1], weight, cos_table, sin_table, head_dim, cols,
                       heads, head_rows, p.eps, p.flags);
      }
      case OpKind::FlashAttn:
      case OpKind::VedaSparseAttn:
      case OpKind::GatherTiles:
      case OpKind::ScatterTiles:
      case OpKind::TripPool:
      case OpKind::TileScores:
      case OpKind::ScatterGated:
      case OpKind::GemmNvfp4:
        break;  // the attention and Veda code objects' runners, and the cuBLASLt one, take these before this one is asked
    }
    return make_error(Errc::Unsupported, strf("the CUDA plugin has no kernel for %s", describe_op_text(p).c_str()));
  }

 private:
  static std::string describe_op_text(const OpProblem& p) { return backend::describe_op(p); }

  // Everything static that decides whether the kernels cover the request, and the operation's buffers (so run() can
  // check the operand count it was given against them).
  static Result<std::vector<backend::OpBuffer>> plan(const OpProblem& p) {
    if (!has_kernel(p.kind)) {
      return make_error(Errc::Unsupported, strf("the CUDA plugin has no kernel for %s yet: the attention and tile-order operations are not ported "
                                                "(HIP carries them as their own code objects)",
                                                describe_op_text(p).c_str()));
    }
    if (p.kind != OpKind::DequantW4a8 && storage_name(p.dtype) == nullptr) {  // (DEQUANT_W4A8 writes int8: no activation type)
      return make_error(Errc::Unsupported, strf("the CUDA operation kernels store tensors as F32 or BF16; %s is not one of them (%s). "
                                                "Nothing is converted behind the caller's back.",
                                                dtype_name(p.dtype), describe_op_text(p).c_str()));
    }
    // (VSA_SELECT's aux type is I32, its tables; validate_op_desc admitted nothing else.)
    if (backend::op_uses_aux(p.kind, p.flags) && p.kind != OpKind::VsaSelect && storage_name(p.aux_dtype) == nullptr) {
      return make_error(Errc::Unsupported, strf("the CUDA operation kernels store vectors and outputs as F32 or BF16; %s is not one of them (%s). "
                                                "Nothing is converted behind the caller's back.",
                                                dtype_name(p.aux_dtype), describe_op_text(p).c_str()));
    }
    auto buffers = backend::op_buffers(p);
    if (!buffers) return std::move(buffers).take_error();
    const std::uint64_t largest = backend::op_max_elements(buffers.value());
    if (largest > backend::kOpInt32Elements) {
      return make_error(Errc::Unsupported,
                        strf("the CUDA operation kernels index with 32 bits; %s has a tensor of %llu elements, more than %llu (the "
                             "operation is not split or truncated)",
                             describe_op_text(p).c_str(), static_cast<unsigned long long>(largest),
                             static_cast<unsigned long long>(backend::kOpInt32Elements)));
    }
    if (p.kind == OpKind::VsaSelect && p.cols > static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES)) {
      return make_error(Errc::Unsupported,
                        strf("the CUDA VSA_SELECT kernel keeps a row's keys in shared memory, up to %u tiles; %s has %lld (the row is not split behind the "
                             "caller's back)",
                             static_cast<unsigned>(ZETHUS_VSA_SELECT_MAX_TILES), describe_op_text(p).c_str(), static_cast<long long>(p.cols)));
    }
    if (p.kind == OpKind::HeadRope && p.head_dim > kHeadRopeMaxHeadDim) {
      return make_error(Errc::Unsupported,
                        strf("the CUDA HEAD_ROPE kernel keeps a head's row in registers, up to %lld channels; %s has %lld (the row is not split "
                             "behind the caller's back)",
                             static_cast<long long>(kHeadRopeMaxHeadDim), describe_op_text(p).c_str(), static_cast<long long>(p.head_dim)));
    }
    if (p.kind == OpKind::RotateQuantInt8 && p.cols > kQuantWideCols) {
      return make_error(Errc::Unsupported,
                        strf("the CUDA ROTATE_QUANT_INT8 kernel keeps the rotated row in shared memory, up to %lld columns; %s has %lld (the row is not split "
                             "behind the caller's back)",
                             static_cast<long long>(kQuantWideCols), describe_op_text(p).c_str(), static_cast<long long>(p.cols)));
    }
    if (p.kind == OpKind::Conv) {
      // The kernel computes input coordinates in 32-bit signed integers: the padded extent of every axis (which bounds the
      // coordinates, the stride and the dilated kernel) has to fit, and so does the number of blocks.
      const backend::OpGeometry& g = p.geometry;
      for (int axis = 0; axis < 3; ++axis) {
        const std::uint64_t padded = static_cast<std::uint64_t>(g.pad_before[axis]) + static_cast<std::uint64_t>(g.extent[axis]) +
                                     static_cast<std::uint64_t>(g.pad_after[axis]);
        if (padded > backend::kOpInt32Elements) {
          return make_error(Errc::Unsupported,
                            strf("the CUDA CONV kernel indexes with 32 bits; %s has a padded extent of %llu along axis %d, more than %llu",
                                 describe_op_text(p).c_str(), static_cast<unsigned long long>(padded), axis,
                                 static_cast<unsigned long long>(backend::kOpInt32Elements)));
        }
      }
      const std::uint64_t positions = static_cast<std::uint64_t>(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
      const std::uint64_t blocks = ceil_div(positions, kConvTileM) * ceil_div(static_cast<std::uint64_t>(g.channels_out / g.groups), kConvTileN) *
                                   static_cast<std::uint64_t>(g.groups);
      if (blocks > backend::kOpInt32Elements) {
        return make_error(Errc::Unsupported, strf("the CUDA CONV kernel would need %llu blocks, more than %llu: %s",
                                                  static_cast<unsigned long long>(blocks),
                                                  static_cast<unsigned long long>(backend::kOpInt32Elements), describe_op_text(p).c_str()));
      }
    }
    if (p.kind == OpKind::ConvTranspose) {
      // The kernel works out input coordinates in 32-bit signed integers from the output position, the crop and the
      // dilated kernel: the upsampled extent of every axis (before the crops) bounds them and has to fit, as does
      // the number of blocks.
      const backend::OpGeometry& g = p.geometry;
      for (int axis = 0; axis < 3; ++axis) {
        const std::uint64_t full = static_cast<std::uint64_t>(g.extent[axis] - 1) * static_cast<std::uint64_t>(g.stride[axis]) +
                                   static_cast<std::uint64_t>(g.dilation[axis]) * static_cast<std::uint64_t>(g.kernel[axis] - 1) + 1;
        if (full > backend::kOpInt32Elements) {
          return make_error(Errc::Unsupported,
                            strf("the CUDA CONV_TRANSPOSE kernel indexes with 32 bits; %s has an upsampled extent of %llu along axis %d, more than %llu",
                                 describe_op_text(p).c_str(), static_cast<unsigned long long>(full), axis,
                                 static_cast<unsigned long long>(backend::kOpInt32Elements)));
        }
      }
      const std::uint64_t positions = static_cast<std::uint64_t>(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
      const std::uint64_t blocks = ceil_div(positions, kConvTileM) * ceil_div(static_cast<std::uint64_t>(g.channels_out / g.groups), kConvTileN) *
                                   static_cast<std::uint64_t>(g.groups);
      if (blocks > backend::kOpInt32Elements) {
        return make_error(Errc::Unsupported, strf("the CUDA CONV_TRANSPOSE kernel would need %llu blocks, more than %llu: %s",
                                                  static_cast<unsigned long long>(blocks),
                                                  static_cast<unsigned long long>(backend::kOpInt32Elements), describe_op_text(p).c_str()));
      }
    }
    return std::move(buffers).value();
  }
};

}  // namespace

std::unique_ptr<backend::OpRunner> make_cuda_op_runner() { return std::make_unique<CudaOpRunner>(); }

}  // namespace zethus::cuda
