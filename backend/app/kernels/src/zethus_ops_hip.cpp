// The ABI 1.1 to 1.3 operations (and 1.6's DEQUANT_INT8, 1.9's ROTATE_QUANT_INT8 and DEQUANT_ACC, 1.11's HEAD_ROPE, 1.12's SWIGLU_ACC, 1.13's VSA_SELECT,
// 1.14's CONVERT_ROWS, 1.15's DEQUANT_Q6_K) of the HIP backend plugin (native/backends/hip): the runner that maps an operation
// request onto the kernels in zethus_ops_kernels.hip (and zethus_conv_kernels.hpp, which it includes) and enqueues them
// on the context's stream.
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
//
// The kernels are looked up by name in the device image the build embedded (HipContext::kernel); the names are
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
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_conv_args.h"

namespace zethus::hip {
namespace {

using backend::OpKind;
using backend::OpOperands;
using backend::OpProblem;

// The block size zethus_ops_kernels.hip is written for (kThreads there). Row operations launch one block per row.
constexpr std::uint32_t kThreads = 256;
// A grid-stride kernel is correct for any grid of at least one block; the cap only keeps the launch modest.
constexpr std::uint64_t kMaxBlocks = std::uint64_t{1} << 20;

// ROW_NORM of a row of at most kRowNormWaveCols columns runs as zethus_row_norm_wave_*: one group of 32 lanes a row, kRowNormRowsPerBlock rows a
// block, instead of one 256-thread block a row. The same sum in the same tree, so the same bits (native/tests/backends/hip_row_norm_test.cpp holds
// the two to it); what changes is the cost: the q/k norm of FastH3 (1.17 million rows of 128 columns a call) took 4.2 ms with a block a row, which
// is five times the time its data needs.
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
                  ZETHUS_ROWNORM_L2_CLAMP == (1u << 6) && ZETHUS_HEAD_ROPE_NORM == (1u << 0) && ZETHUS_CONVERT_AFFINE == (1u << 0),
              "zethus_ops_kernels.hip mirrors these flag values");
static_assert(ZETHUS_OP_DIV_ROWS == 36 && ZETHUS_OP_FINITE_ROWS == 37, "ABI 1.22 sampler operation codes (renumbered in the merge: 32-35 went to the NVFP4/W4A8 series)");
static_assert(ZETHUS_OP_Q4_K_GEMM == 40 && ZETHUS_OP_Q6_K_GEMM == 41 && ZETHUS_OP_SILU_MUL == 42, "ABI 1.26 Prompt+ batch codes (zethus_ops_kernels.hip names these kernels)");
static_assert(ZETHUS_OP_QWEN_GDN_CONV == 43 && ZETHUS_OP_QWEN_GDN_HEADS == 44 && ZETHUS_OP_QWEN_ATTN_PREP == 45 && ZETHUS_OP_QWEN_ATTN_CORE == 46 &&
                  ZETHUS_OP_F32_GEMM == 47,
              "ABI 1.26 Prompt+ fused stage codes (zethus_ops_kernels.hip names these kernels)");

// ... and VSA_SELECT's limits (kSelectMaxRegions and kSelectMaxTiles there: the regions of its table and the tiles whose keys fit its LDS).
static_assert(ZETHUS_VSA_SELECT_MAX_REGIONS == 8u && ZETHUS_VSA_SELECT_MAX_TILES == 1024u, "zethus_ops_kernels.hip mirrors these limits");

// HEAD_ROPE holds a head's row in registers, a lane to 4 or 8 channels (zethus_ops_kernels.hip: kSlots), so a head of up to 256 channels runs; a
// wider one is Unsupported, not split. One group of 32 lanes a (token, head) row, as the narrow row norm: eight rows a block.
constexpr std::int64_t kHeadRopeMaxHeadDim = 256;

// The tile CONV computes per block (kConvTileM and kConvTileN in zethus_conv_kernels.hpp).
constexpr std::uint64_t kConvTileM = 64;
constexpr std::uint64_t kConvTileN = 64;

// ROTATE_QUANT_INT8 keeps the rotated row in LDS: the narrow entry point holds up to kQuantNarrowCols columns, the wide one up to
// kQuantWideCols (zethus_ops_kernels.hip); a wider row is Unsupported, not split.
constexpr std::int64_t kQuantNarrowCols = 8192;
constexpr std::int64_t kQuantWideCols = 16384;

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

std::string kernel_name(const OpProblem& p) {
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
    case OpKind::Conv: return strf("zethus_conv_%s_%s", activation, vector_name(p));
    case OpKind::ConvTranspose: return strf("zethus_conv_transpose_%s_%s", activation, vector_name(p));
    case OpKind::Snake: return strf("zethus_snake_%s_%s", activation, vector_name(p));
    case OpKind::Clamp: return strf("zethus_clamp_%s_f32", activation);
    case OpKind::Mul: return strf("zethus_mul_%s_f32", activation);
    case OpKind::Sqrt: return strf("zethus_sqrt_%s_f32", activation);
    case OpKind::Log: return strf("zethus_log_%s_f32", activation);
    case OpKind::DequantInt8: return strf("zethus_dequant_int8_%s_f32", activation);  // the scales are F32, the result `activation`
    case OpKind::DequantQ6K: return strf("zethus_dequant_q6_k_%s_f32", activation);    // ABI 1.15: the scales are inside the blocks, the result `activation`
    case OpKind::Q4KGemv: return "zethus_q4_k_gemv_f32";  // ABI 1.24: packed Q4_K blocks, F32 vector and result
    case OpKind::Q6KGemv: return "zethus_q6_k_gemv_f32";  // ABI 1.25: packed Q6_K blocks (the Prompt+ head), F32 vector and result
    case OpKind::Q4KGemm: return "zethus_q4_k_gemm_f32";  // ABI 1.26: the matvec body over a batch of F32 rows (heads)
    case OpKind::Q6KGemm: return "zethus_q6_k_gemm_f32";  // ABI 1.26: the same over the 210-byte Q6_K blocks
    case OpKind::SiluMul: return "zethus_silu_mul_f32";   // ABI 1.26: (a * sigmoid(a)) * b, F32 elementwise
    case OpKind::QwenGdnConv: return "zethus_qwen_gdn_conv_f32";    // ABI 1.26: the Prompt+ GDN stage
    case OpKind::QwenGdnHeads: return "zethus_qwen_gdn_heads_f32";  // ABI 1.26: the recurrent scan, one block a head
    case OpKind::QwenAttnPrep: return "zethus_qwen_attn_prep_f32";  // ABI 1.26: QK norm, partial RoPE, KV append
    case OpKind::QwenAttnCore: return "zethus_qwen_attn_core_f32";  // ABI 1.26: causal attention with the output gate
    case OpKind::F32Gemm: return "zethus_f32_gemm_f32";             // ABI 1.26: dense F32 weight times a batch of vectors
    case OpKind::Q4KGemvSplit: return "zethus_q4_k_gemv_split_f32";  // ABI 1.26: block-first matvec, atomics into a zeroed out
    case OpKind::Q6KGemvSplit: return "zethus_q6_k_gemv_split_f32";
    case OpKind::DequantNvfp4: return strf("zethus_dequant_nvfp4_%s_f32", activation);  // ABI 1.18: bytes in, the result `activation`
    case OpKind::DequantW4a8: return "zethus_dequant_w4a8";  // ABI 1.20: bytes and floats in, int8 out: no activation type in the name
    case OpKind::DequantAcc: return strf("zethus_dequant_acc_%s_f32", activation);    // ABI 1.9: the scales are F32, the result `activation`
    case OpKind::SwigluAcc: return strf("zethus_swiglu_acc_%s_f32", activation);      // ABI 1.12: the same
    case OpKind::DivRows: return "zethus_div_rows_f32_f32";
    case OpKind::FiniteRows: return "zethus_finite_rows_f32_i32";
    case OpKind::VsaSelect: return "zethus_vsa_select_f32";                            // ABI 1.13: F32 scores and I32 tables, one kernel
    case OpKind::ConvertRows:                                                          // ABI 1.14: named for the source's type and the result's
      return strf("zethus_convert_rows_%s_to_%s", storage_name(p.aux_dtype), activation);
    case OpKind::HeadRope: return strf("zethus_head_rope_%s_%s", activation, vector_name(p));  // ABI 1.11: the vector is the norm's weight
    case OpKind::RotateQuantInt8:
      // ABI 1.28: scalar 0 is the identity path; group 256 keeps its row in LDS and chooses width.
      if (p.scalar == 0.0f) return "zethus_quant_int8_bf16_f32";
      return strf("zethus_rotate_quant_int8_bf16_f32%s", p.cols > kQuantNarrowCols ? "_wide" : "");
    case OpKind::FlashAttn:
    case OpKind::VedaSparseAttn:
    case OpKind::GatherTiles:
    case OpKind::ScatterTiles:
    case OpKind::ScatterGated:
    case OpKind::TripPool:
    case OpKind::TileScores:
    case OpKind::QuantNvfp4:  // ABI 1.19: the FP4 matrix units are NVIDIA's; plan() answers Unsupported before a kernel is asked for
    case OpKind::GemmNvfp4: break;  // the attention and Veda code objects name their own kernels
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
Status enqueue(HipContext& ctx, hipFunction_t function, std::uint32_t blocks, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, blocks, kThreads, params);
}

class HipOpRunner final : public backend::OpRunner {
 public:
  Status supports(const OpProblem& p) const override {
    auto planned = plan(p);
    if (!planned) return std::move(planned).take_error();
    if (p.kind == OpKind::Q4KGemv && p.dtype != DType::F32) {
      return make_error(Errc::Unsupported, "Q4_K_GEMV's HIP kernel reads and writes F32");
    }
    if (p.kind == OpKind::Q6KGemv && p.dtype != DType::F32) {  // ABI 1.25: the same one kernel shape as Q4_K_GEMV
      return make_error(Errc::Unsupported, "Q6_K_GEMV's HIP kernel reads and writes F32");
    }
    if ((p.kind == OpKind::Q4KGemm || p.kind == OpKind::Q6KGemm) && p.dtype != DType::F32) {  // ABI 1.26: the batch kernels are F32
      return make_error(Errc::Unsupported, "the Q4_K/Q6_K_GEMM HIP kernels read and write F32");
    }
    if (p.kind == OpKind::SiluMul && p.dtype != DType::F32) {  // ABI 1.26
      return make_error(Errc::Unsupported, "SILU_MUL's HIP kernel reads and writes F32");
    }
    if ((p.kind == OpKind::Q4KGemvSplit || p.kind == OpKind::Q6KGemvSplit) && p.dtype != DType::F32) {  // ABI 1.26: the split matvecs are F32
      return make_error(Errc::Unsupported, "the split GEMV HIP kernels read and write F32");
    }
    if (backend::op_is_qwen_stage(p.kind) && p.dtype != DType::F32) {  // ABI 1.26: the fused stage kernels are F32
      return make_error(Errc::Unsupported, "the Qwen stage HIP kernels read and write F32");
    }
    return {};
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    auto planned = plan(p);  // the adapter asked already; a direct caller might not have
    if (!planned) return std::move(planned).take_error();
    if (o.count != planned.value().size()) {
      return make_error(Errc::Internal, strf("%s: %zu operands were passed, the operation takes %zu", describe_op_text(p).c_str(),
                                             o.count, planned.value().size()));
    }

    auto& ctx = static_cast<HipContext&>(base);
    auto function = ctx.kernel(ops_device_images(), kernel_name(p));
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
      case OpKind::DivRows:
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), o.ptr[1],
                       static_cast<const void*>(o.ptr[2]), elements, cols);
      case OpKind::FiniteRows:
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, kMaxBlocks)),
                       static_cast<const void*>(o.ptr[0]), o.ptr[1], rows, cols);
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
        const bool gate_ch = p.has(ZETHUS_HEADS_MERGE_GATE_CHANNEL);
        const bool gated = gate_ch || p.has(ZETHUS_HEADS_MERGE_GATE);
        const void* gate = gated ? o.ptr[2] : none;
        const std::uint32_t gate_on = gate_ch ? 2u : (gated ? 1u : 0u);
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
        // ABI 1.19: the reflect bits sit beside the replicate ones; the shared validation refuses both on one axis
        args.reflect = (p.has(ZETHUS_CONV_REFLECT_AXIS0) ? 1u : 0u) | (p.has(ZETHUS_CONV_REFLECT_AXIS1) ? 2u : 0u) |
                       (p.has(ZETHUS_CONV_REFLECT_AXIS2) ? 4u : 0u);
        args.cin = u32(g.channels_in);
        args.cout = u32(g.channels_out);
        args.groups = u32(g.groups);
        args.cin_group = u32(g.channels_in / g.groups);
        args.cout_group = u32(g.channels_out / g.groups);
        args.positions = u32(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
        args.tiles_m = static_cast<std::uint32_t>(ceil_div(args.positions, kConvTileM));
        args.tiles_n = static_cast<std::uint32_t>(ceil_div(args.cout_group, kConvTileN));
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
        args.tiles_m = static_cast<std::uint32_t>(ceil_div(args.positions, kConvTileM));
        args.tiles_n = static_cast<std::uint32_t>(ceil_div(args.cout_group, kConvTileN));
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
      case OpKind::Q4KGemv:
        // blocks, x, out: one thread per output row; its grid-stride loop covers more rows than one launch holds
        return enqueue(ctx, function.value(), blocks_for(rows), static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], rows, cols);
      case OpKind::Q6KGemv:
        // blocks, x, out: one thread per output row, as for Q4_K_GEMV (ABI 1.25)
        return enqueue(ctx, function.value(), blocks_for(rows), static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], rows, cols);
      case OpKind::Q4KGemm:
      case OpKind::Q6KGemm:
        // blocks, x, out, rows, cols, batch: one thread per (output row, batch position) (ABI 1.26)
        return enqueue(ctx, function.value(), blocks_for(static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(p.heads)),
                       static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], rows, cols, static_cast<uint32_t>(p.heads));
      case OpKind::SiluMul:
        // a, b, out, elements: grid-stride elementwise (ABI 1.26)
        return enqueue(ctx, function.value(), blocks_for(elements), static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], elements);
      case OpKind::QwenGdnConv:
        // qkv (in place), conv_w, conv_state: one block per two head-rows of channels (ABI 1.26)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(cols) / static_cast<std::uint64_t>(p.head_dim) / 2, kMaxBlocks)),
                       o.ptr[0], static_cast<const void*>(o.ptr[1]), o.ptr[2], static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                       static_cast<uint32_t>(p.head_dim), p.eps);
      case OpKind::QwenGdnHeads:
        // qkv, z, a, b, ssm, ssn, rec (in place), out: one block per value head (ABI 1.26)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(p.heads), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), static_cast<const void*>(o.ptr[3]),
                       static_cast<const void*>(o.ptr[4]), static_cast<const void*>(o.ptr[5]), o.ptr[6], o.ptr[7],
                       static_cast<uint32_t>(rows), static_cast<uint32_t>(p.heads), static_cast<uint32_t>(p.head_dim), p.eps);
      case OpKind::QwenAttnPrep:
        // qg, k (both in place), v, qk_w, kcache, vcache, pos: one block per (position, head-row) (ABI 1.27);
        // flags carries ZETHUS_QWEN_ATTN_MROPE (ABI 1.29: pos = [2 + 3 * rows], per-row (t, h, w) rope positions)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(rows) * (static_cast<std::uint64_t>(p.heads) + p.heads / 4), kMaxBlocks)),
                       o.ptr[0], o.ptr[1], static_cast<const void*>(o.ptr[2]), static_cast<const void*>(o.ptr[3]), o.ptr[4], o.ptr[5],
                       static_cast<const float*>(o.ptr[6]), static_cast<uint32_t>(rows), static_cast<uint32_t>(p.heads),
                       static_cast<uint32_t>(p.head_dim), static_cast<uint32_t>(cols), p.eps, static_cast<uint32_t>(p.flags));
      case OpKind::QwenAttnCore:
        // qg, kcache, vcache, attn_out: one block per (position, query head) (ABI 1.26)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(rows) * p.heads, kMaxBlocks)), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), static_cast<const void*>(o.ptr[2]), o.ptr[3], static_cast<const float*>(o.ptr[4]), static_cast<uint32_t>(rows),
                       static_cast<uint32_t>(p.heads), static_cast<uint32_t>(p.head_dim));
      case OpKind::F32Gemm:
        // w, x, out, rows, cols, batch: one thread per output row, or one warp per row at batch 1
        return enqueue(ctx, function.value(),
                       p.heads == 1 ? blocks_for(static_cast<std::uint64_t>(rows) * 32u) : blocks_for(rows),
                       static_cast<const void*>(o.ptr[0]), static_cast<const void*>(o.ptr[1]),
                       o.ptr[2], static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(p.heads));
      case OpKind::Q4KGemvSplit:
      case OpKind::Q6KGemvSplit:
        // blocks, x, out, rows, cols: one warp per weight row, lanes over its blocks (ABI 1.26)
        return enqueue(ctx, function.value(), blocks_for(static_cast<std::uint64_t>(rows) * 32u), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), o.ptr[2], static_cast<uint32_t>(rows), static_cast<uint32_t>(cols));
      case OpKind::DequantNvfp4:
        // packed, scales, out, and the tensor scale: a thread takes four outputs when the result's address allows a quad store, one otherwise (the
        // kernel's grid-stride loop covers the rest either way)
        return enqueue(ctx, function.value(), blocks_for(ceil_div(elements, 4)), static_cast<const void*>(o.ptr[0]),
                       static_cast<const void*>(o.ptr[1]), o.ptr[2], rows, cols, p.scalar);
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
      case OpKind::RotateQuantInt8:
        // x, q, scale: one block per row (the kernel steps through the rows when there are more of them than the cap)
        return enqueue(ctx, function.value(), static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, kMaxBlocks)),
                       static_cast<const void*>(o.ptr[0]), o.ptr[1], o.ptr[2], rows, cols);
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
      case OpKind::QuantNvfp4:
      case OpKind::GemmNvfp4:
        break;  // the attention and Veda code objects' runners take these before this one is asked; the FP4 kinds never get here (plan())
    }
    return make_error(Errc::Unsupported, strf("the HIP plugin has no kernel for %s", describe_op_text(p).c_str()));
  }

 private:
  static std::string describe_op_text(const OpProblem& p) { return backend::describe_op(p); }

  // Everything static that decides whether the kernels cover the request, and the operation's buffers (so run() can
  // check the operand count it was given against them).
  static Result<std::vector<backend::OpBuffer>> plan(const OpProblem& p) {
    if (p.kind == OpKind::DivRows || p.kind == OpKind::FiniteRows) {
      const DType aux = p.kind == OpKind::DivRows ? DType::F32 : DType::I32;
      if (p.dtype != DType::F32 || p.aux_dtype != aux) {
        return make_error(Errc::Unsupported, "DIV_ROWS and FINITE_ROWS require F32 activations and their declared auxiliary type");
      }
    }

    if (p.kind == OpKind::QuantNvfp4 || p.kind == OpKind::GemmNvfp4) {
      return make_error(Errc::Unsupported, strf("the HIP plugin has no FP4 matrix units to run %s on: a host decodes the weight with DEQUANT_NVFP4 and uses "
                                                "the bfloat16 GEMM",
                                                describe_op_text(p).c_str()));
    }
    if (p.kind != OpKind::DequantW4a8 && storage_name(p.dtype) == nullptr) {  // (DEQUANT_W4A8 writes int8: no activation type)
      return make_error(Errc::Unsupported, strf("the HIP operation kernels store tensors as F32 or BF16; %s is not one of them (%s). "
                                                "Nothing is converted behind the caller's back.",
                                                dtype_name(p.dtype), describe_op_text(p).c_str()));
    }
    // (VSA_SELECT's aux type is I32, its tables; validate_op_desc admitted nothing else.)
    if (backend::op_uses_aux(p.kind, p.flags) && p.kind != OpKind::VsaSelect && p.kind != OpKind::FiniteRows && storage_name(p.aux_dtype) == nullptr) {
      return make_error(Errc::Unsupported, strf("the HIP operation kernels store vectors and outputs as F32 or BF16; %s is not one of them (%s). "
                                                "Nothing is converted behind the caller's back.",
                                                dtype_name(p.aux_dtype), describe_op_text(p).c_str()));
    }
    auto buffers = backend::op_buffers(p);
    if (!buffers) return std::move(buffers).take_error();
    const std::uint64_t largest = backend::op_max_elements(buffers.value());
    if (largest > backend::kOpInt32Elements) {
      return make_error(Errc::Unsupported,
                        strf("the HIP operation kernels index with 32 bits; %s has a tensor of %llu elements, more than %llu (the "
                             "operation is not split or truncated)",
                             describe_op_text(p).c_str(), static_cast<unsigned long long>(largest),
                             static_cast<unsigned long long>(backend::kOpInt32Elements)));
    }
    if (p.kind == OpKind::VsaSelect && p.cols > static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES)) {
      return make_error(Errc::Unsupported,
                        strf("the HIP VSA_SELECT kernel keeps a row's keys in LDS, up to %u tiles; %s has %lld (the row is not split behind the "
                             "caller's back)",
                             static_cast<unsigned>(ZETHUS_VSA_SELECT_MAX_TILES), describe_op_text(p).c_str(), static_cast<long long>(p.cols)));
    }
    if (p.kind == OpKind::HeadRope && p.head_dim > kHeadRopeMaxHeadDim) {
      return make_error(Errc::Unsupported,
                        strf("the HIP HEAD_ROPE kernel keeps a head's row in registers, up to %lld channels; %s has %lld (the row is not split "
                             "behind the caller's back)",
                             static_cast<long long>(kHeadRopeMaxHeadDim), describe_op_text(p).c_str(), static_cast<long long>(p.head_dim)));
    }
    if (p.kind == OpKind::RotateQuantInt8 && p.scalar == 256.0f && p.cols > kQuantWideCols) {
      return make_error(Errc::Unsupported,
                        strf("the HIP ROTATE_QUANT_INT8 kernel keeps the rotated row in LDS, up to %lld columns; %s has %lld (the row is not split "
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
                            strf("the HIP CONV kernel indexes with 32 bits; %s has a padded extent of %llu along axis %d, more than %llu",
                                 describe_op_text(p).c_str(), static_cast<unsigned long long>(padded), axis,
                                 static_cast<unsigned long long>(backend::kOpInt32Elements)));
        }
      }
      const std::uint64_t positions = static_cast<std::uint64_t>(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
      const std::uint64_t blocks = ceil_div(positions, kConvTileM) * ceil_div(static_cast<std::uint64_t>(g.channels_out / g.groups), kConvTileN) *
                                   static_cast<std::uint64_t>(g.groups);
      if (blocks > backend::kOpInt32Elements) {
        return make_error(Errc::Unsupported, strf("the HIP CONV kernel would need %llu blocks, more than %llu: %s",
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
                            strf("the HIP CONV_TRANSPOSE kernel indexes with 32 bits; %s has an upsampled extent of %llu along axis %d, more than %llu",
                                 describe_op_text(p).c_str(), static_cast<unsigned long long>(full), axis,
                                 static_cast<unsigned long long>(backend::kOpInt32Elements)));
        }
      }
      const std::uint64_t positions = static_cast<std::uint64_t>(g.out_extent[0] * g.out_extent[1] * g.out_extent[2]);
      const std::uint64_t blocks = ceil_div(positions, kConvTileM) * ceil_div(static_cast<std::uint64_t>(g.channels_out / g.groups), kConvTileN) *
                                   static_cast<std::uint64_t>(g.groups);
      if (blocks > backend::kOpInt32Elements) {
        return make_error(Errc::Unsupported, strf("the HIP CONV_TRANSPOSE kernel would need %llu blocks, more than %llu: %s",
                                                  static_cast<unsigned long long>(blocks),
                                                  static_cast<unsigned long long>(backend::kOpInt32Elements), describe_op_text(p).c_str()));
      }
    }
    return std::move(buffers).value();
  }
};

}  // namespace

std::unique_ptr<backend::OpRunner> make_hip_op_runner() { return std::make_unique<HipOpRunner>(); }

}  // namespace zethus::hip
