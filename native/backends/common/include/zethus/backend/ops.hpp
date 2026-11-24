// Host-side model of an operation request (ABI 1.1 to 1.20, zethus_op_desc): validation of the C descriptor, the
// list of buffers the operation takes with their byte extents, and the aliasing rule.
//
// The operations are the element-wise and row-wise steps between the GEMMs of a transformer block; their
// definitions are in zethus/abi/backend.h and nowhere else. Nothing in here touches a device or a vendor
// library, so every plugin can answer op_check from it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

enum class OpKind : std::int32_t {
  RowNorm = ZETHUS_OP_ROW_NORM,
  BiasAdd = ZETHUS_OP_BIAS_ADD,
  GeluTanh = ZETHUS_OP_GELU_TANH,
  SoftmaxRows = ZETHUS_OP_SOFTMAX_ROWS,
  HeadsSplit = ZETHUS_OP_HEADS_SPLIT,
  HeadsMerge = ZETHUS_OP_HEADS_MERGE,
  GatedResidual = ZETHUS_OP_GATED_RESIDUAL,
  Add = ZETHUS_OP_ADD,
  DepthToSpace = ZETHUS_OP_DEPTH_TO_SPACE,
  Conv = ZETHUS_OP_CONV,
  ConvTranspose = ZETHUS_OP_CONV_TRANSPOSE,
  Snake = ZETHUS_OP_SNAKE,
  Clamp = ZETHUS_OP_CLAMP,
  Mul = ZETHUS_OP_MUL,
  Sqrt = ZETHUS_OP_SQRT,
  Log = ZETHUS_OP_LOG,
  FlashAttn = ZETHUS_OP_FLASH_ATTN,
  VedaSparseAttn = ZETHUS_OP_VEDA_SPARSE_ATTN,
  ScatterGated = ZETHUS_OP_SCATTER_GATED,
  GatherTiles = ZETHUS_OP_GATHER_TILES,
  ScatterTiles = ZETHUS_OP_SCATTER_TILES,
  TripPool = ZETHUS_OP_TRIP_POOL,
  DequantInt8 = ZETHUS_OP_DEQUANT_INT8,
  TileScores = ZETHUS_OP_TILE_SCORES,
  RotateQuantInt8 = ZETHUS_OP_ROTATE_QUANT_INT8,
  DequantAcc = ZETHUS_OP_DEQUANT_ACC,
  HeadRope = ZETHUS_OP_HEAD_ROPE,
  SwigluAcc = ZETHUS_OP_SWIGLU_ACC,
  VsaSelect = ZETHUS_OP_VSA_SELECT,
  ConvertRows = ZETHUS_OP_CONVERT_ROWS,
  DequantQ6K = ZETHUS_OP_DEQUANT_Q6_K,
  DivRows = ZETHUS_OP_DIV_ROWS,
  FiniteRows = ZETHUS_OP_FINITE_ROWS,
  DequantNvfp4 = ZETHUS_OP_DEQUANT_NVFP4,
  QuantNvfp4 = ZETHUS_OP_QUANT_NVFP4,
  GemmNvfp4 = ZETHUS_OP_GEMM_NVFP4,
  DequantW4a8 = ZETHUS_OP_DEQUANT_W4A8,
  Q4KGemv = ZETHUS_OP_Q4_K_GEMV,
  Q6KGemv = ZETHUS_OP_Q6_K_GEMV,
  Q4KGemm = ZETHUS_OP_Q4_K_GEMM,  // ABI 1.26: the matvec over a batch of vectors (heads is the batch)
  Q6KGemm = ZETHUS_OP_Q6_K_GEMM,
  SiluMul = ZETHUS_OP_SILU_MUL,  // ABI 1.26: (a * sigmoid(a)) * b, F32 elementwise
  QwenGdnConv = ZETHUS_OP_QWEN_GDN_CONV,    // ABI 1.26: the GDN layer's conv+silu+l2norm over T positions
  QwenGdnHeads = ZETHUS_OP_QWEN_GDN_HEADS,  // ABI 1.26: the recurrent scan, gated norm and tiled write
  QwenAttnPrep = ZETHUS_OP_QWEN_ATTN_PREP,  // ABI 1.26: QK norm, partial RoPE and the KV append
  QwenAttnCore = ZETHUS_OP_QWEN_ATTN_CORE,  // ABI 1.26: causal attention with the output gate
  F32Gemm = ZETHUS_OP_F32_GEMM,             // ABI 1.26: a dense F32 weight times a batch of vectors
  Q4KGemvSplit = ZETHUS_OP_Q4_K_GEMV_SPLIT,  // ABI 1.26: thread-per-(row, block) matvec, atomics into a zeroed out
  Q6KGemvSplit = ZETHUS_OP_Q6_K_GEMV_SPLIT,
};

// The Prompt+ (Qwen3.5 GDN) fused stage kinds of ABI 1.26: model-shaped, all-F32, one submission per
// layer per forward of T positions.
constexpr bool op_is_qwen_stage(OpKind kind) noexcept {
  return kind == OpKind::QwenGdnConv || kind == OpKind::QwenGdnHeads || kind == OpKind::QwenAttnPrep || kind == OpKind::QwenAttnCore;
}

// The tile-order operations of ABI 1.5 (the Veda module's movement and pooling of the packed sequence), and SCATTER_GATED
// (ABI 1.8), which returns VSA's tiles to the packed rows with its gated coarse branch added: it reads the same descriptor fields.
constexpr bool op_is_veda_tiles(OpKind kind) noexcept {
  return kind == OpKind::GatherTiles || kind == OpKind::ScatterTiles || kind == OpKind::TripPool || kind == OpKind::ScatterGated;
}

// The two operations of ABI 1.4 (the attention of the MiniMax H3 transformer).
constexpr bool op_is_attention(OpKind kind) noexcept {
  return kind == OpKind::FlashAttn || kind == OpKind::VedaSparseAttn;
}

const char* op_kind_name(OpKind kind) noexcept;

// Whether the operation, with these flags, takes vectors or tables (weight, scale, shift, bias, gate, cos,
// sin; the filter and bias of CONV), or names the type of its output in aux_dtype (SOFTMAX_ROWS with
// OUTPUT_AUX), and so needs an aux_dtype. When it does not, the descriptor's aux_dtype must be 0.
bool op_uses_aux(OpKind kind, std::uint32_t flags) noexcept;

// The geometry of CONV, DEPTH_TO_SPACE (ABI 1.2) and CONV_TRANSPOSE (ABI 1.3), as validated, plus the extents of the
// result that follow from it. All zero for every other kind.
struct OpGeometry {
  std::int64_t extent[3]{};      // input extents, axis 0 (frames) first
  std::int64_t channels_in{0};
  std::int64_t channels_out{0};
  std::int64_t groups{0};        // CONV only
  std::int64_t kernel[3]{};      // CONV only
  std::int64_t stride[3]{};      // CONV: the stride; DEPTH_TO_SPACE: the block each input position expands to
  std::int64_t dilation[3]{};    // CONV only
  std::int64_t pad_before[3]{};  // CONV only
  std::int64_t pad_after[3]{};   // CONV only
  std::int64_t out_extent[3]{};  // the result's extents: CONV's O_a, DEPTH_TO_SPACE's E*S minus the dropped slice
};

// The geometry of the two attention operations (ABI 1.4), as validated and with the ABI's zero means "the natural
// layout" resolved: row_stride is always heads * 128 or more, the selection strides are always positive. Zero for every
// other kind.
struct AttentionGeometry {
  std::int64_t batch{0};              // FLASH_ATTN: the sequences; VEDA_SPARSE_ATTN: 1
  std::int64_t key_rows{0};           // FLASH_ATTN: key and value rows of one sequence; VEDA_SPARSE_ATTN: == rows
  std::int64_t row_stride{0};         // elements between two rows of q, k, v and out
  std::int64_t index_head_stride{0};  // VEDA_SPARSE_ATTN: elements between two heads' selection tables
  std::int64_t index_query_stride{0}; // VEDA_SPARSE_ATTN: elements between two rows of one head's table
  std::int64_t head_group{0};         // heads swept together; 0 leaves it to the backend
};

// The geometry of the ABI 1.5 tile-order operations, as validated and with the ABI's zero-means-dense resolved. Zero
// for every other kind.
struct TileOrderGeometry {
  std::int64_t head_first{0};  // first covered head of the packed tensor
  std::int64_t slots{0};       // N = n_tiles * 128, rows of the tiled side
  std::int64_t row_stride{0};  // elements between two rows of the packed tensor (resolved)
  std::int64_t out_stride{0};  // elements between two rows of the tiled side (resolved)
  std::int64_t video_tiles{0}; // TRIP_POOL: the leading tiles to pool
};

// A validated request. Every field has been checked against the ABI rules; nothing here says that a
// particular backend supports the dtypes or extents.
struct OpProblem {
  OpKind kind{OpKind::RowNorm};
  std::uint32_t flags{0};
  DType dtype{DType::Invalid};      // activation tensors
  DType aux_dtype{DType::Invalid};  // vectors and tables; Invalid when op_uses_aux() is false
  std::int64_t rows{0}, cols{0}, heads{0}, head_dim{0};
  float eps{0.0f};     // the descriptor's value rounded to float32
  float scalar{0.0f};  // likewise
  OpGeometry geometry; // CONV and DEPTH_TO_SPACE
  AttentionGeometry attention;  // FLASH_ATTN and VEDA_SPARSE_ATTN
  TileOrderGeometry tiles;      // GATHER_TILES, SCATTER_TILES, SCATTER_GATED and TRIP_POOL; TILE_SCORES keeps its tile count in video_tiles

  bool has(std::uint32_t flag) const noexcept { return (flags & flag) != 0; }
};

// Whether the operation's geometry lives in the 1.2 fields of the descriptor (CONV, DEPTH_TO_SPACE, CONV_TRANSPOSE).
bool op_uses_geometry(OpKind kind) noexcept;

// One buffer of an operation, in the order op_run takes them.
struct OpBuffer {
  const char* name{""};
  DType type{DType::Invalid};
  std::uint64_t elements{0};
  std::uint64_t bytes{0};
  bool written{false};
  // When this buffer is written: the position of the buffer it may be the same range as (in place), or -1.
  int in_place_with{-1};
};

// Addresses of the operands, in the order of op_buffers(), offsets applied and extents checked.
struct OpOperands {
  void* ptr[ZETHUS_OP_MAX_BUFFERS]{};
  std::size_t count{0};
};

// Checks a descriptor against the ABI rules. A malformed descriptor is InvalidArgument with a message
// that names the field; a kind this build does not know is Unsupported.
Result<OpProblem> validate_op_desc(const zethus_op_desc* desc);

// The buffers the operation takes, in call order, with element counts and byte extents (overflow checked).
Result<std::vector<OpBuffer>> op_buffers(const OpProblem& problem);

// "ROW_NORM BF16 (aux F32) rows=64 cols=4096 flags=RMS|SCALE|SCALE_PLUS_ONE|SHIFT"
std::string describe_op(const OpProblem& problem);

// The largest tensor (in elements) most device kernels index with 32 bits. A runner that cannot go beyond
// it reports Unsupported for a larger one; it does not split the work behind the caller's back.
constexpr std::uint64_t kOpInt32Elements = 0x7fffffffull;

// The largest element count among the operation's buffers.
std::uint64_t op_max_elements(const std::vector<OpBuffer>& buffers) noexcept;

}  // namespace zethus::backend
