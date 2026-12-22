#include "zethus/backend/ops.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <utility>

#include "zethus/backend/attn.hpp"
#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

Error invalid(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

Result<DType> dtype_from_code(const char* field, std::int32_t code) {
  if (code < static_cast<std::int32_t>(DType::F32) || code > static_cast<std::int32_t>(DType::F8E5M2)) {
    return invalid(strf("op: %s is not a known dtype code (got %d)", field, code));
  }
  return static_cast<DType>(code);
}

constexpr std::uint32_t kRowNormFlags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE |
                                        ZETHUS_ROWNORM_SHIFT | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SILU |
                                        ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_LAYERNORM;
constexpr std::uint32_t kConvFlags = ZETHUS_CONV_BIAS | ZETHUS_CONV_REPLICATE_AXIS0 | ZETHUS_CONV_REPLICATE_AXIS1 |
                                     ZETHUS_CONV_REPLICATE_AXIS2 |
                                     ZETHUS_CONV_REFLECT_AXIS0 | ZETHUS_CONV_REFLECT_AXIS1 | ZETHUS_CONV_REFLECT_AXIS2;
constexpr std::uint32_t kConvTransposeFlags = ZETHUS_CONV_TRANSPOSE_BIAS | ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0 |
                                              ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1 | ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2;
constexpr std::uint32_t kDepthToSpaceFlags = ZETHUS_DEPTH_TO_SPACE_DROP_FIRST | ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST;

std::uint32_t defined_flags(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return kRowNormFlags;
    case OpKind::HeadsSplit: return ZETHUS_HEADS_SPLIT_ROPE;
    case OpKind::HeadsMerge: return ZETHUS_HEADS_MERGE_GATE | ZETHUS_HEADS_MERGE_GATE_CHANNEL;
    case OpKind::SoftmaxRows: return ZETHUS_SOFTMAX_OUTPUT_AUX;
    case OpKind::Conv: return kConvFlags;
    case OpKind::ConvTranspose: return kConvTransposeFlags;
    case OpKind::DepthToSpace: return kDepthToSpaceFlags;
    case OpKind::HeadRope: return ZETHUS_HEAD_ROPE_NORM;
    case OpKind::ConvertRows: return ZETHUS_CONVERT_AFFINE;
    case OpKind::QwenAttnPrep: return ZETHUS_QWEN_ATTN_MROPE;
    default: return 0;
  }
}

bool uses_heads(OpKind kind) noexcept {
  return kind == OpKind::HeadsSplit || kind == OpKind::HeadsMerge || op_is_attention(kind) || op_is_veda_tiles(kind) ||
         kind == OpKind::TileScores || kind == OpKind::HeadRope || kind == OpKind::VsaSelect;
}
}  // namespace

bool op_uses_geometry(OpKind kind) noexcept {
  return kind == OpKind::Conv || kind == OpKind::DepthToSpace || kind == OpKind::ConvTranspose;
}

bool op_uses_aux(OpKind kind, std::uint32_t flags) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return (flags & (ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SHIFT)) != 0;
    case OpKind::BiasAdd:
    case OpKind::GatedResidual:
    case OpKind::Conv: return true;  // CONV: the weight (and the bias) have the aux type
    case OpKind::ConvTranspose: return true;  // the weight (and the bias) have the aux type
    case OpKind::Snake: return true;          // alpha and beta have the aux type
    case OpKind::VedaSparseAttn: return true;  // the index, count and valid tables are the aux tensors
    case OpKind::GatherTiles:
    case OpKind::ScatterTiles:
    case OpKind::ScatterGated:  // ABI 1.8: the permutation is I32 as for SCATTER_TILES
    case OpKind::TripPool: return true;  // the permutation, and TRIP_POOL's valid counts, are I32
    case OpKind::DequantInt8: return true;  // the row scales (F32)
    case OpKind::RotateQuantInt8:           // ABI 1.9: the row scales it writes (F32)
    case OpKind::SwigluAcc:                 // ABI 1.12: the same scales, for the two products it reads
    case OpKind::DequantAcc: return true;   // ABI 1.9: the row and column scales it reads (F32)
    case OpKind::TileScores: return false;  // the weights are bf16 by definition, and there are no tables
    case OpKind::DequantQ6K: return false;  // ABI 1.15: the Q6_K blocks carry their own scales, so no tensor is an aux one
    case OpKind::Q4KGemv: return false;      // ABI 1.24: the Q4_K blocks carry their own scales
    case OpKind::Q6KGemv: return false;       // ABI 1.25: the Q6_K blocks carry their own scale
    case OpKind::Q4KGemm:                     // ABI 1.26: the same blocks, a batch of vectors (heads is the batch)
    case OpKind::Q6KGemm: return false;       // ABI 1.26: the same, over the 210-byte Q6_K blocks
    case OpKind::Q4KGemvSplit:                // ABI 1.26: the split matvecs carry their own scales in the blocks
    case OpKind::Q6KGemvSplit: return false;
    case OpKind::SiluMul:                     // ABI 1.26: three plain F32 tensors, no tables
    case OpKind::QwenGdnConv:                 // ABI 1.26: the fused stage kinds carry every operand as an F32 buffer
    case OpKind::QwenGdnHeads:
    case OpKind::QwenAttnPrep:
    case OpKind::QwenAttnCore:
    case OpKind::F32Gemm:
    case OpKind::DequantNvfp4: return false;  // ABI 1.18: the block scales are bytes of their own, the tensor scale is the descriptor's
    case OpKind::QuantNvfp4:                  // ABI 1.19: the scales are bytes of their own, alpha is F32 by definition
    case OpKind::GemmNvfp4: return false;
    case OpKind::DequantW4a8: return true;  // ABI 1.20: the codebook (F32)
    case OpKind::VsaSelect: return true;    // ABI 1.13: the region table and the selection table are I32
    case OpKind::DivRows: return true;      // ABI 1.18: the F32 column divisors
    case OpKind::FiniteRows: return true;   // ABI 1.18: the I32 row flags
    case OpKind::ConvertRows: return true;  // ABI 1.14: the type of the source (dtype is the type of the result)
    case OpKind::HeadRope: return (flags & ZETHUS_HEAD_ROPE_NORM) != 0;  // ABI 1.11: the norm's weight; cos and sin have the type of x
    case OpKind::FlashAttn: return false;
    case OpKind::HeadsSplit: return (flags & ZETHUS_HEADS_SPLIT_ROPE) != 0;
    case OpKind::HeadsMerge: return (flags & (ZETHUS_HEADS_MERGE_GATE | ZETHUS_HEADS_MERGE_GATE_CHANNEL)) != 0;
    case OpKind::SoftmaxRows: return (flags & ZETHUS_SOFTMAX_OUTPUT_AUX) != 0;  // aux_dtype is the type of y
    case OpKind::GeluTanh:
    case OpKind::Add:
    case OpKind::Clamp:
    case OpKind::Mul:
    case OpKind::Sqrt:
    case OpKind::Log:
    case OpKind::DepthToSpace: return false;
  }
  return false;
}

namespace {

// A float32 the descriptor's double stands for. A double that is finite but beyond float32's range is
// rejected rather than turned into an infinity.
Result<float> to_float32(const char* field, double value) {
  if (!std::isfinite(value)) return invalid(strf("op: %s must be finite", field));
  const float narrowed = static_cast<float>(value);
  if (!std::isfinite(narrowed)) return invalid(strf("op: %s = %g does not fit in float32", field, value));
  return narrowed;
}

Result<OpBuffer> buffer(const char* name, DType type, std::initializer_list<std::int64_t> dims, bool written,
                        int in_place_with) {
  std::uint64_t elements = 1;
  for (std::int64_t dim : dims) {
    const auto d = checked::to_u64(dim);
    const auto next = d ? checked::mul(elements, *d) : std::nullopt;
    if (!next) return invalid(strf("op: the extent of %s overflows 64 bits", name));
    elements = *next;
  }
  const auto bytes = checked::mul(elements, static_cast<std::uint64_t>(dtype_size(type)));
  if (!bytes) return invalid(strf("op: the byte extent of %s overflows 64 bits", name));
  OpBuffer out;
  out.name = name;
  out.type = type;
  out.elements = elements;
  out.bytes = *bytes;
  out.written = written;
  out.in_place_with = in_place_with;
  return out;
}

// A buffer of `rows` rows `stride` elements apart, each holding `row_elements` (the attention operations' layout).
Result<OpBuffer> span_buffer(const char* name, DType type, std::int64_t rows, std::int64_t stride, std::int64_t row_elements,
                             bool written) {
  const auto lead = checked::mul(static_cast<std::uint64_t>(rows - 1), static_cast<std::uint64_t>(stride));
  const auto total = lead ? checked::add(*lead, static_cast<std::uint64_t>(row_elements)) : std::nullopt;
  const auto count = total ? checked::to_i64(*total) : std::nullopt;
  if (!count) return invalid(strf("op: the extent of %s overflows 64 bits", name));
  return buffer(name, type, {*count}, written, -1);
}

// True when every 1.2 geometry field of the descriptor is 0 (what an operation that does not use them requires).
bool geometry_fields_zero(const zethus_op_desc& d) noexcept {
  const auto zero3 = [](const std::int64_t (&v)[3]) { return v[0] == 0 && v[1] == 0 && v[2] == 0; };
  return zero3(d.extent) && d.channels_in == 0 && d.channels_out == 0 && d.groups == 0 && zero3(d.kernel) && zero3(d.stride) &&
         zero3(d.dilation) && zero3(d.pad_before) && zero3(d.pad_after);
}

// True when every 1.4 attention field of the descriptor is 0 (what every operation but the two attention ones requires). Only
// meaningful for a descriptor whose struct_size covers them.
bool attention_fields_zero(const zethus_op_desc& d) noexcept {
  return d.attn_batch == 0 && d.attn_key_rows == 0 && d.attn_row_stride == 0 && d.attn_index_head_stride == 0 &&
         d.attn_index_query_stride == 0 && d.attn_head_group == 0;
}

// True when every 1.5 Veda field of the descriptor is 0 (what every operation but the three tile-order ones requires). Only
// meaningful for a descriptor whose struct_size covers them.
bool veda_fields_zero(const zethus_op_desc& d) noexcept {
  return d.veda_head_first == 0 && d.veda_tile_slots == 0 && d.veda_row_stride == 0 && d.veda_out_stride == 0 &&
         d.veda_video_tiles == 0;
}

// True for the kinds ABI 1.5 added (GATHER_TILES, SCATTER_TILES, TRIP_POOL) and for SCATTER_GATED (1.8, kind 19, which sits below them
// in the numbering and reads the same descriptor fields as SCATTER_TILES).
constexpr bool is_tile_order_kind(std::int32_t kind) noexcept {
  return (kind >= ZETHUS_OP_GATHER_TILES && kind <= ZETHUS_OP_TRIP_POOL) || kind == ZETHUS_OP_SCATTER_GATED;
}

// True for the kinds that read the 1.5 Veda fields of the descriptor: the three above, and TILE_SCORES (ABI 1.7) and VSA_SELECT (ABI 1.13),
// which read veda_video_tiles alone.
constexpr bool takes_veda_fields(std::int32_t kind) noexcept {
  return is_tile_order_kind(kind) || kind == ZETHUS_OP_TILE_SCORES || kind == ZETHUS_OP_VSA_SELECT;
}

const char* tile_order_kind_name(std::int32_t kind) noexcept {
  return kind == ZETHUS_OP_GATHER_TILES    ? "GATHER_TILES"
         : kind == ZETHUS_OP_SCATTER_TILES ? "SCATTER_TILES"
         : kind == ZETHUS_OP_SCATTER_GATED ? "SCATTER_GATED"
         : kind == ZETHUS_OP_TILE_SCORES   ? "TILE_SCORES"
         : kind == ZETHUS_OP_VSA_SELECT    ? "VSA_SELECT"
                                           : "TRIP_POOL";
}

// Reads the 1.2 geometry of a CONV or DEPTH_TO_SPACE descriptor into p.geometry and works out the extents of the result. The
// caller has checked that the descriptor carries the fields.
Status read_geometry(const zethus_op_desc& d, OpProblem& p) {
  OpGeometry& g = p.geometry;
  const char* kind_name = op_kind_name(p.kind);
  const bool conv = p.kind == OpKind::Conv;
  const bool transpose = p.kind == OpKind::ConvTranspose;

  const auto at_least_one = [&](const char* field, int axis, std::int64_t value) -> Status {
    if (value >= 1) return {};
    if (axis < 0) return invalid(strf("op: %s needs %s of at least 1 (got %lld)", kind_name, field, static_cast<long long>(value)));
    return invalid(strf("op: %s needs %s[%d] of at least 1 (got %lld)", kind_name, field, axis, static_cast<long long>(value)));
  };
  const auto not_negative = [&](const char* field, int axis, std::int64_t value) -> Status {
    if (value >= 0) return {};
    return invalid(strf("op: %s needs %s[%d] of at least 0 (got %lld)", kind_name, field, axis, static_cast<long long>(value)));
  };
  const auto unused = [&](const char* field, int axis, std::int64_t value) -> Status {
    if (value == 0) return {};
    if (axis < 0) return invalid(strf("op: %s does not use %s, it must be 0 (got %lld)", kind_name, field, static_cast<long long>(value)));
    return invalid(strf("op: %s does not use %s[%d], it must be 0 (got %lld)", kind_name, field, axis, static_cast<long long>(value)));
  };

  for (int a = 0; a < 3; ++a) {
    if (Status s = at_least_one("extent", a, d.extent[a]); !s.ok()) return s;
    if (Status s = at_least_one("stride", a, d.stride[a]); !s.ok()) return s;
    g.extent[a] = d.extent[a];
    g.stride[a] = d.stride[a];
  }
  if (Status s = at_least_one("channels_in", -1, d.channels_in); !s.ok()) return s;
  if (Status s = at_least_one("channels_out", -1, d.channels_out); !s.ok()) return s;
  g.channels_in = d.channels_in;
  g.channels_out = d.channels_out;

  if (!conv && !transpose) {
    // DEPTH_TO_SPACE: stride is the block; the channels in are the channels out times the block.
    if (Status s = unused("groups", -1, d.groups); !s.ok()) return s;
    for (int a = 0; a < 3; ++a) {
      if (Status s = unused("kernel", a, d.kernel[a]); !s.ok()) return s;
      if (Status s = unused("dilation", a, d.dilation[a]); !s.ok()) return s;
      if (Status s = unused("pad_before", a, d.pad_before[a]); !s.ok()) return s;
      if (Status s = unused("pad_after", a, d.pad_after[a]); !s.ok()) return s;
    }
    std::uint64_t block = static_cast<std::uint64_t>(d.channels_out);
    for (int a = 0; a < 3; ++a) {
      const auto next = checked::mul(block, static_cast<std::uint64_t>(d.stride[a]));
      if (!next) return invalid("op: DEPTH_TO_SPACE channels_out times the block overflows 64 bits");
      block = *next;
    }
    if (block != static_cast<std::uint64_t>(d.channels_in)) {
      return invalid(strf("op: DEPTH_TO_SPACE channels_in must be channels_out * stride[0] * stride[1] * stride[2] = %llu (got %lld)",
                          static_cast<unsigned long long>(block), static_cast<long long>(d.channels_in)));
    }
    const bool drop = p.has(ZETHUS_DEPTH_TO_SPACE_DROP_FIRST);
    for (int a = 0; a < 3; ++a) {
      const auto product = checked::mul(static_cast<std::uint64_t>(d.extent[a]), static_cast<std::uint64_t>(d.stride[a]));
      const auto dropped = (a == 0 && drop && product) ? checked::sub(*product, 1) : product;
      const auto out = dropped ? checked::to_i64(*dropped) : std::nullopt;
      if (!out) return invalid(strf("op: DEPTH_TO_SPACE extent[%d] times stride[%d] overflows 64 bits", a, a));
      if (*out < 1) {
        return invalid(strf("op: DEPTH_TO_SPACE with DROP_FIRST needs extent[0] * stride[0] of at least 2 (got %lld)",
                            static_cast<long long>(d.extent[0]) * static_cast<long long>(d.stride[0])));
      }
      g.out_extent[a] = *out;
    }
    return {};
  }

  // CONV and CONV_TRANSPOSE share the group rules; their per-axis rules differ.
  if (Status s = at_least_one("groups", -1, d.groups); !s.ok()) return s;
  g.groups = d.groups;
  if (d.channels_in % d.groups != 0) {
    return invalid(strf("op: %s channels_in (%lld) is not a multiple of groups (%lld)", kind_name,
                        static_cast<long long>(d.channels_in), static_cast<long long>(d.groups)));
  }
  if (d.channels_out % d.groups != 0) {
    return invalid(strf("op: %s channels_out (%lld) is not a multiple of groups (%lld)", kind_name,
                        static_cast<long long>(d.channels_out), static_cast<long long>(d.groups)));
  }
  if (transpose) {
    for (int a = 0; a < 3; ++a) {
      if (Status s = at_least_one("kernel", a, d.kernel[a]); !s.ok()) return s;
      if (Status s = at_least_one("dilation", a, d.dilation[a]); !s.ok()) return s;
      if (Status s = not_negative("pad_before", a, d.pad_before[a]); !s.ok()) return s;
      if (Status s = not_negative("pad_after", a, d.pad_after[a]); !s.ok()) return s;
      g.kernel[a] = d.kernel[a];
      g.dilation[a] = d.dilation[a];
      g.pad_before[a] = d.pad_before[a];
      g.pad_after[a] = d.pad_after[a];

      // O = (E - 1) * stride + dilation * (K - 1) + 1 - pad_before - pad_after, every step checked.
      const auto spread = checked::mul(static_cast<std::uint64_t>(d.extent[a] - 1), static_cast<std::uint64_t>(d.stride[a]));
      const auto reach = checked::mul(static_cast<std::uint64_t>(d.dilation[a]), static_cast<std::uint64_t>(d.kernel[a] - 1));
      const auto grown = spread ? checked::add(*spread, *reach) : std::nullopt;
      const auto full = grown ? checked::add(*grown, 1) : std::nullopt;
      if (!full) return invalid(strf("op: CONV_TRANSPOSE axis %d: the upsampled extent overflows 64 bits", a));
      const auto crops = checked::add(static_cast<std::uint64_t>(d.pad_before[a]), static_cast<std::uint64_t>(d.pad_after[a]));
      if (!crops || *crops >= *full) {
        return invalid(strf("op: CONV_TRANSPOSE axis %d: the crops (%lld + %lld) leave nothing of the upsampled extent %llu", a,
                            static_cast<long long>(d.pad_before[a]), static_cast<long long>(d.pad_after[a]),
                            static_cast<unsigned long long>(*full)));
      }
      const auto out_signed = checked::to_i64(*full - *crops);
      if (!out_signed) return invalid(strf("op: CONV_TRANSPOSE axis %d: the output extent overflows 64 bits", a));
      g.out_extent[a] = *out_signed;
    }
    return {};
  }
  for (int a = 0; a < 3; ++a) {
    if (Status s = at_least_one("kernel", a, d.kernel[a]); !s.ok()) return s;
    if (Status s = at_least_one("dilation", a, d.dilation[a]); !s.ok()) return s;
    if (Status s = not_negative("pad_before", a, d.pad_before[a]); !s.ok()) return s;
    if (Status s = not_negative("pad_after", a, d.pad_after[a]); !s.ok()) return s;
    g.kernel[a] = d.kernel[a];
    g.dilation[a] = d.dilation[a];
    g.pad_before[a] = d.pad_before[a];
    g.pad_after[a] = d.pad_after[a];
    if (p.kind == OpKind::Conv) {
      // ABI 1.19: a reflect axis mirrors about its edge, so a pad that reaches past the mirrored half (extent or
      // more) would fold twice; and one axis carries one mode.
      const bool reflect = p.has(ZETHUS_CONV_REFLECT_AXIS0 << a);
      const bool replicate = p.has(ZETHUS_CONV_REPLICATE_AXIS0 << a);
      if (reflect && replicate) {
        return invalid(strf("op: CONV flag axis %d carries both a reflect and a replicate pad mode", a));
      }
      if (reflect && (d.pad_before[a] >= d.extent[a] || d.pad_after[a] >= d.extent[a] || d.extent[a] < 2)) {
        return invalid(strf("op: CONV flag axis %d: a reflect pad (%lld, %lld) needs the extent to be at least 2 and over it the "
                            "pad stays under %lld (got %lld)",
                            a, static_cast<long long>(d.pad_before[a]), static_cast<long long>(d.pad_after[a]),
                            static_cast<long long>(d.extent[a]), static_cast<long long>(d.extent[a])));
      }
    }

    // O = (pad_before + E + pad_after - dilation * (K - 1) - 1) / stride + 1, every step checked.
    const auto padded = checked::add(static_cast<std::uint64_t>(d.pad_before[a]), static_cast<std::uint64_t>(d.extent[a]));
    const auto padded_all = padded ? checked::add(*padded, static_cast<std::uint64_t>(d.pad_after[a])) : std::nullopt;
    const auto reach = checked::mul(static_cast<std::uint64_t>(d.dilation[a]), static_cast<std::uint64_t>(d.kernel[a] - 1));
    const auto span = reach ? checked::add(*reach, 1) : std::nullopt;
    if (!padded_all || !span) return invalid(strf("op: CONV axis %d: the padded extent or the dilated kernel overflows 64 bits", a));
    if (*padded_all < *span) {
      return invalid(strf("op: CONV axis %d: the dilated kernel spans %llu elements but the padded input has only %llu", a,
                          static_cast<unsigned long long>(*span), static_cast<unsigned long long>(*padded_all)));
    }
    const std::uint64_t out = (*padded_all - *span) / static_cast<std::uint64_t>(d.stride[a]) + 1;
    const auto out_signed = checked::to_i64(out);
    if (!out_signed) return invalid(strf("op: CONV axis %d: the output extent overflows 64 bits", a));
    g.out_extent[a] = *out_signed;
  }
  return {};
}

// Reads the 1.4 geometry of an attention descriptor into p.attention and checks it against the operation's rules. The
// caller has checked that the descriptor carries the fields and that the operation is one of the two attention kinds.
Status read_attention_geometry(const zethus_op_desc& d, OpProblem& p) {
  const char* kind_name = op_kind_name(p.kind);
  AttentionGeometry& a = p.attention;
  // Heads of 128, and for the dense forward heads of 64 too (ABI 1.17): another width is well formed but not what the kernels compute.
  const bool narrow_flash = p.kind == OpKind::FlashAttn && p.head_dim == kAttnFlashNarrowHeadDim;
  if (p.head_dim != kAttnHeadDim && !narrow_flash) {
    return make_error(Errc::Unsupported, strf("op: %s is written for heads of %lld%s; head_dim %lld is not something its kernels compute", kind_name,
                                              static_cast<long long>(kAttnHeadDim), p.kind == OpKind::FlashAttn ? " or 64" : "",
                                              static_cast<long long>(p.head_dim)));
  }
  if (!(p.scalar > 0.0f)) {
    return invalid(strf("op: %s needs scalar (the factor a raw q.k product is multiplied by, log2(e) / sqrt(head_dim)) above 0 (got %g)",
                        kind_name, static_cast<double>(p.scalar)));
  }
  const std::int64_t row_elements = p.heads * p.head_dim;
  a.row_stride = d.attn_row_stride == 0 ? row_elements : d.attn_row_stride;
  if (a.row_stride < row_elements) {
    return invalid(strf("op: %s needs attn_row_stride of at least heads * head_dim = %lld (got %lld)", kind_name,
                        static_cast<long long>(row_elements), static_cast<long long>(d.attn_row_stride)));
  }
  if (d.attn_head_group < 0) {
    return invalid(strf("op: %s needs attn_head_group of at least 0 (got %lld)", kind_name, static_cast<long long>(d.attn_head_group)));
  }
  a.head_group = d.attn_head_group;

  if (p.kind == OpKind::FlashAttn) {
    if (d.attn_batch < 1) {
      return invalid(strf("op: FLASH_ATTN needs attn_batch (the sequences) of at least 1 (got %lld)", static_cast<long long>(d.attn_batch)));
    }
    if (d.attn_key_rows < 1) {
      return invalid(strf("op: FLASH_ATTN needs attn_key_rows of at least 1 (got %lld)", static_cast<long long>(d.attn_key_rows)));
    }
    if (d.attn_index_head_stride != 0 || d.attn_index_query_stride != 0) {
      return invalid("op: FLASH_ATTN has no selection tables, so attn_index_head_stride and attn_index_query_stride must be 0");
    }
    a.batch = d.attn_batch;
    a.key_rows = d.attn_key_rows;
    return {};
  }

  if (d.attn_batch != 0) {
    return invalid(strf("op: VEDA_SPARSE_ATTN is self attention over one sequence; attn_batch must be 0 (got %lld)",
                        static_cast<long long>(d.attn_batch)));
  }
  if (d.attn_key_rows != 0) {
    return invalid(strf("op: VEDA_SPARSE_ATTN's keys are its own rows; attn_key_rows must be 0 (got %lld)",
                        static_cast<long long>(d.attn_key_rows)));
  }
  if (p.rows % kAttnTile != 0) {
    return invalid(strf("op: VEDA_SPARSE_ATTN pads the sequence into whole tiles of %lld rows; rows must be a multiple of it (got %lld)",
                        static_cast<long long>(kAttnTile), static_cast<long long>(p.rows)));
  }
  const std::int64_t tiles = p.rows / kAttnTile;
  if (tiles > kAttnMaxTiles) {
    return make_error(Errc::Unsupported, strf("op: VEDA_SPARSE_ATTN over %lld tiles is more than the %lld a selection table addresses",
                                              static_cast<long long>(tiles), static_cast<long long>(kAttnMaxTiles)));
  }
  a.batch = 1;
  a.key_rows = p.rows;
  a.index_query_stride = d.attn_index_query_stride == 0 ? tiles : d.attn_index_query_stride;
  a.index_head_stride = d.attn_index_head_stride == 0 ? tiles * a.index_query_stride : d.attn_index_head_stride;
  if (a.index_query_stride < 1 || a.index_head_stride < 1) {
    return invalid(strf("op: VEDA_SPARSE_ATTN needs positive selection strides (attn_index_head_stride %lld, attn_index_query_stride %lld)",
                        static_cast<long long>(d.attn_index_head_stride), static_cast<long long>(d.attn_index_query_stride)));
  }
  return {};
}

// Reads the 1.5 geometry of a tile-order descriptor into p.tiles and checks it against the operation's rules.
Status read_tile_order_geometry(const zethus_op_desc& d, OpProblem& p) {
  const char* kind_name = op_kind_name(p.kind);
  TileOrderGeometry& g = p.tiles;
  if (d.veda_head_first < 0) {
    return invalid(strf("op: %s needs veda_head_first of at least 0 (got %lld)", kind_name, static_cast<long long>(d.veda_head_first)));
  }
  if (d.veda_tile_slots < kAttnTile || d.veda_tile_slots % kAttnTile != 0) {
    return invalid(strf("op: %s needs veda_tile_slots to be a whole number of 128-row tiles (got %lld)", kind_name,
                        static_cast<long long>(d.veda_tile_slots)));
  }
  const std::int64_t dense = p.heads * kAttnHeadDim;
  g.head_first = d.veda_head_first;
  g.slots = d.veda_tile_slots;
  g.video_tiles = d.veda_video_tiles;
  g.row_stride = d.veda_row_stride == 0 ? dense : d.veda_row_stride;
  g.out_stride = d.veda_out_stride == 0 ? dense : d.veda_out_stride;
  if (g.row_stride < (g.head_first + p.heads) * kAttnHeadDim) {
    return invalid(strf("op: %s needs veda_row_stride of at least (veda_head_first + heads) * head_dim = %lld (got %lld)", kind_name,
                        static_cast<long long>((g.head_first + p.heads) * kAttnHeadDim), static_cast<long long>(g.row_stride)));
  }
  if (g.out_stride < dense) {
    return invalid(strf("op: %s needs veda_out_stride of at least heads * head_dim = %lld (got %lld)", kind_name,
                        static_cast<long long>(dense), static_cast<long long>(g.out_stride)));
  }
  if (p.kind == OpKind::TripPool) {
    if (p.rows != 0) return invalid(strf("op: TRIP_POOL takes rows = 0 (the call is veda_tile_slots by veda_video_tiles), got %lld",
                                         static_cast<long long>(p.rows)));
    if (g.head_first != 0) return invalid("op: TRIP_POOL needs veda_head_first = 0");
    if (d.veda_row_stride != 0) return invalid("op: TRIP_POOL needs veda_row_stride = 0");
    if (g.video_tiles < 1 || g.video_tiles * kAttnTile > g.slots) {
      return invalid(strf("op: TRIP_POOL needs veda_video_tiles in 1..%lld (got %lld)", static_cast<long long>(g.slots / kAttnTile),
                          static_cast<long long>(g.video_tiles)));
    }
    return {};
  }
  if (p.rows < 1) return invalid(strf("op: %s needs rows (the packed rows) of at least 1 (got %lld)", kind_name, static_cast<long long>(p.rows)));
  if (d.veda_video_tiles != 0) return invalid(strf("op: %s does not pool, so veda_video_tiles must be 0 (got %lld)", kind_name, static_cast<long long>(d.veda_video_tiles)));
  return {};
}

// Reads the 1.5 geometry of a TILE_SCORES descriptor (ABI 1.7) into p.tiles. It uses veda_video_tiles, the tiles scored, and none
// of the other four Veda fields: the features and the scores are contiguous, and the call covers its heads from the first.
Status read_tile_scores_geometry(const zethus_op_desc& d, OpProblem& p) {
  if (d.veda_head_first != 0 || d.veda_tile_slots != 0 || d.veda_row_stride != 0 || d.veda_out_stride != 0) {
    return invalid(strf("op: TILE_SCORES uses only veda_video_tiles of the ABI 1.5 Veda fields; veda_head_first (%lld), veda_tile_slots (%lld), "
                        "veda_row_stride (%lld) and veda_out_stride (%lld) must be 0",
                        static_cast<long long>(d.veda_head_first), static_cast<long long>(d.veda_tile_slots),
                        static_cast<long long>(d.veda_row_stride), static_cast<long long>(d.veda_out_stride)));
  }
  if (d.veda_video_tiles < 1) {
    return invalid(strf("op: TILE_SCORES needs veda_video_tiles (the tiles scored) of at least 1 (got %lld)",
                        static_cast<long long>(d.veda_video_tiles)));
  }
  p.tiles.video_tiles = d.veda_video_tiles;
  return {};
}

// Reads the 1.5 geometry of a VSA_SELECT descriptor (ABI 1.13) into p.tiles. It uses veda_video_tiles, the video tiles (the last of the cols
// tiles), and none of the other four Veda fields.
Status read_vsa_select_geometry(const zethus_op_desc& d, OpProblem& p) {
  if (d.veda_head_first != 0 || d.veda_tile_slots != 0 || d.veda_row_stride != 0 || d.veda_out_stride != 0) {
    return invalid(strf("op: VSA_SELECT uses only veda_video_tiles of the ABI 1.5 Veda fields; veda_head_first (%lld), veda_tile_slots (%lld), "
                        "veda_row_stride (%lld) and veda_out_stride (%lld) must be 0",
                        static_cast<long long>(d.veda_head_first), static_cast<long long>(d.veda_tile_slots),
                        static_cast<long long>(d.veda_row_stride), static_cast<long long>(d.veda_out_stride)));
  }
  if (d.veda_video_tiles < 1 || d.veda_video_tiles > p.cols) {
    return invalid(strf("op: VSA_SELECT needs veda_video_tiles (the video tiles, the last of the cols = %lld tiles) in 1..cols (got %lld)",
                        static_cast<long long>(p.cols), static_cast<long long>(d.veda_video_tiles)));
  }
  p.tiles.video_tiles = d.veda_video_tiles;
  return {};
}

}  // namespace

const char* op_kind_name(OpKind kind) noexcept {
  switch (kind) {
    case OpKind::RowNorm: return "ROW_NORM";
    case OpKind::BiasAdd: return "BIAS_ADD";
    case OpKind::GeluTanh: return "GELU_TANH";
    case OpKind::SoftmaxRows: return "SOFTMAX_ROWS";
    case OpKind::HeadsSplit: return "HEADS_SPLIT";
    case OpKind::HeadsMerge: return "HEADS_MERGE";
    case OpKind::GatedResidual: return "GATED_RESIDUAL";
    case OpKind::Add: return "ADD";
    case OpKind::DepthToSpace: return "DEPTH_TO_SPACE";
    case OpKind::Conv: return "CONV";
    case OpKind::ConvTranspose: return "CONV_TRANSPOSE";
    case OpKind::Snake: return "SNAKE";
    case OpKind::Clamp: return "CLAMP";
    case OpKind::Mul: return "MUL";
    case OpKind::Sqrt: return "SQRT";
    case OpKind::Log: return "LOG";
    case OpKind::FlashAttn: return "FLASH_ATTN";
    case OpKind::VedaSparseAttn: return "VEDA_SPARSE_ATTN";
    case OpKind::GatherTiles: return "GATHER_TILES";
    case OpKind::ScatterTiles: return "SCATTER_TILES";
    case OpKind::ScatterGated: return "SCATTER_GATED";
    case OpKind::TripPool: return "TRIP_POOL";
    case OpKind::DequantInt8: return "DEQUANT_INT8";
    case OpKind::TileScores: return "TILE_SCORES";
    case OpKind::RotateQuantInt8: return "ROTATE_QUANT_INT8";
    case OpKind::DequantAcc: return "DEQUANT_ACC";
    case OpKind::HeadRope: return "HEAD_ROPE";
    case OpKind::SwigluAcc: return "SWIGLU_ACC";
    case OpKind::VsaSelect: return "VSA_SELECT";
    case OpKind::ConvertRows: return "CONVERT_ROWS";
    case OpKind::DequantQ6K: return "DEQUANT_Q6_K";
    case OpKind::Q4KGemv: return "Q4_K_GEMV";
    case OpKind::Q6KGemv: return "Q6_K_GEMV";
    case OpKind::Q4KGemvSplit: return "Q4_K_GEMV_SPLIT";
    case OpKind::Q6KGemvSplit: return "Q6_K_GEMV_SPLIT";
    case OpKind::Q4KGemm: return "Q4_K_GEMM";
    case OpKind::Q6KGemm: return "Q6_K_GEMM";
    case OpKind::SiluMul: return "SILU_MUL";
    case OpKind::QwenGdnConv: return "QWEN_GDN_CONV";
    case OpKind::QwenGdnHeads: return "QWEN_GDN_HEADS";
    case OpKind::QwenAttnPrep: return "QWEN_ATTN_PREP";
    case OpKind::QwenAttnCore: return "QWEN_ATTN_CORE";
    case OpKind::F32Gemm: return "F32_GEMM";
    case OpKind::DequantNvfp4: return "DEQUANT_NVFP4";
    case OpKind::QuantNvfp4: return "QUANT_NVFP4";
    case OpKind::GemmNvfp4: return "GEMM_NVFP4";
    case OpKind::DequantW4a8: return "DEQUANT_W4A8";
    case OpKind::DivRows: return "DIV_ROWS";
    case OpKind::FiniteRows: return "FINITE_ROWS";
  }
  return "unknown";
}

Result<OpProblem> validate_op_desc(const zethus_op_desc* desc) {
  if (desc == nullptr) return invalid("op: the descriptor is null");
  if (desc->struct_size < ZETHUS_OP_DESC_SIZE_1_1) {
    return invalid(strf("op: descriptor struct_size %u is smaller than the 1.1 layout (%u bytes)",
                        static_cast<unsigned>(desc->struct_size), static_cast<unsigned>(ZETHUS_OP_DESC_SIZE_1_1)));
  }
  if (desc->reserved != 0) return invalid(strf("op: reserved must be 0 (got %d)", static_cast<int>(desc->reserved)));
  if (desc->kind <= ZETHUS_OP_INVALID) return invalid(strf("op: kind must be set (got %d)", static_cast<int>(desc->kind)));
  if (takes_veda_fields(desc->kind) && desc->struct_size < ZETHUS_OP_DESC_SIZE_1_5) {
    // The three ABI 1.5 operations, TILE_SCORES (1.7) and SCATTER_GATED (1.8) take their geometry in the 1.5 fields, so a descriptor
    // that ends before them cannot ask for one. The geometry itself is read below (read_tile_order_geometry,
    // read_tile_scores_geometry).
    return invalid(strf("op: %s takes its geometry in the ABI 1.5 fields of the descriptor; struct_size %u ends before them (it must be at "
                        "least %u)",
                        tile_order_kind_name(desc->kind), static_cast<unsigned>(desc->struct_size),
                        static_cast<unsigned>(ZETHUS_OP_DESC_SIZE_1_5)));
  }
  // 19, the hole between the two attention kinds and 1.5, is SCATTER_GATED since 1.8; 23, which 1.6 left free, is TILE_SCORES since
  // 1.7; 25 and 26 are ROTATE_QUANT_INT8 and DEQUANT_ACC since 1.9, 27 is HEAD_ROPE since 1.11, 28 SWIGLU_ACC since 1.12, 29 VSA_SELECT
  // since 1.13, 30 CONVERT_ROWS since 1.14, 31 DEQUANT_Q6_K since 1.15, 32 DEQUANT_NVFP4 since 1.18, 33 QUANT_NVFP4 and 34 GEMM_NVFP4 since
  // 1.19, 35 DEQUANT_W4A8 since 1.20, 36 DIV_ROWS / 37 FINITE_ROWS since 1.22, 38 Q4_K_GEMV since 1.24, 39 Q6_K_GEMV since 1.25, and
  // 40 Q4_K_GEMM / 41 Q6_K_GEMM / 42 SILU_MUL / 43 QWEN_GDN_CONV / 44 QWEN_GDN_HEADS / 45 QWEN_ATTN_PREP / 46 QWEN_ATTN_CORE /
  // 47 F32_GEMM and 48/49 the split matvecs since 1.26.
  // Nothing above 49 is assigned.
  if (desc->kind > ZETHUS_OP_Q6_K_GEMV_SPLIT) {
    return make_error(Errc::Unsupported, strf("op: kind %d is not an operation this backend knows", static_cast<int>(desc->kind)));
  }

  OpProblem p;
  p.kind = static_cast<OpKind>(desc->kind);
  const char* kind_name = op_kind_name(p.kind);

  if ((desc->flags & ~defined_flags(p.kind)) != 0) {
    return invalid(strf("op: %s does not define flag bits 0x%x (got flags 0x%x)", kind_name,
                        static_cast<unsigned>(desc->flags & ~defined_flags(p.kind)), static_cast<unsigned>(desc->flags)));
  }
  p.flags = desc->flags;

  auto dtype = dtype_from_code("dtype", desc->dtype);
  if (!dtype) return std::move(dtype).take_error();
  p.dtype = dtype.value();
  if (op_uses_aux(p.kind, p.flags)) {
    auto aux = dtype_from_code("aux_dtype", desc->aux_dtype);
    if (!aux) return std::move(aux).take_error();
    p.aux_dtype = aux.value();
  } else if (desc->aux_dtype != ZETHUS_DTYPE_INVALID) {
    return invalid(strf("op: %s with these flags takes no vectors or tables, so aux_dtype must be 0 (got %d)", kind_name,
                        static_cast<int>(desc->aux_dtype)));
  }

  // The attention operations are bf16 on heads of 128, and the Veda tables are int32. A well formed descriptor with
  // another type is Unsupported (not what the kernels are written for), not malformed.
  if (op_is_attention(p.kind)) {
    if (p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: %s is a bf16 operation; %s is not something its kernels compute", kind_name,
                                                dtype_name(p.dtype)));
    }
    if (p.kind == OpKind::VedaSparseAttn && p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported,
                        strf("op: VEDA_SPARSE_ATTN's index, count and valid are I32; %s is not", dtype_name(p.aux_dtype)));
    }
  }
  // The ABI 1.5 tile-order operations: bf16 over I32 tables, heads of 128. A well formed descriptor with another type is
  // Unsupported, not malformed.
  if (op_is_veda_tiles(p.kind)) {
    if (p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: %s is a bf16 operation; %s is not something its kernels compute", kind_name,
                                                dtype_name(p.dtype)));
    }
    if (p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported, strf("op: %s's permutation and valid counts are I32; %s is not", kind_name,
                                                dtype_name(p.aux_dtype)));
    }
    // A head width that is a width but not 128 is not done; a width of 0 or less is malformed, and the extents below say so.
    if (desc->head_dim >= 1 && desc->head_dim != kAttnHeadDim) {
      return make_error(Errc::Unsupported, strf("op: %s is written for heads of %lld; head_dim %lld is not something its kernels compute",
                                                kind_name, static_cast<long long>(kAttnHeadDim), static_cast<long long>(desc->head_dim)));
    }
  }
  // DEQUANT_INT8 (ABI 1.6): float32 row scales, and a result in F32, BF16 or F16. A well formed descriptor with another type is
  // Unsupported (the weights of a checkpoint are not stored any other way), not malformed.
  if (p.kind == OpKind::DequantInt8) {
    if (p.aux_dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_INT8's row scales are F32; %s is not something its kernels read",
                                                dtype_name(p.aux_dtype)));
    }
    if (p.dtype != DType::F32 && p.dtype != DType::BF16 && p.dtype != DType::F16) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_INT8 writes F32, BF16 or F16; %s is not something its kernels produce",
                                                dtype_name(p.dtype)));
    }
  }
  // DEQUANT_Q6_K (ABI 1.15): the scales live inside the Q6_K blocks, and a result in F32, BF16 or F16. A well formed descriptor
  // with another type is Unsupported (a GGUF weight decodes to nothing else), not malformed.
  if (p.kind == OpKind::DequantQ6K) {
    if (p.dtype != DType::F32 && p.dtype != DType::BF16 && p.dtype != DType::F16) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_Q6_K writes F32, BF16 or F16; %s is not something its kernels produce",
                                                dtype_name(p.dtype)));
    }
  }
  // Q4_K_GEMV (ABI 1.24): the vector and the result share the descriptor's dtype (F32 or BF16).
  if (p.kind == OpKind::Q4KGemv && p.dtype != DType::F32 && p.dtype != DType::BF16) {
    return make_error(Errc::Unsupported, strf("op: Q4_K_GEMV reads and writes F32 or BF16; %s is not something its kernels produce",
                                              dtype_name(p.dtype)));
  }
  // The split matvecs (ABI 1.26): F32 only, and cols a whole number of 256-column blocks.
  if ((p.kind == OpKind::Q4KGemvSplit || p.kind == OpKind::Q6KGemvSplit) && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: %s reads and writes F32; %s is not something its kernels produce", kind_name,
                                              dtype_name(p.dtype)));
  }
  // Q6_K_GEMV (ABI 1.25): the same fused matvec over the 210-byte Q6_K blocks, and the same two result types.
  if (p.kind == OpKind::Q6KGemv && p.dtype != DType::F32 && p.dtype != DType::BF16) {
    return make_error(Errc::Unsupported, strf("op: Q6_K_GEMV reads and writes F32 or BF16; %s is not something its kernels produce",
                                              dtype_name(p.dtype)));
  }
  // Q4_K_GEMM / Q6_K_GEMM (ABI 1.26): the batch matvecs are written F32 only (the Prompt+ stage carries F32 activations).
  if ((p.kind == OpKind::Q4KGemm || p.kind == OpKind::Q6KGemm) && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: %s reads and writes F32; %s is not something its kernels produce",
                                              kind_name, dtype_name(p.dtype)));
  }
  // SILU_MUL (ABI 1.26): three F32 tensors; the host reference holds the products to the bit.
  if (p.kind == OpKind::SiluMul && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: SILU_MUL reads and writes F32; %s is not something its kernels produce",
                                              dtype_name(p.dtype)));
  }
  // The Prompt+ fused stage kinds (ABI 1.26) are written for F32 activations only.
  if (op_is_qwen_stage(p.kind) && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: %s runs F32 stages; %s is not something its kernels produce", kind_name,
                                              dtype_name(p.dtype)));
  }
  // F32_GEMM (ABI 1.26): a dense float32 weight and a batch of float32 vectors.
  if (p.kind == OpKind::F32Gemm && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: F32_GEMM reads and writes F32; %s is not something its kernels produce",
                                              dtype_name(p.dtype)));
  }
  // DEQUANT_NVFP4 (ABI 1.18): the block scales are bytes in the tiles the header gives, and a result in F32, BF16 or F16. A well formed
  // descriptor with another type is Unsupported, not malformed.
  if (p.kind == OpKind::DequantNvfp4) {
    if (p.dtype != DType::F32 && p.dtype != DType::BF16 && p.dtype != DType::F16) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_NVFP4 writes F32, BF16 or F16; %s is not something its kernels produce",
                                                dtype_name(p.dtype)));
    }
  }
  // DEQUANT_W4A8 (ABI 1.20): a float32 codebook and a result in int8. A well formed descriptor with another type is Unsupported (a W4A8 layer
  // decodes to nothing else), not malformed.
  if (p.kind == OpKind::DequantW4a8) {
    if (p.aux_dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_W4A8's codebook is F32; %s is not something its kernels read", dtype_name(p.aux_dtype)));
    }
    if (p.dtype != DType::I8) {
      return make_error(Errc::Unsupported, strf("op: DEQUANT_W4A8 writes I8; %s is not something its kernels produce", dtype_name(p.dtype)));
    }
  }
  // QUANT_NVFP4 reads an activation in F32 or BF16 and GEMM_NVFP4 writes its result in F32 or BF16 (ABI 1.19); a well formed descriptor with another
  // type is Unsupported, not malformed.
  if (p.kind == OpKind::QuantNvfp4 || p.kind == OpKind::GemmNvfp4) {
    if (p.dtype != DType::F32 && p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: %s works in F32 or BF16; %s is not something its kernels read or produce", kind_name,
                                                dtype_name(p.dtype)));
    }
  }
  // ROTATE_QUANT_INT8 and DEQUANT_ACC (ABI 1.9): float32 scales, a bf16 activation to rotate and quantize, and a result in F32, BF16 or
  // F16. A well formed descriptor with another type is Unsupported (the activations of the engine's int8 layers are bf16 and their
  // scales float32), not malformed.
  if (p.kind == OpKind::RotateQuantInt8 || p.kind == OpKind::DequantAcc) {
    if (p.aux_dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("op: %s's scales are F32; %s is not something its kernels read or write", kind_name,
                                                dtype_name(p.aux_dtype)));
    }
  }
  if (p.kind == OpKind::RotateQuantInt8 && p.dtype != DType::BF16) {
    return make_error(Errc::Unsupported, strf("op: ROTATE_QUANT_INT8 rotates a BF16 activation; %s is not something its kernels read",
                                              dtype_name(p.dtype)));
  }
  if (p.kind == OpKind::DequantAcc && p.dtype != DType::F32 && p.dtype != DType::BF16 && p.dtype != DType::F16) {
    return make_error(Errc::Unsupported, strf("op: DEQUANT_ACC writes F32, BF16 or F16; %s is not something its kernels produce",
                                              dtype_name(p.dtype)));
  }
  // HEAD_ROPE (ABI 1.11): the activations, cos and sin are F32 or BF16 (the types the H3 block runs in), and so is the norm's weight. A well
  // formed descriptor with another type is Unsupported, not malformed.
  if (p.kind == OpKind::HeadRope) {
    if (p.dtype != DType::F32 && p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: HEAD_ROPE computes F32 or BF16 heads; %s is not something its kernels compute",
                                                dtype_name(p.dtype)));
    }
    if (p.has(ZETHUS_HEAD_ROPE_NORM) && p.aux_dtype != DType::F32 && p.aux_dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: HEAD_ROPE's norm weight is F32 or BF16; %s is not something its kernels read",
                                                dtype_name(p.aux_dtype)));
    }
  }
  // SWIGLU_ACC (ABI 1.12): float32 scales over int32 sums, and a result in F32 or BF16 (the types the H3 block runs in). A well formed
  // descriptor with another type is Unsupported, not malformed.
  if (p.kind == OpKind::SwigluAcc) {
    if (p.aux_dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("op: SWIGLU_ACC's scales are F32; %s is not something its kernels read", dtype_name(p.aux_dtype)));
    }
    if (p.dtype != DType::F32 && p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: SWIGLU_ACC writes F32 or BF16; %s is not something its kernels produce", dtype_name(p.dtype)));
    }
  }
  // VSA_SELECT (ABI 1.13): float32 scores, int32 tables. A well formed descriptor with another type is Unsupported, not malformed.
  if (p.kind == OpKind::VsaSelect) {
    if (p.dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("op: VSA_SELECT reads F32 scores; %s is not something its kernels read", dtype_name(p.dtype)));
    }
    if (p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported, strf("op: VSA_SELECT's region and selection tables are I32; %s is not something its kernels read or write",
                                                dtype_name(p.aux_dtype)));
    }
  }
  // CONVERT_ROWS (ABI 1.14): the source (aux_dtype) and the result (dtype) are F32 or BF16, the two types the H3 block runs in. A well formed
  // descriptor with another type is Unsupported, not malformed.
  if (p.kind == OpKind::ConvertRows) {
    if (p.aux_dtype != DType::F32 && p.aux_dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: CONVERT_ROWS reads F32 or BF16; %s is not something its kernels read", dtype_name(p.aux_dtype)));
    }
    if (p.dtype != DType::F32 && p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("op: CONVERT_ROWS writes F32 or BF16; %s is not something its kernels produce", dtype_name(p.dtype)));
    }
  }
  // TILE_SCORES (ABI 1.7): F32 features and scores over bf16 weights. A well formed descriptor with another type is Unsupported
  // (the pooled features and the scores are float32 in the engine the operation reproduces), not malformed.
  if (p.kind == OpKind::TileScores && p.dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("op: TILE_SCORES takes F32 features and writes F32 scores; %s is not something its kernels compute",
                                              dtype_name(p.dtype)));
  }

  // ABI 1.18: the division's vector is F32, the finite reduction's metadata is I32.
  if (p.kind == OpKind::DivRows || p.kind == OpKind::FiniteRows) {
    const DType aux = p.kind == OpKind::DivRows ? DType::F32 : DType::I32;
    if (p.dtype != DType::F32 || p.aux_dtype != aux) {
      return make_error(Errc::Unsupported, strf("op: %s requires dtype F32 and aux_dtype %s (got %s / %s)", kind_name,
                                                dtype_name(aux), dtype_name(p.dtype), dtype_name(p.aux_dtype)));
    }
  }

  // Extents: the ones the operation uses are at least 1, the others are 0.
  const bool heads_op = uses_heads(p.kind);
  const bool geometry_op = op_uses_geometry(p.kind);  // CONV and DEPTH_TO_SPACE keep their extents in the 1.2 fields
  // TRIP_POOL is described by its tile slots, TILE_SCORES by its tile count; TILE_SCORES also uses cols (the feature width) next to
  // heads and head_dim.
  const bool tile_scores = p.kind == OpKind::TileScores;
  const bool head_rope = p.kind == OpKind::HeadRope;  // cols is the number of rotated pairs
  const bool vsa_select = p.kind == OpKind::VsaSelect;  // heads, cols (the tiles) and veda_video_tiles: no rows, no head width
  // Q4_K_GEMM / Q6_K_GEMM (ABI 1.26) keep the batch of vectors in heads, as GEMM_NVFP4 keeps N there.
  const bool batch_gemv = p.kind == OpKind::Q4KGemm || p.kind == OpKind::Q6KGemm || p.kind == OpKind::F32Gemm;
  // The Prompt+ fused stage kinds (ABI 1.26) use rows (T), head_dim, and per kind heads, cols or scalar.
  const bool qwen_stage = op_is_qwen_stage(p.kind);
  const bool qwen_heads = qwen_stage && p.kind != OpKind::QwenGdnConv;   // HEADS: value heads; PREP/CORE: query heads
  const bool rows_used = !geometry_op && p.kind != OpKind::TripPool && !tile_scores && !vsa_select;
  const struct {
    const char* name;
    std::int64_t value;
    bool used;
  } extents[] = {{"rows", desc->rows, rows_used},
                 {"cols", desc->cols, (!heads_op && !geometry_op && p.kind != OpKind::QwenGdnHeads) || tile_scores || head_rope || vsa_select},
                 {"heads", desc->heads, heads_op || p.kind == OpKind::GemmNvfp4 || batch_gemv || qwen_heads},  // GEMM_NVFP4 keeps N in heads (ABI 1.19), the batch GEMMs the batch (ABI 1.26)
                 {"head_dim", desc->head_dim, (heads_op && !vsa_select) || qwen_stage}};
  for (const auto& e : extents) {
    if (e.used && e.value < 1) {
      return invalid(strf("op: %s needs %s of at least 1 (got %lld); a zero-sized operation is rejected", kind_name, e.name,
                          static_cast<long long>(e.value)));
    }
    if (!e.used && e.value != 0) {
      return invalid(strf("op: %s does not use %s, it must be 0 (got %lld)", kind_name, e.name, static_cast<long long>(e.value)));
    }
  }
  p.rows = desc->rows;
  p.cols = desc->cols;
  p.heads = desc->heads;
  p.head_dim = desc->head_dim;
  // TILE_SCORES (ABI 1.7) is written for heads of 128 and for the 384 features a TRIP_POOL call pools (the mean, maximum and
  // minimum of 128 channels). A well formed descriptor with other extents is Unsupported, not malformed.
  if (tile_scores) {
    if (p.head_dim != kAttnHeadDim) {
      return make_error(Errc::Unsupported, strf("op: TILE_SCORES is written for heads of %lld; head_dim %lld is not something its kernels compute",
                                                static_cast<long long>(kAttnHeadDim), static_cast<long long>(p.head_dim)));
    }
    if (p.cols != 3 * kAttnHeadDim) {
      return make_error(Errc::Unsupported,
                        strf("op: TILE_SCORES scores the %lld features TRIP_POOL pools (3 * head_dim); cols %lld is not something its kernels compute",
                             static_cast<long long>(3 * kAttnHeadDim), static_cast<long long>(p.cols)));
    }
  }

  // DEQUANT_Q6_K (ABI 1.15) decodes whole 256-weight blocks: a width that is not a whole number of blocks is malformed.
  if ((p.kind == OpKind::DequantQ6K || p.kind == OpKind::Q4KGemv || p.kind == OpKind::Q6KGemv || p.kind == OpKind::Q4KGemm ||
       p.kind == OpKind::Q6KGemm || p.kind == OpKind::Q4KGemvSplit || p.kind == OpKind::Q6KGemvSplit) && p.cols % 256 != 0) {
    return invalid(strf("op: %s decodes whole blocks of 256 columns; cols %lld is not a multiple of 256",
                        op_kind_name(p.kind), static_cast<long long>(p.cols)));
  }

  // DEQUANT_NVFP4 (ABI 1.18) decodes whole groups of 16 values: a width that is not a whole number of groups is malformed.
  if (p.kind == OpKind::DequantNvfp4 && p.cols % 16 != 0) {
    return invalid(strf("op: DEQUANT_NVFP4 decodes whole groups of 16 columns; cols %lld is not a multiple of 16", static_cast<long long>(p.cols)));
  }

  // DEQUANT_W4A8 (ABI 1.20) decodes whole groups of 16 values: a width that is not a whole number of groups is malformed.
  if (p.kind == OpKind::DequantW4a8 && p.cols % 16 != 0) {
    return invalid(strf("op: DEQUANT_W4A8 decodes whole groups of 16 columns; cols %lld is not a multiple of 16", static_cast<long long>(p.cols)));
  }

  // QUANT_NVFP4 (ABI 1.19) works on whole groups of 16 values; GEMM_NVFP4's contraction width is a whole number of them too (malformed when not),
  // and the library behind it takes K in multiples of 64 and N in multiples of 16 (well formed otherwise, so Unsupported).
  if ((p.kind == OpKind::QuantNvfp4 || p.kind == OpKind::GemmNvfp4) && p.cols % 16 != 0) {
    return invalid(strf("op: %s works on whole groups of 16 columns; cols %lld is not a multiple of 16", kind_name, static_cast<long long>(p.cols)));
  }
  if (p.kind == OpKind::GemmNvfp4 && (p.cols % 64 != 0 || p.heads % 16 != 0)) {
    return make_error(Errc::Unsupported, strf("op: GEMM_NVFP4 takes K (cols) in multiples of 64 and N (heads) in multiples of 16; %lld x %lld is not something its "
                                              "kernels compute",
                                              static_cast<long long>(p.cols), static_cast<long long>(p.heads)));
  }

  // VSA_SELECT (ABI 1.13) keeps a key tile's row in LDS: a call of more tiles than the limit is a well formed request nothing computes.
  if (vsa_select && p.cols > static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES)) {
    return make_error(Errc::Unsupported, strf("op: VSA_SELECT selects among at most %u tiles; cols %lld is not something its kernels compute",
                                              static_cast<unsigned>(ZETHUS_VSA_SELECT_MAX_TILES), static_cast<long long>(p.cols)));
  }

  // HEAD_ROPE rotates pairs of channels (i, i + pairs) of a head: the 2 * pairs of them must lie inside the head.
  if (head_rope && p.cols > p.head_dim / 2) {
    return invalid(strf("op: HEAD_ROPE rotates cols = %lld pairs, which take 2 * cols channels; a head has only head_dim = %lld",
                        static_cast<long long>(p.cols), static_cast<long long>(p.head_dim)));
  }

  // Kind specific rules.
  const bool clamp = p.kind == OpKind::Clamp;
  const bool l2_clamp = p.kind == OpKind::RowNorm && p.has(ZETHUS_ROWNORM_L2_CLAMP);
  const bool layernorm = p.kind == OpKind::RowNorm && p.has(ZETHUS_ROWNORM_LAYERNORM);
  const bool wants_eps = (p.kind == OpKind::RowNorm && p.has(ZETHUS_ROWNORM_RMS)) || l2_clamp || layernorm ||
                         (head_rope && p.has(ZETHUS_HEAD_ROPE_NORM)) || clamp ||
                         p.kind == OpKind::QwenGdnConv || p.kind == OpKind::QwenGdnHeads || p.kind == OpKind::QwenAttnPrep;
  const bool rotate_quant = p.kind == OpKind::RotateQuantInt8;  // scalar is the ConvRot group
  const bool nvfp4 = p.kind == OpKind::DequantNvfp4 || p.kind == OpKind::QuantNvfp4;  // scalar is the tensor scale
  const bool wants_scalar = (p.kind == OpKind::HeadsMerge && p.has(ZETHUS_HEADS_MERGE_GATE | ZETHUS_HEADS_MERGE_GATE_CHANNEL)) || clamp || op_is_attention(p.kind) || tile_scores ||
                            rotate_quant || nvfp4;
  if (p.kind == OpKind::RowNorm) {
    if (p.flags == 0) return invalid("op: ROW_NORM with no flag would be a copy; it is rejected");
    if (l2_clamp && p.has(ZETHUS_ROWNORM_RMS)) return invalid("op: ROW_NORM L2_CLAMP and RMS are mutually exclusive");
    if (layernorm && (p.has(ZETHUS_ROWNORM_RMS) || l2_clamp)) {
      return invalid("op: ROW_NORM LAYERNORM is mutually exclusive with RMS and L2_CLAMP");
    }
    if (p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE) && !p.has(ZETHUS_ROWNORM_SCALE)) {
      return invalid("op: ROW_NORM SCALE_PLUS_ONE needs SCALE");
    }
  }
  if (p.kind == OpKind::HeadsMerge && p.has(ZETHUS_HEADS_MERGE_GATE) && p.has(ZETHUS_HEADS_MERGE_GATE_CHANNEL)) {
    return invalid("op: HEADS_MERGE GATE and GATE_CHANNEL are mutually exclusive");
  }
  if (p.kind == OpKind::HeadsSplit && p.has(ZETHUS_HEADS_SPLIT_ROPE) && p.head_dim % 2 != 0) {
    return invalid(strf("op: HEADS_SPLIT with ROPE_SPLIT needs an even head_dim (got %lld)", static_cast<long long>(p.head_dim)));
  }

  if (wants_eps) {
    auto eps = to_float32("eps", desc->eps);
    if (!eps) return std::move(eps).take_error();
    if (l2_clamp && eps.value() <= 0.0f) return invalid(strf("op: ROW_NORM L2_CLAMP needs eps > 0 after conversion to float32 (got %g)", desc->eps));
    if (!clamp && eps.value() < 0.0f) return invalid(strf("op: eps must be >= 0 (got %g)", desc->eps));
    p.eps = eps.value();
  } else if (desc->eps != 0.0) {
    return invalid(strf("op: %s without normalization does not use eps, it must be 0 (got %g)", kind_name, desc->eps));
  }
  if (wants_scalar) {
    auto scalar = to_float32("scalar", desc->scalar);
    if (!scalar) return std::move(scalar).take_error();
    p.scalar = scalar.value();
  } else if (desc->scalar != 0.0) {
    return invalid(strf("op: %s without a gate does not use scalar, it must be 0 (got %g)", kind_name, desc->scalar));
  }
  if (clamp && p.eps > p.scalar) {
    return invalid(strf("op: CLAMP needs eps (its lower bound, %g) at most scalar (its upper bound, %g)", desc->eps, desc->scalar));
  }
  // The fused Prompt+ stages (ABI 1.26) take their geometry from the descriptor: value heads pair into key
  // heads two to one (GDN) and query heads group four to one (attention), every attention head width is even
  // for the RoPE pairs, and the first position rides in the pos buffer (ABI 1.27) so a recorded graph replays.
  if (p.kind == OpKind::QwenGdnHeads && p.heads % 2 != 0) {
    return invalid(strf("op: QWEN_GDN_HEADS pairs two value heads to a key head; heads %lld is not a pair", static_cast<long long>(p.heads)));
  }
  if ((p.kind == OpKind::QwenAttnPrep || p.kind == OpKind::QwenAttnCore) && (p.heads % 4 != 0 || p.head_dim % 2 != 0)) {
    return invalid(strf("op: %s groups four query heads to a key head and rotates pairs of a head_dim; heads %lld head_dim %lld does not fit",
                        kind_name, static_cast<long long>(p.heads), static_cast<long long>(p.head_dim)));
  }
  if (p.kind == OpKind::QwenAttnPrep || p.kind == OpKind::QwenAttnCore) {
    // a call of more positions than the arenas hold is malformed; positions below that are read from
    // the device buffer at run time (the graph contract) and the engine keeps them inside cols
    if (static_cast<double>(p.rows) > static_cast<double>(p.cols)) {
      return invalid(strf("op: %s steps %lld positions through arenas of %lld rows", kind_name, static_cast<long long>(p.rows),
                          static_cast<long long>(p.cols)));
    }
  }
  // TILE_SCORES: scalar is the rotation group. 64 is the ConvRot group of the checkpoints (convrot_group_size(384)), 0 leaves the
  // features unrotated (a bundle whose predictor is not rotated); any other group is a well formed request nothing computes.
  if (tile_scores && p.scalar != 0.0f && p.scalar != 64.0f) {
    return make_error(Errc::Unsupported, strf("op: TILE_SCORES rotates in groups of 64 or not at all (scalar 64 or 0); a group of %g is not something its "
                                              "kernels compute",
                                              static_cast<double>(p.scalar)));
  }

  // ROTATE_QUANT_INT8: scalar 256 rotates whole ConvRot groups; scalar 0 (ABI 1.28) is the identity-quantizer.
  // Only the rotating form requires its column count to be a whole group.
  if (rotate_quant) {
    if (p.scalar != 0.0f && p.scalar != 256.0f) {
      return make_error(Errc::Unsupported, strf("op: ROTATE_QUANT_INT8 accepts identity (scalar 0) or ConvRot groups (scalar 256); "
                                                "a group of %g is not something its kernels compute",
                                                static_cast<double>(p.scalar)));
    }
    if (p.scalar == 256.0f && p.cols % 256 != 0) {
      return invalid(strf("op: ROTATE_QUANT_INT8 rotates whole groups of 256 columns; cols %lld is not a multiple of 256", static_cast<long long>(p.cols)));
    }
  }

  // The 1.2 geometry fields: read only when the descriptor carries them, required by CONV and DEPTH_TO_SPACE, zero for the rest.
  // The revision's own size, never sizeof(zethus_op_desc): the struct grows with every revision, and a 1.2 or 1.3 host's descriptor
  // still carries the 1.2 geometry.
  const bool carries_geometry = desc->struct_size >= ZETHUS_OP_DESC_SIZE_1_2;
  if (geometry_op) {
    if (!carries_geometry) {
      return invalid(strf("op: %s takes its geometry in the ABI 1.2 fields of the descriptor; struct_size %u ends before them (it must be at "
                          "least %u)",
                          kind_name, static_cast<unsigned>(desc->struct_size), static_cast<unsigned>(ZETHUS_OP_DESC_SIZE_1_2)));
    }
    if (Status s = read_geometry(*desc, p); !s.ok()) return std::move(s).take_error();
  } else if (carries_geometry && !geometry_fields_zero(*desc)) {
    return invalid(strf("op: %s does not use the ABI 1.2 geometry fields (extent, channels_in, channels_out, groups, kernel, stride, dilation, "
                        "pad_before, pad_after), they must be 0",
                        kind_name));
  }
  // The 1.4 attention fields belong to the two attention operations; every other operation needs them to be 0 (a
  // descriptor that ends before them has them as 0).
  if (op_is_attention(p.kind)) {
    if (desc->struct_size < ZETHUS_OP_DESC_SIZE_1_4) {
      return invalid(strf("op: %s takes its geometry in the ABI 1.4 fields of the descriptor; struct_size %u ends before them (it must be at "
                          "least %u)",
                          kind_name, static_cast<unsigned>(desc->struct_size), static_cast<unsigned>(ZETHUS_OP_DESC_SIZE_1_4)));
    }
    if (Status s = read_attention_geometry(*desc, p); !s.ok()) return std::move(s).take_error();
  } else if (desc->struct_size >= ZETHUS_OP_DESC_SIZE_1_4 && !attention_fields_zero(*desc)) {
    // Every operation but the two attention ones, the tile-order ones included (the ABI says so for them too): the fields are 0.
    return invalid(strf("op: %s does not use the ABI 1.4 attention geometry fields (attn_batch, attn_key_rows, attn_row_stride, "
                        "attn_index_head_stride, attn_index_query_stride, attn_head_group), they must be 0",
                        kind_name));
  } else if (op_is_veda_tiles(p.kind)) {
    if (Status s = read_tile_order_geometry(*desc, p); !s.ok()) return std::move(s).take_error();
  }
  // The 1.5 Veda fields belong to the three tile-order operations (read above) and, for veda_video_tiles alone, to TILE_SCORES
  // (read here), so every other operation that gets here needs them to be 0 (a descriptor that ends before them has them as 0).
  if (tile_scores) {
    if (Status s = read_tile_scores_geometry(*desc, p); !s.ok()) return std::move(s).take_error();
  } else if (vsa_select) {
    if (Status s = read_vsa_select_geometry(*desc, p); !s.ok()) return std::move(s).take_error();
  } else if (!op_is_veda_tiles(p.kind) && desc->struct_size >= ZETHUS_OP_DESC_SIZE_1_5 && !veda_fields_zero(*desc)) {
    return invalid(strf("op: %s does not use the ABI 1.5 Veda geometry fields (veda_head_first, veda_tile_slots, veda_row_stride, "
                        "veda_out_stride, veda_video_tiles), they must be 0",
                        kind_name));
  }
  return p;
}

Result<std::vector<OpBuffer>> op_buffers(const OpProblem& p) {
  std::vector<OpBuffer> out;
  out.reserve(ZETHUS_OP_MAX_BUFFERS);
  auto add = [&](Result<OpBuffer> b) -> Status {
    if (!b) return std::move(b).take_error();
    out.push_back(b.value());
    return {};
  };
  const std::int64_t rows = p.rows, cols = p.cols, heads = p.heads, d = p.head_dim;
  switch (p.kind) {
    case OpKind::RowNorm: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_ROWNORM_WEIGHT)) {
        if (Status s = add(buffer("weight", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      if (p.has(ZETHUS_ROWNORM_SCALE)) {
        if (Status s = add(buffer("scale", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      if (p.has(ZETHUS_ROWNORM_SHIFT)) {
        if (Status s = add(buffer("shift", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::DivRows: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("divisor", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::FiniteRows: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("flags", p.aux_dtype, {rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::BiasAdd: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("bias", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::GeluTanh: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::SoftmaxRows: {
      // With OUTPUT_AUX y has the type aux_dtype; it can only be x (the same range) when the two types are the same.
      const DType y_type = p.has(ZETHUS_SOFTMAX_OUTPUT_AUX) ? p.aux_dtype : p.dtype;
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", y_type, {rows, cols}, true, y_type == p.dtype ? 0 : -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::HeadsSplit: {
      if (Status s = add(buffer("x", p.dtype, {rows, heads, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {heads, rows, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_HEADS_SPLIT_ROPE)) {
        if (Status s = add(buffer("cos", p.aux_dtype, {heads, rows, d / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
        if (Status s = add(buffer("sin", p.aux_dtype, {heads, rows, d / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::HeadsMerge: {
      if (Status s = add(buffer("x", p.dtype, {heads, rows, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, heads, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_HEADS_MERGE_GATE_CHANNEL)) {
        if (Status s = add(buffer("gate", p.aux_dtype, {rows, heads, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      } else if (p.has(ZETHUS_HEADS_MERGE_GATE)) {
        if (Status s = add(buffer("gate", p.aux_dtype, {rows, heads}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::GatedResidual: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("a", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("gate", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Add: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("a", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DepthToSpace: {
      const OpGeometry& g = p.geometry;
      if (Status s = add(buffer("x", p.dtype, {g.extent[0], g.extent[1], g.extent[2], g.channels_in}, false, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("y", p.dtype, {g.out_extent[0], g.out_extent[1], g.out_extent[2], g.channels_out}, true, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      break;
    }
    case OpKind::Conv: {
      const OpGeometry& g = p.geometry;
      if (Status s = add(buffer("x", p.dtype, {g.extent[0], g.extent[1], g.extent[2], g.channels_in}, false, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("y", p.dtype, {g.out_extent[0], g.out_extent[1], g.out_extent[2], g.channels_out}, true, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("weight", p.aux_dtype,
                                {g.channels_out, g.kernel[0], g.kernel[1], g.kernel[2], g.channels_in / g.groups}, false, -1));
          !s.ok()) {
        return std::move(s).take_error();
      }
      if (p.has(ZETHUS_CONV_BIAS)) {
        if (Status s = add(buffer("bias", p.aux_dtype, {g.channels_out}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::ConvTranspose: {
      const OpGeometry& g = p.geometry;
      if (Status s = add(buffer("x", p.dtype, {g.extent[0], g.extent[1], g.extent[2], g.channels_in}, false, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("y", p.dtype, {g.out_extent[0], g.out_extent[1], g.out_extent[2], g.channels_out}, true, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("weight", p.aux_dtype,
                                {g.channels_in, g.kernel[0], g.kernel[1], g.kernel[2], g.channels_out / g.groups}, false, -1));
          !s.ok()) {
        return std::move(s).take_error();
      }
      if (p.has(ZETHUS_CONV_TRANSPOSE_BIAS)) {
        if (Status s = add(buffer("bias", p.aux_dtype, {g.channels_out}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::Snake: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("alpha", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("beta", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Clamp: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Mul: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("a", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Sqrt: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Log: {
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::FlashAttn: {
      const AttentionGeometry& a = p.attention;
      const std::int64_t row_elements = p.heads * d;
      const auto rows_of = [](std::int64_t count, std::int64_t per_sequence) -> std::optional<std::int64_t> {
        const auto product = checked::mul(static_cast<std::uint64_t>(count), static_cast<std::uint64_t>(per_sequence));
        return product ? checked::to_i64(*product) : std::nullopt;
      };
      const auto q_rows = rows_of(a.batch, rows);
      const auto k_rows = rows_of(a.batch, a.key_rows);
      if (!q_rows || !k_rows) return invalid("op: FLASH_ATTN's sequences multiply out beyond 64 bits");
      if (Status s = add(span_buffer("q", p.dtype, *q_rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("k", p.dtype, *k_rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("v", p.dtype, *k_rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("out", p.dtype, *q_rows, a.row_stride, row_elements, true)); !s.ok()) return std::move(s).take_error();
      const std::int64_t pad = (a.key_rows + 63) / 64 * 64;
      if (Status s = add(buffer("vt_scratch", p.dtype, {a.batch, p.heads, d, pad}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::GatherTiles:
    case OpKind::ScatterTiles: {
      const TileOrderGeometry& g = p.tiles;
      const std::int64_t covered = (g.head_first + p.heads) * d;
      if (Status s = add(buffer("perm", p.aux_dtype, {g.slots}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (p.kind == OpKind::GatherTiles) {
        if (Status s = add(span_buffer("x", p.dtype, rows, g.row_stride, covered, false)); !s.ok()) return std::move(s).take_error();
        if (Status s = add(span_buffer("out", p.dtype, g.slots, g.out_stride, heads * d, true)); !s.ok()) return std::move(s).take_error();
      } else {
        if (Status s = add(span_buffer("tiled", p.dtype, g.slots, g.out_stride, heads * d, false)); !s.ok()) return std::move(s).take_error();
        if (Status s = add(span_buffer("out", p.dtype, rows + 1, g.row_stride, covered, true)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::ScatterGated: {
      // SCATTER_TILES with the gate in it (ABI 1.8): the fine output in tile order, the coarse branch of every tile (F32, one row of
      // 128 channels per head and tile, contiguous), the gate of every packed row (bf16, the packed layout) and the packed output with
      // its spare row. Nothing is in place.
      const TileOrderGeometry& g = p.tiles;
      const std::int64_t covered = (g.head_first + p.heads) * d;
      if (Status s = add(buffer("perm", p.aux_dtype, {g.slots}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("tiled", p.dtype, g.slots, g.out_stride, heads * d, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("coarse", DType::F32, {p.heads, g.slots / kAttnTile, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("gate", p.dtype, rows, g.row_stride, covered, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("out", p.dtype, rows + 1, g.row_stride, covered, true)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::TripPool: {
      const TileOrderGeometry& g = p.tiles;
      if (Status s = add(span_buffer("tiles", p.dtype, g.slots, g.out_stride, heads * d, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("valid", p.aux_dtype, {g.slots / kAttnTile}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {p.heads, g.video_tiles, 3 * d}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DequantInt8: {
      // the quantized rows come in as bytes (I8), the result goes out in `dtype`, and nothing is in place: the result is not the
      // operand's size
      if (Status s = add(buffer("q", DType::I8, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scale", p.aux_dtype, {rows}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DequantQ6K: {
      // the Q6_K blocks come in as bytes (210 per 256 columns of a row), the result goes out in `dtype`, and nothing is in
      // place: the result is not the operand's size
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * 210}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Q4KGemv: {
      // the packed 144-byte blocks, the input vector and the result
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * 144}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", p.dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Q4KGemvSplit:
    case OpKind::Q6KGemvSplit: {
      // the same three operands as the matvec kinds, with the block width of the quant (ABI 1.26)
      const std::int64_t bb = p.kind == OpKind::Q4KGemvSplit ? 144 : 210;
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * bb}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", p.dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Q6KGemv: {
      // the packed 210-byte blocks, the input vector and the result (ABI 1.25)
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * 210}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", p.dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Q4KGemm: {
      // the packed 144-byte blocks, the batch of input vectors (heads of them) and the batch of results (ABI 1.26)
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * 144}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", DType::F32, {heads, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {heads, rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::Q6KGemm: {
      // the packed 210-byte blocks, the batch of input vectors and the batch of results (ABI 1.26)
      if (Status s = add(buffer("blocks", DType::U8, {rows, (cols / 256) * 210}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", DType::F32, {heads, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {heads, rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::SiluMul: {
      // the gate branch, the up branch and the result, which may land on the gate branch (ABI 1.26)
      if (Status s = add(buffer("a", DType::F32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("b", DType::F32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::QwenGdnConv: {
      // the qkv projection (rewritten in place), the depthwise conv weights and the three-position history (ABI 1.26)
      if (Status s = add(buffer("qkv", DType::F32, {rows, cols}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("conv_w", DType::F32, {cols * 4}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("conv_state", DType::F32, {cols * 3}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::QwenGdnHeads: {
      // the conv'd qkv, the gate projection, the alpha and beta rows, the SSM params, the gated-norm weight,
      // the recurrent state arena (read once, written once) and the tiled output (ABI 1.26)
      if (Status s = add(buffer("qkv", DType::F32, {rows, heads * d * 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("z", DType::F32, {rows, heads * d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("a", DType::F32, {rows, heads}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("b", DType::F32, {rows, heads}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("ssm_params", DType::F32, {heads * 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("ssn_w", DType::F32, {d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("rec", DType::F32, {heads * d * d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {rows, heads * d}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::F32Gemm: {
      // the dense weight, the batch of input vectors and the batch of results (ABI 1.26)
      if (Status s = add(buffer("w", DType::F32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x", DType::F32, {heads, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", DType::F32, {heads, rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::QwenAttnPrep: {
      // the [q|gate] projection and the k rows (both rewritten in place), the v rows, the combined QK-norm
      // weight, and the two KV arenas the appended rows land in (ABI 1.26)
      if (Status s = add(buffer("qg", DType::F32, {rows, heads * d * 2}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("k", DType::F32, {rows, (heads / 4) * d}, true, 1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("v", DType::F32, {rows, (heads / 4) * d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("qk_w", DType::F32, {d * 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("kcache", DType::F32, {cols, heads / 4, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("vcache", DType::F32, {cols, heads / 4, d}, true, -1)); !s.ok()) return std::move(s).take_error();
      // ABI 1.29: with ZETHUS_QWEN_ATTN_MROPE the buffer also carries each row's (t, h, w) rope position
      if (Status s = add(buffer("pos", DType::F32, {p.has(ZETHUS_QWEN_ATTN_MROPE) ? 2 + 3 * rows : 1}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::QwenAttnCore: {
      // the normed and roped [q|gate] projection, the KV arenas through the first position, and the gated
      // attention output (ABI 1.26)
      if (Status s = add(buffer("qg", DType::F32, {rows, heads * d * 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("kcache", DType::F32, {cols, heads / 4, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("vcache", DType::F32, {cols, heads / 4, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("attn_out", DType::F32, {rows, heads * d}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("pos", DType::F32, {1}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DequantNvfp4: {
      // the packed codes (two to a byte) and the block scales in their swizzled tiles come in as bytes, the result goes out in `dtype`, and nothing
      // is in place: the result is not the operand's size
      const std::int64_t scale_bytes = ((rows + 127) / 128) * ((cols + 63) / 64) * 512;
      if (Status s = add(buffer("packed", DType::U8, {rows, cols / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scales", DType::U8, {scale_bytes}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DequantW4a8: {
      // the packed indices (two to a byte), the group scales (one byte per 16 values of a row) and the sixteen codebook entries come in, the int8 rows
      // go out, and nothing is in place: the result is not the operand's size
      if (Status s = add(buffer("packed", DType::U8, {rows, cols / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scales", DType::U8, {rows, cols / 16}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("codebook", p.aux_dtype, {16}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::QuantNvfp4: {
      // the activation in; the packed codes, the block scales in their tiles and the one float32 alpha out. Nothing is in place (the result is
      // smaller than the operand, and alpha is scratch while the operation runs).
      const std::int64_t scale_bytes = ((rows + 127) / 128) * ((cols + 63) / 64) * 512;
      if (Status s = add(buffer("in", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("packed", DType::U8, {rows, cols / 2}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scales", DType::U8, {scale_bytes}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("alpha", DType::F32, {1}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::GemmNvfp4: {
      // rows = M, cols = K, heads = N: the activation's codes and scales, the layer's, alpha, and the [M, N] result
      const std::int64_t x_scale_bytes = ((rows + 127) / 128) * ((cols + 63) / 64) * 512;
      const std::int64_t w_scale_bytes = ((heads + 127) / 128) * ((cols + 63) / 64) * 512;
      if (Status s = add(buffer("x", DType::U8, {rows, cols / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("x_scales", DType::U8, {x_scale_bytes}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("w", DType::U8, {heads, cols / 2}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("w_scales", DType::U8, {w_scale_bytes}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("alpha", DType::F32, {1}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, heads}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::RotateQuantInt8: {
      // the activation in, the int8 rows and one float32 scale per row out; nothing is in place (the result is not the operand's type)
      if (Status s = add(buffer("x", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("q", DType::I8, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scale", p.aux_dtype, {rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::DequantAcc: {
      // the int32 accumulators and the two scale vectors in, the result in `dtype` out; nothing is in place (the accumulators are 4 bytes)
      if (Status s = add(buffer("acc", DType::I32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("row_scale", p.aux_dtype, {rows}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("col_scale", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::SwigluAcc: {
      // the two int32 products, the activation's row scales and the two halves' column scales in, the result in `dtype` out; nothing is in
      // place (the accumulators are 4 bytes, the result at most as wide, and two of them are read)
      if (Status s = add(buffer("gate_acc", DType::I32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("value_acc", DType::I32, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("row_scale", p.aux_dtype, {rows}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("gate_scale", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("value_scale", p.aux_dtype, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("out", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::HeadRope: {
      // x and y are the tokens' heads [tokens, heads * head_dim] (y may be x), the norm's weight [head_dim] when asked for, then the angles
      // of every token [tokens, pairs] in the type of x: one cos and one sin for all the heads of a token. cols is the number of pairs.
      if (Status s = add(buffer("x", p.dtype, {rows, heads, d}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("y", p.dtype, {rows, heads, d}, true, 0)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_HEAD_ROPE_NORM)) {
        if (Status s = add(buffer("weight", p.aux_dtype, {d}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      if (Status s = add(buffer("cos", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("sin", p.dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::TileScores: {
      // The pooled features of the queries and of the keys (F32, as TRIP_POOL writes them), the two projections as the bf16
      // operands DEQUANT_INT8 writes, and the scores. Nothing is in place: the scores are N x N where the features are N x 384.
      const std::int64_t n = p.tiles.video_tiles;
      if (Status s = add(buffer("features_q", p.dtype, {heads, n, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("features_k", p.dtype, {heads, n, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("wq", DType::BF16, {heads, d, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("wk", DType::BF16, {heads, d, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("scores", p.dtype, {heads, n, n}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::VsaSelect: {
      // The tile scores [heads, N, N] (F32) and the region table [ZETHUS_VSA_SELECT_MAX_REGIONS, 3] (I32) in, the selection table
      // [heads, N, N] (I32) out. The selection table is written only where the selection goes (its video rows after the prefix tiles); the
      // buffer is the whole table, and nothing is in place (the scores are read while the selection is written).
      const std::int64_t n = p.cols;
      if (Status s = add(buffer("scores", p.dtype, {heads, n, n}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("regions", p.aux_dtype, {static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_REGIONS), 3}, false, -1)); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = add(buffer("index", p.aux_dtype, {heads, n, n}, true, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
    case OpKind::ConvertRows: {
      // The source (aux_dtype) in, the result (dtype) out, and with AFFINE the two column vectors (always F32: they are the modulation of the
      // head's AdaLN, which the engine computes in float32). Nothing is in place: where the two types are the same the operation is a copy,
      // and a copy over itself is not a conversion.
      if (Status s = add(buffer("src", p.aux_dtype, {rows, cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("dst", p.dtype, {rows, cols}, true, -1)); !s.ok()) return std::move(s).take_error();
      if (p.has(ZETHUS_CONVERT_AFFINE)) {
        if (Status s = add(buffer("factor", DType::F32, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
        if (Status s = add(buffer("shift", DType::F32, {cols}, false, -1)); !s.ok()) return std::move(s).take_error();
      }
      break;
    }
    case OpKind::VedaSparseAttn: {
      const AttentionGeometry& a = p.attention;
      const std::int64_t row_elements = p.heads * d;
      const std::int64_t tiles = rows / kAttnTile;
      if (Status s = add(span_buffer("q", p.dtype, rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("k", p.dtype, rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("v", p.dtype, rows, a.row_stride, row_elements, false)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(span_buffer("out", p.dtype, rows, a.row_stride, row_elements, true)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("vt_scratch", p.dtype, {p.heads, d, rows}, true, -1)); !s.ok()) return std::move(s).take_error();
      const std::int64_t row_entries = std::min(a.index_query_stride, tiles);
      const auto head_part = checked::mul(static_cast<std::uint64_t>(p.heads - 1), static_cast<std::uint64_t>(a.index_head_stride));
      const auto row_part = checked::mul(static_cast<std::uint64_t>(tiles - 1), static_cast<std::uint64_t>(a.index_query_stride));
      std::optional<std::uint64_t> index_elements;
      if (head_part && row_part) {
        const auto tail = checked::add(*row_part, static_cast<std::uint64_t>(row_entries));
        if (tail) index_elements = checked::add(*head_part, *tail);
      }
      const auto index_count = index_elements ? checked::to_i64(*index_elements) : std::nullopt;
      if (!index_count) return invalid("op: the extent of the VEDA_SPARSE_ATTN index table overflows 64 bits");
      if (Status s = add(buffer("index", DType::I32, {*index_count}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("count", DType::I32, {p.heads, tiles}, false, -1)); !s.ok()) return std::move(s).take_error();
      if (Status s = add(buffer("valid", DType::I32, {tiles}, false, -1)); !s.ok()) return std::move(s).take_error();
      break;
    }
  }
  return out;
}

std::string describe_op(const OpProblem& p) {
  std::string flags;
  auto note = [&](bool on, const char* text) {
    if (!on) return;
    if (!flags.empty()) flags += '|';
    flags += text;
  };
  switch (p.kind) {
    case OpKind::RowNorm:
      note(p.has(ZETHUS_ROWNORM_RMS), "RMS");
      note(p.has(ZETHUS_ROWNORM_L2_CLAMP), "L2_CLAMP");
      note(p.has(ZETHUS_ROWNORM_WEIGHT), "WEIGHT");
      note(p.has(ZETHUS_ROWNORM_SCALE), "SCALE");
      note(p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE), "SCALE_PLUS_ONE");
      note(p.has(ZETHUS_ROWNORM_SHIFT), "SHIFT");
      note(p.has(ZETHUS_ROWNORM_SILU), "SILU");
      break;
    case OpKind::HeadsSplit: note(p.has(ZETHUS_HEADS_SPLIT_ROPE), "ROPE_SPLIT"); break;
    case OpKind::HeadsMerge: note(p.has(ZETHUS_HEADS_MERGE_GATE), "GATE"); break;
    case OpKind::SoftmaxRows: note(p.has(ZETHUS_SOFTMAX_OUTPUT_AUX), "OUTPUT_AUX"); break;
    case OpKind::Conv:
      note(p.has(ZETHUS_CONV_BIAS), "BIAS");
      note(p.has(ZETHUS_CONV_REPLICATE_AXIS0), "REPLICATE_AXIS0");
      note(p.has(ZETHUS_CONV_REPLICATE_AXIS1), "REPLICATE_AXIS1");
      note(p.has(ZETHUS_CONV_REPLICATE_AXIS2), "REPLICATE_AXIS2");
      note(p.has(ZETHUS_CONV_REFLECT_AXIS0), "REFLECT_AXIS0");
      note(p.has(ZETHUS_CONV_REFLECT_AXIS1), "REFLECT_AXIS1");
      note(p.has(ZETHUS_CONV_REFLECT_AXIS2), "REFLECT_AXIS2");
      break;
    case OpKind::ConvTranspose:
      note(p.has(ZETHUS_CONV_TRANSPOSE_BIAS), "BIAS");
      note(p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0), "REPLICATE_AXIS0");
      note(p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1), "REPLICATE_AXIS1");
      note(p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2), "REPLICATE_AXIS2");
      break;
    case OpKind::DepthToSpace:
      note(p.has(ZETHUS_DEPTH_TO_SPACE_DROP_FIRST), "DROP_FIRST");
      note(p.has(ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST), "WIDTH_FIRST");
      break;
    case OpKind::HeadRope: note(p.has(ZETHUS_HEAD_ROPE_NORM), "NORM"); break;
    case OpKind::ConvertRows: note(p.has(ZETHUS_CONVERT_AFFINE), "AFFINE"); break;
    default: break;
  }
  std::string text = strf("%s %s", op_kind_name(p.kind), dtype_name(p.dtype));
  if (op_uses_aux(p.kind, p.flags)) text += strf(" (aux %s)", dtype_name(p.aux_dtype));
  if (op_uses_geometry(p.kind)) {
    const OpGeometry& g = p.geometry;
    text += strf(" x=[%lld,%lld,%lld,%lld] y=[%lld,%lld,%lld,%lld]", static_cast<long long>(g.extent[0]), static_cast<long long>(g.extent[1]),
                 static_cast<long long>(g.extent[2]), static_cast<long long>(g.channels_in), static_cast<long long>(g.out_extent[0]),
                 static_cast<long long>(g.out_extent[1]), static_cast<long long>(g.out_extent[2]), static_cast<long long>(g.channels_out));
    if (p.kind == OpKind::Conv || p.kind == OpKind::ConvTranspose) {
      text += strf(" kernel=%lldx%lldx%lld stride=%lldx%lldx%lld dilation=%lldx%lldx%lld groups=%lld", static_cast<long long>(g.kernel[0]),
                   static_cast<long long>(g.kernel[1]), static_cast<long long>(g.kernel[2]), static_cast<long long>(g.stride[0]),
                   static_cast<long long>(g.stride[1]), static_cast<long long>(g.stride[2]), static_cast<long long>(g.dilation[0]),
                   static_cast<long long>(g.dilation[1]), static_cast<long long>(g.dilation[2]), static_cast<long long>(g.groups));
      text += strf(" pad=%lld+%lld,%lld+%lld,%lld+%lld", static_cast<long long>(g.pad_before[0]), static_cast<long long>(g.pad_after[0]),
                   static_cast<long long>(g.pad_before[1]), static_cast<long long>(g.pad_after[1]), static_cast<long long>(g.pad_before[2]),
                   static_cast<long long>(g.pad_after[2]));
    } else {
      text += strf(" block=%lldx%lldx%lld", static_cast<long long>(g.stride[0]), static_cast<long long>(g.stride[1]),
                   static_cast<long long>(g.stride[2]));
    }
    if (!flags.empty()) text += " flags=" + flags;
    return text;
  }
  if (op_is_veda_tiles(p.kind)) {
    const TileOrderGeometry& g = p.tiles;
    text += strf(" rows=%lld heads=%lld head_dim=%lld tiles=%lld (out stride %lld)", static_cast<long long>(p.rows),
                 static_cast<long long>(p.heads), static_cast<long long>(p.head_dim), static_cast<long long>(g.slots),
                 static_cast<long long>(g.out_stride));
    if (g.head_first != 0) text += strf(" head_first=%lld", static_cast<long long>(g.head_first));
    if (g.row_stride != p.heads * p.head_dim) text += strf(" row stride %lld", static_cast<long long>(g.row_stride));
    if (p.kind == OpKind::TripPool) text += strf(" video_tiles=%lld", static_cast<long long>(g.video_tiles));
    return text;
  }
  if (p.kind == OpKind::TileScores) {
    text += strf(" heads=%lld head_dim=%lld tiles=%lld features=%lld rotation=%g", static_cast<long long>(p.heads),
                 static_cast<long long>(p.head_dim), static_cast<long long>(p.tiles.video_tiles), static_cast<long long>(p.cols),
                 static_cast<double>(p.scalar));
    return text;
  }
  if (p.kind == OpKind::VsaSelect) {
    text += strf(" heads=%lld tiles=%lld video_tiles=%lld", static_cast<long long>(p.heads), static_cast<long long>(p.cols),
                 static_cast<long long>(p.tiles.video_tiles));
    return text;
  }
  if (op_is_attention(p.kind)) {
    const AttentionGeometry& a = p.attention;
    if (p.kind == OpKind::FlashAttn) {
      text += strf(" batch=%lld sq=%lld sk=%lld heads=%lld head_dim=%lld", static_cast<long long>(a.batch), static_cast<long long>(p.rows),
                   static_cast<long long>(a.key_rows), static_cast<long long>(p.heads), static_cast<long long>(p.head_dim));
    } else {
      text += strf(" rows=%lld tiles=%lld heads=%lld head_dim=%lld", static_cast<long long>(p.rows),
                   static_cast<long long>(p.rows / kAttnTile), static_cast<long long>(p.heads), static_cast<long long>(p.head_dim));
    }
    text += strf(" stride=%lld scale=%g group=%lld", static_cast<long long>(a.row_stride), static_cast<double>(p.scalar),
                 static_cast<long long>(a.head_group));
    return text;
  }
  if (uses_heads(p.kind)) {
    text += strf(" tokens=%lld heads=%lld head_dim=%lld", static_cast<long long>(p.rows), static_cast<long long>(p.heads),
                 static_cast<long long>(p.head_dim));
    if (p.kind == OpKind::HeadRope) text += strf(" pairs=%lld", static_cast<long long>(p.cols));
  } else {
    text += strf(" rows=%lld cols=%lld", static_cast<long long>(p.rows), static_cast<long long>(p.cols));
    if (p.kind == OpKind::RotateQuantInt8) text += strf(" group=%g", static_cast<double>(p.scalar));
    if (p.kind == OpKind::DequantNvfp4) text += strf(" tensor_scale=%g", static_cast<double>(p.scalar));
    if (p.kind == OpKind::QuantNvfp4) text += strf(" tensor_scale=%g", static_cast<double>(p.scalar));
    if (p.kind == OpKind::GemmNvfp4) text += strf(" n=%lld", static_cast<long long>(p.heads));
  }
  if (!flags.empty()) text += " flags=" + flags;
  return text;
}

std::uint64_t op_max_elements(const std::vector<OpBuffer>& buffers) noexcept {
  std::uint64_t most = 0;
  for (const OpBuffer& b : buffers) most = std::max(most, b.elements);
  return most;
}

}  // namespace zethus::backend
