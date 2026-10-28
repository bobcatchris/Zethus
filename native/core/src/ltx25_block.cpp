#include "zethus/core/ltx25_block.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <utility>

#include "ltx25_device.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::code;
using detail::decode;
using detail::encode;
using detail::kAux;
using detail::kAuxBytes;
using host::BufferRef;

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

LayerShape expected_shape(LinearSlot slot, const BlockDims& d) {
  switch (slot) {
    case LinearSlot::Attn1Q:
    case LinearSlot::Attn1K:
    case LinearSlot::Attn1V:
    case LinearSlot::Attn2Q: return {d.inner(), d.dim};
    case LinearSlot::Attn2K:
    case LinearSlot::Attn2V: return {d.inner(), d.context_dim};
    case LinearSlot::Attn1Out:
    case LinearSlot::Attn2Out: return {d.dim, d.inner()};
    case LinearSlot::Attn1Gate:
    case LinearSlot::Attn2Gate: return {d.heads, d.dim};
    case LinearSlot::FfIn: return {d.ff_dim, d.dim};
    case LinearSlot::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

constexpr std::size_t index_of(LinearSlot s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(VectorSlot s) noexcept { return static_cast<std::size_t>(s); }

struct LinearDevice {
  host::Buffer weight;
  std::optional<host::Buffer> bias;  // float32
  std::uint32_t out{0};
  std::uint32_t in{0};
  std::uint32_t group{0};
};

Error stage_error(const char* stage, Error e) {
  e.message = strf("LTX 2.5 block, %s: %s", stage, e.message.c_str());
  return e;
}

#define ZB_TRY(stage, expr)                                                            \
  do {                                                                                 \
    ::zethus::Status zb_status = (expr);                                               \
    if (!zb_status.ok()) return stage_error((stage), std::move(zb_status).take_error()); \
  } while (false)

// Where the modulation vectors sit inside the AdaLN output (and the table): the order the engine unpacks them in.
constexpr std::uint32_t kShiftMsa = 0, kScaleMsa = 1, kGateMsa = 2;
constexpr std::uint32_t kShiftMlp = 3, kScaleMlp = 4, kGateMlp = 5;
constexpr std::uint32_t kShiftQ = 6, kScaleQ = 7, kGateQ = 8;
constexpr std::uint32_t kPromptShift = 0, kPromptScale = 1;
constexpr std::uint64_t kAdaRows = 9;  // vectors of the AdaLN output (and of the table) for one run of tokens

}  // namespace

// ================================================================================================== Impl

struct Ltx25Block::Impl {
  host::Context* ctx{nullptr};
  BlockDims dims;
  DType act{DType::F32};
  BlockOptions options;

  std::vector<LinearDevice> linears;                // by LinearSlot
  std::vector<host::Buffer> norm_weights;           // Attn1QNorm, Attn1KNorm, Attn2QNorm, Attn2KNorm, float32
  std::vector<float> scale_shift_table;             // [9, dim]
  std::vector<float> prompt_scale_shift_table;      // [2, dim]
  std::map<std::uint32_t, host::Buffer> hadamard;   // by group size, in the activation type

  struct Scratch {
    std::uint32_t tokens{0};
    std::uint32_t context_tokens{0};
    std::uint32_t runs{0};
    std::optional<host::Buffer> x, ctx_in, ctx_mod, ada, pada, cos, sin, n, rot, qlin, klin, vlin, qh, kh, vh, gate, scores, ctxh, core,
        attn, h, f;
  } scratch;

  // The consecutive tokens that share one timestep, in order, as the current call has them (see BlockInputs::run_rows).
  struct Run {
    std::uint64_t first{0};
    std::uint64_t rows{0};
  };
  std::vector<Run> runs;

  // The ConvRot rotation of the last source, kept in scratch.rot, so that projections of one input rotate it once.
  struct RotationCache {
    const host::Buffer* source{nullptr};
    std::uint64_t rows{0};
    std::uint64_t cols{0};
    std::uint32_t group{0};
    bool valid{false};
  } rotation;

  // ---------------------------------------------------------------------------------------- plumbing
  std::uint64_t act_bytes() const noexcept { return dtype_size(act); }

  Status upload_into(const host::Buffer& dst, DType type, std::span<const float> values) {
    const std::vector<std::byte> bytes = encode(type, values);
    return ctx->upload(dst, 0, bytes);
  }

  Result<host::Buffer> upload_new(DType type, std::span<const float> values) {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(values.size() * dtype_size(type), 16));
    if (!buffer) return std::move(buffer).take_error();
    if (Status s = upload_into(buffer.value(), type, values); !s.ok()) return std::move(s).take_error();
    return buffer;
  }

  std::uint64_t score_rows(std::uint64_t tokens, std::uint64_t key_tokens) const noexcept {
    const std::uint64_t per_row = static_cast<std::uint64_t>(dims.heads) * key_tokens;
    const std::uint64_t fit = std::max<std::uint64_t>(options.score_budget_elements / std::max<std::uint64_t>(per_row, 1), 1);
    return std::min(fit, tokens);
  }

  Status ensure_scratch(std::uint32_t tokens, std::uint32_t context_tokens, std::uint32_t run_count);

  // ----------------------------------------------------------------------------------- GEMM and ops
  using GemmShape = detail::GemmShape;

  Status gemm(const GemmShape& g, const BufferRef& a, const BufferRef& b, const BufferRef& c) {
    return detail::run_gemm(*ctx, options.gemm_implementation, g, a, b, c);
  }

  Status run_op(const zethus_op_desc& d, std::initializer_list<BufferRef> refs) {
    return ctx->op(d, std::span<const BufferRef>(refs.begin(), refs.size()));
  }

  zethus_op_desc op_desc(zethus_op_kind kind, DType type, std::uint64_t rows, std::uint64_t cols) const {
    return detail::op_desc(kind, type, rows, cols);
  }

  // dst = rms_norm?(src) * (1 + scale) + shift over `rows` rows from row `row0`, scale and shift being rows `scale_row` and
  // `shift_row` (each `cols` wide) of the float32 table `vec`.
  Status modulate(const host::Buffer& src, const host::Buffer& dst, std::uint64_t row0, std::uint64_t rows, std::uint64_t cols, bool rms,
                  const host::Buffer& vec, std::uint64_t scale_row, std::uint64_t shift_row) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT;
    if (rms) d.flags |= ZETHUS_ROWNORM_RMS;
    d.aux_dtype = code(kAux);
    d.eps = rms ? static_cast<double>(dims.norm_eps) : 0.0;
    const std::uint64_t at = row0 * cols * act_bytes();
    return run_op(d, {{&src, at}, {&dst, at}, {&vec, scale_row * cols * kAuxBytes}, {&vec, shift_row * cols * kAuxBytes}});
  }

  // The stream's modulated norm, run by run: each run of tokens takes its own scale and shift from the AdaLN vectors.
  Status modulate_runs(const host::Buffer& src, const host::Buffer& dst, std::uint32_t scale_slot, std::uint32_t shift_slot) {
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const std::uint64_t first_vector = static_cast<std::uint64_t>(r) * kAdaRows;
      if (Status s = modulate(src, dst, runs[r].first, runs[r].rows, dims.dim, true, *scratch.ada, first_vector + scale_slot,
                              first_vector + shift_slot);
          !s.ok()) {
        return s;
      }
    }
    return {};
  }

  // In place: x = rms_norm(x) * weight over rows of `cols`.
  Status rms_weighted(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols, const host::Buffer& weight) {
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
    d.aux_dtype = code(kAux);
    d.eps = static_cast<double>(dims.norm_eps);
    return run_op(d, {{&x, 0}, {&x, 0}, {&weight, 0}});
  }

  Status bias_add(const host::Buffer& x, DType type, std::uint64_t rows, std::uint64_t cols, const host::Buffer& bias) {
    zethus_op_desc d = op_desc(ZETHUS_OP_BIAS_ADD, type, rows, cols);
    d.aux_dtype = code(kAux);
    return run_op(d, {{&x, 0}, {&x, 0}, {&bias, 0}});
  }

  Status gelu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols) {
    rotation.valid = false;
    const zethus_op_desc d = op_desc(ZETHUS_OP_GELU_TANH, act, rows, cols);
    return run_op(d, {{&x, 0}, {&x, 0}});
  }

  Status heads_split(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, bool rope) {
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_SPLIT, act, tokens, 0);
    d.heads = dims.heads;
    d.head_dim = dims.head_dim;
    if (rope) {
      d.flags = ZETHUS_HEADS_SPLIT_ROPE;
      d.aux_dtype = code(kAux);
      return run_op(d, {{&x, 0}, {&y, 0}, {&*scratch.cos, 0}, {&*scratch.sin, 0}});
    }
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // y[t, h*d + i] = x[h, t, i] * 2 * sigmoid(gate[t, h])
  Status heads_merge_gated(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, const host::Buffer& gate) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
    d.heads = dims.heads;
    d.head_dim = dims.head_dim;
    d.flags = ZETHUS_HEADS_MERGE_GATE;
    d.aux_dtype = code(kAux);
    d.scalar = 2.0;
    return run_op(d, {{&x, 0}, {&y, 0}, {&gate, 0}});
  }

  // x = x + a * gate over `rows` rows from row `row0`, the gate being row `gate_row` (`dim` wide) of the float32 table `vec`.
  Status gated_residual(const host::Buffer& x, const host::Buffer& a, std::uint64_t row0, std::uint64_t rows, const host::Buffer& vec,
                        std::uint64_t gate_row) {
    zethus_op_desc d = op_desc(ZETHUS_OP_GATED_RESIDUAL, act, rows, dims.dim);
    d.aux_dtype = code(kAux);
    const std::uint64_t at = row0 * dims.dim * act_bytes();
    return run_op(d, {{&x, at}, {&a, at}, {&vec, gate_row * dims.dim * kAuxBytes}, {&x, at}});
  }

  // The same, run by run, each run with its own gate.
  Status gated_residual_runs(const host::Buffer& x, const host::Buffer& a, std::uint32_t gate_slot) {
    for (std::size_t r = 0; r < runs.size(); ++r) {
      if (Status s = gated_residual(x, a, runs[r].first, runs[r].rows, *scratch.ada, static_cast<std::uint64_t>(r) * kAdaRows + gate_slot); !s.ok()) {
        return s;
      }
    }
    return {};
  }

  // ------------------------------------------------------------------------------------ linear layers
  // The input a layer's product reads: the source itself, or its ConvRot rotation (computed once per source).
  Result<BufferRef> input_for(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows) {
    if (layer.group == 0) return BufferRef{&src, 0};
    const std::uint64_t cols = layer.in;
    if (!(rotation.valid && rotation.source == &src && rotation.rows == rows && rotation.cols == cols && rotation.group == layer.group)) {
      const auto found = hadamard.find(layer.group);
      if (found == hadamard.end()) return make_error(Errc::Internal, strf("no rotation matrix for ConvRot group %u", layer.group));
      GemmShape g;
      g.m = static_cast<std::int64_t>(rows * cols / layer.group);
      g.n = layer.group;
      g.k = layer.group;
      g.a = g.b = g.c = act;
      g.lda = g.ldb = g.ldc = layer.group;
      if (Status s = gemm(g, {&src, 0}, {&found->second, 0}, {&*scratch.rot, 0}); !s.ok()) return std::move(s).take_error();
      rotation = {&src, rows, cols, layer.group, true};
    }
    return BufferRef{&*scratch.rot, 0};
  }

  // dst[rows, out] = input(src)[rows, in] . weight^T + bias, dst holding `dst_type`.
  Status linear(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type) {
    Result<BufferRef> input = input_for(layer, src, rows);
    if (!input) return std::move(input).take_error();
    GemmShape g;
    g.m = static_cast<std::int64_t>(rows);
    g.n = layer.out;
    g.k = layer.in;
    g.trans_b = true;
    g.a = g.b = act;
    g.c = dst_type;
    g.lda = g.ldb = layer.in;
    g.ldc = layer.out;
    if (Status s = gemm(g, input.value(), {&layer.weight, 0}, {&dst, 0}); !s.ok()) return s;
    if (layer.bias) return bias_add(dst, dst_type, rows, layer.out, *layer.bias);
    return {};
  }

  // ---------------------------------------------------------------------------------------- capture
  Status take(BlockResult& result, const std::string& name, const host::Buffer& buffer, std::uint64_t elements, DType type) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    std::vector<std::byte> bytes(static_cast<std::size_t>(elements * dtype_size(type)));
    if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return s;
    result.stages.push_back({name, decode(type, bytes)});
    return {};
  }

  // A head-major [heads, tokens, head_dim] buffer reported token-major, [tokens, heads * head_dim].
  Status take_heads_as_tokens(BlockResult& result, const std::string& name, const host::Buffer& buffer, std::uint64_t tokens) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    const std::uint64_t heads = dims.heads, d = dims.head_dim;
    std::vector<std::byte> bytes(static_cast<std::size_t>(heads * tokens * d * dtype_size(act)));
    if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return s;
    const std::vector<float> head_major = decode(act, bytes);
    std::vector<float> token_major(head_major.size());
    for (std::uint64_t h = 0; h < heads; ++h) {
      for (std::uint64_t t = 0; t < tokens; ++t) {
        std::memcpy(token_major.data() + (t * heads + h) * d, head_major.data() + (h * tokens + t) * d, d * sizeof(float));
      }
    }
    result.stages.push_back({name, std::move(token_major)});
    return {};
  }

  // ------------------------------------------------------------------------------------- attention
  struct AttentionPlan {
    LinearSlot q, k, v, out, gate;
    VectorSlot q_norm, k_norm;
    bool rope;
    const char* tag;                 // "1" or "2": the suffix of the stage names
    const host::Buffer* q_input;     // [T, dim]
    const host::Buffer* kv_input;    // [key tokens, kv width]
    std::uint64_t key_tokens;
    std::uint32_t gate_index;        // the residual gate's row in the AdaLN vector
  };

  Status attention(const AttentionPlan& p, const BlockInputs& in, bool capture, BlockResult& result);
  Status execute(const BlockInputs& in, bool capture, BlockResult& result);
  Result<BlockResult> run(const BlockInputs& in, bool capture);
};

Status Ltx25Block::Impl::ensure_scratch(std::uint32_t tokens, std::uint32_t context_tokens, std::uint32_t run_count) {
  if (scratch.x && scratch.tokens == tokens && scratch.context_tokens == context_tokens && scratch.runs == run_count) return {};
  rotation.valid = false;
  Scratch fresh;
  fresh.tokens = tokens;
  fresh.context_tokens = context_tokens;
  fresh.runs = run_count;

  const std::uint64_t a = act_bytes();
  const std::uint64_t T = tokens, S = context_tokens;
  const std::uint64_t D = dims.dim, C = dims.context_dim, inner = dims.inner(), H = dims.heads, d = dims.head_dim, FF = dims.ff_dim;
  const std::uint64_t key_max = std::max(T, S);
  const std::uint64_t rot_elements = std::max({T * D, S * C, T * inner, T * FF});

  auto make = [&](std::optional<host::Buffer>& slot, std::uint64_t bytes) -> Status {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(bytes, 16));
    if (!buffer) return std::move(buffer).take_error();
    slot.emplace(std::move(buffer).value());
    return {};
  };
  struct Item {
    std::optional<host::Buffer>* slot;
    std::uint64_t bytes;
  };
  const Item items[] = {
      {&fresh.x, T * D * a},
      {&fresh.ctx_in, S * C * a},
      {&fresh.ctx_mod, S * C * a},
      {&fresh.ada, static_cast<std::uint64_t>(run_count) * kAdaRows * D * kAuxBytes},
      {&fresh.pada, 2 * C * kAuxBytes},
      {&fresh.cos, H * T * (d / 2) * kAuxBytes},
      {&fresh.sin, H * T * (d / 2) * kAuxBytes},
      {&fresh.n, T * D * a},
      {&fresh.rot, rot_elements * a},
      {&fresh.qlin, T * inner * a},
      {&fresh.klin, key_max * inner * a},
      {&fresh.vlin, key_max * inner * a},
      {&fresh.qh, H * T * d * a},
      {&fresh.kh, H * key_max * d * a},
      {&fresh.vh, H * key_max * d * a},
      {&fresh.gate, T * H * kAuxBytes},
      {&fresh.scores, H * score_rows(T, key_max) * key_max * a},
      {&fresh.ctxh, H * T * d * a},
      {&fresh.core, T * inner * a},
      {&fresh.attn, T * D * a},
      {&fresh.h, T * FF * a},
      {&fresh.f, T * D * a},
  };
  for (const Item& item : items) {
    if (Status s = make(*item.slot, item.bytes); !s.ok()) return s;
  }
  scratch = std::move(fresh);
  return {};
}

Status Ltx25Block::Impl::attention(const AttentionPlan& p, const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens, Tk = p.key_tokens;
  const std::uint64_t inner = dims.inner(), H = dims.heads, d = dims.head_dim;
  const std::uint64_t a = act_bytes();
  const auto named = [&](const char* base) { return std::string(base) + p.tag; };

  const LinearDevice& lq = linears[index_of(p.q)];
  const LinearDevice& lk = linears[index_of(p.k)];
  const LinearDevice& lv = linears[index_of(p.v)];
  const LinearDevice& lo = linears[index_of(p.out)];
  const LinearDevice& lg = linears[index_of(p.gate)];

  // projections
  ZB_TRY("query projection", linear(lq, *p.q_input, T, *s.qlin, act));
  if (capture) ZB_TRY("capture query projection", take(result, named("q_proj"), *s.qlin, T * inner, act));
  ZB_TRY("key projection", linear(lk, *p.kv_input, Tk, *s.klin, act));
  if (capture) ZB_TRY("capture key projection", take(result, named("k_proj"), *s.klin, Tk * inner, act));
  ZB_TRY("value projection", linear(lv, *p.kv_input, Tk, *s.vlin, act));
  if (capture) ZB_TRY("capture value projection", take(result, named("v_proj"), *s.vlin, Tk * inner, act));
  ZB_TRY("gate projection", linear(lg, *p.q_input, T, *s.gate, kAux));
  if (capture) ZB_TRY("capture gate logits", take(result, named("gate_logits"), *s.gate, T * H, kAux));

  // q and k: RMS over every head with a learned weight, then RoPE (self-attention only)
  ZB_TRY("query norm", rms_weighted(*s.qlin, T, inner, norm_weights[index_of(p.q_norm)]));
  if (capture) ZB_TRY("capture query norm", take(result, named("qn"), *s.qlin, T * inner, act));
  ZB_TRY("key norm", rms_weighted(*s.klin, Tk, inner, norm_weights[index_of(p.k_norm)]));
  if (capture) ZB_TRY("capture key norm", take(result, named("kn"), *s.klin, Tk * inner, act));
  ZB_TRY("query heads", heads_split(*s.qlin, *s.qh, T, p.rope));
  ZB_TRY("key heads", heads_split(*s.klin, *s.kh, Tk, p.rope));
  ZB_TRY("value heads", heads_split(*s.vlin, *s.vh, Tk, false));
  if (capture && p.rope) {
    ZB_TRY("capture rotated query", take_heads_as_tokens(result, named("qr"), *s.qh, T));
    ZB_TRY("capture rotated key", take_heads_as_tokens(result, named("kr"), *s.kh, Tk));
  }

  // scores, softmax and values, a block of query rows at a time
  const std::uint64_t rows_per_piece = score_rows(T, Tk);
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  std::vector<float> probs;
  if (capture) probs.resize(static_cast<std::size_t>(H * T * Tk));
  for (std::uint64_t q0 = 0; q0 < T; q0 += rows_per_piece) {
    const std::uint64_t rows = std::min(rows_per_piece, T - q0);

    GemmShape scores;
    scores.m = static_cast<std::int64_t>(rows);
    scores.n = static_cast<std::int64_t>(Tk);
    scores.k = static_cast<std::int64_t>(d);
    scores.batch = static_cast<std::int64_t>(H);
    scores.trans_b = true;
    scores.a = scores.b = scores.c = act;
    scores.lda = scores.ldb = static_cast<std::int64_t>(d);
    scores.ldc = static_cast<std::int64_t>(Tk);
    scores.stride_a = static_cast<std::int64_t>(T * d);
    scores.stride_b = static_cast<std::int64_t>(Tk * d);
    scores.stride_c = static_cast<std::int64_t>(rows * Tk);
    scores.alpha = scale;
    ZB_TRY("attention scores", gemm(scores, {&*s.qh, q0 * d * a}, {&*s.kh, 0}, {&*s.scores, 0}));

    const zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, act, H * rows, Tk);
    ZB_TRY("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));

    if (capture) {
      ZB_TRY("capture probabilities", ctx->synchronize());
      std::vector<std::byte> bytes(static_cast<std::size_t>(H * rows * Tk * a));
      ZB_TRY("capture probabilities", ctx->download(*s.scores, 0, bytes));
      const std::vector<float> piece = decode(act, bytes);
      for (std::uint64_t h = 0; h < H; ++h) {
        std::memcpy(probs.data() + (h * T + q0) * Tk, piece.data() + h * rows * Tk, rows * Tk * sizeof(float));
      }
    }

    GemmShape values;
    values.m = static_cast<std::int64_t>(rows);
    values.n = static_cast<std::int64_t>(d);
    values.k = static_cast<std::int64_t>(Tk);
    values.batch = static_cast<std::int64_t>(H);
    values.a = values.b = values.c = act;
    values.lda = static_cast<std::int64_t>(Tk);
    values.ldb = static_cast<std::int64_t>(d);
    values.ldc = static_cast<std::int64_t>(d);
    values.stride_a = static_cast<std::int64_t>(rows * Tk);
    values.stride_b = static_cast<std::int64_t>(Tk * d);
    values.stride_c = static_cast<std::int64_t>(T * d);
    ZB_TRY("attention values", gemm(values, {&*s.scores, 0}, {&*s.vh, 0}, {&*s.ctxh, q0 * d * a}));
  }
  if (capture) result.stages.push_back({named("probs"), std::move(probs)});

  // heads side by side, each scaled by 2 * sigmoid(gate logit), then the output projection
  ZB_TRY("heads merge", heads_merge_gated(*s.ctxh, *s.core, T, *s.gate));
  if (capture) ZB_TRY("capture merged heads", take(result, named("core"), *s.core, T * inner, act));
  ZB_TRY("output projection", linear(lo, *s.core, T, *s.attn, act));
  if (capture) ZB_TRY("capture attention output", take(result, named("a"), *s.attn, T * dims.dim, act));
  return {};
}

Status Ltx25Block::Impl::execute(const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens, S = in.context_tokens;
  const std::uint64_t D = dims.dim, C = dims.context_dim, FF = dims.ff_dim;

  // ---- the inputs
  ZB_TRY("upload x", upload_into(*s.x, act, in.x));
  ZB_TRY("upload context", upload_into(*s.ctx_in, act, in.context));
  {
    // AdaLN values: the table row plus the modulation of the run (the sequence's, with one run), one float32 addition each.
    const std::size_t per_run = static_cast<std::size_t>(kAdaRows * D);
    std::vector<float> ada(runs.size() * per_run), prompt(2 * C);
    for (std::size_t r = 0; r < runs.size(); ++r) {
      for (std::size_t i = 0; i < per_run; ++i) ada[r * per_run + i] = scale_shift_table[i] + in.mod[r * per_run + i];
    }
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = prompt_scale_shift_table[i] + in.prompt_mod[i];
    ZB_TRY("upload modulation", upload_into(*s.ada, kAux, ada));
    ZB_TRY("upload prompt modulation", upload_into(*s.pada, kAux, prompt));
    ZB_TRY("upload cos table", upload_into(*s.cos, kAux, in.cos));
    ZB_TRY("upload sin table", upload_into(*s.sin, kAux, in.sin));
  }
  rotation.valid = false;

  // ---- self-attention
  ZB_TRY("self-attention norm", modulate_runs(*s.x, *s.n, kScaleMsa, kShiftMsa));
  if (capture) ZB_TRY("capture n1", take(result, "n1", *s.n, T * D, act));
  AttentionPlan self{LinearSlot::Attn1Q, LinearSlot::Attn1K, LinearSlot::Attn1V,   LinearSlot::Attn1Out, LinearSlot::Attn1Gate,
                     VectorSlot::Attn1QNorm, VectorSlot::Attn1KNorm, true, "1", &*s.n, &*s.n, T, kGateMsa};
  ZB_TRY("self-attention", attention(self, in, capture, result));
  ZB_TRY("self-attention residual", gated_residual_runs(*s.x, *s.attn, kGateMsa));
  if (capture) ZB_TRY("capture x1", take(result, "x1", *s.x, T * D, act));

  // ---- cross-attention on the text context
  ZB_TRY("context modulation", modulate(*s.ctx_in, *s.ctx_mod, 0, S, C, false, *s.pada, kPromptScale, kPromptShift));
  if (capture) ZB_TRY("capture ctx_mod", take(result, "ctx_mod", *s.ctx_mod, S * C, act));
  ZB_TRY("cross-attention norm", modulate_runs(*s.x, *s.n, kScaleQ, kShiftQ));
  if (capture) ZB_TRY("capture n2", take(result, "n2", *s.n, T * D, act));
  AttentionPlan cross{LinearSlot::Attn2Q, LinearSlot::Attn2K, LinearSlot::Attn2V,   LinearSlot::Attn2Out, LinearSlot::Attn2Gate,
                      VectorSlot::Attn2QNorm, VectorSlot::Attn2KNorm, false, "2", &*s.n, &*s.ctx_mod, S, kGateQ};
  ZB_TRY("cross-attention", attention(cross, in, capture, result));
  ZB_TRY("cross-attention residual", gated_residual_runs(*s.x, *s.attn, kGateQ));
  if (capture) ZB_TRY("capture x2", take(result, "x2", *s.x, T * D, act));

  // ---- feed-forward
  ZB_TRY("feed-forward norm", modulate_runs(*s.x, *s.n, kScaleMlp, kShiftMlp));
  if (capture) ZB_TRY("capture nf", take(result, "nf", *s.n, T * D, act));
  ZB_TRY("feed-forward input layer", linear(linears[index_of(LinearSlot::FfIn)], *s.n, T, *s.h, act));
  if (capture) ZB_TRY("capture h1", take(result, "h1", *s.h, T * FF, act));
  ZB_TRY("feed-forward activation", gelu(*s.h, T, FF));
  ZB_TRY("feed-forward output layer", linear(linears[index_of(LinearSlot::FfOut)], *s.h, T, *s.f, act));
  if (capture) ZB_TRY("capture f", take(result, "f", *s.f, T * D, act));
  ZB_TRY("feed-forward residual", gated_residual_runs(*s.x, *s.f, kGateMlp));

  // ---- the result
  ZB_TRY("synchronize", ctx->synchronize());
  std::vector<std::byte> bytes(static_cast<std::size_t>(T * D * act_bytes()));
  ZB_TRY("download x", ctx->download(*s.x, 0, bytes));
  result.x = decode(act, bytes);
  if (capture) result.stages.push_back({"out", result.x});
  return {};
}

Result<BlockResult> Ltx25Block::Impl::run(const BlockInputs& in, bool capture) {
  const auto started = std::chrono::steady_clock::now();
  const std::uint64_t T = in.tokens, S = in.context_tokens;
  const std::uint64_t D = dims.dim, C = dims.context_dim, H = dims.heads, d = dims.head_dim;
  if (T == 0 || S == 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 block: a run needs at least one token and one context token (got %llu and %llu)",
                                                  static_cast<unsigned long long>(T), static_cast<unsigned long long>(S)));
  }
  auto size_error = [](const char* name, std::size_t have, std::uint64_t want) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 block: input '%s' has %llu values, expected %llu", name,
                                                  static_cast<unsigned long long>(have), static_cast<unsigned long long>(want)));
  };
  if (in.x.size() != T * D) return size_error("x", in.x.size(), T * D);
  if (in.context.size() != S * C) return size_error("context", in.context.size(), S * C);

  // the runs of consecutive tokens that share a timestep: one of all the tokens unless the caller says otherwise
  runs.clear();
  if (in.run_rows.empty()) {
    runs.push_back({0, T});
  } else {
    if (in.run_rows.size() > kMaxModulationRuns) {
      return make_error(Errc::Unsupported, strf("LTX 2.5 block: %zu runs of tokens with their own timestep, the block takes at most %u",
                                                in.run_rows.size(), kMaxModulationRuns));
    }
    std::uint64_t first = 0;
    for (std::size_t r = 0; r < in.run_rows.size(); ++r) {
      if (in.run_rows[r] == 0) return make_error(Errc::InvalidArgument, strf("LTX 2.5 block: run %zu has no tokens", r));
      runs.push_back({first, in.run_rows[r]});
      first += in.run_rows[r];
    }
    if (first != T) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 block: the runs add up to %llu tokens, the sequence has %llu",
                                                    static_cast<unsigned long long>(first), static_cast<unsigned long long>(T)));
    }
  }
  const std::uint64_t mod_values = static_cast<std::uint64_t>(runs.size()) * kAdaRows * D;
  if (in.mod.size() != mod_values) return size_error("mod", in.mod.size(), mod_values);
  if (in.prompt_mod.size() != 2 * C) return size_error("prompt_mod", in.prompt_mod.size(), 2 * C);
  if (in.cos.size() != H * T * (d / 2)) return size_error("cos", in.cos.size(), H * T * (d / 2));
  if (in.sin.size() != H * T * (d / 2)) return size_error("sin", in.sin.size(), H * T * (d / 2));

  if (Status s = ensure_scratch(in.tokens, in.context_tokens, static_cast<std::uint32_t>(runs.size())); !s.ok()) {
    return stage_error("scratch buffers", std::move(s).take_error());
  }
  BlockResult result;
  if (Status s = execute(in, capture, result); !s.ok()) return std::move(s).take_error();
  result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return result;
}

// ================================================================================================ public

Ltx25Block::Ltx25Block(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25Block::Ltx25Block(Ltx25Block&&) noexcept = default;
Ltx25Block& Ltx25Block::operator=(Ltx25Block&&) noexcept = default;
Ltx25Block::~Ltx25Block() = default;

const BlockDims& Ltx25Block::dims() const noexcept { return impl_->dims; }
DType Ltx25Block::activation() const noexcept { return impl_->act; }

Result<BlockResult> Ltx25Block::run(const BlockInputs& inputs, bool capture_stages) { return impl_->run(inputs, capture_stages); }

Result<Ltx25Block> Ltx25Block::create(host::Context& context, const BlockDims& dims, DType activation, BlockWeightSource& weights,
                                      BlockOptions options) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 block: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (dims.dim == 0 || dims.heads == 0 || dims.head_dim == 0 || dims.ff_dim == 0 || dims.context_dim == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 block: every dimension must be non-zero");
  }
  if (dims.head_dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 block: head_dim %u must be even (split RoPE rotates halves)", dims.head_dim));
  }
  if (dims.context_dim != dims.dim) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 block: the prompt AdaLN modulates the context with a table of the stream's width, "
                                              "so context_dim (%u) must equal dim (%u)", dims.context_dim, dims.dim));
  }
  if (!(dims.norm_eps >= 0.0F) || !std::isfinite(dims.norm_eps)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 block: norm_eps must be finite and not negative");
  }

  auto impl = std::make_unique<Impl>();
  impl->ctx = &context;
  impl->dims = dims;
  impl->act = activation;
  impl->options = std::move(options);

  // layers, one at a time: decode, convert, upload, drop the host copy
  impl->linears.reserve(kLinearSlotCount);
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    Result<LinearWeights> layer = weights.linear(slot);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    LinearWeights& w = layer.value();
    const LayerShape want = expected_shape(slot, dims);
    if (w.out_features != want.out || w.in_features != want.in) {
      return make_error(Errc::InvalidArgument, strf("%s is [%u, %u], the block's dimensions need [%u, %u]", what.c_str(), w.out_features,
                                                    w.in_features, want.out, want.in));
    }
    if (w.weight.size() != static_cast<std::uint64_t>(w.out_features) * w.in_features) {
      return make_error(Errc::InvalidArgument, strf("%s holds %llu weights, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(w.weight.size()),
                                                    static_cast<unsigned long long>(static_cast<std::uint64_t>(w.out_features) * w.in_features)));
    }
    if (!w.bias.empty() && w.bias.size() != w.out_features) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu bias values, expected %u", what.c_str(),
                                                    static_cast<unsigned long long>(w.bias.size()), w.out_features));
    }
    if (w.rotation_group != 0 && (w.in_features % w.rotation_group) != 0) {
      return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", what.c_str(),
                                                    w.in_features, w.rotation_group));
    }

    Result<host::Buffer> weight = impl->upload_new(activation, w.weight);
    if (!weight) {
      Error e = std::move(weight).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    LinearDevice device{std::move(weight).value(), std::nullopt, w.out_features, w.in_features, w.rotation_group};
    if (!w.bias.empty()) {
      Result<host::Buffer> bias = impl->upload_new(kAux, w.bias);
      if (!bias) {
        Error e = std::move(bias).take_error();
        e.message = what + " bias: " + e.message;
        return e;
      }
      device.bias.emplace(std::move(bias).value());
    }
    impl->linears.push_back(std::move(device));
  }  // the layer's host copy is gone here, before the next one is read

  // the four norm weights go to the device; the two modulation tables stay on the host (they are added to the AdaLN output there)
  for (const VectorSlot slot : {VectorSlot::Attn1QNorm, VectorSlot::Attn1KNorm, VectorSlot::Attn2QNorm, VectorSlot::Attn2KNorm}) {
    const std::string what = strf("vector '%s'", vector_slot_name(slot));
    Result<std::vector<float>> values = weights.vector(slot);
    if (!values) {
      Error e = std::move(values).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (values.value().size() != dims.inner()) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                    static_cast<unsigned long long>(values.value().size()), dims.inner()));
    }
    Result<host::Buffer> buffer = impl->upload_new(kAux, values.value());
    if (!buffer) return std::move(buffer).take_error();
    impl->norm_weights.push_back(std::move(buffer).value());
  }
  const struct {
    VectorSlot slot;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {VectorSlot::ScaleShiftTable, 9ull * dims.dim, &impl->scale_shift_table},
      {VectorSlot::PromptScaleShiftTable, 2ull * dims.context_dim, &impl->prompt_scale_shift_table},
  };
  for (const auto& table : tables) {
    const std::string what = strf("vector '%s'", vector_slot_name(table.slot));
    Result<std::vector<float>> values = weights.vector(table.slot);
    if (!values) {
      Error e = std::move(values).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (values.value().size() != table.width) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(values.value().size()),
                                                    static_cast<unsigned long long>(table.width)));
    }
    *table.into = std::move(values).value();
  }

  // one rotation matrix per ConvRot group in use, in the activation type (its entries are exact in every float type)
  for (const LinearDevice& layer : impl->linears) {
    if (layer.group == 0 || impl->hadamard.count(layer.group) != 0) continue;
    Result<std::vector<float>> matrix = regular_hadamard(layer.group);
    if (!matrix) return std::move(matrix).take_error();
    Result<host::Buffer> buffer = impl->upload_new(activation, matrix.value());
    if (!buffer) return std::move(buffer).take_error();
    impl->hadamard.emplace(layer.group, std::move(buffer).value());
  }
  return Ltx25Block(std::move(impl));
}

}  // namespace zethus::ltx25

#undef ZB_TRY
