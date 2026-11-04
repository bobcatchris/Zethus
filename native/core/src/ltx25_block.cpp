#include "zethus/core/ltx25_block.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <utility>

#include "ltx25_block_impl.hpp"
#include "ltx25_device.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::decode;
using detail::kAux;
using detail::LinearDevice;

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

Status Ltx25Block::Impl::modulate_runs(const host::Buffer& src, const host::Buffer& dst, std::uint32_t scale_slot, std::uint32_t shift_slot) {
  for (std::size_t r = 0; r < runs.size(); ++r) {
    const std::uint64_t first_vector = static_cast<std::uint64_t>(r) * kAdaRows;
    if (Status s = modulate(src, dst, runs[r].first, runs[r].rows, dims.dim, true, *scratch.ada, first_vector + scale_slot, first_vector + shift_slot);
        !s.ok()) {
      return s;
    }
  }
  return {};
}

Status Ltx25Block::Impl::gated_residual_runs(const host::Buffer& x, const host::Buffer& a, std::uint32_t gate_slot) {
  for (std::size_t r = 0; r < runs.size(); ++r) {
    if (Status s = gated_residual(x, a, runs[r].first, runs[r].rows, dims.dim, *scratch.ada, static_cast<std::uint64_t>(r) * kAdaRows + gate_slot);
        !s.ok()) {
      return s;
    }
  }
  return {};
}

Status Ltx25Block::Impl::ensure_scratch(std::uint32_t tokens, std::uint32_t context_tokens, std::uint32_t run_count) {
  if (scratch.x && scratch.tokens == tokens && scratch.context_tokens == context_tokens && scratch.runs == run_count) return {};
  rotation.valid = false;
  Scratch fresh;
  fresh.tokens = tokens;
  fresh.context_tokens = context_tokens;
  fresh.runs = run_count;

  const std::uint64_t a = act_bytes();
  const std::uint64_t T = tokens, S = context_tokens;
  const std::uint64_t D = dims.dim, C = dims.context_dim, H = dims.heads, d = dims.head_dim, FF = dims.ff_dim;
  const std::uint64_t key_max = std::max(T, S);
  const std::uint64_t rot_needed = std::max({T * D, S * C, T * inner(), T * FF});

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
      {&fresh.ada, static_cast<std::uint64_t>(run_count) * kAdaRows * D * detail::kAuxBytes},
      {&fresh.pada, 2 * C * detail::kAuxBytes},
      {&fresh.cos, H * T * (d / 2) * detail::kAuxBytes},
      {&fresh.sin, H * T * (d / 2) * detail::kAuxBytes},
      {&fresh.n, T * D * a},
      {&fresh.attn, T * D * a},
      {&fresh.h, T * FF * a},
      {&fresh.f, T * D * a},
  };
  for (const Item& item : items) {
    if (Status s = make(*item.slot, item.bytes); !s.ok()) return s;
  }
  if (Status s = ensure_attention(fresh.att, T, key_max); !s.ok()) return s;
  // The scratch of the layers' inputs: a layer that rotates by GEMM needs the rotation buffer; a W8A8 layer the quantized activation, its row scales and
  // the int32 sums of its products (of one chunk of rows, with int8_chunk_rows) and no rotation buffer at all.
  bool dense_rotation = false, any_int8 = false;
  std::uint64_t product_cols = 0;
  for (const LinearDevice& l : linears) {
    if (l.int8) {
      any_int8 = true;
      product_cols = std::max<std::uint64_t>(product_cols, l.out);
    } else if (l.group != 0) {
      dense_rotation = true;
    }
  }
  if (dense_rotation || !any_int8) {
    if (Status s = ensure_rot(rot_needed); !s.ok()) return s;
  }
  if (any_int8) {
    if (Status s = ensure_int8_scratch(rot_needed, key_max, key_max, product_cols); !s.ok()) return s;
  }
  scratch = std::move(fresh);
  scratch_fresh = true;
  return {};
}

Status Ltx25Block::Impl::begin(const BlockInputs& in) {
  Scratch& s = scratch;
  const std::uint64_t D = dims.dim, C = dims.context_dim;

  // What the run takes from the device was put there by a block before it, into the buffers that are still these ones.
  if (scratch_fresh && (in.x_on_device || in.context_on_device || in.tables_on_device)) {
    return stage_error("begin", make_error(Errc::Internal, "the buffers were made for this run, and the run takes its stream, its context or its tables "
                                                            "from the device"));
  }
  scratch_fresh = false;

  // the run's uploads: waited for one by one, or queued on the copy stream behind the work that reads what they replace
  const auto put = [&](const host::Buffer& dst, DType type, std::span<const float> values) -> Status {
    return in.async_uploads ? upload_into_async(dst, type, values, in.uploads_after_mark) : upload_into(dst, type, values);
  };

  if (!in.x_on_device) ZB_TRY("upload x", put(*s.x, act, in.x));
  if (!in.context_on_device) ZB_TRY("upload context", put(*s.ctx_in, act, in.context));
  {
    // AdaLN values: the table row plus the modulation of the run (the sequence's, with one run), one float32 addition each.
    const std::size_t per_run = static_cast<std::size_t>(kAdaRows * D);
    std::vector<float> ada(runs.size() * per_run), prompt(2 * C);
    for (std::size_t r = 0; r < runs.size(); ++r) {
      for (std::size_t i = 0; i < per_run; ++i) ada[r * per_run + i] = scale_shift_table[i] + in.mod[r * per_run + i];
    }
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = prompt_scale_shift_table[i] + in.prompt_mod[i];
    ZB_TRY("upload modulation", put(*s.ada, kAux, ada));
    ZB_TRY("upload prompt modulation", put(*s.pada, kAux, prompt));
    if (!in.tables_on_device) {
      ZB_TRY("upload cos table", put(*s.cos, kAux, in.cos));
      ZB_TRY("upload sin table", put(*s.sin, kAux, in.sin));
    }
  }
  // what the stream's work reads from here on was put there by the copy stream
  if (in.async_uploads) ZB_TRY("fence uploads", ctx->fence_uploads());
  rotation.valid = false;
  return {};
}

Status Ltx25Block::Impl::attention_phase(const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens, S = in.context_tokens;
  const std::uint64_t D = dims.dim, C = dims.context_dim;
  std::vector<BlockStage>* sink = capture ? &result.stages : nullptr;

  // ---- self-attention
  ZB_TRY("self-attention norm", modulate_runs(*s.x, *s.n, kScaleMsa, kShiftMsa));
  if (capture) ZB_TRY("capture n1", take(result.stages, "n1", *s.n, T * D, act));
  AttentionPlan self;
  self.q = &linears[index_of(LinearSlot::Attn1Q)];
  self.k = &linears[index_of(LinearSlot::Attn1K)];
  self.v = &linears[index_of(LinearSlot::Attn1V)];
  self.out = &linears[index_of(LinearSlot::Attn1Out)];
  self.gate = &linears[index_of(LinearSlot::Attn1Gate)];
  self.q_norm = &norm_weights[index_of(VectorSlot::Attn1QNorm)];
  self.k_norm = &norm_weights[index_of(VectorSlot::Attn1KNorm)];
  self.q_cos = self.k_cos = &*s.cos;
  self.q_sin = self.k_sin = &*s.sin;
  self.tag = "1";
  self.q_input = self.kv_input = &*s.n;
  self.q_tokens = self.key_tokens = T;
  self.result = &*s.attn;
  ZB_TRY("self-attention", attention(self, s.att, sink));
  ZB_TRY("self-attention residual", gated_residual_runs(*s.x, *s.attn, kGateMsa));
  if (capture) ZB_TRY("capture x1", take(result.stages, "x1", *s.x, T * D, act));

  // ---- cross-attention on the text context
  ZB_TRY("context modulation", modulate(*s.ctx_in, *s.ctx_mod, 0, S, C, false, *s.pada, kPromptScale, kPromptShift));
  if (capture) ZB_TRY("capture ctx_mod", take(result.stages, "ctx_mod", *s.ctx_mod, S * C, act));
  ZB_TRY("cross-attention norm", modulate_runs(*s.x, *s.n, kScaleQ, kShiftQ));
  if (capture) ZB_TRY("capture n2", take(result.stages, "n2", *s.n, T * D, act));
  AttentionPlan cross;
  cross.q = &linears[index_of(LinearSlot::Attn2Q)];
  cross.k = &linears[index_of(LinearSlot::Attn2K)];
  cross.v = &linears[index_of(LinearSlot::Attn2V)];
  cross.out = &linears[index_of(LinearSlot::Attn2Out)];
  cross.gate = &linears[index_of(LinearSlot::Attn2Gate)];
  cross.q_norm = &norm_weights[index_of(VectorSlot::Attn2QNorm)];
  cross.k_norm = &norm_weights[index_of(VectorSlot::Attn2KNorm)];
  cross.tag = "2";
  cross.q_input = &*s.n;
  cross.q_tokens = T;
  cross.kv_input = &*s.ctx_mod;
  cross.key_tokens = S;
  cross.result = &*s.attn;
  ZB_TRY("cross-attention", attention(cross, s.att, sink));
  ZB_TRY("cross-attention residual", gated_residual_runs(*s.x, *s.attn, kGateQ));
  if (capture) ZB_TRY("capture x2", take(result.stages, "x2", *s.x, T * D, act));
  return {};
}

Status Ltx25Block::Impl::feed_forward_phase(const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens;
  const std::uint64_t D = dims.dim, FF = dims.ff_dim;

  ZB_TRY("feed-forward norm", modulate_runs(*s.x, *s.n, kScaleMlp, kShiftMlp));
  if (capture) ZB_TRY("capture nf", take(result.stages, "nf", *s.n, T * D, act));
  ZB_TRY("feed-forward input layer", linear(linears[index_of(LinearSlot::FfIn)], *s.n, T, *s.h, act));
  if (capture) ZB_TRY("capture h1", take(result.stages, "h1", *s.h, T * FF, act));
  ZB_TRY("feed-forward activation", gelu(*s.h, T, FF));
  ZB_TRY("feed-forward output layer", linear(linears[index_of(LinearSlot::FfOut)], *s.h, T, *s.f, act));
  if (capture) ZB_TRY("capture f", take(result.stages, "f", *s.f, T * D, act));
  ZB_TRY("feed-forward residual", gated_residual_runs(*s.x, *s.f, kGateMlp));
  return {};
}

Status Ltx25Block::Impl::finish(bool capture, BlockResult& result, bool download) {
  if (!download) return {};
  const std::uint64_t T = scratch.tokens;
  const std::uint64_t D = dims.dim;
  ZB_TRY("synchronize", ctx->synchronize());
  std::vector<std::byte> bytes(static_cast<std::size_t>(T * D * act_bytes()));
  ZB_TRY("download x", ctx->download(*scratch.x, 0, bytes));
  result.x = decode(act, bytes);
  if (capture) result.stages.push_back({"out", result.x});
  return {};
}

Status Ltx25Block::Impl::execute(const BlockInputs& in, bool capture, BlockResult& result) {
  if (Status s = begin(in); !s.ok()) return s;
  if (Status s = attention_phase(in, capture, result); !s.ok()) return s;
  if (Status s = feed_forward_phase(in, capture, result); !s.ok()) return s;
  return finish(capture, result);
}

Status Ltx25Block::Impl::prepare(const BlockInputs& in) {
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
  if (!in.x_on_device && in.x.size() != T * D) return size_error("x", in.x.size(), T * D);
  if (!in.context_on_device && in.context.size() != S * C) return size_error("context", in.context.size(), S * C);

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
  if (!in.tables_on_device && in.cos.size() != H * T * (d / 2)) return size_error("cos", in.cos.size(), H * T * (d / 2));
  if (!in.tables_on_device && in.sin.size() != H * T * (d / 2)) return size_error("sin", in.sin.size(), H * T * (d / 2));

  if (Status s = ensure_scratch(in.tokens, in.context_tokens, static_cast<std::uint32_t>(runs.size())); !s.ok()) {
    return stage_error("scratch buffers", std::move(s).take_error());
  }
  return {};
}

Result<BlockResult> Ltx25Block::Impl::run(const BlockInputs& in, bool capture) {
  const auto started = std::chrono::steady_clock::now();
  if (Status s = prepare(in); !s.ok()) return std::move(s).take_error();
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

Status Ltx25Block::reload(BlockWeightSource& weights) { return impl_->reload(weights); }

WeightDecodeCounts Ltx25Block::weight_decode_counts() const noexcept { return impl_->decoded; }

Status Ltx25Block::Impl::reload(BlockWeightSource& weights) {
  // The device buffers are about to be overwritten: the work queued on the stream reads the old ones.
  if (Status s = ctx->synchronize(); !s.ok()) return stage_error("reload", std::move(s).take_error());
  rotation.valid = false;

  // layers, one at a time, into the buffers create made: decoded on the device from the int8 rows where it can be, on the host otherwise
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape shape = expected_shape(slot, dims);
    if (Status s = reload_layer(
            linears[i], what, shape.out, shape.in, [&] { return weights.linear_blockquant(slot); },
            [&] { return weights.linear_quantized(slot); }, [&] { return weights.linear_encoded(slot, act); }, decoded);
        !s.ok()) {
      return s;
    }
    // the adapters that ride beside the layer (none unless the weight source is given some)
    Result<std::vector<LowRankFactors>> adapters = weights.adapters(slot);
    if (!adapters) {
      Error e = std::move(adapters).take_error();
      e.message = what + " adapters: " + e.message;
      return e;
    }
    if (Status s = refill_branches(linears[i], what, adapters.value()); !s.ok()) return s;
  }

  // the four norm weights go into their buffers; the two modulation tables replace the host copies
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
    if (Status s = upload_into(norm_weights[index_of(slot)], kAux, values.value()); !s.ok()) {
      Error e = std::move(s).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
  }
  const struct {
    VectorSlot slot;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {VectorSlot::ScaleShiftTable, 9ull * dims.dim, &scale_shift_table},
      {VectorSlot::PromptScaleShiftTable, 2ull * dims.context_dim, &prompt_scale_shift_table},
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
  return {};
}

Status Ltx25Block::Impl::prefetch(BlockWeightSource& weights, std::uint64_t after_mark) {
  standby.ready = false;
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape shape = expected_shape(slot, dims);
    if (Status s = prefetch_layer(
            linears[i], what, shape.out, shape.in, [&] { return weights.linear_blockquant(slot); },
            [&] { return weights.linear_quantized(slot); }, [&] { return weights.linear_encoded(slot, act); }, after_mark);
        !s.ok()) {
      return s;
    }
    Result<std::vector<LowRankFactors>> adapters = weights.adapters(slot);
    if (!adapters) {
      Error e = std::move(adapters).take_error();
      e.message = what + " adapters: " + e.message;
      return e;
    }
    if (Status s = prefetch_branches(linears[i], what, adapters.value(), after_mark); !s.ok()) return s;
  }

  // the four norm weights into their standby buffers; the two modulation tables are read now and replace the host copies at the activation
  if (standby.norms.size() != norm_weights.size()) standby.norms.resize(norm_weights.size());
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
    if (Status s = prefetch_vector(standby.norms[index_of(slot)], norm_weights[index_of(slot)], kAux, values.value(), after_mark); !s.ok()) {
      Error e = std::move(s).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
  }
  const struct {
    VectorSlot slot;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {VectorSlot::ScaleShiftTable, 9ull * dims.dim, &standby.scale_shift_table},
      {VectorSlot::PromptScaleShiftTable, 2ull * dims.context_dim, &standby.prompt_scale_shift_table},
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
  standby.ready = true;
  return {};
}

Status Ltx25Block::Impl::activate(bool keep) {
  if (!standby.ready) return stage_error("activate", make_error(Errc::Internal, "nothing was prefetched into this block"));
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const std::string what = strf("layer '%s'", linear_slot_name(static_cast<LinearSlot>(i)));
    if (Status s = activate_layer(linears[i], what, decoded, keep); !s.ok()) return s;
  }
  for (const VectorSlot slot : {VectorSlot::Attn1QNorm, VectorSlot::Attn1KNorm, VectorSlot::Attn2QNorm, VectorSlot::Attn2KNorm}) {
    std::swap(norm_weights[index_of(slot)], *standby.norms[index_of(slot)]);
  }
  if (keep) {
    // the tables are host memory a few thousand floats long: copied, so that the set still holds them for the next activation
    scale_shift_table = standby.scale_shift_table;
    prompt_scale_shift_table = standby.prompt_scale_shift_table;
  } else {
    scale_shift_table = std::move(standby.scale_shift_table);
    prompt_scale_shift_table = std::move(standby.prompt_scale_shift_table);
    standby.ready = false;
  }
  rotation.valid = false;
  return {};
}

void Ltx25Block::Impl::deactivate() {
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) deactivate_layer(linears[i]);
  for (const VectorSlot slot : {VectorSlot::Attn1QNorm, VectorSlot::Attn1KNorm, VectorSlot::Attn2QNorm, VectorSlot::Attn2KNorm}) {
    std::swap(norm_weights[index_of(slot)], *standby.norms[index_of(slot)]);
  }
}

void Ltx25Block::Impl::exchange_standby(StandbyBundle& bundle) {
  if (bundle.linear.size() != linears.size()) bundle.linear.resize(linears.size());
  for (std::size_t i = 0; i < linears.size(); ++i) std::swap(linears[i].standby, bundle.linear[i]);
  std::swap(standby, bundle.block);
}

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

  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));

  // W8A8 or W8A16 for the int8 layers (see StageOps::decide_ltx_int8_layers): decided once, here, because the two keep different bytes on the device
  Result<bool> int8_layers = impl->decide_ltx_int8_layers();
  if (!int8_layers) return std::move(int8_layers).take_error();

  // layers, one at a time: the int8 rows as they are for a layer that runs W8A8, else decoded straight to the activation type; upload, drop the host copy
  impl->linears.reserve(kLinearSlotCount);
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape want = expected_shape(slot, dims);
    Result<LinearDevice> device = impl->upload_stage_layer(
        what, int8_layers.value(), want.out, want.in, [&] { return weights.linear_quantized(slot); },
        [&] { return weights.linear_encoded(slot, activation); });
    if (!device) return std::move(device).take_error();
    // the adapters that ride beside the layer (none unless the weight source is given some)
    Result<std::vector<LowRankFactors>> adapters = weights.adapters(slot);
    if (!adapters) {
      Error e = std::move(adapters).take_error();
      e.message = what + " adapters: " + e.message;
      return e;
    }
    if (Status s = impl->refill_branches(device.value(), what, adapters.value()); !s.ok()) return std::move(s).take_error();
    impl->linears.push_back(std::move(device).value());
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
    if (Status s = impl->ensure_hadamard(layer.group); !s.ok()) return std::move(s).take_error();
  }
  return Ltx25Block(std::move(impl));
}

}  // namespace zethus::ltx25

#undef ZB_TRY
