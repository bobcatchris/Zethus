#include "zethus/core/wan22_block.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#include "ltx25_stage_ops.hpp"

namespace zethus::wan22 {
namespace {
using ltx25::detail::GemmShape;
using ltx25::detail::LinearDevice;
using ltx25::detail::StageOps;
using models::wan22::BlockWeights;
using models::wan22::LinearWeights;
constexpr std::uint64_t kMaxElements = 0x7fffffff;

Error invalid(const char* what) { return make_error(Errc::InvalidArgument, std::string("Wan 2.2 block: ") + what); }

// Every device extent fits the signed 32-bit kernels, checked before multiplying or narrowing.
bool product(std::uint64_t a, std::uint64_t b) { return a != 0 && b != 0 && a <= kMaxElements / b; }

std::array<const LinearWeights*, 10> layers(const BlockWeights& w) {
  return {&w.self_q, &w.self_k, &w.self_v, &w.self_o, &w.cross_q, &w.cross_k, &w.cross_v, &w.cross_o,
          &w.ffn_up, &w.ffn_down};
}
std::array<const std::vector<float>*, 7> vectors(const BlockWeights& w) {
  return {&w.self_norm_q.weight, &w.self_norm_k.weight, &w.norm3.weight, &w.norm3.bias,
          &w.cross_norm_q.weight, &w.cross_norm_k.weight, &w.modulation};
}

Status check_weights(const BlockWeights& w, const models::wan22::BlockConfig& c) {
  const auto ls = layers(w);
  for (std::size_t i = 0; i < ls.size(); ++i) {
    const auto& l = *ls[i];
    const std::uint32_t out = i == 8 ? c.ffn_dim : c.dim;
    const std::uint32_t in = i == 9 ? c.ffn_dim : c.dim;
    if (l.out != out || l.in != in || l.weight.size() != std::uint64_t{out} * in ||
        (!l.bias.empty() && l.bias.size() != out)) return invalid("linear weight/bias shape mismatch");
  }
  const auto vs = vectors(w);
  for (std::size_t i = 0; i < vs.size(); ++i) {
    if (vs[i]->size() != std::uint64_t{c.dim} * (i == 6 ? 6 : 1)) return invalid("norm/modulation shape mismatch");
  }
  for (const auto* n : {&w.self_norm_q, &w.self_norm_k, &w.cross_norm_q, &w.cross_norm_k}) {
    if (!n->bias.empty()) return invalid("RMSNorm must not carry a bias");
  }
  return {};
}

bool finite(std::span<const float> values) {
  return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}

Status check_quantized(const QuantoBlockView& w, const models::wan22::BlockConfig& c) {
  if (c.dim > 5120 || c.ffn_dim > 13824) return invalid("quanto dimensions exceed Wan 14B");
  for (std::size_t i = 0; i < w.linears.size(); ++i) {
    const auto& l = w.linears[i];
    const auto out = i == 8 ? c.ffn_dim : c.dim;
    const auto in = i == 9 ? c.ffn_dim : c.dim;
    if (l.out != out || l.in != in || l.data.size() != std::uint64_t{out} * in || l.scale.size() != out ||
        (!l.bias.empty() && l.bias.size() != out) || !finite(l.scale) || !finite(l.bias))
      return invalid("quanto linear shape, scales or bias mismatch");
    if (std::any_of(l.scale.begin(), l.scale.end(), [](float scale) { return std::abs(scale) > 0x1.fep127f / 128.0f; }))
      return invalid("quanto row scale can overflow BF16 weights");
  }
  for (std::size_t i = 0; i < w.parameters.size(); ++i) {
    if (w.parameters[i].size() != std::uint64_t{c.dim} * (i == 6 ? 6 : 1) || !finite(w.parameters[i]))
      return invalid("quanto norm/modulation shape or values mismatch");
  }
  return {};
}

ltx25::BlockOptions stage_options(const BlockOptions& o) {
  ltx25::BlockOptions s;
  s.score_budget_elements = o.score_budget_elements;
  s.gemm_implementation = o.gemm_implementation;
  s.flash_attn = o.flash_attn;
  return s;
}

Status check_geometry(const models::wan22::BlockConfig& c, const BlockGeometry& g, const BlockOptions& o) {
  if (c.dim == 0 || c.ffn_dim == 0 || c.num_heads == 0 || c.dim % c.num_heads != 0 ||
      c.dim / c.num_heads != 128 || !std::isfinite(c.eps) || c.eps <= 0) return invalid("invalid config (head_dim must be 128)");
  if (o.activation != DType::F32 && o.activation != DType::BF16) return invalid("activation must be F32 or BF16");
  if (!product(g.frames, g.height) || !product(std::uint64_t{g.frames} * g.height, g.width) || g.context_tokens == 0)
    return invalid("empty or overflowing grid/context");
  const std::uint64_t t = std::uint64_t{g.frames} * g.height * g.width;
  const auto keys = std::max<std::uint64_t>(t, g.context_tokens);
  if (!product(t, c.dim) || !product(keys, c.dim) || !product(t, c.ffn_dim) ||
      !product(c.dim, c.dim) || !product(c.dim, c.ffn_dim) || !product(6, c.dim) ||
      !product(c.num_heads, keys)) return invalid("device extent exceeds 2^31-1 elements");
  // Unlike StageOps::score_rows, a too-small budget is refused, not silently exceeded.
  if (o.score_budget_elements < std::uint64_t{c.num_heads} * keys || o.score_budget_elements > kMaxElements)
    return invalid("score budget must fit one query row across heads and be <= 2^31-1");
  return {};
}

Status check_ref(host::BufferRef r, std::uint64_t elements, DType type) {
  const auto unit = dtype_size(type);
  const auto bytes = elements * unit;
  if (r.buffer == nullptr || r.buffer->raw() == 0 || r.offset_bytes % unit != 0 ||
      r.offset_bytes > r.buffer->size_bytes() || bytes > r.buffer->size_bytes() - r.offset_bytes)
    return invalid("device buffer extent/offset mismatch");
  return {};
}
Status check_slice(host::BufferRef r, std::uint64_t bytes) {
  const std::uint64_t required = std::max<std::uint64_t>(bytes, 1);
  if (r.buffer == nullptr || r.buffer->raw() == 0 || r.offset_bytes > r.buffer->size_bytes() ||
      required > r.buffer->size_bytes() - r.offset_bytes)
    return invalid("resident slice extent/offset mismatch");
  return {};
}

constexpr std::uint64_t kResidentSliceAlign = 256;

std::uint64_t align_resident_slice(std::uint64_t offset) noexcept {
  return (offset + kResidentSliceAlign - 1) & ~(kResidentSliceAlign - 1);
}

template <class OnSlice>
std::uint64_t visit_resident_slices(const QuantoBlockView& w, std::uint64_t start, OnSlice&& fn) {
  std::uint64_t cursor = start;
  auto take = [&](std::uint64_t bytes) -> std::uint64_t {
    cursor = align_resident_slice(cursor);
    const std::uint64_t at = cursor;
    cursor += std::max<std::uint64_t>(bytes, 1);
    return at;
  };
  for (std::size_t i = 0; i < w.linears.size(); ++i) {
    const QuantoLinearView& l = w.linears[i];
    fn(0, i, take(l.data.size()));
    fn(1, i, take(l.scale.size() * sizeof(float)));
    if (!l.bias.empty()) fn(2, i, take(l.bias.size() * sizeof(float)));
  }
  for (std::size_t p = 0; p < w.parameters.size(); ++p) {
    fn(3, p, take(w.parameters[p].size() * sizeof(float)));
  }
  return align_resident_slice(cursor);
}
}  // namespace

std::uint64_t resident_quanto_bytes(const QuantoBlockView& w) {
  return visit_resident_slices(w, 0, [](int, std::size_t, std::uint64_t) {});
}

Result<std::uint64_t> bind_resident_quanto(const QuantoBlockView& w, const host::Buffer& arena,
                                           std::uint64_t offset_bytes, ResidentQuanto& into) {
  if (arena.raw() == 0 || offset_bytes % kResidentSliceAlign != 0 || offset_bytes > arena.size_bytes())
    return invalid("invalid resident arena or slice alignment");
  const std::uint64_t needed = resident_quanto_bytes(w);
  if (needed > arena.size_bytes() - offset_bytes) return invalid("resident arena is too small for block payload");
  into.data.assign(w.linears.size(), {});
  into.scale.assign(w.linears.size(), {});
  into.bias.assign(w.linears.size(), {});
  into.params.assign(w.parameters.size(), {});
  into.populated = false;
  into.needs_fence = false;
  return visit_resident_slices(w, offset_bytes, [&](int kind, std::size_t idx, std::uint64_t slice_offset) {
    const host::BufferRef ref{&arena, slice_offset};
    if (kind == 0) into.data[idx] = ref;
    else if (kind == 1) into.scale[idx] = ref;
    else if (kind == 2) into.bias[idx] = ref;
    else into.params[idx] = ref;
  });
}

struct Wan22Block::Impl : StageOps {
  models::wan22::BlockConfig config;
  BlockGeometry geometry;
  std::uint64_t tokens;
  bool ready{false};
  std::vector<LinearDevice> weights;
  std::vector<host::Buffer> params;
  struct QuantoStandby {
    std::optional<host::Buffer> data, scale, bias;
  };
  std::array<QuantoStandby, 10> quanto_standby;
  std::array<std::optional<host::Buffer>, 7> parameter_standby;
  std::optional<host::Buffer> quanto_bf16;
  bool prefetched{false};
  // Only fixed-geometry buffers; no allocation during forward_device.
  enum Slot : std::size_t { X, Norm, Wide, Mean, Time, Context, Q, K, V, Qh, Kh, Vh, Scores, Probs, Ctxh, Core, Out, Up, Swap, Vt, Count };
  std::array<std::optional<host::Buffer>, Count> scratch;
  std::optional<host::Buffer> mean_column, ones_row, exchange, cos_ext, sin_ext;

  Impl(host::Context& ctx, models::wan22::BlockConfig c, BlockGeometry g, const BlockOptions& o)
      : StageOps(ctx, o.activation, stage_options(o), c.num_heads, 128, c.eps, "Wan 2.2 block"),
        config(c), geometry(g), tokens(std::uint64_t{g.frames} * g.height * g.width) {}

  ~Impl() { (void)ctx->synchronize(); }  // queued work must not outlive owned weights/scratch
  const host::Buffer& buf(Slot s) const { return *scratch[s]; }

  Status initialize(const BlockWeights& w) {
    for (const auto* l : layers(w)) {
      auto b = upload_new(act, l->weight);
      if (!b) return std::move(b).take_error();
      LinearDevice d{std::move(b).value(), std::nullopt, std::nullopt, l->out, l->in, 0};
      if (auto s = attach_bias(d, "Wan projection", l->bias); !s) return s;
      weights.push_back(std::move(d));
    }
    for (const auto* v : vectors(w)) {
      auto b = upload_new(DType::F32, *v);
      if (!b) return std::move(b).take_error();
      params.push_back(std::move(b).value());
    }
    return initialize_scratch();
  }

  Status initialize_scratch() {
    const std::uint64_t D = config.dim, T = tokens, Kmax = std::max<std::uint64_t>(T, geometry.context_tokens);
    const auto score = std::max(score_rows(T, T) * T, score_rows(T, geometry.context_tokens) * geometry.context_tokens) * heads;
    const std::array<std::uint64_t, Count> elements = {
        T*D, T*D, T*D, T, 6*D, std::uint64_t{geometry.context_tokens}*D, T*D, Kmax*D, Kmax*D,
        T*D, Kmax*D, Kmax*D, score, score, T*D, T*D, T*D, T*config.ffn_dim, T*D};
    for (std::size_t i = 0; i < Count; ++i) {
      if (i == Probs && act == DType::F32) continue;  // F32 softmax reuses scores, no duplicate score-sized allocation
      const auto type = i == Wide || i == Mean || i == Time || i == Scores ? DType::F32 : act;
      auto b = ctx->allocate(std::max<std::uint64_t>(elements[i] * dtype_size(type), 16));
      if (!b) return std::move(b).take_error();
      scratch[i].emplace(std::move(b).value());
    }
    // A column [D,1] of 1/D and a row [1,D] of ones, both F32, for centered LayerNorm.
    auto column = upload_new(DType::F32, std::vector<float>(config.dim, 1.0f / static_cast<float>(config.dim)));
    if (!column) return std::move(column).take_error();
    mean_column.emplace(std::move(column).value());
    auto row = upload_new(DType::F32, std::vector<float>(config.dim, 1.0f));
    if (!row) return std::move(row).take_error();
    ones_row.emplace(std::move(row).value());
    // Row-vector product exchanges ADJACENT pairs: [a,b] -> [-b,a]. Not H3's split-half rotation.
    std::vector<float> matrix(128 * 128, 0.0f);
    for (std::size_t i = 0; i < 128; i += 2) { matrix[i * 128 + i + 1] = 1; matrix[(i + 1) * 128 + i] = -1; }
    auto sw = upload_new(act, matrix);
    if (!sw) return std::move(sw).take_error();
    exchange.emplace(std::move(sw).value());
    const auto tables = models::wan22::rope_tables(geometry.frames, geometry.height, geometry.width,
                                                   models::wan22::kRopeDims, 128);
    std::vector<float> expanded(static_cast<std::size_t>(T * D));
    for (bool sine : {false, true}) {
      const auto& table = sine ? tables.sin : tables.cos;
      for (std::uint64_t t = 0; t < T; ++t) {
        for (std::uint64_t h = 0; h < heads; ++h)
          std::copy_n(table.data() + t * 128, 128, expanded.data() + t * D + h * 128);
      }
      auto b = upload_new(act, expanded);
      if (!b) return std::move(b).take_error();
      (sine ? sin_ext : cos_ext).emplace(std::move(b).value());
    }
    // StageOps' BF16 biased GEMM otherwise lazily allocates its column of ones on the first projection.
    if (act != DType::F32) {
      if (auto s = ensure_ones(Kmax); !s) return s;
    }
    if (options.flash_attn) {
      // The kernel's transposed copy of the values ([heads, 128, keys rounded up to 64], bf16) and a fail-closed probe: a block asked for
      // FLASH_ATTN the backend cannot run refuses to exist, it does not fall back to the composition.
      if (auto s = probe_flash_attn(); !s) return s;
      if (flash_support != StageOps::FlashSupport::Yes)
        return make_error(Errc::Unsupported,
                          strf("Wan 2.2 block: flash_attn is a bf16 operation on heads of 128, and the backend cannot run it here (%s, "
                               "probe %s)",
                               act == DType::BF16 ? "bfloat16" : "float32", flash_support == StageOps::FlashSupport::No ? "no" : "unknown"));
      const std::uint64_t vt = heads * 128 * ((Kmax + 63) / 64 * 64) * sizeof(std::uint16_t);
      auto b = ctx->allocate(std::max<std::uint64_t>(vt, 16));
      if (!b) return std::move(b).take_error();
      scratch[Vt].emplace(std::move(b).value());
    }
    if (auto s = ctx->synchronize(); !s) return s;
    ready = true;
    return {};
  }

  Status initialize_quantized(const QuantoBlockView& w, const std::function<bool()>& cancel) {
    std::uint64_t largest = 0;
    for (const auto& l : w.linears) {
      if (auto s = checkpoint(cancel); !s) return s;
      const auto elements = std::uint64_t{l.out} * l.in;
      auto b = ctx->allocate(elements * act_bytes());
      if (!b) return std::move(b).take_error();
      LinearDevice d{std::move(b).value(), std::nullopt, std::nullopt, l.out, l.in, 0};
      if (auto s = attach_bias(d, "Wan quanto projection", std::vector<float>(l.bias.begin(), l.bias.end())); !s) return s;
      weights.push_back(std::move(d));
      largest = std::max(largest, elements);
    }
    for (const auto values : w.parameters) {
      auto b = upload_new(DType::F32, values);
      if (!b) return std::move(b).take_error();
      params.push_back(std::move(b).value());
    }
    if (act == DType::F32) {
      auto b = ctx->allocate(largest * dtype_size(DType::BF16));
      if (!b) return std::move(b).take_error();
      quanto_bf16.emplace(std::move(b).value());
    }
    if (auto s = initialize_scratch(); !s) return s;
    ready = false;
    if (auto s = prefetch_quantized(w, 0, cancel); !s) return s;
    if (auto s = activate_prefetched(); !s) return s;
    return ctx->synchronize();
  }

  Status upload_quantized_bytes(host::BufferRef dst, std::span<const std::byte> bytes,
                                 std::uint64_t after_mark, const std::function<bool()>& cancel) {
    if (dst.buffer == nullptr || dst.buffer->raw() == 0) return invalid("missing quantized upload destination buffer");
    constexpr std::size_t chunk_bytes = 16ull << 20;
    for (std::size_t offset = 0; offset < bytes.size(); offset += chunk_bytes) {
      if (auto s = checkpoint(cancel); !s) return s;
      const auto piece = bytes.subspan(offset, std::min(chunk_bytes, bytes.size() - offset));
      if (auto s = ctx->upload_async(*dst.buffer, dst.offset_bytes + offset, piece, after_mark); !s) return s;
    }
    return {};
  }

  Status prefetch_quantized(const QuantoBlockView& w, std::uint64_t after_mark, const std::function<bool()>& cancel) {
    if (prefetched) return invalid("an unactivated quanto prefetch is already waiting");
    if (auto s = check_quantized(w, config); !s) return s;
    for (std::size_t i = 0; i < w.linears.size(); ++i) {
      if (weights[i].bias.has_value() != !w.linears[i].bias.empty()) return invalid("quanto refill changes bias presence");
    }
    if (after_mark == 0) {
      if (auto s = ctx->synchronize(); !s) return s;
    }
    if (act == DType::F32 && !quanto_bf16) {
      std::uint64_t largest = 0;
      for (const auto& l : w.linears) largest = std::max(largest, std::uint64_t{l.out} * l.in);
      auto b = ctx->allocate(largest * dtype_size(DType::BF16));
      if (!b) return std::move(b).take_error();
      quanto_bf16.emplace(std::move(b).value());
    }
    for (std::size_t i = 0; i < w.linears.size(); ++i) {
      const auto& l = w.linears[i];
      auto& set = quanto_standby[i];
      for (const auto& entry : {std::pair{&set.data, static_cast<std::uint64_t>(l.data.size())},
                                std::pair{&set.scale, static_cast<std::uint64_t>(l.scale.size_bytes())},
                                std::pair{&set.bias, static_cast<std::uint64_t>(l.bias.size_bytes())}}) {
        if (!*entry.first && entry.second != 0) {
          auto b = ctx->allocate(entry.second);
          if (!b) return std::move(b).take_error();
          entry.first->emplace(std::move(b).value());
        }
      }
      if (auto s = upload_quantized_bytes({&*set.data, 0}, std::as_bytes(l.data), after_mark, cancel); !s) return s;
      if (auto s = upload_quantized_bytes({&*set.scale, 0}, std::as_bytes(l.scale), after_mark, cancel); !s) return s;
      if (set.bias) {
        if (auto s = upload_quantized_bytes({&*set.bias, 0}, std::as_bytes(l.bias), after_mark, cancel); !s) return s;
      }
    }
    for (std::size_t i = 0; i < w.parameters.size(); ++i) {
      auto& buffer = parameter_standby[i];
      if (!buffer) {
        auto b = ctx->allocate(w.parameters[i].size_bytes());
        if (!b) return std::move(b).take_error();
        buffer.emplace(std::move(b).value());
      }
      if (auto s = upload_quantized_bytes({&*buffer, 0}, std::as_bytes(w.parameters[i]), after_mark, cancel); !s) return s;
    }
    if (auto s = checkpoint(cancel); !s) return s;
    prefetched = true;
    return {};
  }

  Status activate_prefetched() {
    if (!prefetched) return invalid("no complete quanto prefetch is waiting");
    prefetched = false;
    if (auto s = ctx->fence_uploads(); !s) return s;
    ready = false;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      auto& layer = weights[i];
      auto& set = quanto_standby[i];
      const auto& target = act == DType::F32 ? *quanto_bf16 : layer.weight;
      auto d = op_desc(ZETHUS_OP_DEQUANT_INT8, DType::BF16, layer.out, layer.in);
      d.aux_dtype = ltx25::detail::code(DType::F32);
      if (auto s = run_op(d, {{&*set.data, 0}, {&*set.scale, 0}, {&target, 0}}); !s) return s;
      // Quanto materializes BF16 weights even when the GEMM later consumes F32.
      if (act == DType::F32) {
        if (auto s = convert_rows({&target, 0}, DType::BF16, {&layer.weight, 0}, DType::F32, layer.out, layer.in); !s) return s;
      }
      if (layer.bias) {
        layer.bias.swap(set.bias);
        if (layer.bias_act) {
          if (auto s = convert_rows({&*layer.bias, 0}, DType::F32, {&*layer.bias_act, 0}, act, 1, layer.out); !s) return s;
        }
      }
      layer.branches.swap(layer.standby.branches);
    }
    for (std::size_t i = 0; i < params.size(); ++i) std::swap(params[i], *parameter_standby[i]);
    ready = true;
    return {};
  }

  Status stage_resident(const QuantoBlockView& w, ResidentQuanto& into, std::uint64_t after_mark,
                        const std::function<bool()>& cancel) {
    if (auto s = check_quantized(w, config); !s) return s;
    for (std::size_t i = 0; i < w.linears.size(); ++i) {
      if (weights[i].bias.has_value() != !w.linears[i].bias.empty())
        return invalid("resident stage changes bias presence");
    }
    if (after_mark == 0) {
      if (auto s = ctx->synchronize(); !s) return s;
    }
    into.populated = false;
    into.needs_fence = false;
    if (!into.data.empty() || !into.params.empty()) {
      if (into.data.size() != w.linears.size() || into.scale.size() != w.linears.size() ||
          into.bias.size() != w.linears.size() || into.params.size() != w.parameters.size())
        return invalid("resident slot layout does not match this payload");
      for (std::size_t i = 0; i < w.linears.size(); ++i) {
        if (auto s = check_slice(into.data[i], w.linears[i].data.size()); !s) return s;
        if (auto s = check_slice(into.scale[i], w.linears[i].scale.size() * sizeof(float)); !s) return s;
        if (!w.linears[i].bias.empty()) {
          if (auto s = check_slice(into.bias[i], w.linears[i].bias.size() * sizeof(float)); !s) return s;
        }
      }
      for (std::size_t p = 0; p < w.parameters.size(); ++p) {
        if (auto s = check_slice(into.params[p], w.parameters[p].size() * sizeof(float)); !s) return s;
      }
    } else {
      // Standalone callers that pass an empty ResidentQuanto get one contiguous block arena.
      auto arena = ctx->allocate(resident_quanto_bytes(w));
      if (!arena) return std::move(arena).take_error();
      into.arena.emplace(std::move(arena).value());
      auto bound = bind_resident_quanto(w, *into.arena, 0, into);
      if (!bound) return std::move(bound).take_error();
    }
    for (std::size_t i = 0; i < w.linears.size(); ++i) {
      const auto& l = w.linears[i];
      if (auto s = upload_quantized_bytes(into.data[i], std::as_bytes(l.data), after_mark, cancel); !s) return s;
      if (auto s = upload_quantized_bytes(into.scale[i], std::as_bytes(l.scale), after_mark, cancel); !s) return s;
      if (!l.bias.empty()) {
        if (auto s = upload_quantized_bytes(into.bias[i], std::as_bytes(l.bias), after_mark, cancel); !s) return s;
      }
    }
    for (std::size_t p = 0; p < w.parameters.size(); ++p) {
      if (auto s = upload_quantized_bytes(into.params[p], std::as_bytes(w.parameters[p]), after_mark, cancel); !s)
        return s;
    }
    into.populated = true;
    into.needs_fence = true;
    return {};
  }

  Status activate_resident(ResidentQuanto& from) {
    if (!from.populated) return invalid("the resident payload is not staged");
    if (from.needs_fence) {
      if (auto s = ctx->fence_uploads(); !s) return s;
      from.needs_fence = false;
    }
    ready = false;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      auto& layer = weights[i];
      const auto& target = act == DType::F32 ? *quanto_bf16 : layer.weight;
      auto d = op_desc(ZETHUS_OP_DEQUANT_INT8, DType::BF16, layer.out, layer.in);
      d.aux_dtype = ltx25::detail::code(DType::F32);
      if (auto s = run_op(d, {from.data[i], from.scale[i], {&target, 0}}); !s) return s;
      if (act == DType::F32) {
        if (auto s = convert_rows({&target, 0}, DType::BF16, {&layer.weight, 0}, DType::F32, layer.out, layer.in); !s) return s;
      }
      if (layer.bias) {
        if (auto s = convert_rows(from.bias[i], DType::F32, {&*layer.bias, 0}, DType::F32, 1, layer.out); !s) return s;
        if (layer.bias_act) {
          if (auto s = convert_rows({&*layer.bias, 0}, DType::F32, {&*layer.bias_act, 0}, act, 1, layer.out); !s) return s;
        }
      }
      layer.branches.swap(layer.standby.branches);
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
      const std::uint64_t elements = params[i].size_bytes() / sizeof(float);
      if (auto s = convert_rows(from.params[i], DType::F32, {&params[i], 0}, DType::F32, 1, elements); !s) return s;
    }
    ready = true;
    return {};
  }

  Status refill(const BlockWeights& w) {
    if (prefetched) return invalid("cannot refill while a quanto prefetch is waiting");
    if (auto s = check_weights(w, config); !s) return s;
    const auto ls = layers(w);
    for (std::size_t i = 0; i < ls.size(); ++i) {
      if (weights[i].bias.has_value() != !ls[i]->bias.empty()) return invalid("refill changes bias presence");
    }
    if (auto s = ctx->synchronize(); !s) return s;
    ready = false;
    for (std::size_t i = 0; i < ls.size(); ++i) {
      if (auto s = upload_into(weights[i].weight, act, ls[i]->weight); !s) return s;
      if (weights[i].bias) {
        if (auto s = upload_into(*weights[i].bias, DType::F32, ls[i]->bias); !s) return s;
        if (weights[i].bias_act) {
          if (auto s = upload_into(*weights[i].bias_act, act, ls[i]->bias); !s) return s;
        }
      }
    }
    const auto vs = vectors(w);
    for (std::size_t i = 0; i < vs.size(); ++i) {
      if (auto s = upload_into(params[i], DType::F32, *vs[i]); !s) return s;
    }
    if (auto s = ctx->synchronize(); !s) return s;
    ready = true;
    return {};
  }

  Status set_adapters(std::uint32_t linear_index, std::span<const ltx25::LowRankFactors> factors) {
    if (linear_index >= weights.size()) return invalid("adapter linear index out of range");
    auto& layer = weights[linear_index];
    const std::string what = strf("Wan 2.2 block linear %u", linear_index);
    // Both sets, so the branch is live now and survives the next activation swap: the
    // fill checks every factor against the layer before either set is written (a
    // synchronous fill to the standby set, queued behind a fresh mark).
    if (auto s = refill_branches(layer, what, factors); !s) return s;
    auto mark = ctx->mark();
    if (!mark) return std::move(mark).take_error();
    if (auto s = prefetch_branches(layer, what, factors, *mark); !s) return s;
    return {};
  }

  Status centered_norm(bool affine) {
    const std::uint64_t D = config.dim;
    if (auto s = convert_rows({&buf(X), 0}, act, {&buf(Wide), 0}, DType::F32, tokens, D); !s) return s;
    GemmShape mean;
    mean.m = static_cast<std::int64_t>(tokens); mean.n = 1; mean.k = config.dim;
    mean.lda = config.dim; mean.ldb = mean.ldc = 1;
    if (auto s = gemm(mean, {&buf(Wide), 0}, {&*mean_column, 0}, {&buf(Mean), 0}); !s) return s;
    GemmShape subtract;
    subtract.m = static_cast<std::int64_t>(tokens); subtract.n = config.dim; subtract.k = 1;
    subtract.lda = 1; subtract.ldb = subtract.ldc = config.dim; subtract.alpha = -1; subtract.beta = 1;
    if (auto s = gemm(subtract, {&buf(Mean), 0}, {&*ones_row, 0}, {&buf(Wide), 0}); !s) return s;
    auto d = op_desc(ZETHUS_OP_ROW_NORM, DType::F32, tokens, D);
    d.flags = ZETHUS_ROWNORM_RMS; d.eps = config.eps;
    if (affine) {
      d.flags |= ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT;
      d.aux_dtype = ltx25::detail::code(DType::F32);
      if (auto s = run_op(d, {{&buf(Wide), 0}, {&buf(Wide), 0}, {&params[2], 0}, {&params[3], 0}}); !s) return s;
    } else {
      if (auto s = run_op(d, {{&buf(Wide), 0}, {&buf(Wide), 0}}); !s) return s;
    }
    return convert_rows({&buf(Wide), 0}, DType::F32, {&buf(Norm), 0}, act, tokens, D);
  }

  Status binary(zethus_op_kind kind, DType type, const host::Buffer& a, const host::Buffer& b,
                const host::Buffer& dst, std::uint64_t rows, std::uint64_t cols) {
    return run_op(op_desc(kind, type, rows, cols), {{&a, 0}, {&b, 0}, {&dst, 0}});
  }

  Status rope(const host::Buffer& x) {
    GemmShape g;
    g.m = static_cast<std::int64_t>(tokens * heads); g.n = g.k = 128;
    g.a = g.b = g.c = act; g.lda = g.ldb = g.ldc = 128;
    if (auto s = gemm(g, {&x, 0}, {&*exchange, 0}, {&buf(Swap), 0}); !s) return s;
    if (auto s = binary(ZETHUS_OP_MUL, act, x, *cos_ext, x, tokens, config.dim); !s) return s;
    if (auto s = binary(ZETHUS_OP_MUL, act, buf(Swap), *sin_ext, buf(Swap), tokens, config.dim); !s) return s;
    return binary(ZETHUS_OP_ADD, act, x, buf(Swap), x, tokens, config.dim);
  }

  Status checkpoint(const std::function<bool()>& cancel) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "Wan 2.2 block: cancelled");
    return {};
  }

  Status attention(bool self, const std::function<bool()>& cancel) {
    const std::uint64_t T = tokens, Tk = self ? T : geometry.context_tokens, D = config.dim, a = act_bytes();
    const auto base = self ? 0u : 4u;
    const auto& source = self ? buf(Norm) : buf(Context);
    if (auto s = linear(weights[base], buf(Norm), T, buf(Q), act); !s) return s;
    if (auto s = linear(weights[base + 1], source, Tk, buf(K), act); !s) return s;
    if (auto s = linear(weights[base + 2], source, Tk, buf(V), act); !s) return s;
    // FULL-DIM RMSNorm before either the adjacent RoPE or the head-major view.
    if (auto s = rms_weighted(buf(Q), T, D, params[self ? 0 : 4]); !s) return s;
    if (auto s = rms_weighted(buf(K), Tk, D, params[self ? 1 : 5]); !s) return s;
    if (self) {
      if (auto s = rope(buf(Q)); !s) return s;
      if (auto s = rope(buf(K)); !s) return s;
    }
    if (options.flash_attn) {
      // ABI 1.4's FLASH_ATTN in place of the split, the score GEMMs, the softmax, the values and the merge. The rope'd q and k already
      // stand token-major [rows, heads * 128] (the kernel's layout), so the kernel reads them where they are; plain merge semantics, no
      // LTX attention gate.
      if (auto s = checkpoint(cancel); !s) return s;
      auto d = op_desc(ZETHUS_OP_FLASH_ATTN, act, T, 0);
      d.heads = heads;
      d.head_dim = 128;
      // exp2 instead of exp: the scale carries log2(e), computed in double and rounded to float32 once (the ABI's rule)
      d.scalar = static_cast<float>(std::numbers::log2e / std::sqrt(128.0));
      d.attn_batch = 1;
      d.attn_key_rows = Tk;
      if (auto s = run_op(d, {{&buf(Q), 0}, {&buf(K), 0}, {&buf(V), 0}, {&buf(Core), 0}, {&buf(Vt), 0}}); !s) return s;
      return linear(weights[base + 3], buf(Core), T, buf(Out), act);
    }
    if (auto s = heads_split(buf(Q), buf(Qh), T, nullptr, nullptr); !s) return s;
    if (auto s = heads_split(buf(K), buf(Kh), Tk, nullptr, nullptr); !s) return s;
    if (auto s = heads_split(buf(V), buf(Vh), Tk, nullptr, nullptr); !s) return s;
    const auto chunk = score_rows(T, Tk);
    const auto& probability = act == DType::F32 ? buf(Scores) : buf(Probs);
    for (std::uint64_t q0 = 0; q0 < T; q0 += chunk) {
      if (auto s = checkpoint(cancel); !s) return s;
      const auto rows = std::min(chunk, T - q0);
      GemmShape scores;
      scores.m = static_cast<std::int64_t>(rows); scores.n = static_cast<std::int64_t>(Tk); scores.k = 128;
      scores.batch = heads; scores.trans_b = true; scores.a = scores.b = act; scores.c = DType::F32;
      scores.lda = scores.ldb = 128; scores.ldc = static_cast<std::int64_t>(Tk);
      scores.stride_a = static_cast<std::int64_t>(T * 128); scores.stride_b = static_cast<std::int64_t>(Tk * 128);
      scores.stride_c = static_cast<std::int64_t>(rows * Tk); scores.alpha = 1.0 / std::sqrt(128.0);
      if (auto s = gemm(scores, {&buf(Qh), q0 * 128 * a}, {&buf(Kh), 0}, {&buf(Scores), 0}); !s) return s;
      auto sm = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, heads * rows, Tk);
      if (act != DType::F32) { sm.flags = ZETHUS_SOFTMAX_OUTPUT_AUX; sm.aux_dtype = ltx25::detail::code(act); }
      if (auto s = run_op(sm, {{&buf(Scores), 0}, {&probability, 0}}); !s) return s;
      GemmShape values;
      values.m = static_cast<std::int64_t>(rows); values.n = 128; values.k = static_cast<std::int64_t>(Tk);
      values.batch = heads; values.a = values.b = values.c = act;
      values.lda = static_cast<std::int64_t>(Tk); values.ldb = values.ldc = 128;
      values.stride_a = static_cast<std::int64_t>(rows * Tk); values.stride_b = static_cast<std::int64_t>(Tk * 128);
      values.stride_c = static_cast<std::int64_t>(T * 128);
      if (auto s = gemm(values, {&probability, 0}, {&buf(Vh), 0}, {&buf(Ctxh), q0 * 128 * a}); !s) return s;
    }
    auto merge = op_desc(ZETHUS_OP_HEADS_MERGE, act, T, 0);
    merge.heads = heads; merge.head_dim = 128;  // plain merge: NO LTX attention gate
    if (auto s = run_op(merge, {{&buf(Ctxh), 0}, {&buf(Core), 0}}); !s) return s;
    return linear(weights[base + 3], buf(Core), T, buf(Out), act);
  }

  Status run(host::BufferRef x, host::BufferRef e, host::BufferRef context, host::BufferRef output,
             const std::function<bool()>& cancel) {
    if (!ready) return invalid("weights are not ready; a complete refill is required");
    for (const auto& s : {check_ref(x, tokens * config.dim, act), check_ref(e, std::uint64_t{6} * config.dim, DType::F32),
                          check_ref(context, std::uint64_t{geometry.context_tokens} * config.dim, act),
                          check_ref(output, tokens * config.dim, act)}) { if (!s) return s; }
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = convert_rows(x, act, {&buf(X), 0}, act, tokens, config.dim); !s) return s;
    if (auto s = convert_rows(context, act, {&buf(Context), 0}, act, geometry.context_tokens, config.dim); !s) return s;
    if (auto s = convert_rows(e, DType::F32, {&buf(Time), 0}, DType::F32, 6, config.dim); !s) return s;
    if (auto s = binary(ZETHUS_OP_ADD, DType::F32, buf(Time), params[6], buf(Time), 6, config.dim); !s) return s;
    if (auto s = centered_norm(false); !s) return s;
    if (auto s = modulate(buf(Norm), buf(Norm), 0, tokens, config.dim, false, buf(Time), 1, 0); !s) return s;
    if (auto s = attention(true, cancel); !s) return s;
    if (auto s = gated_residual(buf(X), buf(Out), 0, tokens, config.dim, buf(Time), 2); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = centered_norm(true); !s) return s;
    if (auto s = attention(false, cancel); !s) return s;
    if (auto s = binary(ZETHUS_OP_ADD, act, buf(X), buf(Out), buf(X), tokens, config.dim); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = centered_norm(false); !s) return s;
    if (auto s = modulate(buf(Norm), buf(Norm), 0, tokens, config.dim, false, buf(Time), 4, 3); !s) return s;
    if (auto s = linear(weights[8], buf(Norm), tokens, buf(Up), act); !s) return s;
    if (auto s = gelu(buf(Up), tokens, config.ffn_dim); !s) return s;
    if (auto s = linear(weights[9], buf(Up), tokens, buf(Out), act); !s) return s;
    if (auto s = gated_residual(buf(X), buf(Out), 0, tokens, config.dim, buf(Time), 5); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    // The only write to caller output, after every cancellable stage succeeded.
    return convert_rows({&buf(X), 0}, act, output, act, tokens, config.dim);
  }
};

Wan22Block::Wan22Block(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22Block::Wan22Block(Wan22Block&&) noexcept = default;
Wan22Block& Wan22Block::operator=(Wan22Block&&) noexcept = default;
Wan22Block::~Wan22Block() = default;

Result<Wan22Block> Wan22Block::create(host::Context& context, const BlockWeights& weights,
                                      models::wan22::BlockConfig config, BlockGeometry geometry, BlockOptions options) {
  if (auto s = check_geometry(config, geometry, options); !s) return std::move(s).take_error();
  if (auto s = check_weights(weights, config); !s) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, config, geometry, options);
  if (auto s = impl->initialize(weights); !s) return std::move(s).take_error();
  return Wan22Block(std::move(impl));
}

Result<Wan22Block> Wan22Block::create_quantized(host::Context& context, const QuantoBlockView& weights,
                                               models::wan22::BlockConfig config, BlockGeometry geometry, BlockOptions options,
                                               const std::function<bool()>& cancel) {
  if (auto s = check_geometry(config, geometry, options); !s) return std::move(s).take_error();
  if (auto s = check_quantized(weights, config); !s) return std::move(s).take_error();
  if (cancel && cancel()) return make_error(Errc::Cancelled, "Wan quanto block: cancelled before allocation");
  auto impl = std::make_unique<Impl>(context, config, geometry, options);
  if (auto s = impl->initialize_quantized(weights, cancel); !s) return std::move(s).take_error();
  return Wan22Block(std::move(impl));
}

Status Wan22Block::prefetch_quantized(const QuantoBlockView& weights, std::uint64_t after_mark,
                                     const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from block");
  auto status = impl_->prefetch_quantized(weights, after_mark, cancel);
  if (!status) (void)impl_->ctx->synchronize();
  return status;
}

Status Wan22Block::activate_prefetched() {
  if (!impl_) return invalid("moved-from block");
  auto status = impl_->activate_prefetched();
  if (!status) (void)impl_->ctx->synchronize();
  return status;
}

Status Wan22Block::stage_resident(const QuantoBlockView& weights, ResidentQuanto& into, std::uint64_t after_mark,
                                  const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from block");
  auto status = impl_->stage_resident(weights, into, after_mark, cancel);
  if (!status) (void)impl_->ctx->synchronize();
  return status;
}

Status Wan22Block::activate_resident(ResidentQuanto& from) {
  if (!impl_) return invalid("moved-from block");
  auto status = impl_->activate_resident(from);
  if (!status) (void)impl_->ctx->synchronize();
  return status;
}

Status Wan22Block::set_adapters(std::uint32_t linear_index, std::span<const ltx25::LowRankFactors> factors) {
  if (!impl_) return invalid("moved-from block");
  auto status = impl_->set_adapters(linear_index, factors);
  if (!status) (void)impl_->ctx->synchronize();
  return status;
}

Status Wan22Block::refill(const BlockWeights& weights) {
  if (!impl_) return invalid("moved-from block");
  return impl_->refill(weights);
}

Status Wan22Block::forward_device(host::BufferRef x, host::BufferRef shared_time, host::BufferRef context,
                                  host::BufferRef output, const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from block");
  auto s = impl_->run(x, shared_time, context, output, cancel);
  if (!s) {
    // Even an error from an OpGate can leave an operation queued. Preserve its error, drain before scratch reuse.
    (void)impl_->ctx->synchronize();
    auto e = std::move(s).take_error();
    return impl_->stage_error("forward", std::move(e));
  }
  return {};
}

Result<std::vector<float>> Wan22Block::forward(std::span<const float> x, std::span<const float> shared_time,
                                               std::span<const float> context, const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from block");
  if (x.size() != impl_->tokens * impl_->config.dim || shared_time.size() != std::uint64_t{6} * impl_->config.dim ||
      context.size() != std::uint64_t{impl_->geometry.context_tokens} * impl_->config.dim) return invalid("host input extent mismatch");
  if (!impl_->ready) return invalid("weights are not ready; a complete refill is required");
  if (auto s = impl_->checkpoint(cancel); !s) return std::move(s).take_error();
  auto xb = impl_->upload_new(impl_->act, x);
  if (!xb) return std::move(xb).take_error();
  auto eb = impl_->upload_new(DType::F32, shared_time);
  if (!eb) return std::move(eb).take_error();
  auto cb = impl_->upload_new(impl_->act, context);
  if (!cb) return std::move(cb).take_error();
  auto out = impl_->ctx->allocate(x.size() * impl_->act_bytes());
  if (!out) return std::move(out).take_error();
  auto s = forward_device({&xb.value(), 0}, {&eb.value(), 0}, {&cb.value(), 0}, {&out.value(), 0}, cancel);
  if (!s) return std::move(s).take_error();
  if (auto sync = impl_->ctx->synchronize(); !sync) return std::move(sync).take_error();
  std::vector<std::byte> bytes(x.size() * impl_->act_bytes());
  if (auto download = impl_->ctx->download(out.value(), 0, bytes); !download) return std::move(download).take_error();
  return ltx25::detail::decode(impl_->act, bytes);
}

}  // namespace zethus::wan22
