#include "zethus/core/wan22_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>

#include "ltx25_stage_ops.hpp"

namespace zethus::wan22 {
namespace {
using ltx25::detail::GemmShape;
using ltx25::detail::LinearDevice;
using ltx25::detail::StageOps;
using models::wan22::LinearWeights;
constexpr std::uint64_t kMaxElements = 0x7fffffff;

Error invalid(const char* what) { return make_error(Errc::InvalidArgument, std::string("Wan 2.2 model: ") + what); }
bool product(std::uint64_t a, std::uint64_t b) { return a != 0 && b != 0 && a <= kMaxElements / b; }
bool finite(std::span<const float> v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
std::array<const LinearWeights*, 7> layers(const ModelWeights& w) {
  return {&w.patch, &w.time_in, &w.time_out, &w.time_projection, &w.text_in, &w.text_out, &w.head};
}
ltx25::BlockOptions stage_options(const BlockOptions& o) {
  ltx25::BlockOptions s;
  s.score_budget_elements = o.score_budget_elements;
  s.gemm_implementation = o.gemm_implementation;
  s.flash_attn = o.flash_attn;
  return s;
}
Status check_geometry(const ModelConfig& c, const ModelGrid& g, const BlockOptions& o) {
  const auto& b = c.block;
  if (b.dim == 0 || b.dim > 5120 || b.ffn_dim == 0 || b.ffn_dim > 13824 || b.num_heads == 0 ||
      b.dim % b.num_heads != 0 || b.head_dim() != 128 || !std::isfinite(b.eps) || b.eps <= 0 ||
      c.blocks == 0 || c.blocks > 40 || c.text_dim == 0 || c.text_dim > 4096 || c.text_tokens == 0 ||
      c.text_tokens > 512 || c.frequency_dim == 0 || c.frequency_dim > 256 || c.frequency_dim % 2 != 0)
    return invalid("invalid model configuration");
  if (g.height % 2 != 0 || g.width % 2 != 0 || !product(g.frames, g.height) ||
      !product(std::uint64_t{g.frames} * g.height, g.width)) return invalid("empty, odd or overflowing latent grid");
  const std::uint64_t pixels = std::uint64_t{g.frames} * g.height * g.width, t = pixels / 4;
  const auto keys = std::max<std::uint64_t>(t, c.text_tokens);
  if (!product(pixels, 36) || !product(t, b.dim) || !product(t, b.ffn_dim) || !product(keys, b.dim) ||
      !product(b.dim, b.dim) || !product(b.dim, b.ffn_dim) || !product(b.dim, 6 * b.dim) ||
      !product(c.text_tokens, c.text_dim) || !product(b.num_heads, keys))
    return invalid("device extent exceeds 2^31-1 elements");
  if (o.score_budget_elements < std::uint64_t{b.num_heads} * keys || o.score_budget_elements > kMaxElements)
    return invalid("score budget must fit one query row and be <= 2^31-1");
  if (o.activation != DType::F32 && o.activation != DType::BF16)
    return invalid("activation must be F32 or BF16");
  return {};
}
Status check_weights(const ModelWeights& w, const ModelConfig& c) {
  const auto d = c.block.dim;
  const std::array<std::uint32_t, 7> outs{d, d, d, 6 * d, d, d, 64};
  const std::array<std::uint32_t, 7> ins{144, c.frequency_dim, d, d, c.text_dim, d, d};
  const auto ls = layers(w);
  for (std::size_t i = 0; i < ls.size(); ++i) {
    const auto& l = *ls[i];
    if (l.out != outs[i] || l.in != ins[i] || l.weight.size() != std::uint64_t{outs[i]} * ins[i] ||
        l.bias.size() != outs[i] || !finite(l.weight) || !finite(l.bias))
      return invalid("global linear weight/bias shape or finite-value mismatch");
  }
  if (w.head_modulation.size() != std::uint64_t{2} * d || !finite(w.head_modulation))
    return invalid("head modulation shape or finite-value mismatch");
  return {};
}
Status check_ref(host::BufferRef r, std::uint64_t elements) {
  const auto bytes = elements * sizeof(float);
  if (r.buffer == nullptr || r.buffer->raw() == 0 || r.offset_bytes % sizeof(float) != 0 ||
      r.offset_bytes > r.buffer->size_bytes() || bytes > r.buffer->size_bytes() - r.offset_bytes)
    return invalid("device buffer extent/offset mismatch");
  return {};
}
Status checkpoint(const std::function<bool()>& cancel) {
  if (cancel && cancel()) return make_error(Errc::Cancelled, "Wan 2.2 model: cancelled");
  return {};
}
}

struct Wan22Model::Impl : StageOps {
  ModelConfig config;
  ModelGrid grid, patch_grid;
  ModelDeviceBlockFn block;
  std::uint64_t tokens;
  DType block_act;
  std::vector<LinearDevice> weights;
  std::optional<host::Buffer> head_modulation, mean_column, ones_row, head_ones;
  enum Slot : std::size_t {
    Packed, RawText, Sinusoid, TimeHidden, E, TimeActivated, Time, TextHidden, Context,
    X, Next, Wide, Mean, Norm, HeadTable, Patches, Published, HostPacked, HostText,
    BlockX, BlockNext, BlockContext, Count
  };
  std::array<std::optional<host::Buffer>, Count> scratch;
  std::vector<float> packed_host, text_host, patches_host;

  Impl(host::Context& ctx, ModelConfig c, ModelGrid g, ModelDeviceBlockFn fn, const BlockOptions& o)
      : StageOps(ctx, DType::F32, stage_options(o), c.block.num_heads, 128, c.block.eps, "Wan 2.2 model"),
        config(c), grid(g), patch_grid{g.frames, g.height / 2, g.width / 2}, block(std::move(fn)),
        tokens(std::uint64_t{g.frames} * (g.height / 2) * (g.width / 2)), block_act(o.activation) {}
  ~Impl() { (void)ctx->synchronize(); }
  const host::Buffer& buf(Slot s) const { return *scratch[s]; }

  Status initialize(const ModelWeights& w) {
    for (const auto* l : layers(w)) {
      auto b = upload_new(DType::F32, l->weight);
      if (!b) return std::move(b).take_error();
      LinearDevice device{std::move(b).value(), std::nullopt, std::nullopt, l->out, l->in, 0};
      if (auto s = attach_bias(device, "global projection", l->bias); !s) return s;
      weights.push_back(std::move(device));
    }
    const std::uint64_t d = config.block.dim, t = tokens, n = config.text_tokens;
    const std::array<std::uint64_t, BlockX> elements{
        t * 144, n * config.text_dim, config.frequency_dim, d, d, d, 6 * d, n * d, n * d,
        t * d, t * d, t * d, t, t * d, 2 * d, t * 64, t * 64, t * 144, n * config.text_dim};
    for (std::size_t i = 0; i < BlockX; ++i) {
      auto b = ctx->allocate(std::max<std::uint64_t>(elements[i] * sizeof(float), 16));
      if (!b) return std::move(b).take_error();
      scratch[i].emplace(std::move(b).value());
    }
    if (block_act == DType::BF16) {
      for (const auto& [slot_id, count] : {std::pair{BlockX, t * d}, std::pair{BlockNext, t * d},
                                           std::pair{BlockContext, n * d}}) {
        auto b = ctx->allocate(std::max<std::uint64_t>(count * dtype_size(DType::BF16), 16));
        if (!b) return std::move(b).take_error();
        scratch[slot_id].emplace(std::move(b).value());
      }
    }
    for (const auto& pair : {
             std::pair{&head_modulation, w.head_modulation},
             std::pair{&mean_column, std::vector<float>(config.block.dim, 1.0f / static_cast<float>(config.block.dim))},
             std::pair{&ones_row, std::vector<float>(config.block.dim, 1.0f)},
             std::pair{&head_ones, std::vector<float>(2, 1.0f)}}) {
      auto b = upload_new(DType::F32, pair.second);
      if (!b) return std::move(b).take_error();
      pair.first->emplace(std::move(b).value());
    }
    packed_host.resize(static_cast<std::size_t>(t * 144));
    text_host.resize(static_cast<std::size_t>(n * config.text_dim));
    patches_host.resize(static_cast<std::size_t>(t * 64));
    return ctx->synchronize();
  }

  Status silu(const host::Buffer& source, const host::Buffer& destination) {
    auto d = op_desc(ZETHUS_OP_HEADS_MERGE, DType::F32, config.block.dim, 0);
    d.heads = d.head_dim = 1;
    d.flags = ZETHUS_HEADS_MERGE_GATE;
    d.aux_dtype = ltx25::detail::code(DType::F32);
    d.scalar = 1;
    return run_op(d, {{&source, 0}, {&destination, 0}, {&source, 0}});
  }

  Status centered_norm(const host::Buffer& x) {
    const auto d = config.block.dim;
    if (auto s = convert_rows({&x, 0}, DType::F32, {&buf(Wide), 0}, DType::F32, tokens, d); !s) return s;
    GemmShape mean;
    mean.m = static_cast<std::int64_t>(tokens); mean.n = 1; mean.k = d;
    mean.lda = d; mean.ldb = mean.ldc = 1;
    if (auto s = gemm(mean, {&buf(Wide), 0}, {&*mean_column, 0}, {&buf(Mean), 0}); !s) return s;
    GemmShape subtract;
    subtract.m = static_cast<std::int64_t>(tokens); subtract.n = d; subtract.k = 1;
    subtract.lda = 1; subtract.ldb = subtract.ldc = d; subtract.alpha = -1; subtract.beta = 1;
    if (auto s = gemm(subtract, {&buf(Mean), 0}, {&*ones_row, 0}, {&buf(Wide), 0}); !s) return s;
    auto norm = op_desc(ZETHUS_OP_ROW_NORM, DType::F32, tokens, d);
    norm.flags = ZETHUS_ROWNORM_RMS; norm.eps = config.block.eps;
    if (auto s = run_op(norm, {{&buf(Wide), 0}, {&buf(Wide), 0}}); !s) return s;
    return convert_rows({&buf(Wide), 0}, DType::F32, {&buf(Norm), 0}, DType::F32, tokens, d);
  }

  Status run(host::BufferRef packed, host::BufferRef text, std::int64_t timestep,
             host::BufferRef output, const std::function<bool()>& cancel) {
    if (timestep < 0 || timestep > 1000) return invalid("integer timestep must be in 0..1000");
    for (const auto& s : {check_ref(packed, tokens * 144), check_ref(text, std::uint64_t{config.text_tokens} * config.text_dim),
                          check_ref(output, tokens * 64)}) { if (!s) return s; }
    if (auto s = checkpoint(cancel); !s) return s;
    auto sinusoid = models::wan22::timestep_embedding(config.frequency_dim, timestep);
    if (!sinusoid) return std::move(sinusoid).take_error();
    if (auto s = ctx->upload(buf(Sinusoid), 0, std::as_bytes(std::span<const float>(*sinusoid))); !s) return s;
    if (auto s = convert_rows(packed, DType::F32, {&buf(Packed), 0}, DType::F32, tokens, 144); !s) return s;
    if (auto s = convert_rows(text, DType::F32, {&buf(RawText), 0}, DType::F32, config.text_tokens, config.text_dim); !s) return s;
    if (auto s = linear(weights[1], buf(Sinusoid), 1, buf(TimeHidden), DType::F32); !s) return s;
    if (auto s = silu(buf(TimeHidden), buf(TimeActivated)); !s) return s;
    if (auto s = linear(weights[2], buf(TimeActivated), 1, buf(E), DType::F32); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = silu(buf(E), buf(TimeActivated)); !s) return s;
    if (auto s = linear(weights[3], buf(TimeActivated), 1, buf(Time), DType::F32); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = linear(weights[4], buf(RawText), config.text_tokens, buf(TextHidden), DType::F32); !s) return s;
    if (auto s = gelu(buf(TextHidden), config.text_tokens, config.block.dim); !s) return s;
    if (auto s = linear(weights[5], buf(TextHidden), config.text_tokens, buf(Context), DType::F32); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = linear(weights[0], buf(Packed), tokens, buf(X), DType::F32); !s) return s;
    const bool bf16_blocks = block_act == DType::BF16;
    const Slot context_slot = bf16_blocks ? BlockContext : Context;
    Slot current = bf16_blocks ? BlockX : X;
    Slot next = bf16_blocks ? BlockNext : Next;
    if (bf16_blocks) {
      if (auto s = convert_rows({&buf(Context), 0}, DType::F32, {&buf(BlockContext), 0}, DType::BF16,
                                config.text_tokens, config.block.dim); !s)
        return s;
      if (auto s = convert_rows({&buf(X), 0}, DType::F32, {&buf(BlockX), 0}, DType::BF16,
                                tokens, config.block.dim); !s)
        return s;
    }
    for (std::uint32_t index = 0; index < config.blocks; ++index) {
      if (auto s = checkpoint(cancel); !s) return s;
      if (auto s = block(index, patch_grid, {&buf(current), 0}, {&buf(Time), 0}, {&buf(context_slot), 0},
                         {&buf(next), 0}, cancel); !s)
        return s;
      std::swap(current, next);
    }
    if (bf16_blocks) {
      if (auto s = convert_rows({&buf(current), 0}, DType::BF16, {&buf(X), 0}, DType::F32,
                                tokens, config.block.dim); !s)
        return s;
      current = X;
    }
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = centered_norm(buf(current)); !s) return s;
    GemmShape duplicate;
    duplicate.m = 2; duplicate.n = config.block.dim; duplicate.k = 1;
    duplicate.lda = 1; duplicate.ldb = duplicate.ldc = config.block.dim;
    if (auto s = gemm(duplicate, {&*head_ones, 0}, {&buf(E), 0}, {&buf(HeadTable), 0}); !s) return s;
    if (auto s = run_op(op_desc(ZETHUS_OP_ADD, DType::F32, 2, config.block.dim),
                        {{&buf(HeadTable), 0}, {&*head_modulation, 0}, {&buf(HeadTable), 0}}); !s) return s;
    if (auto s = modulate(buf(Norm), buf(Norm), 0, tokens, config.block.dim, false, buf(HeadTable), 1, 0); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    if (auto s = linear(weights[6], buf(Norm), tokens, buf(Patches), DType::F32); !s) return s;
    if (auto s = ctx->synchronize(); !s) return s;
    if (auto s = checkpoint(cancel); !s) return s;
    // GEMM publication cannot return an OpGate cancellation after writing the caller's output.
    GemmShape publish;
    publish.m = publish.k = 1; publish.n = static_cast<std::int64_t>(tokens * 64);
    publish.lda = 1; publish.ldb = publish.ldc = publish.n;
    return gemm(publish, {&*head_ones, 0}, {&buf(Patches), 0}, output);
  }

  void pack(std::span<const float> input) {
    for (std::uint32_t f = 0; f < grid.frames; ++f) {
      for (std::uint32_t y = 0; y < patch_grid.height; ++y) {
        for (std::uint32_t x = 0; x < patch_grid.width; ++x) {
          const auto row = (std::uint64_t{f} * patch_grid.height + y) * patch_grid.width + x;
          for (std::uint32_t c = 0; c < 36; ++c) {
            for (std::uint32_t dy = 0; dy < 2; ++dy) {
              for (std::uint32_t dx = 0; dx < 2; ++dx) {
                const auto source = ((std::uint64_t{c} * grid.frames + f) * grid.height + y * 2 + dy) * grid.width + x * 2 + dx;
                packed_host[static_cast<std::size_t>(row * 144 + c * 4 + dy * 2 + dx)] = input[static_cast<std::size_t>(source)];
              }
            }
          }
        }
      }
    }
  }
};

Wan22Model::Wan22Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22Model::Wan22Model(Wan22Model&&) noexcept = default;
Wan22Model& Wan22Model::operator=(Wan22Model&&) noexcept = default;
Wan22Model::~Wan22Model() = default;

Result<Wan22Model> Wan22Model::create(host::Context& context, const ModelWeights& weights,
                                      ModelConfig config, ModelGrid grid, ModelDeviceBlockFn block, BlockOptions options) {
  if (context.raw() == nullptr || !block) return invalid("missing context or block callback");
  if (auto s = check_geometry(config, grid, options); !s) return std::move(s).take_error();
  if (auto s = check_weights(weights, config); !s) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, config, grid, std::move(block), options);
  if (auto s = impl->initialize(weights); !s) return std::move(s).take_error();
  return Wan22Model(std::move(impl));
}

Status Wan22Model::forward_device(host::BufferRef packed_input, host::BufferRef padded_raw_text,
                                  std::int64_t timestep, host::BufferRef output, const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from model");
  auto s = impl_->run(packed_input, padded_raw_text, timestep, output, cancel);
  if (!s) {
    (void)impl_->ctx->synchronize();
    return impl_->stage_error("forward", std::move(s).take_error());
  }
  return {};
}

Result<std::vector<float>> Wan22Model::forward(std::span<const float> input, std::span<const float> text,
                                               std::int64_t timestep, const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from model");
  auto& p = *impl_;
  if (input.size() != p.tokens * 144 || text.size() % p.config.text_dim != 0 ||
      text.size() / p.config.text_dim > p.config.text_tokens || !finite(input) || !finite(text) ||
      timestep < 0 || timestep > 1000) return invalid("host input/text extent, finite value or timestep mismatch");
  if (auto s = checkpoint(cancel); !s) return std::move(s).take_error();
  p.pack(input);
  std::fill(p.text_host.begin(), p.text_host.end(), 0.0f);
  std::copy(text.begin(), text.end(), p.text_host.begin());
  if (auto s = p.ctx->upload(p.buf(Impl::HostPacked), 0, std::as_bytes(std::span<const float>(p.packed_host))); !s)
    return std::move(s).take_error();
  if (auto s = p.ctx->upload(p.buf(Impl::HostText), 0, std::as_bytes(std::span<const float>(p.text_host))); !s)
    return std::move(s).take_error();
  if (auto s = forward_device({&p.buf(Impl::HostPacked), 0}, {&p.buf(Impl::HostText), 0}, timestep, {&p.buf(Impl::Published), 0}, cancel); !s)
    return std::move(s).take_error();
  if (auto s = p.ctx->synchronize(); !s) return std::move(s).take_error();
  if (auto s = p.ctx->download(p.buf(Impl::Published), 0, std::as_writable_bytes(std::span<float>(p.patches_host))); !s)
    return std::move(s).take_error();
  if (auto s = checkpoint(cancel); !s) return std::move(s).take_error();
  return models::wan22::unpatchify(p.grid, p.patches_host);
}

}
