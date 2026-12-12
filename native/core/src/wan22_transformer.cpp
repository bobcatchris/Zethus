#include "zethus/core/wan22_transformer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/wan22_weights.hpp"
#include "zethus/models/wan22_checkpoint.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::wan22 {
namespace {
constexpr std::uint64_t kMaxElements = 0x7fffffff;
Error invalid(const char* what) {
  return make_error(Errc::InvalidArgument, std::string("Wan 2.2 transformer: ") + what);
}
bool valid_expert(Component expert) { return expert == Component::High || expert == Component::Low; }
std::size_t slot(Component expert) { return expert == Component::High ? 0 : 1; }
bool product(std::uint64_t a, std::uint64_t b) { return a != 0 && b != 0 && a <= kMaxElements / b; }
Status checkpoint(const std::function<bool()>& cancel) {
  if (cancel && cancel()) return make_error(Errc::Cancelled, "Wan 2.2 transformer: cancelled");
  return {};
}

// Match Wan22Model's checks here: create must refuse geometry before reading even a
// single payload, rather than discovering it at the subsequent device-global upload.
Status check_geometry(const ModelConfig& c, const ModelGrid& g, const BlockOptions& o) {
  const auto& b = c.block;
  if (b.dim == 0 || b.dim > 5120 || b.ffn_dim == 0 || b.ffn_dim > 13824 || b.num_heads == 0 ||
      b.dim % b.num_heads != 0 || b.head_dim() != 128 || !std::isfinite(b.eps) || b.eps <= 0 ||
      c.blocks == 0 || c.blocks > 40 || c.text_dim == 0 || c.text_dim > 4096 || c.text_tokens == 0 ||
      c.text_tokens > 512 || c.frequency_dim == 0 || c.frequency_dim > 256 || c.frequency_dim % 2 != 0)
    return invalid("invalid model configuration");
  if (g.height % 2 != 0 || g.width % 2 != 0 || !product(g.frames, g.height) ||
      !product(std::uint64_t{g.frames} * g.height, g.width))
    return invalid("empty, odd or overflowing latent grid");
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
}  // namespace

struct Wan22Transformer::Impl {
  host::Context* ctx;
  ModelConfig config;
  ModelGrid grid;
  // Declaration order keeps mappings alive beyond all borrowed views, and destroys
  // models (and their callbacks) before the shared block. The destructor drains first.
  std::array<std::shared_ptr<const MappedFile>, 2> mappings;
  std::array<std::vector<MappedQuantoBlock>, 2> views;
  std::optional<Wan22Block> block;
  std::array<std::optional<Wan22Model>, 2> models;
  // The resident cache (Z-832): one contiguous device arena holding slices for the active
  // expert's quantized payload across all block indices, reused on expert switch with zero
  // per-slice allocations/frees so cancellation teardown stays fast. Every later activation
  // (both CFG legs, every step) decodes directly from device memory.
  std::optional<host::Buffer> resident_arena;
  std::vector<ResidentQuanto> resident;
  std::optional<Component> resident_expert;
  bool resident_usable{false};
  std::uint64_t resident_total_bytes{0};
  std::uint64_t resident_activations{0}, streamed_activations{0};
  struct Identity {
    Component expert;
    std::uint32_t index;
    bool operator==(const Identity&) const = default;
  };
  std::optional<Identity> current, pending;
  const models::AdapterStack* adapters{nullptr};  // borrowed; must outlive this transformer

  Impl(host::Context& context, ModelConfig c, ModelGrid g) : ctx(&context), config(c), grid(g) {}
  ~Impl() { (void)ctx->synchronize(); }

  Status initialize_resident() {
    // One block's standby stream per evaluation is the whole reason this exists: with the
    // cache the host->device traffic of a step drops from ~2x the expert bytes to zero. The
    // budget keeps a margin for the decode workspace and activations on top of the payload;
    // a card that cannot hold it keeps the streamed behaviour unchanged. ZETHUS_WAN22_RESIDENT=0
    // is the diagnostic kill switch. A failed allocation leaves resident_usable false.
    if (const char* gate = std::getenv("ZETHUS_WAN22_RESIDENT"); gate != nullptr && std::strcmp(gate, "0") == 0)
      return {};
    std::uint64_t total_bytes = 0;
    for (const MappedQuantoBlock& view : views[0]) total_bytes += resident_quanto_bytes(view.view());
    constexpr std::uint64_t kMarginBytes = 2ull << 30;
    auto info = ctx->info();
    if (!info || info->total_memory_bytes == 0) return {};
    if (info->free_memory_bytes < total_bytes + kMarginBytes) return {};
    auto arena = ctx->allocate(total_bytes);
    if (!arena) return {};
    resident_arena.emplace(std::move(arena).value());
    resident.resize(config.blocks);
    std::uint64_t cursor = 0;
    for (std::uint32_t b = 0; b < config.blocks; ++b) {
      auto next = bind_resident_quanto(views[0][b].view(), *resident_arena, cursor, resident[b]);
      if (!next) {
        resident.clear();
        resident_arena.reset();
        return {};
      }
      cursor = *next;
    }
    resident_total_bytes = total_bytes;
    resident_usable = true;
    return {};
  }

  // The job's adapters beside one block's ten linears, in Wan22Block slot order. The
  // stack's reachable targets name modules "blocks.N.<stem>"; a module the stack does
  // not hold clears the slot. Applied on every activation (streamed and resident), so
  // streamed weights can never drop the branch and the next block's factors never leak.
  Status apply_adapters(std::uint32_t index) {
    if (adapters == nullptr) return {};
    static constexpr std::array<const char*, 10> stems{
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
        "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};
    for (std::uint32_t i = 0; i < stems.size(); ++i) {
      const std::string module = strf("blocks.%u.%s", index, stems[i]);
      const std::span<const models::AdapterFactors> bound = adapters->layers(module);
      std::vector<ltx25::LowRankFactors> factors;
      factors.reserve(bound.size());
      for (const models::AdapterFactors& f : bound) {
        ltx25::LowRankFactors one;
        one.rank = f.rank;
        one.in_features = f.in_features;
        one.out_features = f.out_features;
        one.storage = f.storage;
        one.factor = f.factor;
        one.a = f.a;
        one.b = f.b;
        factors.push_back(one);
      }
      if (auto s = block->set_adapters(i, factors); !s) return s;
    }
    return {};
  }

  Status activate() {
    const auto next = *pending;
    // The block consumes its pending bit even on activation failure. Invalidate our
    // current identity BEFORE any decode: never run partially decoded/swapped weights.
    pending.reset();
    current.reset();
    if (auto s = block->activate_prefetched(); !s) return s;
    if (auto s = apply_adapters(next.index); !s) return s;
    current = next;
    ++streamed_activations;
    return {};
  }

  Status prefetch(Identity next, std::uint64_t mark, const std::function<bool()>& cancel) {
    if (auto s = block->prefetch_quantized(views[slot(next.expert)][next.index].view(), mark, cancel); !s)
      return s;  // partial copies are drained internally; the block has no pending prefetch
    pending = next;  // set only after the complete prefetch, including its final cancel poll
    return {};
  }

  Status ensure(Identity wanted, const std::function<bool()>& cancel) {
    if (auto s = checkpoint(cancel); !s) return s;
    // There is no discard-prefetched API. A completed prefetch left by cancellation
    // must be consumed, even when a retry wants a different expert or block zero.
    if (pending) {
      if (auto s = activate(); !s) return s;
    }
    if (current && *current == wanted) return {};
    if (resident_usable) {
      if (resident_expert != wanted.expert) {
        // The switch re-uploads into the same arena behind this mark; older decodes that
        // read the previous expert's bytes are covered exactly as the standby stream's were.
        resident_expert = wanted.expert;
        for (ResidentQuanto& cached : resident) {
          cached.populated = false;
          cached.needs_fence = false;
        }
      }
      if (auto s = checkpoint(cancel); !s) return s;
      auto& cached = resident[wanted.index];
      if (!cached.populated) {
        auto mark = ctx->mark();
        if (!mark) return std::move(mark).take_error();
        // Wait for any compute prior to this block activation, then upload asynchronously.
        if (auto s = block->stage_resident(views[slot(wanted.expert)][wanted.index].view(), cached, *mark, cancel); !s)
          return s;
      }
      current.reset();  // never run partially decoded weights
      if (auto s = block->activate_resident(cached); !s) return s;
      if (auto s = apply_adapters(wanted.index); !s) return s;
      current = wanted;
      ++resident_activations;
      return {};
    }
    // Covers the most recent decode and any older standby readers. Also works after
    // a failed activation: all weights are reloaded before forward is enabled again.
    auto mark = ctx->mark();
    if (!mark) return std::move(mark).take_error();
    if (auto s = prefetch(wanted, *mark, cancel); !s) return s;
    return activate();
  }

  Status run_block(Component expert, std::uint32_t index, const ModelGrid& patch_grid,
                   host::BufferRef x, host::BufferRef time, host::BufferRef text,
                   host::BufferRef out, const std::function<bool()>& cancel) {
    if (index >= config.blocks || patch_grid.frames != grid.frames ||
        patch_grid.height != grid.height / 2 || patch_grid.width != grid.width / 2)
      return invalid("block callback index/grid mismatch");
    if (auto s = ensure({expert, index}, cancel); !s) return s;
    // AFTER activation/decode, BEFORE current forward. The standby's older readers
    // and decode are covered, but current forward does not read that standby or next resident slice.
    // Queue current compute before staging the next block so pinned-slot waits do not stall submission.
    auto mark = ctx->mark();
    if (!mark) return std::move(mark).take_error();
    if (auto s = block->forward_device(x, time, text, out, cancel); !s) return s;
    if (resident_usable) {
      if (!resident_expert) resident_expert = expert;
      if (index + 1 < config.blocks && *resident_expert == expert && !resident[index + 1].populated) {
        return block->stage_resident(views[slot(expert)][index + 1].view(), resident[index + 1], *mark, cancel);
      }
      return {};
    }
    if (index + 1 < config.blocks) return prefetch({expert, index + 1}, *mark, cancel);
    return {};  // no speculative next-call or next-expert prefetch
  }
};

Wan22Transformer::Wan22Transformer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22Transformer::Wan22Transformer(Wan22Transformer&&) noexcept = default;
Wan22Transformer& Wan22Transformer::operator=(Wan22Transformer&&) noexcept = default;
Wan22Transformer::~Wan22Transformer() = default;

Wan22Transformer::ResidentStats Wan22Transformer::resident_stats() const {
  if (!impl_) return {};
  ResidentStats out;
  out.resident_activations = impl_->resident_activations;
  out.streamed_activations = impl_->streamed_activations;
  out.resident_bytes = impl_->resident_total_bytes;
  out.resident_active = impl_->resident_usable;
  return out;
}

Result<Wan22Transformer> Wan22Transformer::create(host::Context& context, const SafetensorsFile& high,
                                                   const SafetensorsFile& low, ModelConfig config,
                                                   ModelGrid grid, BlockOptions options,
                                                   const std::function<bool()>& cancel,
                                                   const models::AdapterStack* adapters) {
  if (context.raw() == nullptr) return invalid("missing context");
  if (auto s = check_geometry(config, grid, options); !s) return std::move(s).take_error();
  const std::array files{&high, &low};
  // BOTH global scopes and every requested block: strictly metadata-only. A closed
  // file with a late bad header must name that error, not an earlier payload read.
  for (const auto* file : files) {
    if (auto s = models::wan22::validate_model_checkpoint(file->index(), config, cancel); !s)
      return std::move(s).take_error();
    for (std::uint32_t i = 0; i < config.blocks; ++i) {
      if (auto s = models::wan22::validate_block_checkpoint(file->index(), i, config.block, cancel); !s)
        return std::move(s).take_error();
    }
  }
  auto impl = std::make_unique<Impl>(context, config, grid);
  impl->adapters = adapters;
  for (std::size_t e = 0; e < files.size(); ++e) {
    impl->mappings[e] = files[e]->mapping();
    impl->views[e].reserve(config.blocks);
    for (std::uint32_t i = 0; i < config.blocks; ++i) {
      auto view = MappedQuantoBlock::open(*files[e], i, config.block, cancel);
      if (!view) return std::move(view).take_error();
      impl->views[e].push_back(std::move(view).value());
    }
  }
  const BlockGeometry geometry{grid.frames, grid.height / 2, grid.width / 2, config.text_tokens};
  if (auto s = impl->initialize_resident(); !s) return std::move(s).take_error();
  auto block = Wan22Block::create_quantized(context, impl->views[0][0].view(), config.block, geometry, options, cancel);
  if (!block) return std::move(block).take_error();
  impl->block.emplace(std::move(block).value());
  impl->current = Impl::Identity{Component::High, 0};
  if (auto s = impl->apply_adapters(0); !s) return std::move(s).take_error();
  for (std::size_t e = 0; e < files.size(); ++e) {
    // Scope bounds dense host globals to one expert. Wan22Model synchronizes its
    // uploads, so these finite typed-loader payloads are released immediately after.
    auto weights = models::wan22::load_model_weights(*files[e], config, cancel);
    if (!weights) return std::move(weights).take_error();
    if (auto s = checkpoint(cancel); !s) return std::move(s).take_error();
    const auto expert = e == 0 ? Component::High : Component::Low;
    ModelDeviceBlockFn callback = [owner = impl.get(), expert](std::uint32_t index, const ModelGrid& g,
        host::BufferRef x, host::BufferRef time, host::BufferRef text, host::BufferRef out,
        const std::function<bool()>& cancelled) {
      return owner->run_block(expert, index, g, x, time, text, out, cancelled);
    };
    auto model = Wan22Model::create(context, *weights, config, grid, std::move(callback), options);
    if (!model) return std::move(model).take_error();
    impl->models[e].emplace(std::move(model).value());
    if (auto s = checkpoint(cancel); !s) return std::move(s).take_error();
  }
  return Wan22Transformer(std::move(impl));
}

Status Wan22Transformer::forward_device(Component expert, host::BufferRef packed_input,
                                         host::BufferRef padded_raw_text, std::int64_t timestep,
                                         host::BufferRef output, const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from transformer");
  if (!valid_expert(expert)) return invalid("component must be High or Low");
  auto s = impl_->models[slot(expert)]->forward_device(packed_input, padded_raw_text, timestep, output, cancel);
  if (!s) (void)impl_->ctx->synchronize();
  return s;
}

Result<std::vector<float>> Wan22Transformer::forward(Component expert, std::span<const float> input,
                                                      std::span<const float> raw_text, std::int64_t timestep,
                                                      const std::function<bool()>& cancel) {
  if (!impl_) return invalid("moved-from transformer");
  if (!valid_expert(expert)) return invalid("component must be High or Low");
  auto result = impl_->models[slot(expert)]->forward(input, raw_text, timestep, cancel);
  if (!result) (void)impl_->ctx->synchronize();  // includes convenience-upload/download failures
  return result;
}

}  // namespace zethus::wan22
