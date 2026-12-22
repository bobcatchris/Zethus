// Native 2D DiT pipeline. No worker, no torch, no fabricated image: a job that cannot be run
// (no staged text states, no backend plugin, an unported family) is refused by name. The whole
// image path - deterministic latent, flow-match ladder, DiT, VAE, PNG - is native code.
#include "zethus/core/dit2d_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/dit2d_k2_dit.hpp"
#include "zethus/core/dit2d_qwen21_dit.hpp"
#include "zethus/core/dit2d_qwen_vae.hpp"
#include "zethus/core/h3_text.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/core/h3_vision.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/media/geometry.hpp"
#include "zethus/media/image.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

namespace zethus::core::dit2d {
namespace {

// What the Windows video memory manager grants this process on the card right now: the DXGI
// local Budget and CurrentUsage (Task Manager's Dedicated GPU memory ledger). A process whose
// allocations exceed its Budget has them moved to shared system memory (the guard's spill).
struct WddmBudget {
  std::uint64_t budget{0};
  std::uint64_t usage{0};
  bool ok{false};
};

WddmBudget wddm_budget() {
  WddmBudget out;
#if defined(_WIN32)
  Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return out;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> best;
  DXGI_ADAPTER_DESC1 best_desc{};
  for (UINT index = 0;; ++index) {
    Microsoft::WRL::ComPtr<IDXGIAdapter1> candidate;
    if (factory->EnumAdapters1(index, &candidate) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(candidate->GetDesc1(&desc))) continue;
    if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
    if (best == nullptr || desc.DedicatedVideoMemory > best_desc.DedicatedVideoMemory) {
      best = candidate;
      best_desc = desc;
    }
  }
  if (best == nullptr) return out;
  Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
  if (FAILED(best.As(&adapter))) return out;
  DXGI_QUERY_VIDEO_MEMORY_INFO local{};
  if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) return out;
  out.budget = local.Budget;
  out.usage = local.CurrentUsage;
  out.ok = local.Budget > 0;
#endif
  return out;
}

bool is_qwen21(std::string_view family) {
  return family == "qwen21_base" || family == "qwen21_turbo" || family == "qwen21_noctq";
}

Result<host::Plugin> load_plugin(const PipelineFiles& files) {
  if (files.plugin_dir.empty()) {
    return make_error(Errc::Unsupported, "dit2d: no backend plugin directory is configured; refusing to fake an image");
  }
  std::string backend = files.backend;
  if (backend.empty()) {
    const std::vector<std::string> found = host::discover_plugins(files.plugin_dir);
    backend = std::find(found.begin(), found.end(), "hip") != found.end() ? "hip" : "mock";
  }
  return host::Plugin::load(host::plugin_path(files.plugin_dir, backend));
}

Result<media::RgbaImage> to_image(const wan22::VaeTensor& rgb, std::uint32_t width, std::uint32_t height) {
  const std::size_t pixels = static_cast<std::size_t>(width) * height;
  if (rgb.shape.c < 3 || rgb.shape.t != 1 || rgb.shape.h != height || rgb.shape.w != width || rgb.values.size() < 3 * pixels) {
    return make_error(Errc::Corrupt, "dit2d: the VAE did not return one [3, H, W] frame");
  }
  media::RgbaImage img;
  img.width = static_cast<int>(width);
  img.height = static_cast<int>(height);
  img.pixels.resize(pixels * 4);
  for (std::size_t p = 0; p < pixels; ++p) {
    for (std::uint32_t c = 0; c < 3; ++c) {
      const float v = (rgb.values[c * pixels + p] + 1.0F) * 127.5F;
      img.pixels[p * 4 + c] = static_cast<std::uint8_t>(std::clamp(v, 0.0F, 255.0F));
    }
    img.pixels[p * 4 + 3] = 255u;
  }
  return img;
}

// The denoise stage's loaded model kept on the card across jobs. A job's first stage would
// otherwise read the checkpoint, convert its text-fusion weights to host float and upload the
// resident block bank again at every start (measured ~14 s on a warm Krea 1024 job). One entry:
// a different family, checkpoint, block count, adapter set, geometry or budget replaces it.
// The Context is owned by pointer so its address never moves under the DiT objects, which hold
// a reference to it (and to the file and adapter stack declared before them).
struct CachedModel {
  std::string key;
  bool valid{false};
  std::unique_ptr<host::Plugin> plugin;
  std::unique_ptr<host::Context> ctx;
  std::optional<SafetensorsFile> file;
  std::optional<models::AdapterStack> stack;
  std::optional<K2DiT> krea_dit;
  std::optional<Qwen21DiT> qwen_dit;
  std::uint32_t resident_blocks{0};
  std::uint64_t resident_weight_bytes{0};
  // What the last denoise left on the card beside the model (and beside the decoder, when one was preallocated): the transient
  // buffers a later run brings back, which a preallocation beside a released model has to leave room for.
  std::uint64_t denoise_transient_bytes{0};
  bool all_resident{false};

  void reset() {
    krea_dit.reset();
    qwen_dit.reset();
    stack.reset();
    file.reset();
    ctx.reset();
    plugin.reset();
    resident_blocks = 0;
    resident_weight_bytes = 0;
    denoise_transient_bytes = 0;
    all_resident = false;
    valid = false;
    key.clear();
  }
  std::uint64_t live_bytes() const {
    return ctx ? ctx->allocation_stats().live_bytes : 0;
  }
  std::uint64_t peak_bytes() const {
    return ctx ? ctx->allocation_stats().peak_live_bytes : 0;
  }
};

// A file as it is on disk, for the cache key: its size and its last-write time, "?" when it cannot be asked (the path stands alone
// then). The contents are not hashed: the checkpoint is gigabytes, and this is read on every job.
std::string file_identity(const std::filesystem::path& path) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) return "?";
  const std::filesystem::file_time_type written = std::filesystem::last_write_time(path, ec);
  if (ec) return "?";
  return std::to_string(size) + ":" + std::to_string(written.time_since_epoch().count());
}

// A floating-point setting exactly, as its bits: std::to_string's six decimals read 1.0 and 1.0000004 the same, and the two are
// another model.
std::string exact(double value) {
  std::uint64_t bits = 0;
  static_assert(sizeof bits == sizeof value, "a double is 64 bits here");
  std::memcpy(&bits, &value, sizeof bits);
  return strf("%016llx", static_cast<unsigned long long>(bits));
}

// What the context's device has free, 0 when it does not say.
std::uint64_t free_on(host::Context& ctx) {
  if (Result<host::DeviceInfo> info = ctx.info(); info) return info.value().free_memory_bytes;
  return 0;
}

CachedModel& cached_model() {
  static CachedModel cache;
  return cache;
}

// The receipt's stage record (PipelineOutcome::stages). The host ledger is armed for the whole run; a stage begins by taking
// the ledger (whatever ran before is dropped) and ends by taking it again, so its kernels and transfers are what the stage's
// own calls submitted. A stage this job never had gets an entry too, saying so - written like the others, never stamped.
class StageLog {
 public:
  explicit StageLog(std::string backend) : backend_(std::move(backend)) {}

  // The contexts whose copies each stage counts (StageRoute::copy). Asked for at a stage's two ends and never held: the job's own
  // context is replaced at every stage unload, and the warm one the denoise stage's model keeps across jobs is evicted to make room.
  using Contexts = std::function<std::vector<const host::Context*>()>;
  void count_copies_of(Contexts contexts) { contexts_ = std::move(contexts); }

  // The Krea DiT's own count of its blocks' norm vectors' uploads (StageRoute::vector_uploads), asked for at a stage's two ends like the
  // contexts. A reading names the DiT it came from: the same DiT at both ends is a model the stage already had (a warm cache hit) and the
  // stage's share is the difference; none, or another, at the beginning is a model the stage made, whose counters are all its own.
  struct VectorReading {
    const void* dit{nullptr};
    h3::H3Block::VectorStats stats;
  };
  using Vectors = std::function<VectorReading()>;
  void count_vectors_of(Vectors vectors) { vectors_ = std::move(vectors); }
  // The model the stage began with is gone and another was made inside it: what the DiT holds is the stage's own, never a difference
  // against a model that no longer exists.
  void vectors_made_inside() { vector_before_ = VectorReading{}; }

  void begin() {
    (void)host::op_use_take();
    begun_ = std::chrono::steady_clock::now();
    copy_before_.clear();
    if (contexts_) {
      for (const host::Context* context : contexts_()) {
        read_copies(context, [&](const host::CopyStats& before) { copy_before_.emplace_back(context->raw(), before); });
      }
    }
    vector_before_ = vectors_ ? vectors_() : VectorReading{};
  }

  PipelineOutcome::StageRoute end(const char* component, const char* phase) {
    const host::OpUse use = host::op_use_take();
    PipelineOutcome::StageRoute route;
    route.component = component;
    route.phase = phase;
    route.route = "native";
    route.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun_).count();
    route.gemms = use.gemm;
    route.uploads = use.upload_calls + use.upload_async_calls;
    route.upload_bytes = use.upload_bytes + use.upload_async_bytes;
    route.downloads = use.download_calls;
    route.download_bytes = use.download_bytes;
    std::uint64_t ops = use.weight_decode_calls;
    for (std::size_t kind = 0; kind < use.ops.size(); ++kind) {
      if (use.ops[kind] == 0) continue;
      ops += use.ops[kind];
      route.kernels.push_back(backend_ + ".op." + host::op_kind_name(static_cast<unsigned>(kind)));
    }
    route.ops = ops;
    if (use.weight_decode_calls != 0) route.kernels.push_back(backend_ + ".weight_decode");
    if (use.gemm != 0) route.kernels.push_back(backend_ + ".gemm");
    if (contexts_) {
      // What the plugin's counters say the stage's copies were, over the contexts it used. A context the stage already had is the
      // difference of its two readings; one made inside the stage (a cold load's model context) is all it holds, which is the stage's own.
      host::CopyStats copy{};  // the ABI struct, which has no initializers: zeroed here
      std::uint32_t lost = 0;
      bool counted = false;
      std::vector<bool> seen(copy_before_.size(), false);
      for (const host::Context* context : contexts_()) {
        read_copies(context, [&](const host::CopyStats& after) {
          std::size_t i = 0;
          while (i < copy_before_.size() && copy_before_[i].first != context->raw()) ++i;
          if (i < copy_before_.size()) {
            seen[i] = true;
            host::copy_stats_add(copy, host::copy_stats_delta(copy_before_[i].second, after));
          } else {
            host::copy_stats_add(copy, after);
          }
          counted = true;
        });
      }
      for (const bool found : seen) {
        if (!found) ++lost;  // a context the stage destroyed before it ended (a model evicted to make room)
      }
      if (counted) {
        route.copy = copy;
        route.copy_counted = true;
        route.copy_contexts_lost = lost;
      }
    }
    if (vectors_) {
      const VectorReading now = vectors_();
      route.vector_counted = now.dit != nullptr;
      if (now.dit != nullptr) {
        route.vector_uploads = now.stats.since(now.dit == vector_before_.dit ? vector_before_.stats : h3::H3Block::VectorStats{});
      }
    }
    return route;
  }

  static PipelineOutcome::StageRoute unused(const char* component, const char* phase) {
    PipelineOutcome::StageRoute route;
    route.component = component;
    route.phase = phase;
    route.route = "unused";
    return route;
  }

  static PipelineOutcome::StageRoute staged(const char* component, const char* phase) {
    PipelineOutcome::StageRoute route;
    route.component = component;
    route.phase = phase;
    route.route = "staged";
    return route;
  }

  // Folds a later part of a stage into its entry (the decoder's buffers are prepared before the denoise and read after it).
  static void merge(PipelineOutcome::StageRoute& into, PipelineOutcome::StageRoute part) {
    into.route = "native";
    into.seconds += part.seconds;
    into.uploads += part.uploads;
    into.upload_bytes += part.upload_bytes;
    into.downloads += part.downloads;
    into.download_bytes += part.download_bytes;
    into.gemms += part.gemms;
    into.ops += part.ops;
    if (part.copy_counted) {
      host::copy_stats_add(into.copy, part.copy);
      into.copy_counted = true;
    }
    into.copy_contexts_lost += part.copy_contexts_lost;
    if (part.vector_counted) {
      into.vector_uploads.add(part.vector_uploads);
      into.vector_counted = true;
    }
    for (std::string& kernel : part.kernels) {
      if (std::find(into.kernels.begin(), into.kernels.end(), kernel) == into.kernels.end()) into.kernels.push_back(std::move(kernel));
    }
  }

 private:
  // The context's copy counters, when its backend counts them: a backend that does not count (Unsupported) and a context that is gone
  // are passed over in silence, and the stage says through copy_counted whether anything was counted.
  template <class Take>
  static void read_copies(const host::Context* context, Take take) {
    if (context == nullptr) return;
    const Result<host::CopyStats> counters = context->copy_stats();
    if (counters) take(counters.value());
  }

  std::string backend_;
  Contexts contexts_;
  Vectors vectors_;
  VectorReading vector_before_;  // the reading a stage began with
  std::vector<std::pair<zethus_context*, host::CopyStats>> copy_before_;  // the readings a stage began with, by context
  std::chrono::steady_clock::time_point begun_{std::chrono::steady_clock::now()};
};

}  // namespace

std::vector<double> ladder_for(std::string_view family, std::uint32_t steps, std::uint64_t tokens) {
  if (family == "qwen21_turbo") {
    std::vector<double> s(models::dit2d::qwen21_turbo_sigmas().begin(), models::dit2d::qwen21_turbo_sigmas().end());
    return s;
  }
  if (is_qwen21(family)) return models::dit2d::flowmatch_ladder(steps);
  // Krea 2: the reference bends at x1 = (256 // align)^2 and x2 = (1280 // align)^2 with
  // align = compression(8) * patch(2) = 16 (krea2_main.py) - the same align the pipeline's
  // grid (width / 16) divides by, so seq_len and the anchors live on one scale. The old
  // align-8 hardcode (1024 / 25600) bent every Krea job's ladder off the reference's.
  constexpr std::uint32_t align = 16;  // compression(8) * patch(2)
  return models::dit2d::krea2_ladder(static_cast<std::uint32_t>(tokens), steps,
                                     (256u / align) * (256u / align), (1280u / align) * (1280u / align));
}

Dit2dPipeline::Dit2dPipeline(PipelineFiles files, models::dit2d::FamilySpec spec)
    : files_(std::move(files)), spec_(std::move(spec)) {}

Dit2dPipeline::~Dit2dPipeline() = default;

Result<PipelineOutcome> Dit2dPipeline::run(const PipelineJob& job, const CancelFn& cancel,
                                           const PipelineCallbacks& callbacks) {
  const auto emit_phase = [&](const char* name) {
    if (callbacks.phase) callbacks.phase(name);
  };
  const auto emit_vram = [&](const host::Context& context) {
    if (!callbacks.vram) return;
    const double mb = static_cast<double>(context.allocation_stats().live_bytes + cached_model().live_bytes()) /
                      (1024.0 * 1024.0);
    callbacks.vram(mb);
  };
  if (!job.cache_model) cached_model().reset();  // a non-caching run never inherits or leaves a model
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled before execution started");
  }
  const Result<models::dit2d::StillPlan> plan_res = models::dit2d::plan(spec_.id, {job.width, job.height, job.steps});
  if (!plan_res) return plan_res.error();
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during setup");

  if (files_.transformer.empty()) {
    return make_error(Errc::Unsupported, "dit2d: native 2D DiT execution is not implemented (no model loaded, no image written)");
  }
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled before the text stage");

  const auto begun = std::chrono::steady_clock::now();
  host::trace_mark("dit2d_begin");
  emit_phase("cold_load");
  Result<host::Plugin> plugin = load_plugin(files_);
  if (!plugin) return std::move(plugin).take_error();
  Result<host::Context> ctx = plugin.value().create_context(0);
  if (!ctx) return std::move(ctx).take_error();
  host::trace_mark("dit2d_ctx");

  // The stage record for the receipt: the ledger is armed for the run and disarmed on every way out, a refusal included.
  std::string backend_name = files_.backend;
  if (const Result<host::BackendDescription> described = plugin.value().describe(); described && !described.value().name.empty()) {
    backend_name = described.value().name;
  }
  if (backend_name.empty()) backend_name = "core";
  // Where the Krea DiT this job runs lives (the optional that holds it), once it is known: its blocks count their vectors' uploads
  // themselves. Held through the optional and never as an address of the DiT: a run that does not cache its model lets it go after
  // the denoise, and the optional is what empties.
  const std::optional<K2DiT>* vector_home = nullptr;
  StageLog stage_log(backend_name);
  // The contexts whose copies each stage's record counts: the job's own and the warm one the model keeps across jobs.
  stage_log.count_copies_of([&]() {
    std::vector<const host::Context*> contexts;
    if (ctx) contexts.push_back(&ctx.value());
    if (cached_model().ctx) contexts.push_back(cached_model().ctx.get());
    return contexts;
  });
  // Before the job has settled on its model, a warm cache's DiT is what a stage that finds it would run (the denoise stage's load on a hit);
  // a Qwen job has none, and its stages are not counted.
  stage_log.count_vectors_of([&]() -> StageLog::VectorReading {
    const std::optional<K2DiT>* home = vector_home;
    if (home == nullptr && job.cache_model) home = &cached_model().krea_dit;
    const K2DiT* dit = home != nullptr && home->has_value() ? &**home : nullptr;
    return {dit, dit != nullptr ? dit->vector_stats() : h3::H3Block::VectorStats{}};
  });
  host::op_use_arm(true);
  struct LedgerDisarmer {
    ~LedgerDisarmer() { host::op_use_arm(false); }
  } disarmer;
  PipelineOutcome::StageRoute vision_route = StageLog::unused("vision_encoder", "vision_encode");
  PipelineOutcome::StageRoute text_route = job.text_hidden.empty() ? StageLog::unused("text_encoder", "text_encode")
                                                                  : StageLog::staged("text_encoder", "text_encode");
  PipelineOutcome::StageRoute vae_encode_route = StageLog::unused("vae_encoder", "vae_encode");
  PipelineOutcome::StageRoute vae_decode_route = StageLog::unused("vae_decoder", "vae_decode");
  PipelineOutcome::StageRoute dit_route = StageLog::unused("transformer", "denoise");
  PipelineOutcome::StageRoute export_route = StageLog::unused("export", "export");

  // Stage unload (the fleet's one-stage-at-a-time rule, enforced): freeing a stage's buffers
  // is not enough on WDDM - the driver keeps the freed segments committed to this process, so
  // the next stage's allocations stack on top of the last stage's cache until the card pages
  // into host RAM (the live Krea-conditioning guard-stop: 1.47 GB shared). Destroying the
  // context returns every segment at once; the next stage starts from a fresh context.
  std::size_t peak_live_bytes = 0;
  const auto unload_stage = [&]() -> Result<void> {
    if (Status s = ctx.value().synchronize(); !s.ok()) return std::move(s).take_error();
    peak_live_bytes = std::max(peak_live_bytes, ctx.value().allocation_stats().peak_live_bytes);
    (void)ctx.value().destroy();
    ctx = plugin.value().create_context(0);
    if (!ctx) return std::move(ctx).take_error();
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
    return {};
  };

  // ---- stage 1: the text states. Either staged states, or the job's token ids through the native Qwen3-VL
  // encoder. There is no third route: without one of them the job is refused, never fabricated. No checkpoint of the
  // denoise stage is opened until they exist (Z-819): one stage's pages in host RAM at a time.
  std::vector<float> text = job.text_hidden;
  std::vector<float> negative_text_hidden = job.negative_text_hidden;
  std::uint32_t text_tokens = job.text_tokens;
  if (text.empty()) {
    if (job.token_ids.empty()) {
      return make_error(Errc::Unsupported, "dit2d: no staged text states and no token ids; refusing to fabricate an embedding");
    }
    if (files_.text_encoder.empty()) {
      return make_error(Errc::Unsupported, "dit2d: token ids present but no text encoder checkpoint is configured");
    }
    emit_phase("text_encode");
    host::trace_mark("text_begin");
    const std::span<const std::int32_t> ids(job.token_ids.data(), job.token_ids.size());
    const bool krea_family = !is_qwen21(spec_.id);
    if (krea_family) {
      // Krea 2 consumes the Qwen3-VL 4B mid-layer stack [tokens, 12, 2560]: the gateway's conditioning
      // template (34-token system/user prefix, the prompt, a 5-token assistant suffix), the worker's
      // selected layers (2, 5, ..., 35 as hidden-state indices, i.e. 1, 4, ..., 34 zero-indexed) captured
      // after each block, the 34 template prefix rows dropped - backend/engine/models/krea2/krea2_main.py
      // (Qwen3VLConditioner.forward stacks torch.stack(mid_results, dim=2) and slices off the prefix).
      static constexpr std::uint32_t kSelect[12] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34};
      constexpr std::uint32_t kPrefix = 34, kLayers = 12, kHidden = 2560;
      const std::vector<std::uint32_t> capture(std::begin(kSelect), std::end(kSelect));
      // Conditioning grounding (edit/style/pose): the gateway's ids carry one
      // <|vision_start|><|image_pad|>xN<|vision_end|> span per picture after the prefix; the
      // tower's merged rows replace the pad embeddings (the reference's masked_scatter), and
      // the mrope axes split over the picture rows. No picture, no tower, no span.
      std::vector<h3::TextVisual> visuals;
      std::vector<std::vector<float>> grounding_store;
      if (!job.cond_pictures.empty()) {
        if (job.vision_checkpoint.empty()) {
          return make_error(Errc::Unsupported,
                            "dit2d: conditioning pictures need the Qwen3-VL vision checkpoint, none is configured");
        }
        stage_log.begin();
        Result<SafetensorsFile> vision_file = SafetensorsFile::open(job.vision_checkpoint);
        if (!vision_file) return std::move(vision_file).take_error();
        const std::filesystem::path vision_config = job.vision_checkpoint.parent_path() / "config.json";
        Result<h3::vision::VisionDims> vdims = h3::vision::read_vision_dims(vision_config, vision_file.value());
        if (!vdims) return std::move(vdims).take_error();
        Result<h3::vision::VisionEncoder> tower_r =
            h3::vision::VisionEncoder::create(ctx.value(), vdims.value(), DType::BF16, vision_file.value());
        if (!tower_r) return std::move(tower_r).take_error();
        std::optional<h3::vision::VisionEncoder> tower;
        tower.emplace(std::move(tower_r).value());
        emit_phase("vision_encode");
        constexpr std::int32_t kVisionStart = 151652, kVisionEnd = 151653;
        std::uint32_t cursor = kPrefix;
        for (const PipelineJob::CondPicture& pic : job.cond_pictures) {
          const std::vector<float>& planes = pic.planes;
          // planes are [3, pic_h, pic_w] in [0, 1] at the picture's own size; the tower path
          // wants 8-bit RGB.
          const std::uint32_t ph = pic.height, pw = pic.width;
          std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(ph) * pw * 3);
          for (std::size_t p = 0; p < static_cast<std::size_t>(ph) * pw; ++p) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              const float v = planes[static_cast<std::size_t>(c) * ph * pw + p];
              rgb8[p * 3 + c] = static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0F), 0L, 255L));
            }
          }
          // The reference caps grounding pictures at a 768 edge before the processor resize;
          // the gateway's pad counts use the same cap, and this path recomputes the grid from
          // the capped size so the two agree (a mismatch refuses by name below).
          std::uint32_t cap_h = ph, cap_w = pw;
          if (std::max(ph, pw) > 768) {
            const double s = 768.0 / static_cast<double>(std::max(ph, pw));
            // The reference (and the gateway's span mirror) size the cap with Python round()
            // (banker's rounding); nearbyint matches, lround would differ at exact .5 ties.
            cap_h = std::max(1u, static_cast<std::uint32_t>(std::nearbyint(static_cast<double>(ph) * s)));
            cap_w = std::max(1u, static_cast<std::uint32_t>(std::nearbyint(static_cast<double>(pw) * s)));
          }
          std::vector<std::uint8_t> capped;
          const std::uint8_t* rgb_ptr = rgb8.data();
          if (cap_h != ph || cap_w != pw) {
            // The reference caps with PIL Lanczos on uint8 (krea2_main.py:339) BEFORE the
            // processor's bicubic-AA smart resize. A float bicubic-AA cap here double-resizes
            // with the wrong kernel family; its pixel deltas amplify ~10x through tower+LM
            // into the stack (measured rel 0.17 vs the processor chain) and flip the chaotic
            // DiT into speckle. Match the reference order: Lanczos cap on uint8, then
            // picture_patches' bicubic-AA smart resize below.
            media::RgbaImage src_img;
            src_img.width = static_cast<int>(pw);
            src_img.height = static_cast<int>(ph);
            src_img.pixels.resize(static_cast<std::size_t>(ph) * pw * 4);
            for (std::size_t p = 0; p < static_cast<std::size_t>(ph) * pw; ++p) {
              src_img.pixels[p * 4 + 0] = rgb8[p * 3 + 0];
              src_img.pixels[p * 4 + 1] = rgb8[p * 3 + 1];
              src_img.pixels[p * 4 + 2] = rgb8[p * 3 + 2];
              src_img.pixels[p * 4 + 3] = 255;
            }
            auto resized = media::resize_rgba(src_img, static_cast<int>(cap_w), static_cast<int>(cap_h),
                                              media::ResizeFilter::Lanczos);
            if (!resized) return std::move(resized).take_error();
            const media::RgbaImage& dst_img = resized.value();
            capped.resize(static_cast<std::size_t>(cap_h) * cap_w * 3);
            for (std::size_t p = 0; p < static_cast<std::size_t>(cap_h) * cap_w; ++p) {
              capped[p * 3 + 0] = dst_img.pixels[p * 4 + 0];
              capped[p * 3 + 1] = dst_img.pixels[p * 4 + 1];
              capped[p * 3 + 2] = dst_img.pixels[p * 4 + 2];
            }
            rgb_ptr = capped.data();
          }
          h3::vision::PictureGrid grid;
          Result<std::vector<float>> patches =
              h3::vision::picture_patches(std::span<const std::uint8_t>(rgb_ptr, static_cast<std::size_t>(cap_h) * cap_w * 3),
                                          cap_h, cap_w, &grid);
          if (!patches) return std::move(patches).take_error();
          Result<h3::vision::VisionResult> feats =
              tower.value().run(patches.value(), grid.grid_h, grid.grid_w, cancel);
          if (!feats) return std::move(feats).take_error();
          if (feats.value().merged.size() != static_cast<std::size_t>(grid.tokens()) * kHidden) {
            return make_error(Errc::Corrupt, "dit2d: the vision tower returned the wrong merged width for Krea grounding");
          }
          // The gateway's ids put <|vision_start|> then the pads then <|vision_end|>: skip
          // the start marker row, which is where the first placeholder sits.
          if (cursor >= ids.size() || ids[cursor] != kVisionStart) {
            return make_error(Errc::Corrupt, "dit2d: the conditioning ids carry no vision span where the picture sits");
          }
          ++cursor;  // <|vision_start|>
          h3::TextVisual span;
          span.start = cursor;
          span.rows = grid.merged_rows();
          span.cols = grid.merged_cols();
          grounding_store.push_back(std::move(feats.value().merged));
          span.merged = grounding_store.back();
          for (std::vector<float>& deep : feats.value().deepstack) {
            grounding_store.push_back(std::move(deep));
            span.deepstack.push_back(grounding_store.back());
          }
          cursor += span.rows * span.cols;
          if (cursor >= ids.size() || ids[cursor] != kVisionEnd) {
            return make_error(Errc::Corrupt, "dit2d: the conditioning ids do not bracket the picture's placeholders");
          }
          ++cursor;  // <|vision_end|>
          visuals.push_back(std::move(span));
        }
        vision_route = stage_log.end("vision_encoder", "vision_encode");
        vision_file.value().close();
        // The tower's context goes before the text encoder allocates (stage unload): its
        // weights and scratch return to the driver instead of stacking under the LM.
        tower.reset();
        if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();
      }
      stage_log.begin();
      Result<h3::EncodedPrompt> encoded =
          h3::encode_text_from_ids(ctx.value(), files_.text_encoder, ids, cancel, {}, capture, visuals);
      if (!encoded) return std::move(encoded).take_error();
      host::trace_mark("text_pos_done");
      if (encoded.value().run.tokens <= kPrefix) {
        return make_error(Errc::InvalidArgument, "dit2d: the Krea conditioning is shorter than its 34-token template prefix");
      }
      text_tokens = encoded.value().run.tokens - kPrefix;
      text.assign(static_cast<std::size_t>(text_tokens) * kLayers * kHidden, 0.0F);
      for (std::uint32_t s = 0; s < kLayers; ++s) {
        const std::string want = "L" + std::to_string(kSelect[s]) + ".out";
        const auto found = std::find_if(encoded.value().run.stages.begin(), encoded.value().run.stages.end(),
                                        [&](const ltx25::BlockStage& stage) { return stage.name == want; });
        if (found == encoded.value().run.stages.end()) {
          return make_error(Errc::Corrupt, "dit2d: the encoder returned no '" + want + "' capture for the Krea mid-layer stack");
        }
        if (found->values.size() != static_cast<std::size_t>(encoded.value().run.tokens) * kHidden) {
          return make_error(Errc::Corrupt, "dit2d: the '" + want + "' capture is not [tokens, 2560]");
        }
        for (std::uint32_t t = 0; t < text_tokens; ++t) {
          const float* src = found->values.data() + static_cast<std::size_t>(t + kPrefix) * kHidden;
          float* dst = text.data() + (static_cast<std::size_t>(t) * kLayers + s) * kHidden;
          std::memcpy(dst, src, kHidden * sizeof(float));
        }
      }
      // CFG leg (guide_scale > 1): the negative prompt's stack through the same encoder, with the
      // same grounding visuals (the reference encodes the negative with the grounding images too,
      // krea2_main.py _encode_prompts(negative_prompts, images=grounding_images)). The negative
      // ids carry the same vision spans at the same rows, so the spans apply verbatim.
      if (job.guide_scale > 1.0F && !job.negative_token_ids.empty()) {
        const std::span<const std::int32_t> neg_ids(job.negative_token_ids.data(),
                                                    job.negative_token_ids.size());
        Result<h3::EncodedPrompt> neg_encoded =
            h3::encode_text_from_ids(ctx.value(), files_.text_encoder, neg_ids, cancel, {}, capture, visuals);
        if (!neg_encoded) return std::move(neg_encoded).take_error();
        host::trace_mark("text_neg_done");
        if (neg_encoded.value().run.tokens <= kPrefix) {
          return make_error(Errc::InvalidArgument,
                            "dit2d: the Krea negative conditioning is shorter than its 34-token template prefix");
        }
        const std::uint32_t neg_tokens = neg_encoded.value().run.tokens - kPrefix;
        negative_text_hidden.assign(static_cast<std::size_t>(neg_tokens) * kLayers * kHidden, 0.0F);
        for (std::uint32_t s = 0; s < kLayers; ++s) {
          const std::string want = "L" + std::to_string(kSelect[s]) + ".out";
          const auto found = std::find_if(neg_encoded.value().run.stages.begin(),
                                          neg_encoded.value().run.stages.end(),
                                          [&](const ltx25::BlockStage& stage) { return stage.name == want; });
          if (found == neg_encoded.value().run.stages.end()) {
            return make_error(Errc::Corrupt,
                              "dit2d: the encoder returned no '" + want + "' capture for the Krea negative stack");
          }
          if (found->values.size() != static_cast<std::size_t>(neg_encoded.value().run.tokens) * kHidden) {
            return make_error(Errc::Corrupt, "dit2d: the '" + want + "' capture is not [tokens, 2560]");
          }
          for (std::uint32_t t = 0; t < neg_tokens; ++t) {
            const float* src = found->values.data() + static_cast<std::size_t>(t + kPrefix) * kHidden;
            float* dst = negative_text_hidden.data() + (static_cast<std::size_t>(t) * kLayers + s) * kHidden;
            std::memcpy(dst, src, kHidden * sizeof(float));
          }
        }
      }
      text_route = stage_log.end("text_encoder", "text_encode");
    } else {
      // Qwen21 consumes the Qwen3-VL 8B final states [tokens, 4096]: the last layer's output with NO
      // final norm (the reference disables the model's norm with a forward hook and reads
      // hidden_states[-1], backend/engine/models/qwen21/prompt.py). The reference's t2i template starts
      // with a fixed 14-token system turn the gateway's prestage sends and the reference drops
      // (_drop_idx); the core drops exactly those rows - but only when they are really there, so a
      // caller that sends bare prompt tokens (an older gateway, a probe) keeps every row it sent.
      static constexpr std::int32_t kQwen21System[14] = {151644, 8948, 198, 1092, 30782, 408, 323, 23643,
                                                        279, 3897, 9934, 13, 151645, 198};
      constexpr std::uint32_t kPrefix = 14, kHidden = 4096;
      stage_log.begin();
      Result<h3::EncodedPrompt> encoded = h3::encode_text_from_ids(ctx.value(), files_.text_encoder, ids, cancel);
      if (!encoded) return std::move(encoded).take_error();
      const bool has_system_prefix = encoded.value().run.tokens >= kPrefix &&
          std::equal(kQwen21System, kQwen21System + kPrefix, job.token_ids.data());
      const std::uint32_t drop = has_system_prefix ? kPrefix : 0;
      if (encoded.value().run.tokens <= drop) {
        return make_error(Errc::InvalidArgument, "dit2d: the Qwen21 conditioning is empty once its template prefix is dropped");
      }
      text_tokens = encoded.value().run.tokens - drop;
      const std::vector<float>& states = encoded.value().run.states;
      if (states.size() != static_cast<std::size_t>(encoded.value().run.tokens) * kHidden) {
        return make_error(Errc::Corrupt, "dit2d: the 8B encoder's states are not [tokens, 4096]");
      }
      text.assign(states.begin() + static_cast<std::ptrdiff_t>(drop) * kHidden, states.end());
      host::trace_mark("text_pos_done");
      text_route = stage_log.end("text_encoder", "text_encode");
    }
  }
  host::trace_mark("text_done");
  const bool krea = !is_qwen21(spec_.id);
  // Qwen21 wants the final hidden states [tokens, 4096]; Krea wants the Qwen3-VL mid-layer stack
  // [tokens, 12, 2560]. Neither is invented from a prompt string.
  constexpr std::uint32_t kQwenHidden = 4096, kKreaLayers = 12, kKreaHidden = 2560;
  const std::uint32_t per_token = krea ? kKreaLayers * kKreaHidden : kQwenHidden;
  if (text_tokens == 0 || text.size() != static_cast<std::size_t>(text_tokens) * per_token) {
    return make_error(Errc::InvalidArgument,
                      krea ? "dit2d: Krea text must be the [tokens, 12, 2560] mid-layer stack"
                           : "dit2d: the text states are not [tokens, 4096]");
  }
  if (!negative_text_hidden.empty() && negative_text_hidden.size() % per_token != 0) {
    return make_error(Errc::InvalidArgument, "dit2d: the negative text states are not whole token rows");
  }
  const bool cfg = !negative_text_hidden.empty() && job.guide_scale > 1.0F;

  const std::uint32_t gh = plan_res->height / 16, gw = plan_res->width / 16;
  if (gh == 0 || gw == 0) return make_error(Errc::InvalidArgument, "dit2d: the snapped image is smaller than one latent patch");
  const std::size_t tokens = static_cast<std::size_t>(gh) * gw;
  if (files_.vae.empty()) {
    return make_error(Errc::Unsupported, "dit2d: no VAE checkpoint configured; refusing to fabricate an image");
  }

  // The text stage is over: the encoder gave the card back on its way out and its checkpoint is unmapped. The pages
  // it read go back to the OS here, and the context goes too (stage unload), before the VAE
  // encode or the denoise stage opens its own mapping on a fresh context.
  if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();
  host::trace_mark("text_unloaded");

  // ---- img2img pre-stage: the start image is encoded with the in-core Qwen VAE encoder (its buffers die with
  // this scope, before the transformer maps). The ladder is cut to the denoise fraction below and the initial
  // latent mixes the image's own latent with that much noise: x = sigma_k * noise + (1 - sigma_k) * latent
  // (the flow interpolation this route's Euler update assumes), exactly as the PH3 route does it.
  stage_log.begin();
  std::vector<float> start_latent;
  std::uint32_t img2img_start_step = 0;
  if (!job.start_rgb.empty()) {
    const std::size_t wanted = static_cast<std::size_t>(3) * plan_res->width * plan_res->height;
    if (job.start_rgb.size() != wanted) {
      return make_error(Errc::InvalidArgument,
                        strf("dit2d: the start image must be [3, %u, %u] float planes (got %zu values)",
                             plan_res->width, plan_res->height, job.start_rgb.size()));
    }
    if (!(job.denoise > 0.0F) || job.denoise > 1.0F) {
      return make_error(Errc::InvalidArgument, "dit2d: denoise must be a number above 0 and at most 1");
    }
    if (plan_res->width % 32 != 0 || plan_res->height % 32 != 0) {
      return make_error(Errc::InvalidArgument, "dit2d: img2img needs both sides to be multiples of 32 (the VAE patch grid)");
    }
    // The VAE encoder stage needs the card to itself: a model cached by an earlier job is let go
    // before this stage allocates (the denoise stage loads the model again for this job).
    if (job.cache_model) {
      host::trace_mark("model_cache_evicted_for_vae_encode");
      cached_model().reset();
    }
    emit_phase("vae_encode");
    Result<SafetensorsFile> vae_enc_file = SafetensorsFile::open(files_.vae);
    if (!vae_enc_file) return std::move(vae_enc_file).take_error();
    // the encoder takes rgb in [-1, 1], interleaved [height, width, 3]; the job's planes are [3, height, width]
    std::vector<float> rgb_pm1(job.start_rgb.size());
    const std::size_t plane_size = static_cast<std::size_t>(plan_res->width) * plan_res->height;
    for (std::uint32_t y = 0; y < plan_res->height; ++y) {
      for (std::uint32_t x = 0; x < plan_res->width; ++x) {
        for (std::uint32_t c = 0; c < 3; ++c) {
          rgb_pm1[(static_cast<std::size_t>(y) * plan_res->width + x) * 3 + c] =
              job.start_rgb[static_cast<std::size_t>(c) * plane_size + static_cast<std::size_t>(y) * plan_res->width + x] * 2.0F - 1.0F;
        }
      }
    }
    // Each family encodes in its own latent space: qwen21_* through the 64-channel encoder,
    // the Krea families through the 16-channel Wan-shaped one (their decoder's space).
    Result<std::vector<float>> encoded = [&]() -> Result<std::vector<float>> {
      if (krea) {
        Result<QwenVaeEncoder16> enc16 = QwenVaeEncoder16::create(ctx.value(), vae_enc_file.value());
        if (!enc16) return std::move(enc16).take_error();
        return enc16.value().encode(rgb_pm1, plan_res->height, plan_res->width);
      }
      Result<QwenVaeEncoder> enc64 = QwenVaeEncoder::create(ctx.value(), vae_enc_file.value());
      if (!enc64) return std::move(enc64).take_error();
      return enc64.value().encode(rgb_pm1, plan_res->height, plan_res->width);
    }();
    if (!encoded) return std::move(encoded).take_error();
    if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during start-image encode");
    start_latent = std::move(encoded).value();
    if (start_latent.size() != tokens * 64) {
      return make_error(Errc::Corrupt, "dit2d: the start image encoded to the wrong latent size");
    }
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }

  // ---- conditioning latents (Krea edit/style/pose): each picture encodes at the target size
  // (the reference's resize_to_target path) into packed DiT tokens the denoise stage prepends.
  std::vector<float> cond_tokens;
  std::vector<CondSpan> cond_spans;
  if (!job.cond_pictures.empty()) {
    if (!krea) {
      return make_error(Errc::InvalidArgument, "dit2d: conditioning pictures are a Krea-family input");
    }
    // The VAE encoder stage needs the card to itself: a model cached by an earlier job is let go
    // before this stage allocates (the denoise stage loads the model again for this job).
    if (job.cache_model) {
      host::trace_mark("model_cache_evicted_for_vae_encode");
      cached_model().reset();
    }
    emit_phase("vae_encode");
    Result<SafetensorsFile> vae_enc_file = SafetensorsFile::open(files_.vae);
    if (!vae_enc_file) return std::move(vae_enc_file).take_error();
    Result<QwenVaeEncoder16> enc16 = QwenVaeEncoder16::create(ctx.value(), vae_enc_file.value());
    if (!enc16) return std::move(enc16).take_error();
    const std::size_t plane_size = static_cast<std::size_t>(plan_res->width) * plan_res->height;
    for (const PipelineJob::CondPicture& pic : job.cond_pictures) {
      const std::vector<float>& planes = pic.planes;
      if (planes.size() != static_cast<std::size_t>(pic.height) * pic.width * 3) {
        return make_error(Errc::InvalidArgument, "dit2d: a conditioning picture's planes do not match its size");
      }
      // Resize to the target size first (the reference's resize_to_target for frame 1; the
      // fit-proportional variant for later frames is a fidelity nuance left to the worker).
      std::vector<float> rgb_pm1(plane_size * 3);
      if (pic.height == plan_res->height && pic.width == plan_res->width) {
        for (std::size_t i = 0; i < plane_size; ++i) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            rgb_pm1[i * 3 + c] = planes[static_cast<std::size_t>(c) * plane_size + i] * 2.0F - 1.0F;
          }
        }
      } else {
        // Resize through the media path with Lanczos (the reference's resize_to_target filter,
        // krea2_main.py): the float-plane bicubic helper produced ringing latents at this
        // downscale (the speckled outputs).
        media::RgbaImage src_img;
        src_img.width = static_cast<int>(pic.width);
        src_img.height = static_cast<int>(pic.height);
        src_img.pixels.resize(static_cast<std::size_t>(pic.height) * pic.width * 4);
        for (std::size_t p = 0; p < static_cast<std::size_t>(pic.height) * pic.width; ++p) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float v = planes[static_cast<std::size_t>(c) * pic.height * pic.width + p];
            src_img.pixels[p * 4 + c] = static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0F), 0L, 255L));
          }
          src_img.pixels[p * 4 + 3] = 255;
        }
        auto resized = media::resize_rgba(src_img, static_cast<int>(plan_res->width),
                                          static_cast<int>(plan_res->height), media::ResizeFilter::Lanczos);
        if (!resized) return std::move(resized).take_error();
        const media::RgbaImage& dst_img = resized.value();
        for (std::size_t i = 0; i < plane_size; ++i) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            rgb_pm1[i * 3 + c] = static_cast<float>(dst_img.pixels[i * 4 + c]) / 127.5F - 1.0F;
          }
        }
      }
      Result<std::vector<float>> encoded = enc16.value().encode(rgb_pm1, plan_res->height, plan_res->width);
      if (!encoded) return std::move(encoded).take_error();
      if (encoded.value().size() != tokens * 64) {
        return make_error(Errc::Corrupt, "dit2d: a conditioning picture encoded to the wrong latent size");
      }
      cond_tokens.insert(cond_tokens.end(), encoded.value().begin(), encoded.value().end());
      cond_spans.push_back(CondSpan{gh, gw});
      if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during conditioning encode");
    }
  }
  if (!job.start_rgb.empty() || !job.cond_pictures.empty()) vae_encode_route = stage_log.end("vae_encoder", "vae_encode");
  // The VAE encode stage is over: its encoder's context goes before the denoise stage
  // allocates (stage unload), so the DiT's resident bank never stacks on it.
  if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();

  // ---- stage 2: denoise. The transformer mapping, the adapters and the DiT live from here to the release after the
  // ladder. The DiT streams one block at a time and reads the mapping and the adapters through raw pointers, so it
  // is the first to go.
  host::trace_mark("stage2_begin");
  stage_log.begin();
  const std::uint32_t blocks = job.block_count ? job.block_count : (krea ? 28u : 32u);
  // Adapter factor bytes for the budget: the stack is opened once here and moved into the
  // model slot below when the model has to be built (a cache hit drops the probe).
  std::optional<models::AdapterStack> adapter_probe;
  if (!job.adapters.empty()) {
    Result<models::AdapterStack> opened = models::AdapterStack::open(spec_.id, files_.checkpoint_root, job.adapters);
    if (!opened) return std::move(opened).take_error();
    adapter_probe.emplace(std::move(opened).value());
  }
  std::uint64_t resident_budget_bytes = 0;
  bool cache_enabled = job.cache_model;
  if (Result<host::BackendDescription> desc = plugin.value().describe(); desc && desc.value().device) {
    if (Result<host::DeviceInfo> info = ctx.value().info(); info && info.value().total_memory_bytes > 0) {
      const auto& dev = info.value();
      // The budget has to leave room for the job's own working set: the activations scale with
      // the total token count (text + conditioning references + image), and the adapter factors
      // sit beside the bank. Measured on windows+gfx1100, the non-bank peak is ~1 GiB of
      // DiT-level buffers plus ~0.9 MiB/token. A fixed 2 GiB reserve let a 1024x1024 Krea
      // reference job (8288 tokens, rank-256 adapter) put all 28 blocks resident, and the guard
      // cancelled it at step 3.
      const std::uint64_t total_tokens =
          static_cast<std::uint64_t>(text_tokens) + cond_tokens.size() / 64 + static_cast<std::uint64_t>(tokens);
      std::uint64_t adapter_bytes = 0;
      if (adapter_probe) {
        for (const std::string& module : adapter_probe->modules()) {
          for (const models::AdapterFactors& f : adapter_probe->layers(module)) adapter_bytes += f.a.size() + f.b.size();
        }
      }
      const std::uint64_t activation_reserve = (1024ull * 1024ull * 1024ull) + total_tokens * 900ull * 1024ull;
      const std::uint64_t out_pixels = static_cast<std::uint64_t>(plan_res->width) * plan_res->height;
      // A still larger than 1024^2 has one block more than the activation reserve accounts for
      // near the usable-VRAM ceiling: a plain 1888x1248 Krea job with 27 blocks paged ~30 MB
      // into shared memory for three seconds (guard "over"); a gigabyte of headroom lowers the
      // bank by a couple of blocks (25 held; peak 17.65 GB) and keeps the run clean.
      const std::uint64_t large_still_reserve =
          (krea && out_pixels > 1024ull * 1024ull) ? (1024ull << 20) : 0;
      const std::uint64_t base_headroom =
          2048ull * 1024ull * 1024ull + activation_reserve + adapter_bytes + large_still_reserve;
      const std::uint64_t cap55 = (dev.total_memory_bytes / 100ull) * 55ull;
      // The device's free figure excludes a model cached by the previous job. That memory is
      // ours and is either the entry this job reuses or the one a miss frees before building,
      // so it counts as available here; without it the budget collapses to 0 on the second job
      // and the key (which carries the budget) misses.
      const std::uint64_t cached_bytes = job.cache_model ? cached_model().live_bytes() : 0;
      const std::uint64_t avail = dev.free_memory_bytes > 0
          ? std::min(dev.total_memory_bytes, dev.free_memory_bytes + cached_bytes)
          : dev.total_memory_bytes;
      // The gateway's bank budget is a floor, never a ceiling below what fits: stills go fully
      // resident when the card has room (which also ends per-step adapter re-folds on the tail).
      const std::uint64_t applied = job.resident_budget_mb * 1024ull * 1024ull;
      const auto budget_for = [&](std::uint64_t headroom) {
        const std::uint64_t after = avail > headroom ? (avail - headroom) : 0;
        const std::uint64_t internal = std::min(cap55, after);
        return std::min(std::max(applied, internal), after);
      };
      const std::uint64_t base_budget = budget_for(base_headroom);
      if (job.cache_model && krea) {
        // A cached Krea job pre-allocates the 16-channel VAE decoder before the denoise (see the
        // prepare below), so the bank must leave room for its fixed plan: measured 1024^2
        // weights 279 MB + boundary 25 MB + scratch 1560 MB, scaling with the output pixels.
        // The cache is used only when the full block stack still fits resident; a bank that has
        // to stream its tail on every step costs more than the reload it saves.
        const std::uint64_t decoder_reserve =
            (279ull << 20) + ((25ull + 1560ull) << 20) * out_pixels / (1024ull * 1024ull);
        const std::uint64_t with_budget = budget_for(base_headroom + decoder_reserve);
        // Without CFG (the default) the prompt precompute's device weights are freed before the
        // block loop (K2DiT::free_prompt_weights_after_encode), so the full bank + pre-allocated
        // decoder peaks ~18.3 GB. With CFG the two prompt legs keep those weights: the bank is
        // capped at 26 blocks so the peak stays ~19.0 GB, a gigabyte under the card's usable VRAM
        // (the 28-block peak of ~20.0 GB sat right at the WDDM cliff where allocations paged into
        // shared memory).
        const std::uint32_t want_blocks = cfg ? std::min<std::uint32_t>(blocks, 26u) : blocks;
        constexpr std::uint64_t kKreaBlockBytes = 469ull << 20;  // one K2 block set, rounded up
        const std::uint64_t need = static_cast<std::uint64_t>(want_blocks) * kKreaBlockBytes;
        if (with_budget >= need) {
          resident_budget_bytes = want_blocks < blocks ? std::min(with_budget, need) : with_budget;
        } else {
          cache_enabled = false;
          resident_budget_bytes = base_budget;
        }
      } else {
        resident_budget_bytes = base_budget;
      }
    }
  }
  if (cache_enabled && krea && resident_budget_bytes == 0) cache_enabled = false;
  if (!cache_enabled) cached_model().reset();  // a run that leaves no cache never inherits one
  if (host::trace_enabled()) {
    const WddmBudget wm = wddm_budget();
    if (wm.ok) host::trace_mark("wddm_start", static_cast<std::uint32_t>(wm.budget >> 20), static_cast<std::uint32_t>(wm.usage >> 20));
  }
  // The cache key: everything that shapes the device-side model and its resident bank. A job
  // with a different key (another family, checkpoint, block count, geometry, adapter set or
  // budget) replaces the entry. The model slot owns the mapping, the adapters and the DiT from
  // here to the end of the denoise stage (and past it when the job caches the model).
  std::string cache_key(spec_.id);
  cache_key += "|"; cache_key += files_.transformer.string();
  cache_key += "|"; cache_key += file_identity(files_.transformer);  // a checkpoint replaced in place is another model
  cache_key += "|"; cache_key += files_.plugin_dir.string();
  cache_key += "|"; cache_key += files_.backend;
  cache_key += "|"; cache_key += std::to_string(blocks);
  cache_key += "|"; cache_key += std::to_string(tokens);
  cache_key += "|"; cache_key += std::to_string(resident_budget_bytes);
  for (const models::AdapterRequest& a : job.adapters) {
    cache_key += "|"; cache_key += a.name; cache_key += "="; cache_key += a.path.string();
    cache_key += "@"; cache_key += file_identity(a.path);  // an adapter file replaced in place is another adapter
    cache_key += "/"; cache_key += exact(a.strength);
    cache_key += "/"; cache_key += std::to_string(a.declared_rank);
    cache_key += "/"; cache_key += exact(a.alpha);
  }
  CachedModel local_model;
  CachedModel& model = cache_enabled ? cached_model() : local_model;
  bool cache_hit = false;
  if (cache_enabled && cached_model().valid && cached_model().key == cache_key) {
    cache_hit = true;
  } else {
    model.reset();
    host::Context* build_ctx = nullptr;
    if (cache_enabled) {
      Result<host::Plugin> cached_plugin = load_plugin(files_);
      if (!cached_plugin) return std::move(cached_plugin).take_error();
      model.plugin = std::make_unique<host::Plugin>(std::move(cached_plugin.value()));
      Result<host::Context> cached_ctx = model.plugin->create_context(0);
      if (!cached_ctx) {
        model.reset();
        return std::move(cached_ctx).take_error();
      }
      model.ctx = std::make_unique<host::Context>(std::move(cached_ctx.value()));
      build_ctx = model.ctx.get();
    } else {
      build_ctx = &ctx.value();
    }
    Result<SafetensorsFile> file = SafetensorsFile::open(files_.transformer);
    if (!file) {
      model.reset();
      return std::move(file).take_error();
    }
    host::trace_mark("dit_opened");
    model.file.emplace(std::move(file.value()));
    if (adapter_probe) {
      model.stack.emplace(std::move(*adapter_probe));
      adapter_probe.reset();
    }
    host::trace_mark("adapters_opened");
    host::trace_mark("dit_create_begin", blocks, static_cast<std::uint32_t>(resident_budget_bytes >> 20));
    if (krea) {
      Result<K2DiT> made = K2DiT::create(*build_ctx, *model.file, blocks, model.stack ? &*model.stack : nullptr,
                                         resident_budget_bytes);
      if (!made) {
        model.reset();
        return std::move(made).take_error();
      }
      model.krea_dit.emplace(std::move(made).value());
    } else {
      Result<Qwen21DiT> made = Qwen21DiT::create(*build_ctx, *model.file, blocks, model.stack ? &*model.stack : nullptr,
                                                resident_budget_bytes);
      if (!made) {
        model.reset();
        return std::move(made).take_error();
      }
      model.qwen_dit.emplace(std::move(made).value());
    }
    model.resident_blocks = krea ? model.krea_dit->resident_block_count() : model.qwen_dit->resident_block_count();
    model.resident_weight_bytes = krea ? model.krea_dit->resident_weight_bytes() : 0;
    model.all_resident = model.resident_blocks == blocks;
    host::trace_mark("dit_created", model.resident_blocks, blocks);
    // When every block is resident in VRAM, the transformer mmap is no longer needed during denoise:
    // close it and trim the host working set before step 1.
    if (model.all_resident) {
      model.file->close();
#if defined(_WIN32)
      ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
    }
    model.key = cache_key;
    model.valid = true;
    stage_log.vectors_made_inside();  // the denoise stage made this model: its vectors' uploads are all its own
  }
  vector_home = &model.krea_dit;
  adapter_probe.reset();
  if (cache_hit) {
    host::trace_mark("model_cache_hit", model.resident_blocks,
                     static_cast<std::uint32_t>(model.resident_weight_bytes >> 20));
  }
  const std::uint32_t resident_blocks = model.resident_blocks;
  const std::uint64_t resident_weight_bytes = model.resident_weight_bytes;
  // How the Krea DiT's blocks sit, and where its tail's ledger stands: a cached model keeps the counts of the jobs before, and the job
  // reports the difference.
  Residency residency = Residency::Full;
  std::uint32_t blocks_streamed = 0;
  std::uint64_t tail_prefetches_before = 0, tail_reloads_before = 0, projected_before = 0, block_major_before = 0;
  // A guided Krea job with a streamed tail can run each step's two legs block-major (K2DiT::run_pair under ZETHUS_CFG_BLOCK_MAJOR, a
  // diagnostic): every streamed block goes up once a step instead of once a leg. With every block resident there is no transfer to
  // save, and the second leg's stream would be paid for nothing, so such a job keeps the leg-major way whatever the knob says.
  bool legs_block_major = false;
  if (krea && model.krea_dit) {
    residency = model.krea_dit->residency();
    blocks_streamed = model.krea_dit->streamed_block_count();
    tail_prefetches_before = model.krea_dit->tail_prefetch_count();
    tail_reloads_before = model.krea_dit->tail_reload_count();
    projected_before = model.krea_dit->projected_row_bytes();
    block_major_before = model.krea_dit->block_major_step_count();
    legs_block_major = legs_run_block_major(cfg, model.krea_dit->cfg_block_major(), blocks_streamed);
  }

  emit_vram(ctx.value());
  host::trace_mark("dit_ready", resident_blocks, static_cast<std::uint32_t>(resident_weight_bytes >> 20));
  dit_route = stage_log.end("transformer", "denoise");  // the model's load, or a cache hit's absence of one
  stage_log.begin();                                     // the decoder's buffers, prepared below, are the decoder's
  if (krea && model.krea_dit) {
    // The prompt-only weights are let go once the job's contexts are prepared: one, or CFG's two when its legs differ. A repeated
    // prompt is one context, prepared once.
    model.krea_dit->free_prompt_weights_after_encode(true, cfg && text != negative_text_hidden ? 2u : 1u);
  }
  Result<std::vector<float>> latent = h3::torch_randn_f32(static_cast<std::uint64_t>(job.seed), tokens * 64);
  if (!latent) return std::move(latent).take_error();
  const std::vector<double> sigmas = ladder_for(spec_.id, plan_res->steps, tokens);
  if (sigmas.size() < 2) return make_error(Errc::Corrupt, "dit2d: the family's sigma ladder is empty");
  const std::uint32_t total_steps = static_cast<std::uint32_t>(sigmas.size() - 1);
  if (!start_latent.empty()) {
    img2img_start_step = static_cast<std::uint32_t>(
        std::lround((1.0F - job.denoise) * static_cast<double>(total_steps)));
    if (img2img_start_step >= total_steps) img2img_start_step = total_steps - 1u;
    const float sigma_start = static_cast<float>(sigmas[img2img_start_step]);
    for (std::size_t i = 0; i < latent.value().size(); ++i) {
      latent.value()[i] = sigma_start * latent.value()[i] + (1.0F - sigma_start) * start_latent[i];
    }
  }
  // The stage-3 decoder's host side (weights, memory plan, descriptor preflight) is built before the
  // denoise when the model is cached: its device buffers are then allocated by initialize_device()
  // immediately after the last denoise step, while the card is still busy and the process's WDDM
  // residency budget is high. Created after the pause, the 1.5 GB scratch arena is placed in shared
  // system memory beside the cached bank (observed: 1,538 MB shared, decode 2.4 s -> 5.9 s).
  host::Context* decode_ctx = (cache_enabled && model.ctx) ? model.ctx.get() : &ctx.value();
  std::optional<SafetensorsFile> vae_file;
  std::optional<QwenVaeDecoder> vae;
  if (cache_enabled) {
    Result<SafetensorsFile> opened = SafetensorsFile::open(files_.vae);
    if (!opened) return std::move(opened).take_error();
    vae_file.emplace(std::move(opened).value());
    // The decoder's plan does not fit beside the cached model before the denoise (said when the decoder is created, or when its
    // buffers are allocated). The preallocation is given up, not the job: after the denoise, with the DiT's transient buffers let go,
    // the decoder is made the way of a run that preallocated nothing, and that path lets the cache go if it still does not fit.
    // (It was the job that ended here.)
    const auto refuse_prealloc = [&]() {
      host::trace_mark("vae_prealloc_refused");
      vae.reset();
      vae_file.reset();
      StageLog::merge(vae_decode_route, stage_log.end("vae_decoder", "vae_decode"));
    };
    const bool cache_to_keep = cached_model().valid;
    Result<QwenVaeDecoder> prepared = QwenVaeDecoder::create(*decode_ctx, vae_file.value(), gh, gw, /*defer_device=*/true);
    if (!prepared && prepared.error().code == Errc::OutOfMemory && cache_to_keep) {
      refuse_prealloc();
    } else {
      if (!prepared) return std::move(prepared).take_error();
      vae.emplace(std::move(prepared).value());
      // Allocate the decoder's device buffers now, while the free VRAM is still unfragmented by the
      // denoise stage's scratch: requested after the denoise frees 4.5 GB in scattered buffers, the
      // 1.5 GB scratch arena was placed in shared system memory (observed 1,538 MB, decode 5.9 s
      // instead of 2.4 s) even with the DXGI budget 8 GB under its ceiling.
      host::trace_mark("vae_prepared");
      if (Result<void> initialized = vae->initialize_device(); !initialized) {
        if (initialized.error().code != Errc::OutOfMemory || !cache_to_keep) {
          return std::move(initialized).take_error();
        }
        refuse_prealloc();
      } else if (cache_hit && cached_model().denoise_transient_bytes > 0 && free_on(*decode_ctx) < cached_model().denoise_transient_bytes) {
        // A model served from the cache is here in its released state, and the plan was checked against room the denoise is about to
        // use again: with less free than its last denoise left beside the model, the preallocation is given up as well.
        refuse_prealloc();
      } else {
        host::trace_mark("vae_preinitialized");
        StageLog::merge(vae_decode_route, stage_log.end("vae_decoder", "vae_decode"));
      }
    }
  }
  stage_log.begin();
  emit_phase("denoise");
  host::trace_mark("denoise_begin", total_steps, cfg ? 1u : 0u);
  host::op_profile_reset();  // a diagnostic (ZETHUS_OP_PROFILE): the table of this job's denoise loop alone
  for (std::size_t step = img2img_start_step; step + 1 < sigmas.size(); ++step) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during denoise");
    const auto step_begun = std::chrono::steady_clock::now();
    const double t = sigmas[step];
    auto predict = [&](const std::vector<float>& states) -> Result<std::vector<float>> {
      if (krea) return model.krea_dit.value().run(latent.value(), states, t, gh, gw, cond_tokens, cond_spans);
      return model.qwen_dit.value().run(latent.value(), states, gh, gw, t);
    };
    std::vector<float> velocity, negative;
    if (legs_block_major) {
      // both legs of the step through the blocks together: the same two runs, each block loaded once
      Result<K2DiT::CfgStep> both =
          model.krea_dit->run_pair(latent.value(), text, negative_text_hidden, t, gh, gw, cond_tokens, cond_spans);
      if (!both) return std::move(both).take_error();
      velocity = std::move(both->positive);
      negative = std::move(both->negative);
    } else {
      Result<std::vector<float>> guided = predict(text);
      if (!guided) return std::move(guided).take_error();
      velocity = std::move(guided).value();
      if (cfg) {
        Result<std::vector<float>> unguided = predict(negative_text_hidden);
        if (!unguided) return std::move(unguided).take_error();
        negative = std::move(unguided).value();
      }
    }
    if (cfg) {  // the same Euler merge either way: the guidance is not the traversal's to change
      for (std::size_t i = 0; i < velocity.size(); ++i) {
        velocity[i] = negative[i] + job.guide_scale * (velocity[i] - negative[i]);
      }
    }
    models::dit2d::euler_update(*latent, velocity, t, sigmas[step + 1]);
    const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_begun).count();
    if (callbacks.step) callbacks.step(static_cast<std::uint32_t>(step + 1), total_steps, step_s);
    emit_vram(ctx.value());
    host::op_profile_flush();  // the table so far, after every step: a cancelled job leaves its steps' profile behind
  }
  host::trace_mark("denoise_done");
  const std::uint64_t live_at_denoise_end = cache_enabled ? cached_model().live_bytes() : 0;
  std::uint64_t tail_prefetches = 0, tail_reloads = 0, projected_row_bytes = 0;  // the job's own, read while the model is still here
  std::uint64_t cfg_block_major_steps = 0;
  if (krea && model.krea_dit) {
    tail_prefetches = model.krea_dit->tail_prefetch_count() - tail_prefetches_before;
    tail_reloads = model.krea_dit->tail_reload_count() - tail_reloads_before;
    projected_row_bytes = model.krea_dit->projected_row_bytes() - projected_before;
    cfg_block_major_steps = model.krea_dit->block_major_step_count() - block_major_before;
  }
  // The transformer's stage is its load and its ladder together; what follows (the decoder's buffers) is the decoder's.
  StageLog::merge(dit_route, stage_log.end("transformer", "denoise"));
  stage_log.begin();
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled before decode");

  // ---- stage 2 is over. A run that does not cache its model gives the DiT's device buffers, the
  // adapters' LoRA mappings and the transformer mapping back before the VAE stage loads anything;
  // a caching run keeps them resident for the next job of the same model.
  std::vector<models::AdapterOutcome> adapter_outcomes;
  if (model.stack) {
    const auto outcomes = model.stack->outcomes();
    adapter_outcomes.assign(outcomes.begin(), outcomes.end());
  }
  if (!cache_enabled) {
    model.reset();
  } else if (model.valid) {
    // The cached model stays for the next job, but its transient buffers (text-fusion/projection
    // device weights and the run scratch) are let go so the VAE decoder's working set fits beside
    // the resident block bank without spilling into shared memory. The next run re-uploads them.
    if (krea && model.krea_dit) model.krea_dit->release_transient();
    if (!krea && model.qwen_dit) model.qwen_dit->release_transient();
    // what the release gave back is what the next run brings back (a model just built held part of it before its first denoise, so
    // the growth during the denoise alone would understate it)
    if (live_at_denoise_end > cached_model().live_bytes()) {
      cached_model().denoise_transient_bytes = live_at_denoise_end - cached_model().live_bytes();
    }
  }
  // Stage unload again for a non-caching run: its denoise context goes before the decoder allocates.
  // A caching run's local context has been empty since the text stage and the model lives in its
  // own context, so no unload is needed and the decoder's device buffers initialize at once.
  if (!cache_enabled) {
    if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();
  }
  emit_vram(ctx.value());
  host::trace_mark("denoise_unloaded");

  const auto log_free = [&](const char* tag) {
    if (!host::trace_enabled()) return;
    if (Result<host::DeviceInfo> inf = decode_ctx->info(); inf) {
      host::trace_mark(tag, static_cast<std::uint32_t>(inf.value().free_memory_bytes >> 20),
                       static_cast<std::uint32_t>(inf.value().total_memory_bytes >> 20));
    }
  };
  log_free("free_before_vae");
  if (host::trace_enabled()) {
    const WddmBudget wm = wddm_budget();
    if (wm.ok) host::trace_mark("wddm_before_vae", static_cast<std::uint32_t>(wm.budget >> 20), static_cast<std::uint32_t>(wm.usage >> 20));
  }
  if (cache_enabled && vae) {
    Result<void> initialized = vae->initialize_device();
    if (!initialized && cached_model().valid && initialized.error().code == Errc::OutOfMemory) {
      // The decoder's plan needs more than the cached model leaves free: the cache is only a
      // speed cache, so it is let go and the decoder is created fresh on the local context.
      host::trace_mark("model_cache_evicted_for_vae_decode");
      vae.reset();
      vae_file.reset();
      cached_model().reset();
      decode_ctx = &ctx.value();
    } else if (!initialized) {
      return std::move(initialized).take_error();
    }
  }
  // ---- stage 3: decode. The VAE mapping and its decoder live to the release below; nothing of the denoise stage
  // is left beside them. When the model cache is kept, the decoder lives on the cached context itself so the
  // resident block bank and the decoder share one context.
  if (!vae) {
    if (!vae_file) {
      Result<SafetensorsFile> opened = SafetensorsFile::open(files_.vae);
      if (!opened) return std::move(opened).take_error();
      vae_file.emplace(std::move(opened).value());
    }
    Result<QwenVaeDecoder> made = QwenVaeDecoder::create(*decode_ctx, vae_file.value(), gh, gw);
    if (!made && cache_enabled && cached_model().valid && made.error().code == Errc::OutOfMemory) {
      host::trace_mark("model_cache_evicted_for_vae_decode");
      cached_model().reset();
      decode_ctx = &ctx.value();
      Result<QwenVaeDecoder> retried = QwenVaeDecoder::create(*decode_ctx, vae_file.value(), gh, gw);
      if (!retried) return std::move(retried).take_error();
      vae.emplace(std::move(retried).value());
    } else {
      if (!made) return std::move(made).take_error();
      vae.emplace(std::move(made).value());
    }
  }
  if (host::trace_enabled()) {
    const WddmBudget wm = wddm_budget();
    if (wm.ok) host::trace_mark("wddm_after_vae", static_cast<std::uint32_t>(wm.budget >> 20), static_cast<std::uint32_t>(wm.usage >> 20));
  }
  emit_phase("vae_decode");
  host::trace_mark("vae_created");
  log_free("free_after_vae_create");
  emit_vram(ctx.value());
  Result<wan22::VaeTensor> rgb = vae.value().decode(latent.value());
  if (!rgb) return std::move(rgb).take_error();
  emit_vram(ctx.value());
  host::trace_mark("vae_done");
  StageLog::merge(vae_decode_route, stage_log.end("vae_decoder", "vae_decode"));
  log_free("free_after_vae_decode");

  // The peak is the largest single stage's live footprint (each stage ran on its own context
  // and handed the card back - unload_stage accumulated their peaks). The VAE stage's release
  // hands the card back before the export runs, which is host only; what the plugin answers
  // to the destruction has nobody left to tell (the image is already decoded).
  const std::size_t peak_bytes = std::max(
      {peak_live_bytes, ctx.value().allocation_stats().peak_live_bytes, cached_model().peak_bytes()});
  vae.reset();
  vae_file.reset();
  emit_vram(ctx.value());
  (void)ctx.value().destroy();
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif

  // ---- export: host only, with the card given back.
  stage_log.begin();
  emit_phase("export");
  Result<media::RgbaImage> img = to_image(rgb.value(), plan_res->width, plan_res->height);
  if (!img) return std::move(img).take_error();
  Result<std::vector<std::uint8_t>> png = media::encode_png(img.value(), /*keep_alpha=*/false);
  if (!png) return std::move(png).take_error();
  if (!job.output_file.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(job.output_file.parent_path(), ec);
    std::ofstream out(job.output_file, std::ios::binary | std::ios::trunc);
    if (!out) return make_error(Errc::Io, "dit2d: cannot open '" + job.output_file.string() + "' for writing");
    out.write(reinterpret_cast<const char*>(png->data()), static_cast<std::streamsize>(png->size()));
    out.flush();
    if (!out) return make_error(Errc::Io, "dit2d: writing '" + job.output_file.string() + "' failed");
  }
  host::trace_mark("export_done");
  export_route = stage_log.end("export", "export");
  export_route.route = "host";  // the PNG is encoded on the core's CPU: no model, and the card has been given back
  emit_phase("end_to_end");
  host::trace_flush();  // ZETHUS_STEP_TRACE: this job's phase marks, after the work so writing them costs nothing

  PipelineOutcome outcome;
  outcome.served_width = plan_res->width;
  outcome.served_height = plan_res->height;
  outcome.steps_executed = total_steps - img2img_start_step;
  outcome.blocks_resident = resident_blocks;
  outcome.resident_weight_bytes = resident_weight_bytes;
  outcome.residency = residency;
  outcome.blocks_streamed = blocks_streamed;
  outcome.tail_prefetches = tail_prefetches;
  outcome.tail_reloads = tail_reloads;
  outcome.projected_row_bytes = projected_row_bytes;
  outcome.cfg_block_major_steps = cfg_block_major_steps;
  outcome.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
  outcome.peak_memory_bytes = peak_bytes;
  outcome.format = "png";
  outcome.adapters = std::move(adapter_outcomes);
  outcome.model_cache_hit = cache_hit;
  outcome.stages = {std::move(vision_route), std::move(text_route), std::move(vae_encode_route), std::move(dit_route),
                    std::move(vae_decode_route), std::move(export_route)};
  return outcome;
}

}  // namespace zethus::core::dit2d
