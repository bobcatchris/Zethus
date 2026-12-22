#include "zethus/core/ipc/engine.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <new>
#include <random>
#include <span>
#include <string_view>
#include <system_error>

#include "zethus/core/ipc/adapters.hpp"
#include "zethus/core/ipc/copy_receipt.hpp"
#include "zethus/core/ipc/dit2d_receipt.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_pictures.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/core/ipc/trace.hpp"
#include "zethus/core/gemma_text.hpp"
#include "zethus/core/ltx25_gemma.hpp"
#include "zethus/core/ltx25_picture_stage.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/mosr_upscaler.hpp"
#include "zethus/core/wan22_pipeline.hpp"
#include "zethus/core/dit2d_pipeline.hpp"
#include "zethus/core/qwen9b_text.hpp"
#include "zethus/core/ph3_pipeline.hpp"
#include "zethus/core/vram_tier.hpp"  // Z-820 O4: the door judges at the device's own tier
#include "zethus/formats/json.hpp"
#include "zethus/media/image.hpp"
#include "zethus/media/outpaint.hpp"
#include "zethus/models/adapter_binding.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/tokenizers/prompt_clean.hpp"
#include "zethus/tokenizers/tokenizer.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace zethus::ipc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_of(Clock::duration d) { return std::chrono::duration<double>(d).count(); }
double rounded(double value, double scale) { return std::round(value * scale) / scale; }

std::filesystem::path resolve_mosr_weights(const std::filesystem::path& checkpoint_root) {
  std::error_code ec;
  for (const auto& candidate : {checkpoint_root / "upscalers" / core::upscale::kMosrWeightsFile,
                                checkpoint_root / core::upscale::kMosrWeightsFile}) {
    if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
  }
  return {};
}

bool is_picture_path(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
}

Result<std::vector<std::uint8_t>> read_binary_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return make_error(Errc::Io, "cannot open file '" + path.string() + "'");
  const std::streamsize size = in.tellg();
  if (size <= 0) return make_error(Errc::InvalidArgument, "input file '" + path.string() + "' is empty");
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
    return make_error(Errc::Io, "failed reading '" + path.string() + "'");
  }
  return bytes;
}

Status write_binary_file(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return make_error(Errc::Io, "cannot open '" + path.string() + "' for writing");
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  out.flush();
  if (!out) return make_error(Errc::Io, "writing '" + path.string() + "' failed");
  return {};
}

// ------------------------------------------------------------------------------------ model resolution

struct Resolved {
  std::string family;
  std::string component;  // the manifest component the id named, when it named one
  bool reserved{false};   // one of the ids that name the conformance workload itself
};

constexpr std::string_view kReservedIds[] = {"mock", "conformance"};

// The Director's camera move id as the gateway reads it: trimmed and lower case ("  Zoom_In " -> "zoom_in").
std::string folded_move_id(std::string_view id) {
  std::size_t begin = 0;
  std::size_t end = id.size();
  while (begin < end && std::isspace(static_cast<unsigned char>(id[begin])) != 0) ++begin;
  while (end > begin && std::isspace(static_cast<unsigned char>(id[end - 1])) != 0) --end;
  std::string folded(id.substr(begin, end - begin));
  for (char& c : folded) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return folded;
}

// The last element of a manifest path ("a/b/c.safetensors" -> "c.safetensors").
std::string_view file_name(std::string_view path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

// The same without the checkpoint suffix ("c"). The gateway lists a checkpoint under its file's stem and sends that as the job's model id, and its
// catalogue lists both kinds of checkpoint file there are (.safetensors and .gguf, whatever the case: it lower-cases a suffix before it looks), so
// the stem of each of them is a name for it. (Z-217: a GGUF checkpoint, the uncensored family's main one, was not one before.)
std::string_view file_stem(std::string_view path) {
  std::string_view name = file_name(path);
  for (const std::string_view suffix : {std::string_view(".safetensors"), std::string_view(".gguf")}) {
    if (name.size() < suffix.size()) continue;
    const std::string_view tail = name.substr(name.size() - suffix.size());
    const bool same = std::equal(tail.begin(), tail.end(), suffix.begin(),
                                 [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == static_cast<unsigned char>(b); });
    if (same) return name.substr(0, name.size() - suffix.size());
  }
  return name;
}

// A model id names a family, or one of the family's components by its manifest path, its file name, or its file
// name without the suffix (what a model picker shows). Families are compared and reported by their canonical key
// (models::canonical_family): an id or a manifest that still uses an older spelling of a key is the same family as
// the one that uses the settled spelling, and the answer is always the settled one.
std::optional<Resolved> resolve(const EngineConfig& config, std::string_view id) {
  if (id.empty()) return std::nullopt;
  const std::string_view wanted = models::canonical_family(id);
  for (const models::Manifest& manifest : config.manifests) {
    const std::string family(models::canonical_family(manifest.family));
    if (family == wanted) return Resolved{family, {}, false};
    for (const models::ManifestComponent& component : manifest.components) {
      if (component.path == id || file_name(component.path) == id || file_stem(component.path) == id) {
        return Resolved{family, component.id, false};
      }
    }
  }
  for (std::string_view reserved : kReservedIds) {
    if (reserved == id) return Resolved{"conformance", {}, true};
  }
  return std::nullopt;
}

// The families this core has a native pipeline for. A manifest can describe a family whose pipeline is not written
// yet. That is catalogue knowledge, not a capability: the core does not advertise such a family as a model, and a
// job for it is refused for that reason rather than run through another family's pipeline. Both families a manifest
// describes today have one: the LTX 2.5 distilled two-stage pipeline and, since IPC 1.2, the two MiniMax H3 families, FL2VA
// and FastH3 Omni (the transformer and the sampler; the text encoder, noise tape and VAEs are the gateway's stages around them).
// FastH3 Omni, in either of its files: the int8 ConvRot one and the W4A8 one (one student: the same blocks, PDD heads, VSA attention and sampler).
bool is_fasth3_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "h3_fasth3_omni" || canonical == "h3_fasth3_omni_w4a8";
}

// FL2VA's architecture and sampler on a transformer whose AdaLN is a curve table: the 10Eros NVFP4-HQ export (rank 16, grid 4097),
// the W4A8 export of the pruned FL2VA (rank 8, grid 1025) and the W4A8 export of the pruned Ref2VA (the same curve table: it has every
// tensor name of the FL2VA W4A8 file). The table's own shape says the grid and the rank of the file (h3::curve_transformer_dims).
bool is_curve_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "h3_eros" || canonical == "h3_fl2va_w4a8" || canonical == "h3_ref2va_w4a8";
}

bool is_h3_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "h3_fl2va" || is_curve_family(family) || is_fasth3_family(family);
}

// P-H3 Image is an H3-shaped transformer, but not a staged H3 job: this family has its own 100% in-core route.
bool is_ph3_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ph3_image" || canonical == "minimax_h3_image" || canonical == "minimax_h3_image_hybrid";
}

bool is_wan22_family(std::string_view family) { return models::canonical_family(family) == "wan22"; }

bool is_ltx_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ltx25_distilled" || canonical == "ltx25_uncensored" ||
         canonical == "ltx23_distilled" || canonical == "ltx23_uncensored" ||
         canonical == "sulphur";
}

bool is_dit2d_family(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "qwen21_base" || canonical == "qwen21_turbo" ||
         canonical == "qwen21_noctq" || canonical == "krea_noct" ||
         canonical == "krea2_turbo" || canonical == "krea2_raw";
}

bool has_native_pipeline(std::string_view family) {
  return is_ltx_family(family) || is_h3_family(family) || is_ph3_family(family) || is_wan22_family(family) || is_dit2d_family(family);
}

// What `auto` is for a family whose manifest declares attention modes and no dense one: FastH3 Omni lists only "vsa", its dense flash is
// not a mode of that model, so `auto` never falls to it and is the family's own sparse mode. For every family that declares a dense mode
// (or none at all) `auto` stays `auto`, which the pipeline resolves by the sparse module's advice.
h3::AttentionChoice auto_for_family(const models::ManifestFamilyFields& fields) {
  const auto declares = [&fields](const char* mode) {
    return std::find(fields.attention_modes.begin(), fields.attention_modes.end(), mode) != fields.attention_modes.end();
  };
  // A family that declares dense modes and no sparse one (the Ref2VA W4A8 export: its own predictor is not a file the engine carries) runs the fused dense kernel:
  // `auto` for it never reaches the Veda module, whose predictor was made for another model.
  if (!fields.attention_modes.empty() && !declares("veda") && !declares("vsa") && (declares("flash") || declares("sdpa"))) return h3::AttentionChoice::Flash;
  if (fields.attention_modes.empty() || declares("flash") || declares("sdpa")) return h3::AttentionChoice::Auto;
  if (declares("vsa")) return h3::AttentionChoice::Vsa;
  if (declares("veda")) return h3::AttentionChoice::Veda;
  return h3::AttentionChoice::Auto;
}

// Whether a family may use the Veda module at all: its manifest declares "veda" (a manifest that declares no modes places no limit, as the validator reads it).
// The module is built from the predictor bundle of the FL2VA-class families; a family whose manifest names only dense modes gets none, so no `auto` and no
// request reaches a predictor made for another model.
bool family_may_use_veda(const models::ManifestFamilyFields* fields) {
  if (fields == nullptr || fields->attention_modes.empty()) return true;
  return std::find(fields->attention_modes.begin(), fields->attention_modes.end(), "veda") != fields->attention_modes.end();
}
bool family_may_use_veda(const models::Manifest* manifest) {
  return family_may_use_veda(manifest != nullptr && manifest->family_fields ? &*manifest->family_fields : nullptr);
}

// ------------------------------------------------------------------------------------------ workload

// One GEMM per step: C[64x64] = A[64x64] * B[64x64] in F32, row-major, on inputs derived from the seed. The
// inputs are multiples of 1/4 in [-1, 1], so every product and every partial sum is exact in a float and a
// correct plugin returns the host reference bit for bit; the check still allows the F32 tolerance of the
// conformance suite (relative 4e-6, absolute 1e-6) because a device is not obliged to sum in a fixed order.
constexpr std::size_t kDim = 64;

struct StepStats {
  double gemm_s{0.0};
  double max_abs_error{0.0};
  bool matches{false};
  std::string implementation;
};

std::uint64_t splitmix(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

float dyadic(std::uint64_t& state) {
  const int steps_of_a_quarter = static_cast<int>(splitmix(state) % 9u) - 4;
  return static_cast<float>(steps_of_a_quarter) / 4.0f;
}

class Workload {
 public:
  static Result<Workload> open(const host::Plugin& plugin, const zethus_gemm_desc& desc) {
    Result<host::Context> ctx = plugin.create_context(0);
    if (!ctx) return std::move(ctx).take_error();
    const std::uint64_t bytes = static_cast<std::uint64_t>(kDim * kDim * sizeof(float));
    Result<host::Buffer> a = ctx->allocate(bytes);
    if (!a) return std::move(a).take_error();
    Result<host::Buffer> b = ctx->allocate(bytes);
    if (!b) return std::move(b).take_error();
    Result<host::Buffer> c = ctx->allocate(bytes);
    if (!c) return std::move(c).take_error();
    return Workload(std::move(ctx).value(), std::move(a).value(), std::move(b).value(), std::move(c).value(), desc);
  }

  std::uint64_t bytes_held() const { return a_.size_bytes() + b_.size_bytes() + c_.size_bytes(); }

  Result<StepStats> run_step(std::uint64_t seed, std::uint32_t step) {
    std::uint64_t state = seed ^ (static_cast<std::uint64_t>(step) * 0xD6E8FEB86659FD93ull);
    for (float& v : ha_) v = dyadic(state);
    for (float& v : hb_) v = dyadic(state);
    if (Status s = ctx_.upload(a_, 0, std::as_bytes(std::span<const float>(ha_))); !s.ok()) return std::move(s).take_error();
    if (Status s = ctx_.upload(b_, 0, std::as_bytes(std::span<const float>(hb_))); !s.ok()) return std::move(s).take_error();

    StepStats stats;
    const auto begun = Clock::now();
    Result<host::GemmRunReport> report = ctx_.gemm(desc_, host::BufferRef{&a_, 0}, host::BufferRef{&b_, 0}, host::BufferRef{&c_, 0});
    if (!report) return std::move(report).take_error();
    if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
    stats.gemm_s = seconds_of(Clock::now() - begun);
    stats.implementation = report->implementation;

    if (Status s = ctx_.download(c_, 0, std::as_writable_bytes(std::span<float>(hc_))); !s.ok()) return std::move(s).take_error();
    stats.matches = true;
    for (std::size_t i = 0; i < kDim; ++i) {
      for (std::size_t j = 0; j < kDim; ++j) {
        double want = 0.0;
        for (std::size_t k = 0; k < kDim; ++k) want += static_cast<double>(ha_[i * kDim + k]) * static_cast<double>(hb_[k * kDim + j]);
        const double got = static_cast<double>(hc_[i * kDim + j]);
        const double error = std::fabs(got - want);
        if (!(error <= 4e-6 * std::fabs(want) + 1e-6)) stats.matches = false;  // a NaN fails here too
        if (error > stats.max_abs_error || std::isnan(error)) stats.max_abs_error = error;
      }
    }
    return stats;
  }

 private:
  Workload(host::Context ctx, host::Buffer a, host::Buffer b, host::Buffer c, const zethus_gemm_desc& desc)
      : ctx_(std::move(ctx)), a_(std::move(a)), b_(std::move(b)), c_(std::move(c)), desc_(desc), ha_(kDim * kDim), hb_(kDim * kDim), hc_(kDim * kDim) {}

  host::Context ctx_;
  host::Buffer a_;
  host::Buffer b_;
  host::Buffer c_;
  zethus_gemm_desc desc_;
  std::vector<float> ha_;
  std::vector<float> hb_;
  std::vector<float> hc_;
};

// 2*m*n*k floating-point operations in the workload's GEMM.
constexpr double kGemmFlops = 2.0 * static_cast<double>(kDim) * static_cast<double>(kDim) * static_cast<double>(kDim);

bool gpu_lease_held() {
  const char* value = std::getenv("ZETHUS_GPU_LEASE_HELD");
  if (!value) return false;
  std::string_view v(value);
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n')) v.remove_suffix(1);
  return v == "1" || v == "true" || v == "TRUE";
}

std::int64_t pick_seed() {
  std::random_device entropy;
  return static_cast<std::int64_t>(entropy() & 0x7fffffffu);
}

}  // namespace

// The families whose text encoder (the manifest's text_encoder component, Gemma 4) the core runs itself when a job sends token ids (IPC 1.4).
bool has_core_text_stage(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ltx25_distilled" || canonical == "ltx25_uncensored";
}

// The families whose text encoder (the manifest's text_encoder component, Qwen3-VL) the core runs itself when a job sends token ids: the H3 families, which share
// the one encoder (the same checkpoint file under every manifest).
bool has_core_h3_text_stage(std::string_view family) { return is_h3_family(family); }

// The families whose clip the core decodes itself when a job asks (IPC 1.5): the H3 families, which share the two VAE checkpoints (the manifests' video_vae and audio_vae).
bool has_core_h3_decode_stage(std::string_view family) { return is_h3_family(family); }

// The families whose first and last pictures the core turns into the job's latents, prompt states and noise tape itself when a job sends them as pixels (IPC 1.6):
// the H3 families, which share the Qwen3-VL checkpoint (its vision tower and its language model) and the video VAE's encoder.
bool has_core_h3_pictures_stage(std::string_view family) { return is_h3_family(family); }

// The families whose first frame the core holds at a staged picture: the LTX families, whose joint pass takes tokens held at a clean latent.
bool has_core_first_frame_stage(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ltx25_distilled" || canonical == "ltx25_uncensored";
}

// The families whose last frame the core guides with a staged picture: the same, for the same reason (one more conditioning of the same joint pass).
bool has_core_last_frame_stage(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ltx25_distilled" || canonical == "ltx25_uncensored";
}

// The families whose pictures the core encodes itself (IPC 1.7): the LTX 2.5 families, whose video VAE encoder is ltx25::VideoEncoder.
bool has_core_picture_stage(std::string_view family) {
  const std::string_view canonical = models::canonical_family(family);
  return canonical == "ltx25_distilled" || canonical == "ltx25_uncensored";
}

// ------------------------------------------------------------------------------------------- helpers

std::uint64_t unix_time_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

std::string new_job_id() {
  std::random_device entropy;
  std::array<std::uint8_t, 16> bytes{};
  for (std::size_t i = 0; i < bytes.size(); i += 4) {
    const std::uint32_t word = static_cast<std::uint32_t>(entropy());
    for (std::size_t j = 0; j < 4; ++j) bytes[i + j] = static_cast<std::uint8_t>((word >> (8 * j)) & 0xffu);
  }
  return hex_encode(bytes);
}

std::string json_number(double value) {
  if (!std::isfinite(value)) return "null";
  std::array<char, 64> buffer{};
  const std::to_chars_result written = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (written.ec != std::errc{}) return "null";
  return std::string(buffer.data(), written.ptr);
}

Event make_outcome_event(std::string_view name, std::string job_id, std::string rest_json, std::string error,
                         double cancel_latency_ms, double flag_set_ms, double wall_s) {
  Event event;
  event.name = std::string(name);
  event.job_id = std::move(job_id);
  event.ts_unix_ns = unix_time_ns();
  event.mode = "native";
  JobOutcome outcome;
  outcome.status = event.name;
  outcome.result_json = std::move(rest_json);
  outcome.error = std::move(error);
  outcome.cancel_latency_ms = cancel_latency_ms;
  outcome.flag_set_ms = flag_set_ms;
  outcome.wall_s = wall_s;
  event.body = std::move(outcome);
  return event;
}

Event make_generic_event(std::string_view name, std::string job_id, std::string json) {
  Event event;
  event.name = std::string(name);
  event.job_id = std::move(job_id);
  event.ts_unix_ns = unix_time_ns();
  event.mode = "native";
  event.body = GenericEvent{std::move(json)};
  return event;
}

// --------------------------------------------------------------------------------------------- engine

struct JobEngine::Job {
  std::string id;
  std::uint64_t owner{0};
  GenerateSpec spec;
  Resolved model;
  Clock::time_point accepted_at;

  std::mutex mutex;
  std::condition_variable cv;
  bool cancel_requested{false};
  Clock::time_point cancel_at;
  std::string cancel_reason;
  bool finished{false};
};

JobEngine::JobEngine(EngineConfig config, EventSink& sink) : config_(std::move(config)), sink_(sink) {}

JobEngine::~JobEngine() {
  cancel_all("the engine is shutting down");
  (void)wait_idle(std::chrono::seconds(10));
  std::thread worker;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    worker = std::move(worker_);
  }
  if (worker.joinable()) worker.join();
}

Status JobEngine::prepare() {
  if (config_.backend.empty()) return make_error(Errc::InvalidArgument, "no backend named");
  const std::filesystem::path file = host::plugin_path(config_.plugin_dir, config_.backend);
  Result<host::Plugin> plugin = host::Plugin::load(file);
  if (!plugin) {
    Error e = std::move(plugin).take_error();
    e.message = "backend '" + config_.backend + "': " + e.message;
    return e;
  }
  Result<host::BackendDescription> described = plugin->describe();
  if (!described) return std::move(described).take_error();
  if (described->device && !gpu_lease_held()) {
    return make_error(Errc::Unsupported,
                      "backend '" + config_.backend +
                          "' executes on an accelerator, and nothing may start work on the GPU without the lease: "
                          "acquire it with tools/ops/gpu_lease.py and set ZETHUS_GPU_LEASE_HELD=1");
  }

  zethus_gemm_desc desc = host::make_gemm_desc();
  const std::int64_t dim = static_cast<std::int64_t>(kDim);
  desc.m = dim;
  desc.n = dim;
  desc.k = dim;
  desc.batch = 1;
  desc.a_type = ZETHUS_DTYPE_F32;
  desc.b_type = ZETHUS_DTYPE_F32;
  desc.c_type = ZETHUS_DTYPE_F32;
  desc.compute_type = ZETHUS_DTYPE_F32;
  desc.lda = dim;
  desc.ldb = dim;
  desc.ldc = dim;
  desc.alpha = 1.0;
  desc.beta = 0.0;
  // config_ outlives workload_desc_, so the name it holds stays valid for as long as the descriptor is used.
  if (!config_.gemm_implementation.empty()) desc.implementation = config_.gemm_implementation.c_str();
  if (Status check = plugin->gemm_check(desc); !check.ok()) {
    Error e = std::move(check).take_error();
    e.message = "backend '" + config_.backend + "' cannot run the conformance GEMM: " + e.message;
    return e;
  }
  description_ = std::move(described).value();
  workload_desc_ = desc;
  plugin_ = std::move(plugin).value();
  return {};
}

Capabilities JobEngine::capabilities() const {
  Capabilities caps;
  const auto add = [&caps](std::string key, std::string value) { caps.push_back(Capability{std::move(key), std::move(value)}); };
  add("backend", config_.backend);
  add("backend.device", description_.device ? "true" : "false");
  add("backend.version", description_.version);
  add("workload", "protocol_conformance");
  add("produces_media", "false");
  // Prompt+ (Z-845 item 5, IPC 1.9): the core answers enhance jobs itself when the Qwen 9B checkpoint is
  // present. The decoder's parity with the real Python engine is pinned by the ORACLE prefill test
  // (qwen9b_text_test); the claim `prompt.enhancer` carries the receipts ladder for this path.
  std::error_code enhancer_ec;
  std::filesystem::path enhancer_dir = config_.checkpoint_root / "encoders" / "Qwen3_5_9B_Abliterated";
  if (!std::filesystem::is_directory(enhancer_dir, enhancer_ec)) {
    enhancer_dir = config_.checkpoint_root / "Qwen3_5_9B_Abliterated";
  }
  const bool prompt_enhancer_carried = std::filesystem::is_directory(enhancer_dir, enhancer_ec);
  if (prompt_enhancer_carried) {
    add(std::string(kPromptEnhancerStageName), qualification_for(kPromptEnhancerStageName));
    // Handoff Section 5: this core takes a thinking allowance on enhance_prompt (EnhancePromptSpec's thinking_tokens), and this is
    // the most. A gateway reads it before it sends one, and does not send one to a core that does not say it.
    add("prompt.enhancer.thinking", std::to_string(core::qwen9b::kMaxThinkingTokens));
  }
  const bool upscale_carried = !resolve_mosr_weights(config_.checkpoint_root).empty();
  std::string cmds = "generate,cancel,settings,ping,shutdown";
  if (upscale_carried) cmds += ",upscale";
  if (prompt_enhancer_carried) cmds += ",enhance_prompt";
  add("commands", std::move(cmds));
  add("unsupported_commands", upscale_carried ? "benchmark" : "upscale,benchmark");
  add("conformance_model_ids", "mock,conformance");
  bool core_text_advertised = false;
  bool core_h3_text_advertised = false;
  bool core_h3_decode_advertised = false;
  bool core_h3_pictures_advertised = false;
  bool core_h3_tape_advertised = false;
  bool core_first_frame_advertised = false;
  bool core_last_frame_advertised = false;
  bool core_picture_advertised = false;
  for (const models::Manifest& manifest : config_.manifests) {
    const std::string family(models::canonical_family(manifest.family));
    // Only a family the core can run is a model it advertises: the gateway routes on this key. FastH3 Omni runs on its VSA attention and
    // nothing else, so a core without that module does not carry it.
    if (!has_native_pipeline(family)) continue;
    if (is_fasth3_family(family) && !config_.h3_vsa_attention) continue;
    add("model." + family, qualification_for(family));
    if (has_core_text_stage(family) && !core_text_advertised) {
      // IPC 1.4: this core can encode the prompt itself from its token ids (ltx25_gemma.hpp). The gateway sends ids only to a core that says so, and by
      // default only to one whose claim for it reaches the route's minimum: the state is the claim named kTextStageName ("text.gemma4", a file of the claims
      // directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kTextStageName), qualification_for(kTextStageName));
      core_text_advertised = true;
    }
    if (has_core_h3_text_stage(family) && !core_h3_text_advertised) {
      // This core can encode an H3 prompt itself from its token ids (h3_text.hpp, the Qwen3-VL layers): the same rule, the claim named kH3TextStageName
      // ("text.qwen3vl", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kH3TextStageName), qualification_for(kH3TextStageName));
      core_h3_text_advertised = true;
    }
    if (has_core_h3_decode_stage(family) && !core_h3_decode_advertised) {
      // This core can decode an H3 clip itself (h3_clip_decode.hpp: the video VAE and the audio VAE over the job's two latents): the same rule, the claim named
      // kH3DecodeStageName ("decode.h3", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kH3DecodeStageName), qualification_for(kH3DecodeStageName));
      core_h3_decode_advertised = true;
    }
    if (has_core_h3_pictures_stage(family) && !core_h3_pictures_advertised) {
      // This core can take an H3 job's pictures as pixels and make their latents, the prompt's states with the vision tower and the noise tape itself (h3_pictures.hpp):
      // the same rule, the claim named kH3PicturesStageName ("pictures.h3", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kH3PicturesStageName), qualification_for(kH3PicturesStageName));
      core_h3_pictures_advertised = true;
    }
    if (has_core_h3_text_stage(family) && !core_h3_tape_advertised) {
      // IPC 1.8 (Z-845): this core draws a text-only job's noise tape itself (h3_torch_rng.hpp, the torch-compatible generator - the same
      // tape the gateway's draw_initial_noise draws, within the port's parity tolerance): the same rule, the claim named kH3TapeStageName
      // ("tape.h3", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kH3TapeStageName), qualification_for(kH3TapeStageName));
      core_h3_tape_advertised = true;
    }
    if (has_core_first_frame_stage(family) && !core_first_frame_advertised) {
      // This core holds a clip's first frame at a staged picture (ltx25::PipelineJob::conditions). The gateway stages the picture's latents and
      // sends image_start only to a core that says so, and by default only to one whose claim reaches the route's minimum: the state is the claim named
      // kFirstFrameStageName ("ltx.first_frame", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kFirstFrameStageName), qualification_for(kFirstFrameStageName));
      core_first_frame_advertised = true;
    }
    if (has_core_last_frame_stage(family) && !core_last_frame_advertised) {
      // This core guides a clip's last frame with a staged picture (ltx25::PipelineJob::keyframes), by the same rule: the gateway stages the latents and
      // sends image_end only to a core that says so, at the state the claim named kLastFrameStageName ("ltx.last_frame") gives on this backend, else build_verified.
      add(std::string(kLastFrameStageName), qualification_for(kLastFrameStageName));
      core_last_frame_advertised = true;
    }
    if (has_core_picture_stage(family) && !core_picture_advertised) {
      // IPC 1.7: this core encodes a job's pictures itself (ltx25::encode_job_pictures), from the prepared pixels of image_start and image_end, with its own video
      // VAE encoder. The gateway prepares and sends pixels only to a core that says so, and by default only to one whose claim reaches the route's minimum: the state
      // is the claim named kPictureStageName ("ltx.picture_encode", a file of the claims directory's `stages` directory) on this backend, else build_verified.
      add(std::string(kPictureStageName), qualification_for(kPictureStageName));
      core_picture_advertised = true;
    }
    // The attention modes an H3 job may ask for here, so that the gateway can pick one this core runs (a mode that is not listed is
    // refused by name). "veda" is listed only when this build carries the sparse module; "auto" is that module when it is there and its
    // advice serves the job, and flash when it is not (the Veda module's advice is flash until a quality gate approves it). FastH3 Omni's
    // one mode is "vsa", which is also what `auto` is for it: the family declares no dense mode.
    if (is_fasth3_family(family)) {
      add("attention." + family, "auto,vsa");
    } else if (is_h3_family(family)) {
      // "veda" is a mode of the families whose manifest declares it (a family of dense modes only, the Ref2VA W4A8 export, is never offered the module)
      add("attention." + family, config_.h3_sparse_attention && family_may_use_veda(&manifest) ? "auto,flash,sdpa,veda" : "auto,flash,sdpa");
    }
  }
  return caps;
}

std::string JobEngine::qualification_for(std::string_view family) const {
  return std::string(models::claimed_state(config_.qualifications, family, config_.backend));
}

std::string JobEngine::resolve_family(std::string_view model_id) const {
  const std::optional<Resolved> found = resolve(config_, model_id);
  return found ? found->family : std::string{};
}

// ------------------------------------------------------------------------------------------ validation

namespace {

bool staged_by_path(const std::optional<PayloadRef>& ref) { return ref && !ref->path.empty(); }

bool has_payload_ref(const PayloadRef& ref) {
  const bool has_bytes = ref.inline_bytes.has_value() && !ref.inline_bytes->empty();
  return !ref.path.empty() || has_bytes || ref.region.has_value();
}

Result<std::vector<std::uint8_t>> read_file_bytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    return make_error(Errc::NotFound, "cannot open '" + path.string() + "'");
  }
  const auto sz = in.tellg();
  if (sz < 0) {
    return make_error(Errc::Io, "failed to stat '" + path.string() + "'");
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  if (!bytes.empty() && !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
    return make_error(Errc::Io, "read failed on '" + path.string() + "'");
  }
  return bytes;
}

// The token ids of a job's text_token_ids (IPC 1.4): inline int32 little endian, 1 to the encoder's window of them, none negative. The first thing
// wrong with the reference, or "".
std::string check_text_token_ids(const PayloadRef& ref, std::size_t window = ltx25::kGemmaMaxTokens) {
  if (!ref.inline_bytes || !ref.path.empty() || ref.region) return "text_token_ids must carry its ids inline (int32 little endian), not as a file or a shared window";
  const std::size_t bytes = ref.inline_bytes->size();
  if (bytes == 0 || bytes % 4 != 0) return strf("text_token_ids holds %zu bytes: whole int32 ids are four bytes each, and a prompt has at least one", bytes);
  const std::size_t count = bytes / 4;
  if (count > window) return strf("text_token_ids holds %zu ids but the encoder's window is %zu tokens", count, window);
  for (std::size_t i = 0; i < count; ++i) {
    std::int32_t id = 0;
    std::memcpy(&id, ref.inline_bytes->data() + 4 * i, 4);
    if (id < 0) return strf("text_token_ids holds a negative id (%d) at position %zu", id, i);
  }
  return {};
}

// A picture's prepared pixels (IPC 1.7), judged to be what the field says before anything else is asked of the job: a file named by a path. The pixels of a
// clip's picture are megabytes (float32, both stages), so they are never inline and never in a shared window; the file's own contents are judged when the job
// reads it (ltx25::read_staged_pixels). The first thing wrong with the reference, or "".
std::string check_picture_pixels(const PayloadRef& ref, const char* field) {
  if (ref.path.empty() || ref.inline_bytes || ref.region) {
    return strf("%s must name its pixel file (a path): the pixels are too large to travel inline or in a shared window", field);
  }
  return {};
}

// Text from a request as it may appear in a refusal: at most 64 bytes, cut at a character boundary (an event's JSON must stay valid UTF-8).
std::string shown(std::string_view text) {
  constexpr std::size_t kLimit = 64;
  if (text.size() <= kLimit) return std::string(text);
  std::size_t cut = kLimit;
  while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;  // not in the middle of a multi-byte character
  return std::string(text.substr(0, cut)) + "...";
}

// The adapters a job names, judged by what is declared for the job: the first thing wrong with them, or "". The stack depth is judged
// first, then each descriptor in order: it must name a file (a `name` in the LoRA store, or the `path` the gateway resolved it to), and its
// strength, rank and alpha must fit the declaration (models/adapters.hpp). The conformance workload is judged by the declaration every
// family of this build shares; a family route that learns to apply adapters replaces its refusal with this check against its own.
std::string check_adapter_descriptors(const std::vector<LoraSpec>& loras, const models::AdapterDeclaration& declared) {
  if (std::string problem = models::check_adapter_stack(declared, loras.size()); !problem.empty()) return problem;
  for (std::size_t i = 0; i < loras.size(); ++i) {
    const LoraSpec& adapter = loras[i];
    if (adapter.name.empty() && adapter.path.empty()) {
      return strf("adapter %zu names no file: it needs a name in the LoRA store or the path the gateway resolved it to", i + 1);
    }
    if (std::string problem = models::check_adapter(declared, adapter.strength, adapter.rank, adapter.alpha); !problem.empty()) {
      return strf("adapter %zu (%s): %s", i + 1, shown(adapter.name.empty() ? adapter.path : adapter.name).c_str(), problem.c_str());
    }
  }
  return {};
}

// The adapters a family job names, judged as the run will apply them: the family's own declaration (a family with none takes no adapters), each
// descriptor naming the file the gateway resolved it to, and the files opened and bound to the family's transformer. The first thing wrong, or "".
std::string check_family_adapters(const EngineConfig& config, const std::string& family, const std::vector<LoraSpec>& loras) {
  const models::AdapterDeclaration* declared = models::find_adapter_declaration(config.adapters, family);
  if (declared == nullptr) return "the family '" + family + "' declares no adapter support, so it takes no adapters";
  if (std::string problem = check_adapter_descriptors(loras, *declared); !problem.empty()) return problem;
  for (std::size_t i = 0; i < loras.size(); ++i) {
    if (loras[i].path.empty()) {
      return strf("adapter %zu (%s): this core applies an adapter from the file the gateway resolved it to, and only a name arrived", i + 1,
                  shown(loras[i].name).c_str());
    }
  }
  Result<std::unique_ptr<StackAdapterProvider>> opened = open_job_adapters(family, config.checkpoint_root, loras, declared);
  if (!opened) return opened.error().message;
  return {};
}

// What the route's text-to-video request carries that a family job does not define. Each family's native pipeline defines exactly what
// it accepts; anything the route does not define is refused here rather than silently ignored in the run.

// The two-stage LTX route.
std::string validate_two_stage_job(const GenerateSpec& spec, const std::string& family, const models::Manifest* manifest,
                                       std::uint64_t device_total_bytes) {
  if (spec.text_token_ids) {
    // The text is the core's own (IPC 1.4): the prompt's ids, encoded here. It is one source or the other, never both.
    if (!has_core_text_stage(family)) return "the family '" + family + "' has no text encoder in this core: text_token_ids is not defined for it";
    if (spec.text_hidden_states) return "a job names its text once: text_token_ids (the core encodes it) and text_hidden_states (the gateway staged it) were both sent";
    if (std::string problem = check_text_token_ids(*spec.text_token_ids); !problem.empty()) return problem;
    if (manifest != nullptr && manifest->find("text_encoder") == nullptr) return "the manifest of family '" + family + "' names no text_encoder component to run";
  } else if (!spec.text_hidden_states || spec.text_hidden_states->path.empty()) {
    return "a " + family + " job runs the native pipeline from staged text: text_hidden_states must name the staged file";
  }
  if (spec.width == 0 || spec.height == 0 || spec.width % 64 != 0 || spec.height % 64 != 0) {
    return strf("%ux%u is not a two-stage size: width and height must be nonzero multiples of 64", spec.width, spec.height);
  }
  std::uint32_t frame_step = 8, frame_base = 1, frame_min = 17;
  if (manifest != nullptr && manifest->family_fields) {
    frame_step = manifest->family_fields->frame_formula[0];
    frame_base = manifest->family_fields->frame_formula[1];
    frame_min = manifest->family_fields->frame_min;
  }
  if (spec.frames != 0 && (spec.frames < frame_min || (spec.frames - frame_base) % frame_step != 0)) {
    return strf("frames %u is not a frame count of this family (a multiple of %u plus %u, at least %u; 0 takes the minimum)",
                spec.frames, frame_step, frame_base, frame_min);
  }
  // The decode of this size, judged here. A latent whose decoder tensor passes the element count the operations index is refused by its decode,
  // but only after the whole denoise has run (Z-318); the same rule, applied to the request, refuses it before any model is read. The frame
  // count the job runs with is the one it names, or the family's minimum when it names none.
  if (const Status fits = ltx25::check_decode_fits(spec.width, spec.height, spec.frames != 0 ? spec.frames : frame_min,
                                                   device_total_bytes != 0 ? ltx25::decode_tile_peak_bytes(device_total_bytes) : 0);
      !fits.ok()) {
    return fits.error().message;
  }
  if (family == "sulphur") {
    if (spec.cfg < 0.0) return "cfg cannot be negative";
  } else if (spec.cfg != 0.0 && std::fabs(spec.cfg - 1.0) > 1e-9) {
    return "cfg must be 1.0 for the distilled route (its guide is fixed); 0 takes the route's guide";
  }
  // The first frame: a picture is conditioned through its staged latents (the gateway's video encoder made them, ltx25::read_staged_picture) or, since IPC 1.7,
  // through its prepared pixels (first_frame_pixels), which the core encodes itself (ltx25::encode_job_pictures): one or the other, never both. The picture alone,
  // with neither, is refused by name; and latents or pixels with no picture are a job that says two things.
  const bool picture_stage = has_core_picture_stage(family);
  const auto judge_pixels = [&](const std::optional<PayloadRef>& pixels, const char* pixels_field, const std::optional<PayloadRef>& latent, const char* latent_field,
                                const std::optional<PayloadRef>& image, const char* image_field) -> std::string {
    if (!pixels) return {};
    if (!picture_stage) return "the family '" + family + "' has no picture encoder in this core: " + pixels_field + " is not defined for it";
    if (latent) {
      return strf("a job conditions %s once: %s (the core encodes it) and %s (the gateway staged it) were both sent", image_field, pixels_field, latent_field);
    }
    if (std::string problem = check_picture_pixels(*pixels, pixels_field); !problem.empty()) return problem;
    if (!image) return strf("%s is the prepared pixels of %s, which this job does not carry", pixels_field, image_field);
    return {};
  };
  if (std::string problem = judge_pixels(spec.first_frame_pixels, "first_frame_pixels", spec.first_frame_latent, "first_frame_latent", spec.image_start, "image_start");
      !problem.empty()) {
    return problem;
  }
  if (std::string problem = judge_pixels(spec.end_frame_pixels, "end_frame_pixels", spec.end_frame_latent, "end_frame_latent", spec.image_end, "image_end");
      !problem.empty()) {
    return problem;
  }
  // The core encodes either every picture of a job or none of them: one picture's prepared pixels beside the other's staged latent would be two routes through
  // one job's pictures, which the receipt could only describe as both.
  if (spec.first_frame_pixels || spec.end_frame_pixels) {
    if (spec.image_start && !spec.first_frame_pixels) {
      return "a job's pictures are encoded together by one route: image_end carries prepared pixels, so image_start must carry first_frame_pixels as well";
    }
    if (spec.image_end && !spec.end_frame_pixels) {
      return "a job's pictures are encoded together by one route: image_start carries prepared pixels, so image_end must carry end_frame_pixels as well";
    }
  }
  const char* const pixels_instead = "; a core with the picture stage (ltx.picture_encode) takes the prepared pixels instead";
  const bool first_frame = static_cast<bool>(spec.image_start) && has_core_first_frame_stage(family);
  if (first_frame && !spec.first_frame_pixels && !staged_by_path(spec.first_frame_latent)) {
    return std::string("image_start is conditioned through its staged latent (first_frame_latent), which this job does not carry") +
           (picture_stage ? std::string(pixels_instead) + " (first_frame_pixels)" : std::string());
  }
  if (!spec.image_start && staged_by_path(spec.first_frame_latent)) {
    return "first_frame_latent is the staged latent of image_start, which this job does not carry";
  }
  // The last frame, the same way: the picture's staged latents (the gateway's video encoder made them, with no resampling filter named for this picture), its
  // prepared pixels, or the job says two things.
  const bool last_frame = static_cast<bool>(spec.image_end) && has_core_last_frame_stage(family);
  if (last_frame && !spec.end_frame_pixels && !staged_by_path(spec.end_frame_latent)) {
    return std::string("image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry") +
           (picture_stage ? std::string(pixels_instead) + " (end_frame_pixels)" : std::string());
  }
  if (!spec.image_end && staged_by_path(spec.end_frame_latent)) {
    return "end_frame_latent is the staged latent of image_end, which this job does not carry";
  }
  // This route generates from noise, or from noise around a first frame it holds and/or a last frame it guides with. The gateway sends denoising_strength
  // 1.0 on every job (a full denoise, its request default) and 0 means unset: both are that, and for a picture that is the picture held through the whole
  // denoise. A partial strength is the strength the pictures are held at (the first frame follows the denoise part of the way; the last frame's mask is
  // 1 - strength as well); with no picture it would start from an input clip, which the route does not define.
  if (!first_frame && !last_frame && spec.denoising_strength != 0.0 && std::fabs(spec.denoising_strength - 1.0) > 1e-9) {
    return "denoising_strength is not defined by the text-to-video route (it generates from noise: 1.0, or 0 for unset)";
  }
  // A family whose adapter naming is ported applies the adapters a job names (JobEngine::validate judges them against the family's
  // declaration and binds them to its transformer); every other family refuses them here, as it refuses the rest of what it does not define.
  // (This refusal runs before the base-image emptiness guard below: on a route that does not take a base image at all, the honest
  // answer is that the route does not define it, whatever the reference carries.)
  const bool takes_adapters = models::adapter_naming_known(family);
  if ((spec.image_start && !first_frame) || (spec.image_end && !last_frame) || spec.mask || spec.base_image || !spec.guide_frames.empty() ||
      (!spec.loras.empty() && !takes_adapters)) {
    return takes_adapters ? "conditioning inputs (images, guides, mask) are not defined by this route"
                          : "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route";
  }
  if (spec.base_image) {
    const bool has_bytes = spec.base_image->inline_bytes.has_value() && !spec.base_image->inline_bytes->empty();
    if (spec.base_image->path.empty() && !has_bytes) {
      return "base_image was provided but carries no path or inline bytes";
    }
  }
  // The Director's camera move. The gateway puts camera_motion "static" (no move) on every job, so the field is
  // always present. A move is conditioning the video families read out of the prompt; under the hybrid route the
  // gateway encodes that prompt, so the staged text would have to carry the move, and nothing in the staged file
  // says whether it does. "static" and empty are no move; any other id is refused, not silently dropped.
  if (const std::string move = folded_move_id(spec.camera_motion); !move.empty() && move != "static") {
    return "the camera move '" + move + "' is not defined by this route (only 'static': the staged text carries no move)";
  }
  // The gateway names the export by its codec ("h264"); the route's one mux is libx264 into an
  // mp4 container (the frozen baseline's export block), so both names denote the same output.
  if (!spec.format.empty() && spec.format != "mp4" && spec.format != "h264") {
    return "the route produces mp4 (h264) only, not '" + spec.format + "'";
  }
  if (manifest != nullptr && manifest->family_fields) {
    const auto& fields = *manifest->family_fields;
    // A schedule of n sigmas is n - 1 steps; a family with no second stage has none of them.
    const auto steps_of = [](const std::vector<double>& sigmas) {
      return sigmas.empty() ? 0u : static_cast<std::uint32_t>(sigmas.size()) - 1u;
    };
    const std::uint32_t stage_1_steps = steps_of(fields.stage_1_sigmas);
    const std::uint32_t total_steps = stage_1_steps + steps_of(fields.stage_2_sigmas);
    if (spec.steps != 0 && spec.steps != stage_1_steps && spec.steps != total_steps) {
      return strf("steps %u contradicts the family's locked schedules (%u + %u steps; 0 takes them)", spec.steps,
                  stage_1_steps, total_steps - stage_1_steps);
    }
  }
  // The same rule the wan22 route applies (validate_wan22_job): an explicit attention must be one the family's manifest declares;
  // "auto" and empty take the route's qualified default.
  if (!spec.attention_mode.empty() && spec.attention_mode != "auto") {
    const bool declared =
        manifest != nullptr && manifest->family_fields &&
        std::find(manifest->family_fields->attention_modes.begin(), manifest->family_fields->attention_modes.end(),
                  spec.attention_mode) != manifest->family_fields->attention_modes.end();
    if (!declared) return "attention '" + spec.attention_mode + "' is not one of this family's modes";
  }
  return {};
}

// Z-845 IPC 1.9: a reference picture may arrive as raw RGB (the core's own picture
// stage) named `reference_<i>_<w>x<h>.rgb`, or as the staged latent safetensors of the
// older route. The two representations never ride the same field entry.
inline bool is_raw_reference_picture(const PayloadRef& ref) {
  return !ref.path.empty() && ref.path.size() > 4 &&
         ref.path.compare(ref.path.size() - 4, 4, ".rgb") == 0;
}

// The file name a raw reference picture's path ends in.
inline std::string raw_reference_name(const PayloadRef& ref) { return path_from_utf8(ref.path).filename().string(); }

// The index and the pixel size a raw reference picture's name carries (`reference_<i>_<w>x<h>.rgb`), read the one way by the validator and the
// executor: empty when the name is one, the refusal when it is not. The rules are the picture stage's own (h3_pictures.cpp): a positive size on
// the 16 pixel cell, and at least 32 pixels on a side, where the engine's resize snaps a reference.
inline std::string read_raw_reference_name(std::string_view name, int& index, int& width, int& height) {
  const std::size_t underscore = name.rfind('_');
  const std::size_t separator = underscore == std::string_view::npos ? std::string_view::npos : name.find('x', underscore + 1);
  const std::size_t dot = name.rfind('.');
  const bool named = underscore != std::string_view::npos && separator != std::string_view::npos && dot != std::string_view::npos && dot > separator &&
                      std::sscanf(std::string(name).c_str(), "reference_%d_%dx%d.rgb", &index, &width, &height) == 3;
  if (!named) return "a reference picture must be named reference_<index>_<width>x<height>.rgb: " + std::string(name);
  if (width <= 0 || height <= 0 || width % 16 || height % 16) {
    return "a reference picture's name must carry a positive 16-aligned size: " + std::string(name);
  }
  if (width < 32 || height < 32) return strf("a reference picture is %dx%d; the engine sends references snapped to a multiple of 32 pixels", width, height);
  return {};
}

// The job's pictures travel as pixels the core encodes itself: the clip's first or last picture (IPC 1.6) or a FastH3 reference picture (IPC 1.9).
// validate_h3_job and run_h3 both decide it here. They once disagreed - the validator counted a raw reference and the executor did not - so a job
// whose only pictures were references was admitted as a picture job and run as a text-only one, its reference files handed to the pipeline as
// staged latents.
inline bool has_core_pictures(const GenerateSpec& spec) {
  if (spec.first_picture_rgb.has_value() || spec.last_picture_rgb.has_value()) return true;
  for (const PayloadRef& ref : spec.image_refs) {
    if (is_raw_reference_picture(ref)) return true;
  }
  return false;
}

// The MiniMax H3 first/last-frame route (IPC 1.2): the gateway stages the encoded text and its token tags, the noise tape and the
// keyframe latents (none for a text-to-video job); the core samples. Everything the staged inputs decide is not a request field here.
std::string validate_h3_job(const GenerateSpec& spec, const models::Manifest* manifest, std::string_view family,
                            bool sparse_attention_available) {
  struct Required {
    const std::optional<PayloadRef>* ref;
    const char* field;
  };
  // The text is one of two things: the states the gateway's encoder staged (with their tags), or the prompt's token ids (IPC 1.4) which the core encodes itself.
  const bool core_text = spec.text_token_ids.has_value();
  // Z-845 IPC 1.9: a reference image may also arrive as raw RGB (the core's picture stage);
  // the gateway names it `reference_<i>_<w>x<h>.rgb`, and a staged reference latent keeps its
  // `.safetensors` path. The two representations never ride the same field entry.
  std::size_t raw_ref_count = 0;
  for (const PayloadRef& ref : spec.image_refs) if (is_raw_reference_picture(ref)) ++raw_ref_count;
  // one rule with the executor (has_core_pictures): a raw reference is a picture the core encodes, as a clip picture is
  const bool core_pictures = has_core_pictures(spec);
  if (core_text) {
    if (!has_core_h3_text_stage(family)) return "the family '" + std::string(family) + "' has no text encoder in this core: text_token_ids is not defined for it";
    if (spec.text_hidden_states || spec.text_token_tags) {
      return "a job names its text once: text_token_ids (the core encodes it) and the staged text (text_hidden_states, text_token_tags) were both sent";
    }
    if (std::string problem = check_text_token_ids(*spec.text_token_ids, h3::kTextMaxTokens); !problem.empty()) return problem;
    if (manifest != nullptr && manifest->find("text_encoder") == nullptr) return "the manifest of family '" + std::string(family) + "' names no text_encoder component to run";
    // A first or last frame is shown to the encoder with the prompt (its presentation has the picture), which needs the vision tower: a job with a picture sends
    // it as pixels (first_picture_rgb, last_picture_rgb: the core's picture stage, IPC 1.6) or stages its text.
    if ((spec.image_start || spec.image_end || raw_ref_count != 0) && !core_pictures) {
      return "a job with a first or last frame or reference pictures shows them to the text encoder, which needs the vision tower: send them as pixels "
             "(the core's picture stage) or stage its text (text_hidden_states and text_token_tags) instead of sending text_token_ids";
    }
  }
  // IPC 1.6: the core's picture stage. The pictures are raw pixel files; the core draws the tape and encodes them, so nothing else of the job's inputs is staged.
  if (core_pictures) {
    if (!has_core_h3_pictures_stage(family)) {
      return "the family '" + std::string(family) + "' has no picture stage in this core: its pictures as pixels are not defined for it";
    }
    if (!core_text) return "pictures as pixels need text_token_ids: the core shows the pictures to its own text encoder, with the prompt";
    if (raw_ref_count > 9) return strf("%zu reference pictures; FastH3 Omni takes at most 9", raw_ref_count);
    for (const PayloadRef& ref : spec.image_refs) {
      if (is_raw_reference_picture(ref) && !staged_by_path(ref)) return "a reference picture as pixels must name its raw RGB file by path";
      if (!is_raw_reference_picture(ref) && (spec.first_picture_rgb || spec.last_picture_rgb || raw_ref_count != 0)) {
        return "a job whose pictures are encoded in the core sends every reference as pixels, not as a staged latent";
      }
    }
    // Every raw reference's name says its index and its pixel size, read as the executor and the picture stage read it (read_raw_reference_name), and
    // the indices count from 0 in the order sent: the stage places reference i by that index. Refused here, at the door, and not once the models are loaded.
    std::size_t expected_index = 0;
    for (const PayloadRef& ref : spec.image_refs) {
      if (!is_raw_reference_picture(ref)) continue;
      int index = 0, width = 0, height = 0;
      if (std::string problem = read_raw_reference_name(raw_reference_name(ref), index, width, height); !problem.empty()) return problem;
      if (static_cast<std::size_t>(index) != expected_index) {
        return strf("a reference picture's name counts its index from 0 in the order sent: '%s' says %d where %zu was expected",
                    raw_reference_name(ref).c_str(), index, expected_index);
      }
      ++expected_index;
    }
    for (const auto& [ref, field] : {std::pair{&spec.first_picture_rgb, "first_picture_rgb"}, std::pair{&spec.last_picture_rgb, "last_picture_rgb"}}) {
      if (ref->has_value() && (!staged_by_path(*ref) || (*ref)->inline_bytes || (*ref)->region)) {
        return strf("%s must name the raw pixel file by path (8-bit RGB, rows from the top): the core writes the job's latents beside it", field);
      }
    }
    for (const auto& [ref, field] : {std::pair{&spec.initial_video_noise, "initial_video_noise"}, std::pair{&spec.initial_audio_noise, "initial_audio_noise"},
                                     std::pair{&spec.first_frame_latent, "first_frame_latent"}, std::pair{&spec.end_frame_latent, "end_frame_latent"}}) {
      if (ref->has_value()) {
        return strf("a job with its pictures as pixels stages no noise or keyframe latents (the core draws the tape and encodes the pictures itself); %s was sent", field);
      }
    }
    // An original picture rides along as a record, but one without its pixels would be silently dropped.
    if (spec.image_start && !spec.first_picture_rgb) return "image_start has no first_picture_rgb: the picture would be dropped";
    if (spec.image_end && !spec.last_picture_rgb) return "image_end has no last_picture_rgb: the picture would be dropped";
  }
  // IPC 1.5: the core decodes the clip itself. The two decoders are the manifest's video_vae and audio_vae components.
  if (spec.decode_outputs) {
    if (!has_core_h3_decode_stage(family)) return "the family '" + std::string(family) + "' has no clip decode in this core: decode_outputs is not defined for it";
    if (manifest != nullptr && (manifest->find("video_vae") == nullptr || manifest->find("audio_vae") == nullptr)) {
      return "the manifest of family '" + std::string(family) + "' names no video_vae and audio_vae components to run";
    }
  }
  // Z-845 (IPC 1.8): the core's own tape. Both noise files absent on a text-only job means the core draws the tape (the family must have the
  // stage); ONE of the two is a malformed envelope and is refused by name. A job with staged keyframe latents keeps its staged tape.
  const bool tape_absent = !spec.initial_video_noise.has_value() && !spec.initial_audio_noise.has_value();
  const bool core_tape = core_text && !core_pictures && tape_absent
      && !spec.first_frame_latent.has_value() && !spec.end_frame_latent.has_value() && !spec.base_image.has_value();
  if (spec.initial_video_noise.has_value() != spec.initial_audio_noise.has_value()) {
    return "the noise tape is both files or neither: initial_video_noise and initial_audio_noise are sent together";
  }
  if (!tape_absent && !core_pictures && (!staged_by_path(spec.initial_video_noise) || !staged_by_path(spec.initial_audio_noise))) {
    return "an " + std::string(models::canonical_family(family)) + " job's noise tape must name its two staged files by path";
  }
  if (core_tape && !has_core_h3_text_stage(family)) {
    return "the family '" + std::string(family) + "' has no core tape in this core: stage initial_video_noise and initial_audio_noise";
  }
  for (const Required& need : {Required{&spec.text_hidden_states, "text_hidden_states"}, Required{&spec.text_token_tags, "text_token_tags"},
                               Required{&spec.initial_video_noise, "initial_video_noise"},
                               Required{&spec.initial_audio_noise, "initial_audio_noise"}}) {
    if (core_text && (need.ref == &spec.text_hidden_states || need.ref == &spec.text_token_tags)) continue;  // the core makes them
    if (core_pictures && (need.ref == &spec.initial_video_noise || need.ref == &spec.initial_audio_noise)) continue;  // the core draws them
    if (core_tape && (need.ref == &spec.initial_video_noise || need.ref == &spec.initial_audio_noise)) continue;  // the core draws it (IPC 1.8)
    if (!staged_by_path(*need.ref)) {
      return strf("an %s job runs the native pipeline from its staged inputs: %s must name the staged file",
                  std::string(models::canonical_family(family)).c_str(), need.field);
    }
  }
  // A job with a first frame, a last frame, both or neither (text to video: the reference's own h3-short anchor has none) is one job; what
  // it carries is what it is conditioned on. The gateway forwards the raw keyframe images next to their staged latents. The core
  // conditions from the latents; an image without one would be silently dropped, so it is refused.
  if (spec.image_start && !staged_by_path(spec.first_frame_latent) && !spec.first_picture_rgb) {
    return "image_start is conditioned through its staged latent (first_frame_latent), which this job does not carry";
  }
  if (spec.image_end && !staged_by_path(spec.end_frame_latent) && !spec.last_picture_rgb) {
    return "image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry";
  }
  if (spec.image_refs.size() > 9) {
    return "FastH3 Omni accepts at most 9 reference images";
  }
  for (std::size_t i = 0; i < spec.image_refs.size(); ++i) {
    if (!staged_by_path(spec.image_refs[i])) {
      return strf("reference image %zu must name the staged file", i);
    }
  }
  if (spec.negative_text_hidden_states) {
    return "negative conditioning is not defined by this route (its guide is fixed at 1.0: one model call per step)";
  }
  if (spec.first_frame_pixels || spec.end_frame_pixels) {
    return "first_frame_pixels and end_frame_pixels are not defined by this route (the gateway encodes the keyframes and stages them as first_frame_latent and "
           "end_frame_latent): this core runs no picture encoder for the family";
  }
  if (spec.mask || spec.base_image || !spec.guide_frames.empty() || !spec.loras.empty()) {
    return "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route";
  }
  if (spec.base_image) {
    const bool has_bytes = spec.base_image->inline_bytes.has_value() && !spec.base_image->inline_bytes->empty();
    if (spec.base_image->path.empty() && !has_bytes) {
      return "base_image was provided but carries no path or inline bytes";
    }
  }

  const models::ManifestFamilyFields* fields = manifest != nullptr && manifest->family_fields ? &*manifest->family_fields : nullptr;
  const std::uint32_t snap = fields != nullptr && fields->size_snap != 0 ? fields->size_snap : 16;
  if (spec.width == 0 || spec.height == 0) {
    return strf("width and height are required: the latent grid is ceil(size / %u) on each axis", snap);
  }
  const std::uint32_t grid_w = (spec.width + snap - 1) / snap;
  const std::uint32_t grid_h = (spec.height + snap - 1) / snap;
  if (grid_w % 2 != 0 || grid_h % 2 != 0) {
    return strf("%ux%u is a %ux%u latent grid; both extents must be even (the transformer's patch is 2x2)", spec.width, spec.height, grid_w, grid_h);
  }
  if (core_pictures) {
    // The pictures are encoded at the job's size, one latent cell for every 16 x 16 pixels, and the prompt holds a placeholder for each of them.
    if (snap != 16 || spec.width % 16 != 0 || spec.height % 16 != 0) {
      return strf("%ux%u: a job with its pictures as pixels is a multiple of 16 on each side (one latent cell is 16 x 16 pixels)", spec.width, spec.height);
    }
    const Result<h3::vision::PictureGrid> grid = h3::vision::picture_grid(spec.height, spec.width);
    if (!grid) return grid.error().message;
    // The clip pictures at the job's size, then each raw reference at the size its name carries: the picture stage's own order and sizes
    // (h3_pictures.cpp). One placeholder per picture, and the whole prompt inside the encoder's window once they are shown: refused here,
    // where nothing is loaded, rather than inside the stage.
    std::vector<h3::vision::PictureGrid> grids((spec.first_picture_rgb ? 1u : 0u) + (spec.last_picture_rgb ? 1u : 0u), grid.value());
    for (const PayloadRef& ref : spec.image_refs) {
      if (!is_raw_reference_picture(ref)) continue;
      int index = 0, width = 0, height = 0;
      (void)read_raw_reference_name(raw_reference_name(ref), index, width, height);  // a name that is not a reference picture's was refused above
      const Result<h3::vision::PictureGrid> reference = h3::vision::picture_grid(static_cast<std::uint32_t>(height), static_cast<std::uint32_t>(width));
      if (!reference) return "reference picture '" + raw_reference_name(ref) + "': " + reference.error().message;
      grids.push_back(reference.value());
    }
    std::vector<std::int32_t> ids(spec.text_token_ids->inline_bytes->size() / 4);
    std::memcpy(ids.data(), spec.text_token_ids->inline_bytes->data(), ids.size() * 4);
    const Result<std::vector<std::int32_t>> expanded = h3::expand_picture_ids(ids, grids, h3::vision::kImagePadToken);
    if (!expanded) return "the prompt does not fit its pictures: " + expanded.error().message;
  }
  if (const std::uint32_t frame_min = fields != nullptr ? fields->frame_min : 0; spec.frames != 0 && spec.frames < frame_min) {
    return strf("frames %u is below this family's shortest clip (%u; 0 takes it)", spec.frames, frame_min);
  }
  if (spec.cfg != 0.0 && std::fabs(spec.cfg - 1.0) > 1e-9) {
    return "cfg must be 1.0 for this route (no classifier-free guidance: one model call per step); 0 takes the route's guide";
  }
  if (!std::isfinite(spec.denoising_strength) || spec.denoising_strength < 0.0 || spec.denoising_strength > 1.0) {
    return "denoising_strength must be a number from 0 to 1";
  }
  if (!spec.base_image && spec.denoising_strength != 0.0 && std::fabs(spec.denoising_strength - 1.0) > 1e-9) {
    return "denoising_strength is not defined by this route (it generates from the staged noise: 1.0, or 0 for unset)";
  }
  if (const std::string move = folded_move_id(spec.camera_motion); !move.empty() && move != "static") {
    return "the camera move '" + move + "' is not defined by this route (only 'static': the staged text carries no move)";
  }
  if (!spec.format.empty() && spec.format != "mp4" && spec.format != "h264") {
    return "the route produces mp4 (h264) only, not '" + spec.format + "'";
  }

  const Result<h3::AttentionChoice> choice = h3::parse_attention_choice(spec.attention_mode);
  if (!choice) return choice.error().message;
  // A mode the family does not declare is refused by name first (FL2VA is not asked for VSA, FastH3 Omni is not asked for flash).
  if (*choice != h3::AttentionChoice::Auto && fields != nullptr && !fields->attention_modes.empty()) {
    const std::string name = h3::attention_choice_name(*choice);
    if (std::find(fields->attention_modes.begin(), fields->attention_modes.end(), name) == fields->attention_modes.end()) {
      std::string listed;
      for (const std::string& mode : fields->attention_modes) listed += (listed.empty() ? "" : ", ") + mode;
      return "attention '" + name + "' is not one of this family's modes (" + listed + ")";
    }
  }
  // A mode the family declares and this core cannot run is refused by name, never answered with another mode's output. `auto` is the
  // family's own sparse mode when it declares no dense one (auto_for_family), so a core without that module cannot run it either.
  const h3::AttentionChoice effective =
      *choice == h3::AttentionChoice::Auto && fields != nullptr ? auto_for_family(*fields) : *choice;
  if ((effective == h3::AttentionChoice::Veda || effective == h3::AttentionChoice::Vsa) && !sparse_attention_available) {
    if (effective == h3::AttentionChoice::Vsa) {
      return "attention 'vsa' " + std::string(*choice == h3::AttentionChoice::Auto ? "(what `auto` is for this family) " : "") +
             "was asked for and this core has no VSA attention module (there is no silent fallback: this family has no other attention)";
    }
    return "attention 'veda' was asked for and this core has no sparse attention module (ask for 'auto', 'flash' or 'sdpa'; there is no silent fallback)";
  }
  if (!std::isfinite(spec.attention_sparsity) || spec.attention_sparsity < 0.0F || spec.attention_sparsity > 1.0F) {
    return strf("attention_sparsity must be 0 (the trained schedule) or a fraction up to 1, not %g", static_cast<double>(spec.attention_sparsity));
  }
  // The sparsity setting is the Veda module's tau schedule start. VSA keeps the trained share of tiles (the checkpoint's vsa_sparsity, 0.9)
  // and has no such setting: a value would be dropped without a word, so it is refused.
  if (is_fasth3_family(family) && spec.attention_sparsity != 0.0F) {
    return strf("attention_sparsity is the Veda module's tau schedule; this family's VSA keeps its trained tiles and takes no sparsity setting "
                "(0 takes the trained one), not %g",
                static_cast<double>(spec.attention_sparsity));
  }
  // A family with PDD heads (its scheduler is a distilled one) runs the number of steps its heads were distilled for and no other; the
  // pipeline refuses any other count, and a job should not have to start for that.
  if (fields != nullptr && fields->scheduler.rfind("pdd", 0) == 0 && fields->stage_1_sigmas.size() > 1) {
    const std::uint32_t distilled = static_cast<std::uint32_t>(fields->stage_1_sigmas.size()) - 1u;
    if (spec.steps != 0 && spec.steps != distilled) {
      return strf("steps %u contradicts this family's distilled schedule (its PDD heads were distilled for exactly %u steps; 0 takes them)",
                  spec.steps, distilled);
    }
  }
  return {};
}

// P-H3 Image is a 100% in-core image route: the gateway stages nothing, and no Python engine component takes part. A staged tensor
// arriving here means a caller tried to force the old hybrid envelope onto this family, so the job is refused by named field.
std::string validate_ph3_image_job(const GenerateSpec& spec, const models::Manifest* manifest) {
  for (const auto* staged : {&spec.text_hidden_states, &spec.negative_text_hidden_states, &spec.text_token_tags,
                             &spec.initial_video_noise, &spec.initial_audio_noise, &spec.first_frame_latent, &spec.end_frame_latent}) {
    if (staged->has_value()) return "ph3_image is 100% in-core: pre-staged tensors are not accepted by this route";
  }
  if (!spec.image_refs.empty()) {
    return "reference images are not yet defined by the native ph3_image route (the in-core text encoder does not take Qwen vision items)";
  }
  if (spec.image_end || spec.mask || spec.base_image || !spec.guide_frames.empty() || !spec.loras.empty()) {
    return "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route; a start image is (img2img)";
  }
  // A negative prompt is a no-op on this route: the image model is CFG-free (guide 1.0, one model call per step), so there is
  // no unconditional pass to condition. It is accepted and ignored rather than refused, because the Studio always sends its
  // default negative text and these native-only families have no legacy route to fall back to; the result notes it was not
  // applied. (A pre-staged negative_text_hidden_states is still refused above with the other staged tensors.)
  if (spec.prompt.empty()) return "a prompt is required";
  if (spec.teacache || spec.rgba) return "teacache and RGBA export are not defined by this route";
  if (const std::string move = folded_move_id(spec.camera_motion); !move.empty() && move != "static") {
    return "the camera move '" + move + "' is not defined by a still-image route";
  }
  if (!spec.format.empty() && spec.format != "png") return "the ph3_image route produces PNG stills only, not '" + spec.format + "'";
  if (spec.frames != 0 && spec.frames != 1) return "frames must be 1 (or 0 for the family default) on a still-image route";
  if (spec.cfg != 0.0 && std::fabs(spec.cfg - 1.0) > 1e-9) return "cfg must be 1.0 for this route (no classifier-free guidance); 0 takes it";
  // A start image makes the run img2img: its denoise is the fraction of the pinned ladder the sampler runs. Without
  // one the strength is 0 (unset) or 1 (the full ladder), as it has always been here.
  if (spec.image_start) {
    if (!std::isfinite(spec.denoising_strength) || spec.denoising_strength <= 0.0 || spec.denoising_strength > 1.0) {
      return "img2img needs a denoising strength above 0 and at most 1 (the fraction of the ladder to run)";
    }
  } else if (!std::isfinite(spec.denoising_strength) ||
             (spec.denoising_strength != 0.0 && std::fabs(spec.denoising_strength - 1.0) > 1e-9)) {
    return "denoising_strength must be 0 (unset) or 1 on this route (a denoise below 1 needs a start image)";
  }
  const models::ManifestFamilyFields* fields = manifest != nullptr && manifest->family_fields ? &*manifest->family_fields : nullptr;
  if (fields == nullptr) return "the ph3_image manifest declares no family fields";
  if (spec.steps != 0 && fields->stage_1_sigmas.size() > 1) {
    const std::uint32_t locked = static_cast<std::uint32_t>(fields->stage_1_sigmas.size()) - 1u;
    if (spec.steps != locked) return strf("steps %u contradicts this family's pinned %u-step ladder (0 takes it)", spec.steps, locked);
  }
  const std::uint32_t snap = fields->size_snap != 0 ? fields->size_snap : 32;
  if (spec.width == 0 || spec.height == 0) return strf("width and height are required; both sides are multiples of %u", snap);
  if (spec.width % snap != 0 || spec.height % snap != 0) {
    return strf("width and height must be multiples of %u (got %ux%u)", snap, spec.width, spec.height);
  }
  const std::uint32_t latent_w = spec.width / 16;
  const std::uint32_t latent_h = spec.height / 16;
  if (latent_w % 2 != 0 || latent_h % 2 != 0) {
    return strf("%ux%u gives a %ux%u latent grid; both extents must be even (the H3 patch is 2x2)", spec.width, spec.height, latent_w,
                latent_h);
  }
  const Result<h3::AttentionChoice> choice = h3::parse_attention_choice(spec.attention_mode);
  if (!choice) return choice.error().message;
  const std::string name = h3::attention_choice_name(*choice);
  if (name != "auto" && name != "sdpa" && name != "flash") {
    return "attention '" + name + "' is not one of ph3_image's modes (sdpa, flash)";
  }
  return {};
}

std::string validate_wan22_job(const GenerateSpec& spec, const models::Manifest* manifest) {
  if (staged_by_path(spec.text_hidden_states)) {
    if (!staged_by_path(spec.negative_text_hidden_states)) {
      return "a wan22 job requires negative_text_hidden_states with token IDs, including an encoded empty negative prompt";
    }
  } else if (staged_by_path(spec.negative_text_hidden_states)) {
    return "a wan22 job stages its token IDs in pairs: stage both text_hidden_states and "
           "negative_text_hidden_states, or send the raw prompts and let the native tokenizer encode both";
  } else if (spec.prompt.empty()) {
    return "a wan22 job requires staged text_hidden_states or a prompt";
  }
  if (spec.image_start && !has_payload_ref(*spec.image_start)) {
    return "image_start was provided with neither path nor inline bytes";
  }
  if (spec.image_end && !has_payload_ref(*spec.image_end)) {
    return "image_end was provided with neither path nor inline bytes";
  }
  if (spec.mask || spec.base_image || !spec.guide_frames.empty() ||
      spec.text_token_tags || spec.initial_video_noise || spec.initial_audio_noise || spec.first_frame_latent || spec.end_frame_latent) {
    return "conditioning inputs (guides, mask, base image, precomputed latents) are not defined by this route";
  }
  if (spec.teacache) return "teacache is not defined by the wan22 route";
  if (spec.rgba) return "the wan22 route produces RGB video only";

  const models::ManifestFamilyFields* fields = manifest != nullptr && manifest->family_fields ? &*manifest->family_fields : nullptr;
  const std::uint32_t snap = fields != nullptr && fields->size_snap != 0 ? fields->size_snap : 16;
  if (spec.width == 0 || spec.height == 0 || spec.width % snap != 0 || spec.height % snap != 0) {
    return strf("%ux%u is not a wan22 size: width and height must be nonzero multiples of %u", spec.width, spec.height, snap);
  }
  std::uint32_t frame_step = 4, frame_base = 1, frame_min = 5;
  if (fields != nullptr) {
    frame_step = fields->frame_formula[0];
    frame_base = fields->frame_formula[1];
    frame_min = fields->frame_min;
  }
  if (spec.frames != 0 && (spec.frames < frame_min || (spec.frames - frame_base) % frame_step != 0)) {
    return strf("frames %u is not a frame count of this family (a multiple of %u plus %u, at least %u; 0 takes the minimum)",
                spec.frames, frame_step, frame_base, frame_min);
  }
  if (spec.denoising_strength != 0.0 && std::fabs(spec.denoising_strength - 1.0) > 1e-9) {
    return "denoising_strength is not defined by this route (it generates from noise conditioned on the image: 1.0, or 0 for unset)";
  }
  if (const std::string move = folded_move_id(spec.camera_motion); !move.empty() && move != "static") {
    return "the camera move '" + move + "' is not defined by this route (only 'static': the staged text carries no move)";
  }
  if (!spec.format.empty() && spec.format != "mp4" && spec.format != "h264") {
    return "the route produces mp4 (h264) only, not '" + spec.format + "'";
  }
  if (!spec.attention_mode.empty() && spec.attention_mode != "auto") {
    const bool declared =
        fields != nullptr && std::find(fields->attention_modes.begin(), fields->attention_modes.end(), spec.attention_mode) != fields->attention_modes.end();
    if (!declared) return "attention '" + spec.attention_mode + "' is not one of this family's modes";
  }
  if (spec.attention_sparsity != 0.0F) {
    return "attention_sparsity is not defined by this route (its attention keeps the trained schedule; 0 takes it)";
  }
  if (fields != nullptr && !fields->stage_1_sigmas.empty()) {
    const std::uint32_t locked = static_cast<std::uint32_t>(fields->stage_1_sigmas.size()) - 1u;
    if (spec.steps != 0 && spec.steps != locked) {
      return strf("steps %u contradicts the family's locked schedule (%u steps; 0 takes it)", spec.steps, locked);
    }
  }
  return {};
}

std::string validate_dit2d_job(const GenerateSpec& spec, const models::Manifest* /*manifest*/, std::string_view family) {
  const models::dit2d::StillRequest req{spec.width, spec.height, spec.steps};
  const Result<models::dit2d::StillPlan> plan = models::dit2d::plan(family, req);
  if (!plan) {
    return plan.error().message;
  }
  if (!spec.format.empty() && spec.format != "png" && spec.format != "rgba") {
    return "the dit2d route produces still images (png) only, not '" + spec.format + "'";
  }
  if (spec.cfg < 0.0) return "cfg cannot be negative";
  // CFG leg (guide > 1): the negative token ids must ride along; without them there is no
  // unconditional pass to combine against, and silently running guide 1.0 would lie.
  if (spec.cfg > 1.0 && !spec.negative_token_ids.has_value()) {
    return "cfg above 1.0 needs negative_token_ids (the CFG unconditional leg)";
  }
  if (spec.negative_token_ids.has_value()) {
    if (std::string problem = check_text_token_ids(*spec.negative_token_ids, h3::kTextMaxTokens);
        !problem.empty()) {
      return problem;
    }
  }
  if (spec.image_start && !has_payload_ref(*spec.image_start)) {
    return "image_start was provided but carries no path, inline bytes, or shared region";
  }
  if (spec.image_end && !has_payload_ref(*spec.image_end)) {
    return "image_end was provided but carries no path, inline bytes, or shared region";
  }
  if (spec.mask && !has_payload_ref(*spec.mask)) {
    return "mask was provided but carries no path, inline bytes, or shared region";
  }
  if (spec.base_image && !has_payload_ref(*spec.base_image)) {
    return "base_image was provided but carries no path, inline bytes, or shared region";
  }
  if (spec.image_refs.size() > 9) {
    return "dit2d accepts at most 9 reference images";
  }
  for (std::size_t i = 0; i < spec.image_refs.size(); ++i) {
    if (!has_payload_ref(spec.image_refs[i])) {
      return strf("reference image %zu was provided but carries no path, inline bytes, or shared region", i);
    }
  }
  // img2img (image_start, and the Krea reference first slot riding it): the strength is the
  // fraction of the ladder to run, as on the PH3 route. Without a start image only 0
  // (unset) or 1 (the full ladder) is defined; a partial strength with nothing to hold is
  // refused here, before any model is read, not silently dropped after the encode.
  if (spec.image_start) {
    if (!std::isfinite(spec.denoising_strength) || spec.denoising_strength <= 0.0 || spec.denoising_strength > 1.0) {
      return "img2img needs a denoising strength above 0 and at most 1 (the fraction of the ladder to run)";
    }
  } else if (!spec.image_refs.empty()) {
    // Krea conditioning-only job (edit/style/pose references, no start mix): a partial
    // strength shortens the ladder tail from noise, as in the reference.
    if (!std::isfinite(spec.denoising_strength) || spec.denoising_strength < 0.0 || spec.denoising_strength > 1.0) {
      return "denoising_strength must be a number from 0 to 1 when reference pictures are carried";
    }
  } else if (!std::isfinite(spec.denoising_strength) ||
             (spec.denoising_strength != 0.0 && std::fabs(spec.denoising_strength - 1.0) > 1e-9)) {
    return "denoising_strength must be 0 (unset) or 1 on this route (a denoise below 1 needs a start image)";
  }
  if (spec.mask || spec.base_image || !spec.guide_frames.empty()) {
    return "conditioning inputs (mask, base image, guides) are not defined by this route";
  }
  return {};
}

}  // namespace

// Z-820 O4: the device's total memory, queried once through the engine's own backend and cached; 0 (a backend that admits no
// query, a failure, or a backend that is not a device - the mock) leaves the door at the standing line, which is every behaviour
// main ever had on that backend.
std::uint64_t JobEngine::device_total_bytes() const {
  if (!description_.device) return 0;
  if (cached_device_total_bytes_ == 0 && plugin_) {
    if (Result<host::Context> ctx = plugin_->create_context(0)) {
      if (Result<host::DeviceInfo> info = ctx->info()) cached_device_total_bytes_ = info->total_memory_bytes;
    }
  }
  return cached_device_total_bytes_;
}

std::string JobEngine::validate(const GenerateSpec& spec) const {
  if (spec.model_id.empty()) return "model_id is required";
  if (!resolve(config_, spec.model_id)) {
    std::string carried;
    for (const models::Manifest& manifest : config_.manifests) {
      if (!has_native_pipeline(manifest.family)) continue;
      carried += (carried.empty() ? "" : ", ") + std::string(models::canonical_family(manifest.family));
    }
    return "unknown model '" + spec.model_id + "': this core carries " + (carried.empty() ? "no model family" : carried) +
           " (the conformance workload also runs for the ids 'mock' and 'conformance')";
  }
  // A family a manifest describes but this core cannot run yet is named for what it is, not called unknown.
  if (const std::optional<Resolved> found = resolve(config_, spec.model_id);
      found && !found->reserved && !has_native_pipeline(found->family)) {
    return "the family '" + found->family + "' is described by a manifest, but this core has no native pipeline for it yet";
  }
  // A family job runs the family's native pipeline, which defines exactly what it accepts; anything
  // the route does not define is refused here rather than silently ignored in the run.
  if (const std::optional<Resolved> found = resolve(config_, spec.model_id); found && !found->reserved) {
    const models::Manifest* manifest = nullptr;
    for (const models::Manifest& m : config_.manifests) {
      if (models::canonical_family(m.family) == found->family) manifest = &m;
    }
    const std::string problem =
        is_ph3_family(found->family) ? validate_ph3_image_job(spec, manifest)
        : is_h3_family(found->family)
            ? validate_h3_job(spec, manifest, found->family,
                              static_cast<bool>(is_fasth3_family(found->family)
                                                    ? config_.h3_vsa_attention
                                                    : (family_may_use_veda(manifest) ? config_.h3_sparse_attention : h3::SparseAttentionFactory{})))
            : is_wan22_family(found->family) ? validate_wan22_job(spec, manifest)
            : is_dit2d_family(found->family) ? validate_dit2d_job(spec, manifest, found->family)
                                             : validate_two_stage_job(spec, found->family, manifest, device_total_bytes());
    if (!problem.empty()) return problem;
  }
  // The adapters (IPC 1.3). A family job whose family does not apply adapters was refused by its route above, as every conditioning the
  // route does not define is. A family that does (adapter_naming_known) judges them against its own declaration and binds every one to
  // its transformer here, so a job whose adapters cannot be applied is refused at the door and not after the model is loaded. What is left
  // is the conformance workload, which takes them as the declaration every family of this build shares says, acknowledges them in its
  // receipt and applies none.
  if (!spec.loras.empty()) {
    const std::optional<Resolved> found = resolve(config_, spec.model_id);
    if (found && !found->reserved && models::adapter_naming_known(found->family)) {
      if (std::string problem = check_family_adapters(config_, found->family, spec.loras); !problem.empty()) return problem;
    } else if (const std::string problem = check_adapter_descriptors(spec.loras, models::conformance_adapter_declaration()); !problem.empty()) {
      return problem;
    }
  }
  if (spec.steps > config_.max_steps) return strf("steps %u is above the limit of %u", spec.steps, config_.max_steps);
  if (spec.frames > config_.max_frames) return strf("frames %u is above the limit of %u", spec.frames, config_.max_frames);
  if (spec.width > config_.max_dimension || spec.height > config_.max_dimension) {
    return strf("%ux%u is above the limit of %u for a side", spec.width, spec.height, config_.max_dimension);
  }
  if (spec.prompt.size() > config_.max_text_bytes || spec.negative_prompt.size() > config_.max_text_bytes) {
    return strf("a prompt is longer than %zu bytes", config_.max_text_bytes);
  }
  if (!std::isfinite(spec.cfg) || spec.cfg < 0.0 || spec.cfg > 100.0) return "cfg must be a number from 0 to 100";
  if (!std::isfinite(spec.denoising_strength) || spec.denoising_strength < 0.0 || spec.denoising_strength > 1.0) {
    return "denoising_strength must be a number from 0 to 1";
  }
  return {};
}

void JobEngine::publish(std::uint64_t owner, Event event) { sink_.publish(owner, std::move(event)); }

void JobEngine::reject(std::uint64_t owner, const std::string& job_id, const std::string& reason) {
  json::Writer rest(false);
  rest.begin_object().key("reason").value(reason).end_object();
  Event rejected = make_outcome_event("job_rejected", job_id, rest.str(), reason);
  rejected.reason = reason;
  publish(owner, std::move(rejected));
  // The gateway's client ends a job on job_released, so a refusal is closed the same way. No lock was taken
  // for this job, hence lock_released is false.
  publish(owner, make_outcome_event("job_released", job_id, R"({"lock_released":false,"rejected":true})"));
}

void JobEngine::request_cancel(const std::shared_ptr<Job>& job, const std::string& reason) {
  {
    std::lock_guard<std::mutex> lock(job->mutex);
    if (!job->finished && !job->cancel_requested) {
      job->cancel_requested = true;
      job->cancel_at = Clock::now();
      job->cancel_reason = reason;
    }
  }
  job->cv.notify_all();
}

void JobEngine::submit(std::uint64_t owner, std::string job_id, GenerateSpec spec) {
  if (job_id.empty()) job_id = new_job_id();
  if (!plugin_) {
    reject(owner, job_id, "the engine has no backend loaded");
    return;
  }
  const std::string problem = validate(spec);
  if (!problem.empty()) {
    reject(owner, job_id, problem);
    return;
  }

  auto job = std::make_shared<Job>();
  job->id = job_id;
  job->owner = owner;
  job->model = *resolve(config_, spec.model_id);
  job->spec = std::move(spec);
  job->accepted_at = Clock::now();

  std::thread previous;
  std::string holder;
  bool closed = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) {
      closed = true;
    } else if (active_) {
      holder = active_->id;
    } else {
      active_ = job;
      previous = std::move(worker_);
    }
  }
  if (closed) {
    reject(owner, job_id, "the core is stopping and takes no new job");
    return;
  }
  if (!holder.empty()) {
    reject(owner, job_id, "one job runs at a time and job " + holder + " holds the engine");
    return;
  }
  // The previous job's thread has already released the slot; this only waits for it to return.
  if (previous.joinable()) previous.join();
  // A thread that cannot be started (std::system_error from the constructor, or an allocation) must not leave the slot taken above: the engine would stay busy for ever, with no thread to free it, and every
  // later job would be refused. The slot is given back under the lock that took it, before the request is answered (a client that reacts to job_released with another GENERATE finds the engine free).
  std::thread started;
  try {
    if (config_.job_thread_seam) config_.job_thread_seam();
    started = std::thread([this, job] { run(job); });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      active_.reset();
      idle_cv_.notify_all();
    }
    reject(owner, job_id, "the core could not start a thread for this job");
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  worker_ = std::move(started);
}

void JobEngine::launch_worker_job(std::uint64_t owner, const std::string& job_id,
                                   const std::function<void(const std::shared_ptr<Job>&)>& runner) {
  auto job = std::make_shared<Job>();
  job->id = job_id;
  job->owner = owner;
  job->accepted_at = Clock::now();

  std::thread previous;
  std::string holder;
  bool closed = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) {
      closed = true;
    } else if (active_) {
      holder = active_->id;
    } else {
      active_ = job;
      previous = std::move(worker_);
    }
  }
  if (closed) {
    reject(owner, job_id, "the core is stopping and takes no new job");
    return;
  }
  if (!holder.empty()) {
    reject(owner, job_id, "one job runs at a time and job " + holder + " holds the engine");
    return;
  }
  if (previous.joinable()) previous.join();

  std::thread started;
  try {
    started = std::thread([job, runner]() { runner(job); });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      active_.reset();
      idle_cv_.notify_all();
    }
    reject(owner, job_id, "the core could not start a thread for this job");
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  worker_ = std::move(started);
}

void JobEngine::submit_upscale(std::uint64_t owner, std::string job_id, UpscaleSpec spec) {
  if (job_id.empty()) job_id = new_job_id();
  if (!plugin_) {
    reject(owner, job_id, "the engine has no backend loaded");
    return;
  }
  const std::string mode = spec.mode.empty() ? "fast4x" : spec.mode;
  if (mode == "image2x") {
    reject(owner, job_id, "image2x requires Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors which is not present");
    return;
  }
  if (mode != "fast4x") {
    reject(owner, job_id, "native upscale mode '" + mode + "' is not supported yet (supported: fast4x)");
    return;
  }
  if (!spec.input && spec.input_path.empty()) {
    reject(owner, job_id, "fast4x upscale requires input image or input_path");
    return;
  }
  launch_worker_job(owner, job_id, [this, s = std::move(spec)](const std::shared_ptr<Job>& job) mutable {
    run_upscale(job, std::move(s));
  });
}

void JobEngine::submit_enhance_prompt(std::uint64_t owner, std::string job_id, EnhancePromptSpec spec) {
  if (job_id.empty()) job_id = new_job_id();
  if (!plugin_) {
    reject(owner, job_id, "the engine has no backend loaded");
    return;
  }
  // An empty prompt with an attached picture is a legitimate ask (image-only rewrite:
  // the picture is the source of truth and the enhancer's instructions say so). Only a
  // request with neither text nor picture has nothing to enhance.
  const bool has_picture = spec.image && ((spec.image->inline_bytes && !spec.image->inline_bytes->empty()) ||
                                          !spec.image->path.empty());
  if (spec.prompt.empty() && !has_picture) {
    reject(owner, job_id, "prompt is required for prompt enhancement");
    return;
  }
  if (spec.thinking_tokens &&
      (*spec.thinking_tokens < 0 || *spec.thinking_tokens > static_cast<std::int64_t>(core::qwen9b::kMaxThinkingTokens))) {
    // An allowance this core does not take is refused by name, never cut down to one it does: the choice was the caller's.
    reject(owner, job_id, "thinking_tokens " + std::to_string(*spec.thinking_tokens) + " is outside what this core takes (0 to " +
                              std::to_string(core::qwen9b::kMaxThinkingTokens) + ")");
    return;
  }
  launch_worker_job(owner, job_id, [this, s = std::move(spec)](const std::shared_ptr<Job>& job) mutable {
    run_enhance_prompt(job, std::move(s));
  });
}

void JobEngine::run_upscale(const std::shared_ptr<Job>& job, UpscaleSpec spec) {
  const auto begun = Clock::now();
  bool slot_freed = false;

  const auto release_slot = [&] {
    if (!slot_freed) {
      slot_freed = true;
      publish(job->owner, make_outcome_event("job_released", job->id, R"({"lock_released":true})"));
      std::lock_guard<std::mutex> lock(mutex_);
      active_.reset();
      idle_cv_.notify_all();
#if defined(_WIN32)
      ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
    }
  };
  const auto finish = [&](Event terminal) {
    {
      std::lock_guard<std::mutex> job_lock(job->mutex);
      job->finished = true;
    }
    publish(job->owner, std::move(terminal));
    release_slot();
  };
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };
  const auto fail = [&](const std::string& message) {
    const double wall_s = wall();
    json::Writer rest(false);
    rest.begin_object().key("error").value(message).key("wall_s").raw(json_number(wall_s)).end_object();
    finish(make_outcome_event("job_failed", job->id, rest.str(), message, 0.0, 0.0, wall_s));
  };
  const auto finish_cancelled = [&](Clock::time_point flagged) {
    const double wall_s = wall();
    const double latency_ms = rounded(seconds_of(Clock::now() - flagged) * 1000.0, 100.0);
    json::Writer rest(false);
    rest.begin_object()
        .key("cancel_latency_ms").raw(json_number(latency_ms))
        .key("wall_s").raw(json_number(wall_s))
        .key("reason").value(job->cancel_reason)
        .end_object();
    finish(make_outcome_event("job_cancelled", job->id, rest.str(), {}, latency_ms, 0.0, wall_s));
  };

  try {
    {
      json::Writer w(false);
      w.begin_object();
      w.key("dispatch_ms").raw(json_number(rounded(seconds_of(begun - job->accepted_at) * 1000.0, 10.0)));
      w.key("kind").value("upscale");
      w.key("mode").value("fast4x");
      w.key("execution_mode").value("native");
      w.key("engine").value("zethus-core");
      w.key("backend").value(config_.backend);
      w.end_object();
      publish(job->owner, make_outcome_event("job_started", job->id, w.str()));
    }

    auto cancel_fn = [job]() -> bool {
      std::lock_guard<std::mutex> lock(job->mutex);
      return job->cancel_requested;
    };
    if (cancel_fn()) {
      finish_cancelled(job->cancel_at);
      return;
    }

    const std::filesystem::path weights = resolve_mosr_weights(config_.checkpoint_root);
    if (weights.empty()) {
      fail(std::string("missing weights: ") + core::upscale::kMosrWeightsFile);
      return;
    }

    Result<host::Context> ctx = plugin_->create_context(0);
    if (!ctx) {
      fail("the backend could not create a context for upscale: " + ctx.error().message);
      return;
    }

    std::optional<core::upscale::MosrModel> model;
    {
      Result<core::upscale::MosrModel> loaded = core::upscale::MosrModel::load(*ctx, weights);
      if (!loaded) {
        fail("failed to load MoSR upscaler: " + loaded.error().message);
        return;
      }
      model.emplace(std::move(loaded).value());
    }
    // The inference is the only stage that needs the model or the context. Both go as soon as it is done - before
    // the PNG is encoded or the video is muxed, and before the slot is released - so release_slot's trim finds them
    // gone (Z-819: one stage's memory at a time).
    const auto release_device = [&] {
      model.reset();
      (void)ctx.value().destroy();
    };

    const double requested_scale = spec.scale > 0.0 ? spec.scale : static_cast<double>(core::upscale::kMosrScale);
    std::vector<std::uint8_t> src_bytes;
    bool is_still = false;
    std::filesystem::path video_in;
    if (spec.input) {
      if (spec.input->inline_bytes && !spec.input->inline_bytes->empty()) {
        src_bytes = *spec.input->inline_bytes;
        is_still = true;
      } else if (!spec.input->path.empty()) {
        Result<std::vector<std::uint8_t>> loaded = read_binary_file(spec.input->path);
        if (!loaded) {
          fail(loaded.error().message);
          return;
        }
        src_bytes = std::move(loaded).value();
        is_still = true;
      }
    }
    if (!is_still && !spec.input_path.empty() && is_picture_path(spec.input_path)) {
      Result<std::vector<std::uint8_t>> loaded = read_binary_file(spec.input_path);
      if (!loaded) {
        fail(loaded.error().message);
        return;
      }
      src_bytes = std::move(loaded).value();
      is_still = true;
    } else if (!is_still && !spec.input_path.empty()) {
      video_in = spec.input_path;
    }
    if (!is_still && video_in.empty()) {
      fail("fast4x upscale requires a picture or video input");
      return;
    }

    const auto emit_vram = [&](double* out_ded = nullptr) {
      VramSample sample;
      if (!description_.device) {
        sample.vram_dedicated_mb = 0.0;
        sample.vram_shared_mb = 0.0;
        if (out_ded) *out_ded = 0.0;
      } else if (config_.gpu_memory) {
        if (const std::optional<OsGpuMemory> os = config_.gpu_memory->read()) {
          sample.vram_dedicated_mb = rounded(os->local_mb, 10.0);
          sample.vram_shared_process_mb = rounded(os->shared_mb, 10.0);
          if (out_ded) *out_ded = *sample.vram_dedicated_mb;
        }
      }
      Event ve;
      ve.name = "vram";
      ve.job_id = job->id;
      ve.ts_unix_ns = unix_time_ns();
      ve.mode = "native";
      ve.body = std::move(sample);
      publish(job->owner, std::move(ve));
    };
    emit_vram();

    const auto progress_begun = Clock::now();
    auto on_progress = [&](int step, int total) {
      const double elapsed = std::max(1e-6, seconds_of(Clock::now() - progress_begun));
      const double per_step = elapsed / static_cast<double>(std::max(1, step));
      double ded_mb = 0.0;
      emit_vram(&ded_mb);
      Event p;
      p.name = "step_progress";
      p.job_id = job->id;
      p.ts_unix_ns = unix_time_ns();
      p.mode = "native";
      StepProgress sp;
      sp.step = static_cast<std::uint32_t>(step);
      sp.total_steps = static_cast<std::uint32_t>(total);
      sp.step_time_s = rounded(per_step, 1000.0);
      sp.eta_seconds = rounded(per_step * static_cast<double>(std::max(0, total - step)), 100.0);
      sp.phase = "upscale";
      sp.status = "upscaling";
      if (!description_.device) {
        sp.vram_dedicated_mb = 0.0;
        sp.vram_shared_mb = 0.0;
      } else if (ded_mb > 0.0) {
        sp.vram_dedicated_mb = ded_mb;
      }
      p.body = std::move(sp);
      publish(job->owner, std::move(p));
    };

    json::Writer result_w(false);
    result_w.begin_object();
    result_w.key("result").begin_object();
    result_w.key("family").value("fast_4x_upscale");
    result_w.key("mode").value("fast4x");

    if (is_still) {
      Result<core::upscale::MosrModel::StillUpscaled> up = model->upscale_still(*ctx, src_bytes, cancel_fn, on_progress);
      release_device();
      if (!up) {
        if (up.error().code == Errc::Cancelled || cancel_fn()) {
          finish_cancelled(job->cancel_at);
        } else {
          fail("upscale failed: " + up.error().message);
        }
        return;
      }
      Result<core::upscale::MosrModel::StillOutcome> out = core::upscale::mosr_encode_still(*up, requested_scale);
      if (!out) {
        if (cancel_fn()) {
          finish_cancelled(job->cancel_at);
        } else {
          fail("upscale failed: " + out.error().message);
        }
        return;
      }
      const std::filesystem::path out_file = config_.output_dir / "images" / (job->id + ".png");
      if (Status ws = write_binary_file(out_file, out->png_bytes); !ws.ok()) {
        fail(ws.error().message);
        return;
      }
      result_w.key("frames").raw("1");
      result_w.key("fps").raw("0");
      result_w.key("width").value(out->width);
      result_w.key("height").value(out->height);
      result_w.key("codec").value("png");
      result_w.key("format").value("png");
      result_w.key("output_file").value(out_file.string());
      result_w.key("file_size_bytes").raw(std::to_string(out->png_bytes.size()));
      result_w.key("scale").raw(json_number(out->applied_scale));
      result_w.key("credit").value(out->credit);
    } else {
      const std::string use_codec = (spec.format == "prores") ? "prores" : "h264";
      const std::string ext = (use_codec == "prores") ? ".mov" : ".mp4";
      const std::filesystem::path out_file = config_.output_dir / "videos" / (job->id + ext);
      Result<core::upscale::MosrModel::VideoFrames> frames = model->upscale_video_frames(
          *ctx, video_in, out_file, config_.ffmpeg, requested_scale, spec.fps, use_codec, cancel_fn, on_progress);
      release_device();
      if (!frames) {
        if (frames.error().code == Errc::Cancelled || cancel_fn()) {
          finish_cancelled(job->cancel_at);
        } else {
          fail("upscale failed: " + frames.error().message);
        }
        return;
      }
      Result<core::upscale::MosrModel::VideoOutcome> out = core::upscale::mosr_encode_video(
          std::move(frames).value(), video_in, out_file, config_.ffmpeg, cancel_fn);
      if (!out) {
        if (cancel_fn()) {
          finish_cancelled(job->cancel_at);
        } else {
          fail("upscale failed: " + out.error().message);
        }
        return;
      }
      result_w.key("frames").value(out->frames);
      result_w.key("fps").raw(json_number(out->fps));
      result_w.key("width").value(out->width);
      result_w.key("height").value(out->height);
      result_w.key("codec").value(out->codec);
      result_w.key("format").value(out->codec);
      result_w.key("output_file").value(out->output_file.string());
      result_w.key("file_size_bytes").raw(std::to_string(out->file_size_bytes));
      result_w.key("scale").raw(json_number(out->applied_scale));
      result_w.key("credit").value(out->credit);
    }

    const double wall_s = wall();
    result_w.key("execution_mode").value("native");
    result_w.key("engine").value("zethus-core");
    result_w.end_object();
    result_w.end_object();
    finish(make_outcome_event("job_completed", job->id, result_w.str(), {}, 0.0, 0.0, wall_s));
  } catch (const std::exception& e) {
    fail(std::string("upscale exception: ") + e.what());
  } catch (...) {
    fail("upscale exception: unknown");
  }
}

void JobEngine::run_enhance_prompt(const std::shared_ptr<Job>& job, EnhancePromptSpec spec) {
  const auto begun = Clock::now();
  bool terminal_sent = false;
  bool slot_freed = false;

  const auto release_slot = [&] {
    if (!slot_freed) {
      slot_freed = true;
      publish(job->owner, make_outcome_event("job_released", job->id, R"({"lock_released":true})"));
      std::lock_guard<std::mutex> lock(mutex_);
      active_.reset();
      idle_cv_.notify_all();
#if defined(_WIN32)
      ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
    }
  };

  const auto finish = [&](Event terminal) {
    {
      std::lock_guard<std::mutex> job_lock(job->mutex);
      job->finished = true;
    }
    publish(job->owner, std::move(terminal));
    terminal_sent = true;
    release_slot();
  };

  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };

  const auto fail = [&](const std::string& message) {
    const double wall_s = wall();
    json::Writer rest(false);
    rest.begin_object().key("error").value(message).key("wall_s").raw(json_number(wall_s)).end_object();
    finish(make_outcome_event("job_failed", job->id, rest.str(), message, 0.0, 0.0, wall_s));
  };

  const auto finish_cancelled = [&](Clock::time_point flagged) {
    const double wall_s = wall();
    const double latency_ms = rounded(seconds_of(Clock::now() - flagged) * 1000.0, 100.0);
    json::Writer rest(false);
    rest.begin_object()
        .key("cancel_latency_ms").raw(json_number(latency_ms))
        .key("wall_s").raw(json_number(wall_s))
        .key("reason").value(job->cancel_reason)
        .end_object();
    finish(make_outcome_event("job_cancelled", job->id, rest.str(), {}, latency_ms, 0.0, wall_s));
  };

  try {
    {
      json::Writer w(false);
      w.begin_object();
      w.key("dispatch_ms").raw(json_number(rounded(seconds_of(begun - job->accepted_at) * 1000.0, 10.0)));
      w.key("kind").value("enhance_prompt");
      w.key("execution_mode").value("native");
      w.key("engine").value("zethus-core");
      w.key("backend").value(config_.backend);
      w.end_object();
      publish(job->owner, make_outcome_event("job_started", job->id, w.str()));
    }

    std::filesystem::path qwen_dir = config_.checkpoint_root / "encoders" / "Qwen3_5_9B_Abliterated";
    std::error_code ec;
    if (!std::filesystem::is_directory(qwen_dir, ec)) {
      qwen_dir = config_.checkpoint_root / "Qwen3_5_9B_Abliterated";
    }

    auto cancel_fn = [job]() -> bool {
      std::lock_guard<std::mutex> lock(job->mutex);
      return job->cancel_requested;
    };

    if (cancel_fn()) {
      finish_cancelled(job->cancel_at);
      return;
    }

    Result<host::Context> enhance_context = plugin_->create_context(0);
    if (!enhance_context) {
      fail("the backend could not create a context for Prompt+: " + enhance_context.error().message);
      return;
    }
    const auto load_begun = Clock::now();
    std::shared_ptr<core::qwen9b::Qwen9bEngine> qwen;
    if (!config_.prompt_rewrite) {  // production: the engine comes from the checkpoint (a test's seam stands in for it)
      host::op_profile_reset();  // a diagnostic (ZETHUS_OP_PROFILE): the enhancer's own upload + matvec table
      auto qwen_res = core::qwen9b::Qwen9bEngine::load(qwen_dir, &*enhance_context, cancel_fn);
      if (!qwen_res) {
        host::op_profile_flush();
        fail("failed to load Qwen 9B prompt enhancer: " + qwen_res.error().message);
        return;
      }
      qwen = std::move(qwen_res).value();
      host::op_profile_flush();  // the load alone, before generation adds its rows
    }
    const double load_s = rounded(seconds_of(Clock::now() - load_begun), 1000.0);

    auto on_progress = [this, job](std::uint32_t step, std::uint32_t total, std::string_view stage) {
      Event p;
      p.name = "step_progress";
      p.job_id = job->id;
      p.ts_unix_ns = unix_time_ns();
      p.mode = "native";
      StepProgress sp;
      sp.step = step;
      sp.total_steps = total;
      sp.phase = std::string(stage);
      sp.status = std::string(stage);
      p.body = std::move(sp);
      publish(job->owner, std::move(p));
    };

    // The attached picture (when the caller sent one): splice it into the prefill through the
    // native vision tower. Bytes inline, or read from the payload's path - never dropped.
    std::vector<std::uint8_t> image_bytes;
    bool image_error = false;
    std::string image_problem;
    if (spec.image) {
      if (spec.image->inline_bytes && !spec.image->inline_bytes->empty()) {
        image_bytes = *spec.image->inline_bytes;
      } else if (!spec.image->path.empty()) {
        // A web-relative /outputs/... address is resolved against the outputs root, as the
        // generate picture loader does - the Studio sends the stage still by its served URL,
        // and opening it verbatim fails ('cannot open file /outputs/...').
        std::filesystem::path image_path(spec.image->path);
        const std::string& named = spec.image->path;
        if (named.rfind("/outputs/", 0) == 0) {
          image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("/outputs/").size()));
        } else if (named.rfind("outputs/", 0) == 0) {
          image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("outputs/").size()));
        }
        Result<std::vector<std::uint8_t>> loaded = read_binary_file(image_path);
        if (!loaded) {
          image_error = true;
          image_problem = loaded.error().message;
        } else {
          image_bytes = std::move(loaded).value();
        }
      } else {
        image_error = true;
        image_problem = "the attached picture carries no bytes or path";
      }
    }
    const bool picture_carried = !image_bytes.empty();
    Result<core::qwen9b::EnhanceOutcome> enhance_res = [&]() -> Result<core::qwen9b::EnhanceOutcome> {
      if (image_error) return make_error(Errc::InvalidArgument, image_problem);
      core::qwen9b::RewriteJob rewrite;
      rewrite.prompt = spec.prompt;
      rewrite.mode = spec.mode;
      rewrite.family = spec.family;
      rewrite.generation_kind = spec.generation_kind;
      rewrite.image_bytes = std::move(image_bytes);
      rewrite.seed = spec.seed;
      if (spec.thinking_tokens) rewrite.thinking = static_cast<std::uint32_t>(*spec.thinking_tokens);  // 0 is a choice: none
      rewrite.on_progress = on_progress;
      rewrite.cancel = cancel_fn;
      if (config_.prompt_rewrite) return config_.prompt_rewrite(rewrite);
      return qwen->rewrite(rewrite);
    }();
    host::op_profile_flush();  // the whole job now: load + every token's host<->device round trips
    // The engine is this job's whole weight - GBs on the card and the mapped checkpoint under it - and the text is
    // out. It and its context go before the reply is built and published, so release_slot's trim finds them gone
    // (Z-819: one stage's memory at a time).
    qwen.reset();
    (void)enhance_context.value().destroy();
    if (!enhance_res) {
      if (cancel_fn()) {
        finish_cancelled(job->cancel_at);
      } else {
        fail("enhance_prompt failed: " + enhance_res.error().message);
      }
      return;
    }

    const double wall_s = wall();
    json::Writer result_w(false);
    result_w.begin_object();
    // The worker reads the terminal event's "result" object (the generate path's convention:
    // the payload nests under "result" inside result_json, which _outcome_dict spreads).
    result_w.key("result").begin_object();
    result_w.key("text").value(enhance_res->text);
    result_w.key("seconds").raw(json_number(enhance_res->duration_seconds));
    // Z-845: the weights are re-read and re-uploaded for every enhance (Qwen9bEngine::load runs per job), so
    // the wall time of an enhanced prompt is load plus generation. The caller must see the split or it will
    // read the upload as per-token cost.
    result_w.key("load_seconds").raw(json_number(load_s));
    result_w.key("tokens_generated").value(enhance_res->tokens_generated);
    // What the rewrite did, in counts and never a thought: whether the model rewrote anything (false: `text` is the prompt as it
    // came, and a caller that reports "applied" reads this), what the reasoning block took and how it ended, and which decode ran.
    result_w.key("rewritten").raw(enhance_res->rewritten ? "true" : "false");
    result_w.key("thinking_tokens").value(enhance_res->thinking_tokens);
    result_w.key("answer_tokens").value(enhance_res->tokens_generated);
    result_w.key("thinking_end").value(core::qwen9b::thinking_end_name(enhance_res->thinking_end));
    result_w.key("decoder").value(enhance_res->on_device ? "device" : "scalar");
    // The picture was read (the tower spliced its features into the prefill) whenever one was
    // attached and the job completed: enhance_prompt_with_image refuses by name otherwise.
    if (spec.image && picture_carried) {
      result_w.key("image_used").raw("true");
    }
    result_w.key("execution_mode").value("native");
    result_w.key("engine").value("zethus-core");
    result_w.end_object();
    result_w.end_object();

    finish(make_outcome_event("job_completed", job->id, result_w.str(), {}, 0.0, 0.0, wall_s));
  } catch (const std::exception& e) {
    fail(std::string("enhance_prompt exception: ") + e.what());
  } catch (...) {
    fail("enhance_prompt exception: unknown");
  }
}

void JobEngine::cancel(std::uint64_t requester, const std::string& job_id, const std::string& reason) {
  const auto begun = Clock::now();
  std::shared_ptr<Job> job;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_ && (job_id.empty() || active_->id == job_id)) job = active_;
  }
  if (config_.cancel_lookup_seam) config_.cancel_lookup_seam();
  bool active = false;
  if (job) {
    std::lock_guard<std::mutex> lock(job->mutex);
    if (!job->finished) {
      if (!job->cancel_requested) {
        job->cancel_requested = true;
        job->cancel_at = Clock::now();
        job->cancel_reason = reason.empty() ? "cancelled" : reason;
      }
      active = true;
    }
    job->cv.notify_all();
  }
  const double flag_set_ms = rounded(seconds_of(Clock::now() - begun) * 1000.0, 100.0);
  json::Writer rest(false);
  rest.begin_object().key("flag_set_ms").raw(json_number(flag_set_ms)).key("active").value(active).end_object();
  publish(requester, make_outcome_event("cancel_ack", job_id.empty() && active ? job->id : job_id, rest.str(), {}, 0.0, flag_set_ms));
}

Result<SettingsRequest> JobEngine::queue_settings(const SettingsRequest& request) {
  // Z-820 O4: the profile ids the engine runs, not a Profile-4-only lock: 0 is the request's auto (the engine's own default per
  // kind), 1 is the image profile, 2 and 4 are the video profiles (the standing set). The pipelines clamp their ceilings to the
  // device's own tier (vram_tier.hpp decode_tile_peak_bytes), so a lower-tier card's request is admitted and tiled, not refused here.
  if (request.memory_profile == 3 || request.memory_profile > 4) {
    return make_error(
        Errc::Unsupported,
        strf("memory_profile %u is not a profile this core runs (0 auto, 1 image, 2 and 4 video)", request.memory_profile));
  }
  if (!request.attention.empty()) {
    return make_error(Errc::Unsupported, "attention backend selection is not implemented by this core (asked for '" + request.attention + "')");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (request.memory_profile != 0) pending_.memory_profile = request.memory_profile;
  if (request.resident_budget_mb != 0) pending_.resident_budget_mb = request.resident_budget_mb;
  return pending_;
}

void JobEngine::owner_gone(std::uint64_t owner) {
  std::shared_ptr<Job> job;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_ && active_->owner == owner) job = active_;
  }
  if (job) request_cancel(job, "the client that sent the job disconnected");
}

void JobEngine::cancel_all(const std::string& reason) {
  std::shared_ptr<Job> job;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    job = active_;
  }
  if (job) request_cancel(job, reason);
}

bool JobEngine::busy() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_ != nullptr;
}

std::string JobEngine::active_job() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_ ? active_->id : std::string{};
}

bool JobEngine::wait_idle(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  return idle_cv_.wait_for(lock, timeout, [this] { return active_ == nullptr; });
}

void JobEngine::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  closed_ = true;
}

bool JobEngine::closed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_;
}

// ------------------------------------------------------------------------------------------------ run

namespace {

// The heaviest objects of a job are the handler's own locals: a pipeline runner and the mapped checkpoints under it,
// the context, the adapters. They are destroyed when the handler returns, which is after finish() ran release_slot and
// its trim - that trim never saw them. Declared first in run(), this is destroyed last, once every one of them is gone
// (Z-819: the trim after the frees, or it frees nothing).
struct TrimWorkingSetOnExit {
  ~TrimWorkingSetOnExit() {
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }
};

}  // namespace

void JobEngine::run(const std::shared_ptr<Job>& job) {
  TrimWorkingSetOnExit trim_on_exit;
  const auto begun = Clock::now();
  // A throw inside a job ends the JOB, not the process (Z-810). This function is the body of the job's thread (submit starts it), and an exception that left it would be std::terminate: no
  // job_failed, no job_released, and the gateway would see both channels close. Everything from the setup lines to the last statement runs inside the try below (left at its own indent, so that the
  // guard is all of this diff), and its handlers end the job the way fail() does. The two flags are this thread's alone, so they need no lock: they say how far finish got.
  bool terminal_sent = false;  // finish published the terminal event
  bool slot_freed = false;     // job_released is out and active_ is reset

  // The terminal event goes out first, then job_released is queued and the slot freed under one lock, so a
  // client that reacts to job_released with another GENERATE finds the engine free, and one that does not
  // wait still sees the two jobs' events in order. release_slot is the second half of finish, on its own so that the handler below can run it alone.
  const auto release_slot = [&] {
    std::lock_guard<std::mutex> lock(mutex_);
    publish(job->owner, make_outcome_event("job_released", job->id, R"({"lock_released":true})"));
    active_.reset();
    slot_freed = true;
    idle_cv_.notify_all();
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  };
  const auto finish = [&](Event terminal) {
    {
      // Z-808 (the late-ack window): the job is finished from here on. A cancel that takes this lock later finds it so (no flag, active:false); one that took it first has published its ack, which this
      // wait puts ahead of the terminal event.
      std::lock_guard<std::mutex> job_lock(job->mutex);
      job->finished = true;
    }
    publish(job->owner, std::move(terminal));
    terminal_sent = true;
    release_slot();
  };
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };
  const auto fail = [&](const std::string& message) {
    const double wall_s = wall();
    json::Writer rest(false);
    rest.begin_object().key("error").value(message).key("wall_s").raw(json_number(wall_s)).end_object();
    finish(make_outcome_event("job_failed", job->id, rest.str(), message, 0.0, 0.0, wall_s));
  };
  const auto cancelled_at = [&]() -> std::optional<Clock::time_point> {
    std::lock_guard<std::mutex> lock(job->mutex);
    if (!job->cancel_requested) return std::nullopt;
    return job->cancel_at;
  };
  const auto finish_cancelled = [&](Clock::time_point flagged) {
    if (config_.cancel_delay.count() > 0) std::this_thread::sleep_for(config_.cancel_delay);
    const double wall_s = wall();
    const double latency_ms = rounded(seconds_of(Clock::now() - flagged) * 1000.0, 100.0);
    json::Writer rest(false);
    rest.begin_object()
        .key("cancel_latency_ms").raw(json_number(latency_ms))
        .key("wall_s").raw(json_number(wall_s))
        .key("reason").value(job->cancel_reason)
        .end_object();
    finish(make_outcome_event("job_cancelled", job->id, rest.str(), {}, latency_ms, 0.0, wall_s));
  };

  // What a throw leaves behind is told by the two flags. The handler takes pointers, not strings, so nothing outside its own try can throw. (1) Neither flag: the terminal event is not out (the
  // throw came anywhere in the body, or in the publish of the terminal event itself), so fail() sends job_failed and releases the slot, as for any failed job. (2) terminal_sent only: the terminal
  // event is out and job_released is not, so job_released is sent (again, when the first attempt threw after reaching the sink; at-most-once is the sink's property, not proved here) and the slot
  // freed; no second terminal event. (3) Both: nothing is left to say. (4) The handler's own work throws (the sink or the allocator is gone): the job ends without a word, but the engine must not stay
  // busy for ever and a late cancel must find the job finished (finish marks it before it publishes anything, so this only matters if a throw came before that).
  const auto abort_job = [&](const char* kind, const char* what) noexcept {
    try {
      if (slot_freed) return;
      if (terminal_sent) {
        release_slot();
        return;
      }
      const std::string text = std::string("an exception ended this job inside the core (") + kind + "): " + what;
      try {
        if (config_.log) config_.log("job " + job->id + ": " + text);
      } catch (...) {
      }
      fail(text);
    } catch (...) {
      try {
        std::lock_guard<std::mutex> job_lock(job->mutex);
        job->finished = true;
      } catch (...) {
      }
      try {
        std::lock_guard<std::mutex> lock(mutex_);
        active_.reset();
        idle_cv_.notify_all();
      } catch (...) {
      }
    }
  };

  try {
  const GenerateSpec& spec = job->spec;
  const std::uint32_t total = spec.steps != 0 ? spec.steps : config_.default_steps;
  const std::int64_t seed = spec.seed >= 0 ? spec.seed : pick_seed();
  const bool host_backend = !description_.device;

  SettingsRequest applied;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    applied = pending_;
    pending_ = SettingsRequest{};
  }

  // ---- job_started
  {
    json::Writer w(false);
    w.begin_object();
    w.key("dispatch_ms").raw(json_number(rounded(seconds_of(begun - job->accepted_at) * 1000.0, 10.0)));
    w.key("kind").value("generate");
    w.key("execution_mode").value("native");
    w.key("engine").value("zethus-core");
    w.key("gpu").value(description_.name + (host_backend ? " (host CPU)" : ""));
    w.key("vendor").value(description_.vendor);
    w.key("backend").value(config_.backend);
    if (host_backend) w.key("total_vram_mb").raw("0.0");
    if (applied.memory_profile != 0 || applied.resident_budget_mb != 0) {
      w.key("settings_applied").begin_object();
      if (applied.memory_profile != 0) w.key("memory_profile").value(applied.memory_profile);
      if (applied.resident_budget_mb != 0) w.key("resident_budget_mb").value(applied.resident_budget_mb);
      w.end_object();
    }
    w.end_object();
    publish(job->owner, make_outcome_event("job_started", job->id, w.str()));
  }

  // ---- a family job runs the family's native pipeline; the reserved ids run the conformance workload
  if (!job->model.reserved) {
    run_family(job, finish, fail, cancelled_at, finish_cancelled, seed, applied);
    return;
  }

  // ---- the backend: a context and the three operands of the workload's GEMM
  const auto load_begun = Clock::now();
  Result<Workload> opened = Workload::open(*plugin_, workload_desc_);
  if (!opened) {
    fail("the backend could not start the workload: " + opened.error().message);
    return;
  }
  Workload workload = std::move(opened).value();
  const double load_s = rounded(seconds_of(Clock::now() - load_begun), 1000.0);
  const double held_mb = static_cast<double>(workload.bytes_held()) / (1024.0 * 1024.0);

  // ---- the steps
  double gemm_total_s = 0.0;
  double worst_error = 0.0;
  std::string implementation;
  for (std::uint32_t step = 1; step <= total; ++step) {
    if (const auto flagged = cancelled_at()) {
      finish_cancelled(*flagged);
      return;
    }
    const auto step_begun = Clock::now();
    Result<StepStats> done = workload.run_step(static_cast<std::uint64_t>(seed), step);
    if (!done) {
      fail("step " + std::to_string(step) + ": " + done.error().message);
      return;
    }
    if (!done->matches) {
      fail(strf("step %u: the backend's GEMM differs from the host reference (largest absolute error %g)", step,
                done->max_abs_error));
      return;
    }
    gemm_total_s += done->gemm_s;
    worst_error = std::max(worst_error, done->max_abs_error);
    implementation = done->implementation;

    if (config_.step_delay.count() > 0) {
      std::unique_lock<std::mutex> lock(job->mutex);
      job->cv.wait_for(lock, config_.step_delay, [&] { return job->cancel_requested; });
    }
    const double step_s = seconds_of(Clock::now() - step_begun);

    StepProgress progress;
    progress.step = step;
    progress.total_steps = total;
    progress.step_time_s = rounded(step_s, 1e6);
    progress.eta_seconds = rounded(step_s * static_cast<double>(total - step), 100.0);
    progress.tflops_sustained = kGemmFlops / std::max(done->gemm_s, 1e-9) / 1e12;
    progress.vram_dedicated_mb = held_mb;
    if (host_backend) progress.vram_shared_mb = 0.0;  // there is no GPU memory to spill from
    progress.status = strf("conformance:%u", step);
    progress.phase = "conformance";
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));

    if (step == 1) {
      VramSample sample;
      sample.vram_dedicated_mb = held_mb;
      if (host_backend) sample.vram_shared_mb = 0.0;
      Event vram;
      vram.name = "vram";
      vram.job_id = job->id;
      vram.ts_unix_ns = unix_time_ns();
      vram.mode = "native";
      vram.body = std::move(sample);
      publish(job->owner, std::move(vram));
    }
  }
  if (const auto flagged = cancelled_at()) {
    finish_cancelled(*flagged);
    return;
  }

  // ---- job_completed: the receipt says what ran
  const double wall_s = wall();
  json::Writer w(false);
  w.begin_object();
  w.key("wall_s").raw(json_number(wall_s));
  w.key("result").begin_object();
  w.key("family").value(job->model.family);
  w.key("model_id").value(spec.model_id);
  if (!job->model.component.empty()) w.key("component").value(job->model.component);
  w.key("seed").value(seed);
  w.key("steps").value(total);
  w.key("frames").value(spec.frames);
  w.key("width").value(spec.width);
  w.key("height").value(spec.height);
  w.key("execution_mode").value("native");
  w.key("engine").value("zethus-core");
  w.key("workload").value("protocol_conformance");
  w.key("qualification").value("build_verified");
  w.key("produced_media").value(false);
  w.key("output_file").value("");
  w.key("video_url").null();
  w.key("image_url").null();
  w.key("file_size_bytes").value(std::uint64_t{0});
  w.key("codec").value("");
  w.key("load_s").raw(json_number(load_s));
  w.key("duration_s").raw(json_number(wall_s));
  w.key("backend").begin_object();
  w.key("name").value(config_.backend);
  w.key("vendor").value(description_.vendor);
  w.key("version").value(description_.version);
  w.key("device").value(description_.device);
  w.key("bytes_held").value(workload.bytes_held());
  w.end_object();
  w.key("kernel_ids").begin_array().value(implementation).end_array();
  w.key("component_routes").begin_object();
  w.key("text_encode").value("not_implemented");
  w.key("denoise").value("conformance_gemm");
  w.key("vae").value("not_implemented");
  w.end_object();
  w.key("verification").begin_object();
  w.key("gemm_steps").value(total);
  w.key("m").value(std::uint64_t{kDim});
  w.key("n").value(std::uint64_t{kDim});
  w.key("k").value(std::uint64_t{kDim});
  w.key("host_reference_match").value(true);
  w.key("max_abs_error").raw(json_number(worst_error));
  w.key("tolerance").value("relative 4e-6 plus absolute 1e-6 (F32)");
  w.key("gemm_seconds").raw(json_number(rounded(gemm_total_s, 1e6)));
  w.end_object();
  if (applied.memory_profile != 0 || applied.resident_budget_mb != 0) {
    w.key("settings_applied").begin_object();
    if (applied.memory_profile != 0) w.key("memory_profile").value(applied.memory_profile);
    if (applied.resident_budget_mb != 0) w.key("resident_budget_mb").value(applied.resident_budget_mb);
    w.key("effect").value("recorded only: the conformance workload has no memory manager").end_object();
  }
  // The adapters the job named, acknowledged as received: every field of each descriptor, in the order it came, and none applied (an
  // empty list when the job named none, so a reader can take result.adapters unconditionally). A rank or alpha of 0 is the protocol's
  // "not declared", echoed as it arrived. features.loras_applied below keeps the type the gateway's own receipt gave it (Z-114, the list
  // of the adapters a profile attached: engine_bridge.feature_outcome), and it is empty here because this workload attaches none.
  w.key("adapters").begin_array();
  for (const LoraSpec& adapter : spec.loras) {
    w.begin_object();
    w.key("name").value(adapter.name);
    w.key("strength").raw(json_number(adapter.strength));
    w.key("path").value(adapter.path);
    w.key("rank").value(adapter.rank);
    w.key("alpha").raw(json_number(adapter.alpha));
    w.key("applied").value(false);
    w.end_object();
  }
  w.end_array();
  w.key("features").begin_object();
  w.key("prompt_enhancer_applied").value(false);
  w.key("rgba_applied").value(false);
  w.key("inpaint_applied").value(false);
  w.key("loras_applied").begin_array().end_array();
  w.key("notes").begin_array();
  w.value("protocol conformance workload: no model weights were read and no media was produced");
  const bool had_inputs = spec.image_start || spec.image_end || spec.mask || spec.base_image || !spec.guide_frames.empty();
  if (had_inputs) w.value("conditioning inputs were received and not used");
  if (!spec.loras.empty()) {
    w.value(strf("%zu adapter descriptor%s received and not applied: the conformance workload has no weights to merge them into", spec.loras.size(),
                 spec.loras.size() == 1 ? "" : "s"));
  }
  w.end_array();
  w.end_object();
  w.end_object();
  w.end_object();
  finish(make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall_s));
  } catch (const std::bad_alloc&) {
    abort_job("std::bad_alloc", "out of memory");
  } catch (const std::exception& e) {
    abort_job("std::exception", e.what());
  } catch (...) {
    abort_job("an exception that is not a std::exception", "no description");
  }
}

// ------------------------------------------------------------------------------------------------ family

namespace {

// What the core's own text stage did, for the receipt and the log.
struct CoreTextFacts {
  std::uint32_t tokens{0};          // the prompt's tokens that ran (the encoder runs the real rows only)
  double seconds{0.0};              // wall time of the whole stage
  double made_seconds{0.0};         // of which: opening the checkpoint and making the encoder
  double layer_load_seconds{0.0};   // of which: reading and uploading the layers' weights
  double layer_run_seconds{0.0};    // of which: running the layers
  std::string token_ids_sha256;     // of the ids as they came (int32 little endian): what a receipt names the prompt by
};

// What the core's picture stage did for an H3 job whose pictures came as pixels (IPC 1.6), for the receipt.
struct CorePictureFacts {
  std::uint32_t pictures{0};
  std::vector<std::uint32_t> picture_tokens;  // each picture's rows in the prompt
  std::uint32_t expanded_tokens{0};           // the prompt as the language model read it
  std::string expanded_ids_sha256;            // of those ids (int32 little endian)
  double tape_seconds{0.0};
  double latent_seconds{0.0};
  std::uint32_t latent_cache_hits{0};         // pictures whose latent an earlier job had made (PictureLatentCache)
  double tower_seconds{0.0};
  double text_seconds{0.0};
  double seconds{0.0};                        // the whole stage
};

struct CoreText {
  ltx25::StagedText staged;
  CoreTextFacts facts;
};

// The text the core makes itself (IPC 1.4): the Gemma 4 encoder of the family's text_encoder component over the prompt's token ids (already judged
// by check_text_token_ids), on the job's context, in the engine's activation type (bfloat16). What it hands back is the staged form a gateway-staged
// file would have been read into. ltx25::encode_text_from_ids is the whole stage (the encoder's device memory is given back before it returns, on every
// way out, so the transformer that follows finds the card as it was); `cancelled` is asked between layers and ends the run with Errc::Cancelled.
Result<CoreText> encode_core_text(host::Context& context, const std::filesystem::path& encoder_file, const PayloadRef& token_ids,
                                  const std::function<bool()>& cancelled) {
  std::vector<std::int32_t> ids(token_ids.inline_bytes->size() / 4);
  std::memcpy(ids.data(), token_ids.inline_bytes->data(), ids.size() * 4);

  Result<ltx25::EncodedText> encoded = ltx25::encode_text_from_ids(context, encoder_file, ids, cancelled);
  if (!encoded) return std::move(encoded).take_error();
  CoreText out;
  out.staged = std::move(encoded->staged);
  out.facts.tokens = encoded->run.tokens;
  out.facts.seconds = encoded->seconds;
  out.facts.made_seconds = encoded->made_seconds;
  out.facts.layer_load_seconds = encoded->run.layer_load_seconds;
  out.facts.layer_run_seconds = encoded->run.layer_run_seconds;
  out.facts.token_ids_sha256 = ltx25::text_token_ids_digest(ids);
  return out;
}

}  // namespace

const ltx25::StagedText* select_ltx25_text_summary(const std::optional<ltx25::StagedText>& core_staged,
                                                   const ltx25::StagedText* file_staged) noexcept {
  return core_staged.has_value() ? &*core_staged : file_staged;
}

std::string format_ltx25_staged_text_receipt(const ltx25::StagedText* text_ptr,
                                             const std::optional<Ltx25CoreTextReceipt>& core_facts) {
  json::Writer w(false);
  w.begin_object();
  if (core_facts.has_value()) {
    w.key("source").value("core_gemma4");
    w.key("encoder_tokens").value(core_facts->tokens);
    w.key("token_ids_sha256").value(core_facts->token_ids_sha256);
    w.key("encoder_ms").raw(json_number(rounded(core_facts->seconds * 1000.0, 1000.0)));
    w.key("encoder_made_ms").raw(json_number(rounded(core_facts->made_seconds * 1000.0, 1000.0)));
    w.key("encoder_load_ms").raw(json_number(rounded(core_facts->layer_load_seconds * 1000.0, 1000.0)));
    w.key("encoder_run_ms").raw(json_number(rounded(core_facts->layer_run_seconds * 1000.0, 1000.0)));
  } else {
    w.key("source").value("staged_file");
  }
  if (text_ptr != nullptr) {
    w.key("hidden_states").begin_object();
    w.key("shape").begin_array().value(text_ptr->tokens).value(ltx25::kTextSourceDim).value(ltx25::kTextLayers).end_array();
    w.key("staged_rows").value(text_ptr->real_tokens);
    w.key("all_finite").value(true);
    w.key("abs_max").raw(json_number(static_cast<double>(text_ptr->abs_max)));
    w.end_object();
    w.key("attention_mask").begin_object();
    w.key("tokens").value(text_ptr->tokens);
    w.key("prompt_tokens").value(static_cast<std::uint64_t>(std::count(text_ptr->mask.begin(), text_ptr->mask.end(), std::uint8_t{1})));
    w.end_object();
  }
  w.end_object();
  return w.str();
}

void JobEngine::run_family(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                           const std::function<void(const std::string&)>& fail,
                           const std::function<std::optional<Clock::time_point>()>& cancelled_at,
                           const std::function<void(Clock::time_point)>& finish_cancelled, std::int64_t seed,
                           const SettingsRequest& applied) {
  if (is_ph3_family(job->model.family)) {
    run_ph3_image(job, finish, fail, cancelled_at, finish_cancelled, seed, applied);
    return;
  }
  if (is_h3_family(job->model.family)) {
    run_h3(job, finish, fail, cancelled_at, finish_cancelled, seed);
    return;
  }
  if (is_wan22_family(job->model.family)) {
    run_wan22(job, finish, fail, cancelled_at, finish_cancelled, seed, applied);
    return;
  }
  if (is_dit2d_family(job->model.family)) {
    run_dit2d(job, finish, fail, cancelled_at, finish_cancelled, seed, applied);
    return;
  }
  const GenerateSpec& spec = job->spec;
  const auto begun = Clock::now();
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };
  // One line for a reader of the core's log (ipc/trace.hpp); nothing when the core runs quiet.
  const auto note = [this](const std::string& line) {
    if (config_.log) config_.log(line);
  };

  const models::Manifest* manifest = nullptr;
  for (const models::Manifest& m : config_.manifests) {
    if (models::canonical_family(m.family) == job->model.family) manifest = &m;
  }
  if (manifest == nullptr) {
    fail("the manifest of family '" + job->model.family + "' is gone");
    return;
  }
  if (!has_native_pipeline(job->model.family)) {
    fail("the family '" + job->model.family + "' has no native pipeline in this core");
    return;
  }
  if (!manifest->family_fields) {
    fail("the manifest of family '" + job->model.family +
         "' declares no family fields (plan section 7.3); the native pipeline has no schedule to run");
    return;
  }
  const models::ManifestFamilyFields& fields = *manifest->family_fields;
  if (fields.stage_2_sigmas.empty()) {
    fail("the manifest of family '" + job->model.family + "' declares no second stage; the native pipeline runs two");
    return;
  }

  const auto component_file = [&](std::string_view id) -> std::optional<std::filesystem::path> {
    const models::ManifestComponent* component = manifest->find(id);
    if (component == nullptr) return std::nullopt;
    return models::locate_checkpoint(config_.checkpoint_root, component->path);
  };
  ltx25::PipelineFiles files;
  const std::array<std::pair<const char*, std::filesystem::path*>, 8> wanted{{
      {"transformer", &files.transformer},
      {"text_embedding_projection", &files.text_projection},
      {"video_connector", &files.video_connector},
      {"audio_connector", &files.audio_connector},
      {"spatial_upscaler", &files.spatial_upscaler},
      {"video_vae", &files.video_vae},
      {"audio_vae", &files.audio_vae},
      {"vocoder", &files.vocoder},
  }};
  for (const auto& [id, slot] : wanted) {
    std::optional<std::filesystem::path> file = component_file(id);
    if (!file && (std::string_view(id) == "video_connector" || std::string_view(id) == "audio_connector")) {
      file = component_file("text_connector");
    }
    if (!file) {
      fail(std::string("the checkpoint of component '") + id + "' was not found under '" +
           config_.checkpoint_root.string() + "'");
      return;
    }
    *slot = *file;
  }

  if (job->id.find_first_of("/\\") != std::string::npos || job->id.find("..") != std::string::npos) {
    fail("the job id cannot name output files");
    return;
  }

  // The job's text is one of two things (validate_two_stage_job: exactly one): the states the gateway's encoder staged, read now so that a file
  // that is refused is refused before the device is touched, or the prompt's token ids (IPC 1.4), which the core encodes itself below, once the
  // job's context and its progress and cancel hooks exist.
  const bool core_text = spec.text_token_ids.has_value();
  std::optional<ltx25::StagedText> text;
  std::filesystem::path text_encoder_file;
  if (core_text) {
    const std::optional<std::filesystem::path> encoder = component_file("text_encoder");
    if (!encoder) {
      fail("the checkpoint of component 'text_encoder' was not found under '" + config_.checkpoint_root.string() + "'");
      return;
    }
    text_encoder_file = *encoder;
  } else if (spec.text_hidden_states->path != "in_memory" && spec.text_hidden_states->path != "native") {
    // (the two sentinel names are our own in-core routes: the shared staged-text fallback below encodes the prompt on the device)
    Result<ltx25::StagedText> staged = ltx25::read_staged_text(spec.text_hidden_states->path);
    if (!staged) {
      fail("the staged text: " + staged.error().message);
      return;
    }
    text = std::move(staged).value();
  }

  // The pictures: the staged latents of the first frame the clip is held at and of the last frame it is guided by, read now like the staged text, so that a
  // file that is refused is refused before the device is touched. The job's denoising_strength is the strength both are held at (the engine's
  // input_video_strength, one for the first picture and the last): 1.0, or 0 for unset, holds them through the whole denoise.
  //
  // A picture may also come as prepared pixels (IPC 1.7: first_frame_pixels, end_frame_pixels, the door judged that they come for every picture of the job or for
  // none): those are read now, too, and encoded by the core's own video VAE encoder below, once the job's context and its hooks exist.
  ltx25::JobPictures pictures;
  std::optional<ltx25::PicturePixels> first_pixels;
  std::optional<ltx25::PicturePixels> last_pixels;
  const bool core_pictures = spec.first_frame_pixels.has_value() || spec.end_frame_pixels.has_value();
  const std::uint32_t clip_frames = spec.frames != 0 ? spec.frames : fields.frame_min;
  const std::uint32_t picture_channels = ltx25::PipelineDims{}.joint.video.in_channels;
  if (core_pictures) {
    if (spec.first_frame_pixels) {
      Result<ltx25::PicturePixels> read = ltx25::read_staged_pixels(spec.first_frame_pixels->path, spec.height, spec.width);
      if (!read) {
        fail("image_start: " + read.error().message);
        return;
      }
      first_pixels = std::move(read).value();
    }
    if (spec.end_frame_pixels) {
      Result<ltx25::PicturePixels> read = ltx25::read_staged_pixels(spec.end_frame_pixels->path, spec.height, spec.width);
      if (!read) {
        fail("image_end: " + read.error().message);
        return;
      }
      last_pixels = std::move(read).value();
    }
  } else if (spec.image_start || spec.image_end) {
    const std::uint32_t channels = picture_channels;
    Result<ltx25::JobPictures> read = ltx25::read_job_pictures(
        spec.image_start ? std::optional<std::filesystem::path>(spec.first_frame_latent->path) : std::nullopt,
        spec.image_end ? std::optional<std::filesystem::path>(spec.end_frame_latent->path) : std::nullopt, spec.width, spec.height, clip_frames, channels,
        spec.denoising_strength);
    if (!read) {
      fail(read.error().message);
      return;
    }
    pictures = std::move(read).value();
  }

  Result<host::Context> context = plugin_->create_context(0);
  if (!context) {
    fail("the backend could not create a context: " + context.error().message);
    return;
  }

  ltx25::StagedText staged_text_holder;
  std::optional<ltx25::StagedText> negative_text;
  const ltx25::StagedText* text_ptr = nullptr;

  bool text_loaded = false;
  if (core_text) {
    text_loaded = true;  // the core's own text stage (below, at the context) encodes the token ids; nothing is staged
  } else if (text.has_value()) {
    staged_text_holder = std::move(*text);
    text_ptr = &staged_text_holder;
    text_loaded = true;
  }

  if (!text_loaded) {
    if (!spec.prompt.empty()) {
      std::optional<std::filesystem::path> te_path = component_file("text_encoder");
      if (!te_path) {
        fail("the checkpoint of component 'text_encoder' was not found under '" + config_.checkpoint_root.string() + "'");
        return;
      }
      std::filesystem::path tok_path = te_path->parent_path() / "tokenizer.json";
      if (!std::filesystem::exists(tok_path)) {
        tok_path = config_.checkpoint_root / "encoders" / (job->model.family.find("25") != std::string::npos ? "gemma4-12b-ltx-v1" : "gemma-3-12b-it-qat-q4_0-unquantized") / "tokenizer.json";
      }
      auto tok = tokenizers::Tokenizer::from_file(tok_path.string());
      if (!tok) {
        fail("failed to load tokenizer from '" + tok_path.string() + "': " + tok.error().message);
        return;
      }
      auto sf = SafetensorsFile::open(te_path->string());
      if (!sf) {
        fail("failed to open text_encoder checkpoint '" + te_path->string() + "': " + sf.error().message);
        return;
      }
      const auto cancel_fn = [&]() -> bool { return cancelled_at().has_value(); };
      auto encoder = ltx25::GemmaEncoder::create(*context, *sf, {}, cancel_fn);
      if (!encoder) {
        fail("failed to build GemmaEncoder: " + encoder.error().message);
        return;
      }
      auto enc_res = encoder->encode_prompt(spec.prompt, *tok, cancel_fn);
      if (!enc_res) {
        fail("failed to encode prompt: " + enc_res.error().message);
        return;
      }
      staged_text_holder = std::move(enc_res).value();
      text_ptr = &staged_text_holder;
      text_loaded = true;

      if (!spec.negative_prompt.empty()) {
        auto neg_enc_res = encoder->encode_prompt(spec.negative_prompt, *tok, cancel_fn);
        if (!neg_enc_res) {
          fail("failed to encode negative prompt: " + neg_enc_res.error().message);
          return;
        }
        negative_text = std::move(neg_enc_res).value();
      }
    } else {
      fail("the staged text: could not open '" + spec.text_hidden_states->path + "' and no prompt provided");
      return;
    }
  }

  if (!negative_text && spec.negative_text_hidden_states && !spec.negative_text_hidden_states->path.empty()) {
    Result<ltx25::StagedText> neg = ltx25::read_staged_text(spec.negative_text_hidden_states->path);
    if (!neg) {
      fail("the negative staged text: " + neg.error().message);
      return;
    }
    negative_text = std::move(neg).value();
  }

  // The job's adapters, opened before the backend is touched: the files the gateway resolved, bound to the family's transformer, held (mapped)
  // for the whole run and applied as low-rank branches beside the layers. They were judged at the door; a file that changed since is refused here.
  std::unique_ptr<StackAdapterProvider> adapters;
  if (!spec.loras.empty()) {
    Result<std::unique_ptr<StackAdapterProvider>> opened =
        open_job_adapters(job->model.family, config_.checkpoint_root, spec.loras, models::find_adapter_declaration(config_.adapters, job->model.family));
    if (!opened) {
      fail("the adapters could not be opened: " + opened.error().message);
      return;
    }
    adapters = std::move(opened).value();
  }

  Result<ltx25::Ltx25PipelineRunner> runner =
      ltx25::Ltx25PipelineRunner::from_checkpoints(*context, ltx25::PipelineDims{}, files);
  if (!runner) {
    fail("the native pipeline could not be built: " + runner.error().message);
    return;
  }

  const auto as_floats = [](const std::vector<double>& values) {
    std::vector<float> out;
    out.reserve(values.size());
    for (const double v : values) out.push_back(static_cast<float>(v));
    return out;
  };
  std::vector<float> stage_1_sigmas = as_floats(fields.stage_1_sigmas);
  std::vector<float> stage_2_sigmas = as_floats(fields.stage_2_sigmas);
  const std::uint32_t total_steps =
      static_cast<std::uint32_t>(stage_1_sigmas.size() - 1 + stage_2_sigmas.size() - 1);

  ltx25::PipelineJob pjob;
  pjob.width = spec.width;
  pjob.height = spec.height;
  pjob.frames = spec.frames != 0 ? spec.frames : fields.frame_min;
  pjob.fps = fields.fps;
  pjob.seed = seed;
  pjob.stage_1_sigmas = stage_1_sigmas;
  pjob.stage_2_sigmas = stage_2_sigmas;
  pjob.text = text_ptr;
  if (negative_text) pjob.negative_text = &*negative_text;
  pjob.cfg = spec.cfg > 0.0 ? static_cast<float>(spec.cfg) : (job->model.family == "sulphur" ? 4.0f : 1.0f);
  pjob.denoising_strength = spec.denoising_strength > 0.0 ? static_cast<float>(spec.denoising_strength) : 1.0f;
  pjob.activation = DType::BF16;
  pjob.work_dir = config_.output_dir / "jobs" / job->id;
  if (spec.base_image) {
    if (!spec.base_image->path.empty()) {
      pjob.base_image_latent = spec.base_image->path;
    } else if (spec.base_image->inline_bytes.has_value() && !spec.base_image->inline_bytes->empty()) {
      auto tmp_img_path = pjob.work_dir / "base_image.safetensors";
      std::error_code ec;
      std::filesystem::create_directories(pjob.work_dir, ec);
      std::ofstream out(tmp_img_path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(spec.base_image->inline_bytes->data()), spec.base_image->inline_bytes->size());
      pjob.base_image_latent = tmp_img_path;
    }
  }
  pjob.activation = DType::BF16;
  pjob.output_file = config_.output_dir / "videos" / (job->id + ".mp4");
  pjob.ffmpeg = config_.ffmpeg;
  pjob.adapters = adapters.get();
  pjob.resident_budget_mb = applied.resident_budget_mb;
  // The attention the gateway declared for the family (validated against the manifest's attention_modes in validate_two_stage_job).
  pjob.attention = spec.attention_mode.empty() ? std::string("auto") : spec.attention_mode;

  pjob.conditions = pictures.conditions;
  pjob.keyframes = pictures.keyframes;
  {
    std::error_code ec;
    std::filesystem::create_directories(pjob.output_file.parent_path(), ec);
    if (ec) {
      fail("cannot create the output directory '" + pjob.output_file.parent_path().string() + "'");
      return;
    }
  }

  const auto publish_progress = [&](std::uint32_t step, std::uint32_t pass_no, const char* phase,
                                    std::optional<double> step_s) {
    StepProgress progress;
    progress.step = step;
    progress.total_steps = total_steps;
    progress.step_time_s = step_s;
    progress.phase = phase;
    progress.status = phase;
    progress.pass_no = pass_no;
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };

  std::uint32_t current_step = 0;
  std::uint32_t current_pass = 1;
  // Z-267, Z-268: what this job says about its own end and about the device's memory, written to the core's log when run() returns.
  JobTrace trace(job->id);
  // The operating system's account of this process's GPU memory, read at the same moment as the plugin's count (os_gpu_memory.hpp): the other half of
  // the ledger, so that the shared figure the guard reads can be told from the allocations the plugin made.
  const auto os_reading = [&]() -> std::optional<OsGpuMemory> {
    return config_.gpu_memory ? config_.gpu_memory->read() : std::nullopt;
  };
  if (config_.gpu_memory) trace.adapter(config_.gpu_memory->adapter());
  ltx25::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) {
    trace.phase(name, Clock::now());
    publish_progress(current_step, current_pass, name, std::nullopt);
  };
  callbacks.device_memory = [&](const ltx25::DeviceMemorySample& sample) { trace.device_sample(sample, os_reading()); };
  callbacks.exit = [&](const ltx25::PipelineExit& exit) { trace.exited(exit, os_reading()); };
  callbacks.step = [&](std::uint32_t step, std::uint32_t, std::uint32_t pass_no, double seconds) {
    current_step = step;
    current_pass = pass_no;
    publish_progress(step, pass_no, "denoise", rounded(seconds, 1e6));
  };
  // The pipeline can name each stage's latent file as it is written (callbacks.latent_frame). It is not published
  // as a latent_frame event: that event is the Studio's live preview, which the gateway consumes as a WebP picture
  // inline or in a shared window, and a file path in it cannot be read there. The first gateway run of this core
  // published it anyway and the telemetry hub's pump died on the event (no 'webp' in it), after which no event of
  // the job reached the gateway and the job sat at "running" with the clip already written. The latent files are
  // reported where the gate reads them: job_completed's result.latent_frames, and result.latents by digest.
  callbacks.vram = [&](double dedicated_mb) {
    VramSample sample;
    sample.vram_dedicated_mb = rounded(dedicated_mb, 10.0);
    if (!description_.device) sample.vram_shared_mb = 0.0;  // a host backend has no GPU memory to spill from
    Event event;
    event.name = "vram";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(sample);
    publish(job->owner, std::move(event));
  };
  callbacks.cancelled = [&] {
    const bool raised = cancelled_at().has_value();
    if (raised) trace.cancel_seen(Clock::now());
    return raised;
  };

  // The core's own picture stage (IPC 1.7): the prepared pixels of image_start and image_end through the core's video VAE encoder, to the conditions the pipeline
  // holds the clip at, its device memory given back before anything else is read. It reports itself as the phase "core_pictures", and a cancel raised while it
  // runs stops it at the encoder's next operation. The pictures it makes are held exactly as the staged latents' are.
  ltx25::PictureStageFacts picture_facts;
  if (core_pictures) {
    callbacks.phase("core_pictures");
    Result<ltx25::JobPictures> made =
        ltx25::encode_job_pictures(*context, files.video_vae, DType::BF16, first_pixels, last_pixels, spec.width, spec.height, clip_frames, picture_channels,
                                   spec.denoising_strength, callbacks.cancelled, &picture_facts);
    if (!made) {
      if (made.error().code == Errc::Cancelled) {
        finish_cancelled(cancelled_at().value_or(Clock::now()));
        return;
      }
      fail("the picture encoder (the core's own) failed: " + made.error().message);
      return;
    }
    pictures = std::move(made).value();
    pjob.conditions = pictures.conditions;
    pjob.keyframes = pictures.keyframes;
    note(strf("job %s core_pictures pictures=%u activation=%s weight_bytes=%llu made_s=%.3f total_s=%.3f", job->id.c_str(), picture_facts.pictures,
              picture_facts.activation == DType::F32 ? "f32" : "bf16", static_cast<unsigned long long>(picture_facts.weight_bytes), picture_facts.made_seconds,
              picture_facts.seconds));
  }

  // The core's own text stage (IPC 1.4): the Gemma 4 encoder over the prompt's ids, its device memory given back before the transformer is read. It
  // reports itself as the phase "core_text", and a cancel raised while it runs stops it between layers.
  CoreTextFacts core_text_facts;
  if (core_text) {
    callbacks.phase("core_text");
    Result<CoreText> made = encode_core_text(*context, text_encoder_file, *spec.text_token_ids, callbacks.cancelled);
    if (!made) {
      if (made.error().code == Errc::Cancelled) {
        finish_cancelled(cancelled_at().value_or(Clock::now()));
        return;
      }
      fail("the text encoder (the core's own) failed: " + made.error().message);
      return;
    }
    text = std::move(made->staged);
    core_text_facts = made->facts;
    note(strf("job %s core_text tokens=%u ids_sha256=%s layers_s=%.3f load_s=%.3f total_s=%.3f", job->id.c_str(), core_text_facts.tokens,
              core_text_facts.token_ids_sha256.c_str(), core_text_facts.layer_run_seconds, core_text_facts.layer_load_seconds, core_text_facts.seconds));
  }
  text_ptr = select_ltx25_text_summary(text, text_ptr);
  pjob.text = text_ptr;

  const ltx25::StageLayerCounts layers_before = ltx25::stage_layer_counts();
  Result<ltx25::PipelineResult> done = runner->run(pjob, callbacks);
  const ltx25::StageLayerCounts layers_after = ltx25::stage_layer_counts();
  {
    // Before anything else is done with the outcome: run() has returned, so the transformer is already freed and the clock below is the exit's.
    const Clock::time_point returned = Clock::now();
    const bool was_cancelled = !done && done.error().code == Errc::Cancelled;
    note(trace.exit_line(done ? "completed" : (was_cancelled ? "cancelled" : "failed"), returned,
                         was_cancelled ? cancelled_at() : std::nullopt));
    note(trace.device_line());
    // Z-334: the mux's two input streams the run deleted, for a reader of the log (the receipts do not carry it: the files are simply not there).
    // Z-371: how the video decode was cut, in the session log (the finished event carries the same facts as "decode_tiling").
    if (done) note(strf("job %s %s", job->id.c_str(), ltx25::decode_tiling_line(done->decode_tiling).c_str()));
    // Z-384: how a long clip was partitioned into sliding windows (the finished event carries the same facts).
    if (done) note(strf("job %s %s", job->id.c_str(), ltx25::sliding_window_line(done->sliding_window).c_str()));
    if (done && done->raw_streams_freed_bytes != 0) {
      note(strf("job %s streams_deleted bytes=%llu (frames.rgb24 and audio.s16le, the mux's inputs; ZETHUS_KEEP_JOB_FRAMES=1 keeps them)", job->id.c_str(),
                static_cast<unsigned long long>(done->raw_streams_freed_bytes)));
    }
  }
  if (!done) {
    if (done.error().code == Errc::Cancelled) {
      const std::optional<Clock::time_point> flagged = cancelled_at();
      finish_cancelled(flagged.value_or(Clock::now()));
      return;
    }
    fail("the native pipeline failed: " + done.error().message);
    return;
  }

  // The native reference's regression anchor is the digest of every stage latent the run left on
  // disk. A core that cannot read back what it just wrote has an I/O fault a receipt must not hide,
  // so that fails the job here rather than shipping a result nobody can verify.
  std::vector<ltx25::LatentFileFacts> latent_facts;
  for (const std::filesystem::path& file : done->latent_frames) {
    Result<ltx25::LatentFileFacts> facts = ltx25::latent_file_facts(file);
    if (!facts) {
      fail("the stage latent '" + file.string() + "' could not be recorded: " + facts.error().message);
      return;
    }
    latent_facts.push_back(std::move(*facts));
  }

  const double wall_s = wall();
  const ltx25::PipelineTimings& t = done->timings;
  json::Writer w(false);
  w.begin_object();
  w.key("wall_s").raw(json_number(wall_s));
  w.key("result").begin_object();
  w.key("family").value(job->model.family);
  w.key("model_id").value(spec.model_id);
  w.key("seed").value(seed);
  w.key("steps").value(total_steps);
  w.key("frames").value(pjob.frames);
  w.key("width").value(spec.width);
  w.key("height").value(spec.height);
  w.key("execution_mode").value("hybrid");
  w.key("engine").value("zethus-core");
  w.key("workload").value(fields.scheduler);
  w.key("qualification").value(qualification_for(job->model.family));
  w.key("produced_media").value(true);
  // What the clip was held at: the first latent frame is the picture's latent at the strength the job named, through both stages; the last frame
  // is guided by the picture's latent at the pixel frame it sits at, at the same strength. Where the latents came from is the picture's "source": the gateway's
  // staged file, or (IPC 1.7) the core's own video VAE encoder from the prepared pixels, whose facts follow.
  if (!pictures.conditions.empty() || !pictures.keyframes.empty()) {
    const char* const picture_source = core_pictures ? "core_ltx_vae" : "staged_latent";
    w.key("conditioning").begin_object();
    if (!pictures.conditions.empty()) {
      w.key("first_frame").begin_object();
      w.key("held_at_latent_frame").value(pictures.conditions.front().latent_frame);
      w.key("strength").raw(json_number(pictures.conditions.front().strength));
      w.key("source").value(picture_source);
      w.end_object();
    }
    if (!pictures.keyframes.empty()) {
      w.key("last_frame").begin_object();
      w.key("guided_at_pixel_frame").value(pictures.keyframes.front().pixel_frame);
      w.key("strength").raw(json_number(pictures.keyframes.front().strength));
      w.key("source").value(picture_source);
      w.end_object();
    }
    if (core_pictures) {
      // what the core's own encoder did (no latent was staged): which pictures, in which type and at what weight, and where its time went
      w.key("encoder").begin_object();
      w.key("pictures").value(picture_facts.pictures);
      w.key("activation").value(picture_facts.activation == DType::F32 ? "f32" : "bf16");
      w.key("weight_bytes").value(picture_facts.weight_bytes);
      w.key("encoder_ms").raw(json_number(rounded(picture_facts.seconds * 1000.0, 1000.0)));
      w.key("encoder_made_ms").raw(json_number(rounded(picture_facts.made_seconds * 1000.0, 1000.0)));
      const auto write_encoded = [&](const char* name, const std::optional<ltx25::PictureStageFacts::Encoded>& encoded) {
        if (!encoded) return;
        w.key(name).begin_object();
        w.key("stage_1_ms").raw(json_number(rounded(encoded->stage_1_seconds * 1000.0, 1000.0)));
        w.key("stage_2_ms").raw(json_number(rounded(encoded->stage_2_seconds * 1000.0, 1000.0)));
        w.end_object();
      };
      write_encoded("first_frame", picture_facts.first);
      write_encoded("last_frame", picture_facts.last);
      w.end_object();
    }
    w.end_object();
  }
  w.key("output_file").value(done->output_file.string());
  w.key("video_url").null();
  w.key("image_url").null();
  w.key("file_size_bytes").value(done->file_size_bytes);
  w.key("codec").value("h264+aac");
  w.key("duration_s").raw(json_number(wall_s));
  w.key("frames_out").value(done->frames_out);
  w.key("width_out").value(done->width_out);
  w.key("height_out").value(done->height_out);
  w.key("audio_samples").value(done->audio_samples);
  w.key("audio_sample_rate").value(fields.audio_sample_rate);
  // Z-371: the tiling the video decode used (axis, tile size, overlap, count), so a receipt names where a clip's seams are.
  w.key("decode_tiling").raw(ltx25::decode_tiling_json(done->decode_tiling));
  w.key("sliding_window").raw(ltx25::sliding_window_json(done->sliding_window));
  w.key("backend").begin_object();
  w.key("name").value(config_.backend);
  w.key("vendor").value(description_.vendor);
  w.key("version").value(description_.version);
  w.key("device").value(description_.device);
  w.end_object();
  w.key("kernel_ids").begin_array().value(config_.backend + ".gemm").value(config_.backend + ".ops").end_array();
  // The form the transformer's linears were held in for this job: the checkpoint's int8 rows (W8A8) or decoded to the activations' type (W8A16). A record of what the
  // job did, from the stages' own count of the layers they put on the device while it ran, not of what the environment said.
  w.key("ltx_layers").begin_object();
  w.key("int8_rows").value(layers_after.int8_rows - layers_before.int8_rows);
  w.key("decoded").value(layers_after.decoded - layers_before.decoded);
  w.end_object();
  w.key("component_routes").begin_object();
  const std::array<const char*, 8> routed{"transformer", "text_embedding_projection", "video_connector",
                                          "audio_connector", "spatial_upscaler", "video_vae", "audio_vae", "vocoder"};
  for (const char* id : routed) w.key(id).value("native");
  if (core_text) w.key("text_encoder").value("native");  // IPC 1.4: the core encoded the prompt itself; a staged job has no such entry
  if (core_pictures) w.key("video_vae_encoder").value("native");  // IPC 1.7: the core encoded the pictures itself; a job with staged latents has no such entry
  w.end_object();
  w.key("timing").begin_object();
  // IPC 1.4, 1.5: the core's own text stage and picture stage are prestage (everything before the first denoise step) though the pipeline's clock, total_ms
  // below, does not hold them.
  w.key("prestage_ms").raw(json_number(rounded(
      t.prestage_ms() + (core_text ? core_text_facts.seconds * 1000.0 : 0.0) + (core_pictures ? picture_facts.seconds * 1000.0 : 0.0), 1000.0)));
  w.key("denoise_ms").raw(json_number(rounded(t.denoise_ms, 1000.0)));
  w.key("vae_decode_ms").raw(json_number(rounded(t.vae_decode_ms, 1000.0)));
  w.key("audio_vae_ms").raw(json_number(rounded(t.audio_vocoder_ms, 1000.0)));
  w.key("mux_ms").raw(json_number(rounded(t.export_ms, 1000.0)));
  w.key("total_ms").raw(json_number(rounded(t.total_ms, 1000.0)));
  w.end_object();
  w.key("phases").begin_array();
  for (const char* name : {"cold_load", "text_encode", "denoise", "vae_decode", "audio_vocoder", "export", "end_to_end"}) {
    w.value(name);
  }
  w.end_array();
  w.key("phase_ms").begin_object();
  // IPC 1.4: the core's own Gemma 4 stage ran before the pipeline, so end_to_end (the pipeline's clock) does not hold it; "text_encode" below is the pipeline's
  // own conditioning stage (the staged states through the projection and the connector), which both routes run. Its seconds, so the phases add up for a reader.
  if (core_pictures) w.key("core_pictures").raw(json_number(rounded(picture_facts.seconds * 1000.0, 1000.0)));  // IPC 1.7: likewise, before the text stage
  if (core_text) w.key("core_text").raw(json_number(rounded(core_text_facts.seconds * 1000.0, 1000.0)));
  w.key("cold_load").raw(json_number(rounded(t.cold_load_ms, 1000.0)));
  w.key("text_encode").raw(json_number(rounded(t.text_encode_ms, 1000.0)));
  w.key("denoise").raw(json_number(rounded(t.denoise_ms, 1000.0)));
  w.key("vae_decode").raw(json_number(rounded(t.vae_decode_ms, 1000.0)));
  w.key("audio_vocoder").raw(json_number(rounded(t.audio_vocoder_ms, 1000.0)));
  w.key("export").raw(json_number(rounded(t.export_ms, 1000.0)));
  w.key("end_to_end").raw(json_number(rounded(t.total_ms, 1000.0)));
  w.end_object();
  w.key("vram_dedicated_peak_mb").raw(json_number(rounded(done->vram_dedicated_peak_mb, 10.0)));
  // The resident block bank (Z-188): the budget the job ran with (0: none), how many of the transformer's blocks stayed on the device between
  // its passes, and the device memory they held at the most (0 when no bank was kept).
  w.key("resident_budget_mb").value(done->resident_budget_mb);
  w.key("blocks_resident").value(done->blocks_resident);
  w.key("vram_resident_blocks_mb").raw(json_number(rounded(done->vram_resident_blocks_mb, 10.0)));
  if (!description_.device) w.key("vram_shared_mb").raw("0.0");
  w.key("latent_frames").begin_array();
  for (const std::filesystem::path& file : done->latent_frames) w.value(file.string());
  w.end_array();
  // Evidence for the Phase 2 gate's native-reference arm (Option N): the stage latents by digest,
  // and what the staged text was. read_staged_text refuses a non-finite state, so a job that got this
  // far held only finite ones.
  w.key("latents").begin_object();
  for (const ltx25::LatentFileFacts& f : latent_facts) {
    w.key(f.name).begin_object();
    w.key("file").value(f.path.string());
    w.key("sha256").value(f.sha256);
    w.key("bytes").value(f.bytes);
    w.key("dtype").value("F32");
    w.key("shape").begin_array();
    for (const std::uint64_t extent : f.shape) w.value(extent);
    w.end_array();
    w.end_object();
  }
  w.end_object();
  std::optional<Ltx25CoreTextReceipt> staged_receipt;
  if (core_text) {
    staged_receipt = Ltx25CoreTextReceipt{
        core_text_facts.tokens,
        core_text_facts.token_ids_sha256,
        core_text_facts.seconds,
        core_text_facts.made_seconds,
        core_text_facts.layer_load_seconds,
        core_text_facts.layer_run_seconds,
    };
  }
  w.key("staged_text").raw(format_ltx25_staged_text_receipt(text_ptr, staged_receipt));
  write_family_adapters(w, spec.loras, adapters ? &adapters->stack() : nullptr);
  w.key("features").begin_object();
  w.key("prompt_enhancer_applied").value(false);
  w.key("rgba_applied").value(false);
  w.key("inpaint_applied").value(false);
  write_loras_applied(w, spec.loras, adapters ? &adapters->stack() : nullptr);
  w.key("notes").begin_array();
  w.value(core_text ? "the text encoder ran in the core from the prompt's token ids; every downstream component ran natively"
                    : "the text encoder ran gateway-side and its states were staged; every downstream component ran natively");
  if (core_pictures) w.value("the pictures were encoded in the core, by its own video VAE encoder, from the gateway's prepared pixels");
  w.value("noise is drawn from the core's own seeded generator; it does not reproduce the engine's device stream");
  if (adapters) {
    w.value(strf("%zu of %zu adapter%s applied as low-rank branches beside the transformer's layers (the checkpoint's weights are unchanged)",
                 applied_adapters(adapters->stack()), spec.loras.size(), spec.loras.size() == 1 ? "" : "s"));
  }
  w.end_array();
  w.end_object();
  w.end_object();
  w.end_object();
  finish(make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall_s));
}

// ------------------------------------------------------------------------------------------------ H3

namespace {

// A latent file the job left behind, as the gateway's post-stage reads it (`path` first) and as a receipt records it.
void write_latent_ref(json::Writer& w, const h3::LatentFacts& f) {
  w.begin_object();
  w.key("path").value(f.path.string());
  w.key("tensor").value(f.tensor);
  w.key("dtype").value("F32");
  w.key("shape").begin_array();
  for (const std::uint64_t extent : f.shape) w.value(extent);
  w.end_array();
  w.key("bytes").value(f.bytes);
  w.key("sha256").value(f.sha256);
  w.key("finite").value(f.finite);
  if (f.finite) {
    w.key("abs_max").raw(json_number(rounded(f.abs_max, 1e6)));
    w.key("mean").raw(json_number(rounded(f.mean, 1e6)));
    w.key("std").raw(json_number(rounded(f.std, 1e6)));
  }
  w.end_object();
}

}  // namespace

void JobEngine::run_h3(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                       const std::function<void(const std::string&)>& fail,
                       const std::function<std::optional<Clock::time_point>()>& cancelled_at,
                       const std::function<void(Clock::time_point)>& finish_cancelled, std::int64_t seed) {
  const GenerateSpec& spec = job->spec;
  const auto begun = Clock::now();
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };

  const models::Manifest* manifest = nullptr;
  for (const models::Manifest& m : config_.manifests) {
    if (models::canonical_family(m.family) == job->model.family) manifest = &m;
  }
  if (manifest == nullptr) {
    fail("the manifest of family '" + job->model.family + "' is gone");
    return;
  }
  if (!manifest->family_fields) {
    fail("the manifest of family '" + job->model.family +
         "' declares no family fields (plan section 7.3); the native pipeline has no schedule or geometry to run");
    return;
  }
  const models::ManifestFamilyFields& fields = *manifest->family_fields;
  // The text is the staged pair or the prompt's ids the core encodes below (validate_h3_job: one of the two).
  const bool core_text = spec.text_token_ids.has_value();
  // IPC 1.6 and 1.9: the pictures as pixels, the clip's and the references' alike (has_core_pictures: the validator's own rule, so a job admitted as a
  // picture job runs as one). The core then makes the text, the tape and the keyframes itself, so none of them is staged.
  const bool core_pictures = has_core_pictures(spec);
  // IPC 1.8 (Z-845): a text-only job whose two noise files were not sent - the core draws the tape (validate_h3_job checked the envelope).
  const bool core_tape = core_text && !core_pictures && !spec.initial_video_noise.has_value() && !spec.initial_audio_noise.has_value()
      && !spec.first_frame_latent.has_value() && !spec.end_frame_latent.has_value() && !spec.base_image.has_value();
  if ((!core_text && (!staged_by_path(spec.text_hidden_states) || !staged_by_path(spec.text_token_tags))) ||
      (!core_pictures && !core_tape && (!staged_by_path(spec.initial_video_noise) || !staged_by_path(spec.initial_audio_noise))) ||
      (core_pictures && (!core_text || (spec.first_picture_rgb && !staged_by_path(spec.first_picture_rgb)) || (spec.last_picture_rgb && !staged_by_path(spec.last_picture_rgb))))) {
    fail("the job's staged inputs are not all named by path");  // validate() refuses this first; a job that got here has a defect
    return;
  }
  std::filesystem::path text_encoder_file;
  if (core_text) {
    const models::ManifestComponent* encoder_component = manifest->find("text_encoder");
    std::optional<std::filesystem::path> encoder;
    if (encoder_component != nullptr) encoder = models::locate_checkpoint(config_.checkpoint_root, encoder_component->path);
    if (!encoder) {
      fail("the checkpoint of component 'text_encoder' was not found under '" + config_.checkpoint_root.string() + "'");
      return;
    }
    text_encoder_file = *encoder;
  }

  // IPC 1.5: the clip's two decoders, found before anything is loaded so that a missing file fails the job at its start and not after the denoise.
  std::filesystem::path video_vae_file, audio_vae_file;
  if (spec.decode_outputs || core_pictures) {
    // the pictures' encoder is the video VAE's other half (one file); the audio VAE is the decode's alone
    for (const char* id : {"video_vae", "audio_vae"}) {
      if (std::string_view(id) == "audio_vae" && !spec.decode_outputs) continue;
      const models::ManifestComponent* vae_component = manifest->find(id);
      std::optional<std::filesystem::path> vae;
      if (vae_component != nullptr) vae = models::locate_checkpoint(config_.checkpoint_root, vae_component->path);
      if (!vae) {
        fail(std::string("the checkpoint of component '") + id + "' was not found under '" + config_.checkpoint_root.string() + "'");
        return;
      }
      (std::string_view(id) == "video_vae" ? video_vae_file : audio_vae_file) = *vae;
    }
  }

  const models::ManifestComponent* component = manifest->find("transformer");
  std::optional<std::filesystem::path> transformer;
  if (component != nullptr) transformer = models::locate_checkpoint(config_.checkpoint_root, component->path);
  if (!transformer) {
    fail("the checkpoint of component 'transformer' was not found under '" + config_.checkpoint_root.string() + "'");
    return;
  }

  const Result<h3::AttentionChoice> attention = h3::parse_attention_choice(spec.attention_mode);
  if (!attention) {
    fail(attention.error().message);
    return;
  }

  Result<host::Context> context = plugin_->create_context(0);
  if (!context) {
    fail("the backend could not create a context: " + context.error().message);
    return;
  }
  ltx25::BlockOptions block_options;
  if (config_.gpu_memory) {
    const Result<host::DeviceInfo> info = context->info();
    const std::optional<OsGpuMemory> os = config_.gpu_memory->read();
    if (info && info->total_memory_bytes > 0 && os && os->local_budget_mb > 0.0) {
      const std::uint64_t budget_bytes = static_cast<std::uint64_t>(os->local_budget_mb * (1024.0 * 1024.0));
      if (info->total_memory_bytes > budget_bytes) {
        std::uint64_t desktop = info->total_memory_bytes - budget_bytes;
        // DXGI local.Budget subtracts the OS/WDDM reserve (~15% on a 24 GiB card), not the desktop
        // compositor and other processes sharing that budget; leave desktop headroom when budget is high.
        if (budget_bytes > (info->total_memory_bytes * 3) / 4) {
          desktop += std::min<std::uint64_t>(std::uint64_t{3584} << 20, budget_bytes / 6);
        }
        block_options.desktop_bytes = desktop;
      }
    }
  }
  // The family decides the transformer's dimensions and which sparse attention it has: FastH3 Omni's is the VSA module and takes no file,
  // FL2VA's and Eros's is the Veda module behind its predictor bundle.
  const bool fasth3 = is_fasth3_family(job->model.family);
  h3::TransformerDims transformer_dims = fasth3 ? h3::fasth3_transformer_dims() : h3::TransformerDims{};
  if (is_curve_family(job->model.family)) {
    // the curve table's own shape says the grid and the rank of this export; the file is opened for its header only
    Result<SafetensorsFile> header = SafetensorsFile::open(*transformer);
    if (!header) {
      fail("the checkpoint of component 'transformer' could not be opened: " + header.error().message);
      return;
    }
    Result<h3::TransformerDims> curve = h3::curve_transformer_dims(header.value());
    if (!curve) {
      fail("the checkpoint of component 'transformer' is not a curve-table transformer: " + curve.error().message);
      return;
    }
    transformer_dims = std::move(curve).value();
  }
  Result<h3::H3PipelineRunner> runner =
      config_.h3_runner ? config_.h3_runner(*context, *transformer)
                        : h3::H3PipelineRunner::from_checkpoint(
                              *context, transformer_dims, *transformer,
                              fasth3 ? config_.h3_vsa_attention : (family_may_use_veda(&fields) ? config_.h3_sparse_attention : h3::SparseAttentionFactory{}));
  if (!runner) {
    fail("the native pipeline could not be built: " + runner.error().message);
    return;
  }

  h3::PipelineJob pjob;
  if (!core_text) {
    pjob.staged.text_hidden_states = spec.text_hidden_states->path;
    pjob.staged.text_token_tags = spec.text_token_tags->path;
  }
  if (!core_pictures) {  // with pixels the core's own tape (below) is the noise and the keyframes
    if (!core_tape) {  // IPC 1.8: a job the gateway sent without its tape draws it below
      pjob.staged.video_noise = spec.initial_video_noise->path;
      pjob.staged.audio_noise = spec.initial_audio_noise->path;
    }
    if (staged_by_path(spec.first_frame_latent)) {
      pjob.staged.first_frame_latent = spec.first_frame_latent->path;
    } else if (staged_by_path(spec.base_image)) {
      pjob.staged.first_frame_latent = spec.base_image->path;
    }
    if (staged_by_path(spec.end_frame_latent)) pjob.staged.end_frame_latent = spec.end_frame_latent->path;
  }
    if (core_pictures) {
      // with pixels the core's own tape (below) is the noise and the keyframes; a raw reference
      // pixel path is not a staged latent and is read by the picture stage instead.
      for (const PayloadRef& ref : spec.image_refs) {
        if (!is_raw_reference_picture(ref) && staged_by_path(ref)) pjob.staged.image_refs.push_back(ref.path);
      }
    } else {
      for (const PayloadRef& ref : spec.image_refs) {
        if (staged_by_path(ref)) pjob.staged.image_refs.push_back(ref.path);
      }
    }
  const std::uint32_t schedule_steps = fields.stage_1_sigmas.size() > 1 ? static_cast<std::uint32_t>(fields.stage_1_sigmas.size()) - 1u : 0u;
  pjob.steps = spec.steps != 0 ? spec.steps : (schedule_steps != 0 ? schedule_steps : config_.default_steps);
  pjob.shift = fields.shift > 0.0 ? fields.shift : h3::kDefaultVideoShift;
  pjob.audio_shift = fields.audio_shift > 0.0 ? fields.audio_shift : h3::kDefaultAudioShift;
  pjob.fps = fields.fps > 0.0 ? fields.fps : 24.0;
  pjob.seed = seed;
  // The top of the schedule's grid is the manifest's first sigma: 1 for FL2VA, FastH3 Omni's 0.999 (the checkpoint's grid_max_t). The staged
  // noise is the unscaled draw; the run scales it, as the engine does.
  double base_grid_max = fields.stage_1_sigmas.empty() ? 1.0 : fields.stage_1_sigmas.front();
  if (spec.denoising_strength > 0.0 && spec.denoising_strength < 1.0) {
    base_grid_max *= spec.denoising_strength;
  }
  pjob.grid_max_t = base_grid_max;
  // `auto` for a family that declares no dense mode is the family's own sparse mode (auto_for_family); the receipt keeps what was asked.
  const h3::AttentionChoice auto_resolved = *attention == h3::AttentionChoice::Auto ? auto_for_family(fields) : h3::AttentionChoice::Auto;
  pjob.attention = auto_resolved != h3::AttentionChoice::Auto ? auto_resolved : *attention;
  pjob.attention_sparsity = spec.attention_sparsity;
  // ZETHUS_H3_ACTIVATION=f32 is the precision reference (a diagnostic, not a setting, like ZETHUS_SHARED_ALLOWANCE_MB): the same job in
  // float32 end to end, which only the dense attention can run (FLASH_ATTN is a bf16 operation). It exists to measure how far a bf16
  // run is from its own exact arithmetic, the yardstick the quality gate of a sampled latent needs. Anything but bf16 or f32 is refused.
  pjob.activation = DType::BF16;
  if (const char* requested = std::getenv("ZETHUS_H3_ACTIVATION"); requested != nullptr && *requested != '\0') {
    const std::string_view named(requested);
    if (named == "f32" || named == "F32") {
      pjob.activation = DType::F32;
    } else if (named != "bf16" && named != "BF16") {
      fail("ZETHUS_H3_ACTIVATION is '" + std::string(named) + "'; it is bf16 (the default) or f32");
      return;
    }
  }
  if (pjob.activation == DType::F32 && *attention != h3::AttentionChoice::Dense) {
    fail("ZETHUS_H3_ACTIVATION=f32 runs the dense reference only: ask for attention 'sdpa' (the fused and the sparse attention are bf16 operations)");
    return;
  }
  // The engine casts the model call's float32 arguments to bfloat16 and rounds the velocities back (TransformerOptions::engine_call_casts): the
  // run does the same by default. ZETHUS_H3_ENGINE_CASTS=0 turns it off, to measure what it does; a diagnostic, not a setting.
  if (const char* casts = std::getenv("ZETHUS_H3_ENGINE_CASTS"); casts != nullptr && *casts != '\0') {
    const std::string_view named(casts);
    if (named == "0") {
      pjob.engine_call_casts = false;
    } else if (named != "1") {
      fail("ZETHUS_H3_ENGINE_CASTS is '" + std::string(named) + "'; it is 1 (the default) or 0");
      return;
    }
  }
  // ZETHUS_H3_TAPS=<directory> writes the tensors of the first model call there, one file each, and ZETHUS_H3_TAP_BLOCKS=0,1,24,49 names the
  // blocks whose output is kept (the default is every block, which downloads the whole stream). Diagnostics like the one above: they let a
  // run be held against the engine's own forward on the same inputs, layer by layer, and are not settings of the job.
  if (const char* taps = std::getenv("ZETHUS_H3_TAPS"); taps != nullptr && *taps != '\0') {
    pjob.tap_dir = path_from_utf8(taps);
    if (const char* listed = std::getenv("ZETHUS_H3_TAP_BLOCKS"); listed != nullptr && *listed != '\0') {
      std::string_view rest(listed);
      while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        std::uint32_t block = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), block);
        if (item.empty() || parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size()) {
          fail("ZETHUS_H3_TAP_BLOCKS is '" + std::string(listed) + "'; it is a comma list of block numbers");
          return;
        }
        pjob.tap_blocks.push_back(block);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
      }
    }
  }
  pjob.width = spec.width;
  pjob.height = spec.height;
  pjob.size_snap = fields.size_snap != 0 ? fields.size_snap : 16;
  pjob.frames = spec.frames != 0 ? spec.frames : fields.frame_min;
  pjob.frame_step = fields.frame_formula[0] != 0 ? fields.frame_formula[0] : 17;
  pjob.frame_offset = fields.frame_formula[1] != 0 ? fields.frame_formula[1] : 5;

  const auto publish_progress = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, const char* phase,
                                    std::optional<double> step_s) {
    StepProgress progress;
    progress.step = step;
    progress.total_steps = total;
    progress.step_time_s = step_s;
    progress.phase = phase;
    progress.status = phase;
    progress.pass_no = pass_no;
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };

  std::uint32_t current_step = 0;
  std::uint32_t current_total = pjob.steps;
  h3::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) { publish_progress(current_step, current_total, 1, name, std::nullopt); };
  callbacks.step = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double seconds) {
    current_step = step;
    current_total = total;
    publish_progress(step, total, pass_no, "denoise", rounded(seconds, 1e6));
  };
  callbacks.vram = [&](double dedicated_mb) {
    VramSample sample;
    sample.vram_dedicated_mb = rounded(dedicated_mb, 10.0);
    if (!description_.device) sample.vram_shared_mb = 0.0;  // a host backend has no GPU memory to spill from
    Event event;
    event.name = "vram";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(sample);
    publish(job->owner, std::move(event));
  };
  callbacks.cancelled = [&] { return cancelled_at().has_value(); };

  // The core's own text stage (IPC 1.4): the Qwen3-VL layers over the prompt's ids, on the job's context, with the card handed back before the transformer's
  // weights are read (h3::encode_text_from_ids releases the encoder on every way out). It reports itself as the phase "text_encode", and a cancel raised
  // while it runs stops it between layers. Every tag is text: a prompt with a picture would have needed the vision tower and is not sent here.
  CoreTextFacts core_text_facts;
  CorePictureFacts picture_facts;
  if (core_pictures) {
    // The core's own picture stage (IPC 1.6): the job's pictures arrive as raw pixel files at the job's size; the stage draws the noise tape from the job's seed,
    // encodes each picture with the video VAE's encoder, shows the pictures to the Qwen3-VL encoder through its vision tower with the prompt and hands back the
    // states, the tags and the tape. It names its own phases ("picture_encode", then "text_encode") and gives the card back between its models and on every way out.
    std::vector<std::int32_t> ids(spec.text_token_ids->inline_bytes->size() / 4);
    std::memcpy(ids.data(), spec.text_token_ids->inline_bytes->data(), ids.size() * 4);
    std::vector<h3::JobPicture> pictures;
    std::filesystem::path picture_dir;
    const std::uint64_t picture_bytes = std::uint64_t{spec.width} * spec.height * 3;
    struct Source {
      const std::optional<PayloadRef>* ref;
      h3::Anchor anchor;
      const char* field;
    };
    for (const Source& source : {Source{&spec.first_picture_rgb, h3::Anchor::First, "first_picture_rgb"}, Source{&spec.last_picture_rgb, h3::Anchor::Last, "last_picture_rgb"}}) {
      if (!source.ref->has_value()) continue;
      const std::filesystem::path file = path_from_utf8((*source.ref)->path);
      std::error_code ec;
      const std::uintmax_t size = std::filesystem::file_size(file, ec);
      if (ec || size != picture_bytes) {
        fail(strf("%s '%s' %s: a %ux%u picture is %llu bytes of 8-bit RGB", source.field, path_to_utf8(file).c_str(), ec ? ("cannot be read: " + ec.message()).c_str() : "has the wrong size",
                  spec.width, spec.height, static_cast<unsigned long long>(picture_bytes)));
        return;
      }
      h3::JobPicture picture;
      picture.anchor = source.anchor;
      picture.rgb.resize(static_cast<std::size_t>(picture_bytes));
      std::ifstream in(file, std::ios::binary);
      in.read(reinterpret_cast<char*>(picture.rgb.data()), static_cast<std::streamsize>(picture.rgb.size()));
      if (!in) {
        fail(strf("%s '%s' could not be read", source.field, path_to_utf8(file).c_str()));
        return;
      }
      if (picture_dir.empty()) picture_dir = std::filesystem::absolute(file, ec).parent_path();
      pictures.push_back(std::move(picture));
    }
    // Z-845 IPC 1.9: FastH3 reference pictures as raw RGB. The gateway names each file
    // `reference_<i>_<w>x<h>.rgb`, so the VAE's latent grid is w/16 x h/16 and the vision tower
    // takes it from the same pixels. They follow the clip pictures in prompt order.
    for (const PayloadRef& ref : spec.image_refs) {
      if (!is_raw_reference_picture(ref)) continue;
      const std::string name = raw_reference_name(ref);
      int index = 0, w = 0, h = 0;
      if (std::string problem = read_raw_reference_name(name, index, w, h); !problem.empty()) {  // validate() refuses this first; a job here has a defect
        fail(std::move(problem));
        return;
      }
      const std::filesystem::path file = path_from_utf8(ref.path);
      std::error_code ec;
      const std::uintmax_t size = std::filesystem::file_size(file, ec);
      const std::uintmax_t want = std::uintmax_t{static_cast<std::uintmax_t>(w)} * static_cast<std::uintmax_t>(h) * 3;
      if (ec || size != want) {
        fail(strf("reference picture '%s' %s: a %dx%d picture is %llu bytes of 8-bit RGB", name.c_str(),
                  ec ? ("cannot be read: " + ec.message()).c_str() : "has the wrong size", w, h, static_cast<unsigned long long>(want)));
        return;
      }
      h3::JobPicture picture;
      picture.reference = true;
      picture.anchor = h3::Anchor::Frame;
      picture.frame_index = static_cast<std::int32_t>(index);
      picture.width = static_cast<std::uint32_t>(w);
      picture.height = static_cast<std::uint32_t>(h);
      picture.rgb.resize(static_cast<std::size_t>(want));
      std::ifstream in(file, std::ios::binary);
      in.read(reinterpret_cast<char*>(picture.rgb.data()), static_cast<std::streamsize>(picture.rgb.size()));
      if (!in) { fail("reference picture '" + name + "' could not be read"); return; }
      if (picture_dir.empty()) picture_dir = std::filesystem::absolute(file, ec).parent_path();
      pictures.push_back(std::move(picture));
    }
    h3::PictureStageJob stage_job;
    stage_job.ids = ids;
    stage_job.pictures = pictures;
    stage_job.width = spec.width;
    stage_job.height = spec.height;
    stage_job.seed = static_cast<std::uint64_t>(seed);
    stage_job.latent_frames = h3::video_latent_frames(pjob.frames, pjob.frame_step, pjob.frame_offset);
    stage_job.audio_latents = h3::audio_latent_count(h3::video_frames_aligned(pjob.frames, pjob.frame_step, pjob.frame_offset), pjob.fps);
    h3::PictureStageCallbacks stage_callbacks;
    stage_callbacks.phase = callbacks.phase;
    stage_callbacks.cancelled = callbacks.cancelled;
    h3::PictureFiles stage_files;
    stage_files.text_encoder = text_encoder_file;
    stage_files.video_vae = video_vae_file;
    Result<h3::PictureStage> made = config_.h3_pictures ? config_.h3_pictures(*context, stage_files, stage_job, stage_callbacks)
                                                        : h3::run_picture_stage(*context, stage_files, stage_job, stage_callbacks);
    if (!made) {
      if (made.error().code == Errc::Cancelled) {
        finish_cancelled(cancelled_at().value_or(Clock::now()));
        return;
      }
      fail("the picture stage (the core's own) failed: " + made.error().message);
      return;
    }
    const h3::PictureStageFacts& f = made->facts;
    picture_facts.pictures = static_cast<std::uint32_t>(pictures.size());
    picture_facts.picture_tokens = f.picture_tokens;
    picture_facts.expanded_tokens = f.tokens;
    picture_facts.expanded_ids_sha256 = ltx25::text_token_ids_digest(made->expanded_ids);
    picture_facts.tape_seconds = f.tape_seconds;
    picture_facts.latent_seconds = f.latent_seconds;
    picture_facts.latent_cache_hits = f.latent_cache_hits;
    picture_facts.tower_seconds = f.tower_seconds;
    picture_facts.text_seconds = f.text_seconds;
    picture_facts.seconds = f.seconds;
    // the receipt's text figures: the prompt as the gateway sent it (its digest), the rows the encoder ran and where the language model's time went; the stage's
    // whole wall is the job's set-up time
    core_text_facts.tokens = f.tokens;
    core_text_facts.seconds = f.seconds;
    core_text_facts.made_seconds = f.text_seconds - f.text_layer_load_seconds - f.text_layer_run_seconds;
    core_text_facts.layer_load_seconds = f.text_layer_load_seconds;
    core_text_facts.layer_run_seconds = f.text_layer_run_seconds;
    core_text_facts.token_ids_sha256 = ltx25::text_token_ids_digest(ids);
    pjob.text = std::move(made->text);
    pjob.tape = std::move(made->tape);
    pjob.output_dir = picture_dir;
    if (config_.log) {
      config_.log(strf("job %s core_pictures pictures=%u tokens=%u ids_sha256=%s tape_s=%.3f latents_s=%.3f tower_s=%.3f text_s=%.3f total_s=%.3f", job->id.c_str(),
                       picture_facts.pictures, picture_facts.expanded_tokens, core_text_facts.token_ids_sha256.c_str(), picture_facts.tape_seconds,
                       picture_facts.latent_seconds, picture_facts.tower_seconds, picture_facts.text_seconds, picture_facts.seconds));
    }
  } else if (core_text) {
    callbacks.phase("text_encode");
    std::vector<std::int32_t> ids(spec.text_token_ids->inline_bytes->size() / 4);
    std::memcpy(ids.data(), spec.text_token_ids->inline_bytes->data(), ids.size() * 4);
    const std::function<bool()> asked = callbacks.cancelled;
    Result<h3::EncodedPrompt> encoded = config_.h3_text ? config_.h3_text(*context, text_encoder_file, ids, asked)
                                                          : h3::encode_text_from_ids(*context, text_encoder_file, ids, asked);
    if (!encoded) {
      if (encoded.error().code == Errc::Cancelled) {
        finish_cancelled(cancelled_at().value_or(Clock::now()));
        return;
      }
      fail("the text encoder (the core's own) failed: " + encoded.error().message);
      return;
    }
    core_text_facts.tokens = encoded->run.tokens;
    core_text_facts.seconds = encoded->seconds;
    core_text_facts.made_seconds = encoded->seconds - encoded->run.seconds;
    core_text_facts.layer_load_seconds = encoded->run.layer_load_seconds;
    core_text_facts.layer_run_seconds = encoded->run.layer_run_seconds;
    core_text_facts.token_ids_sha256 = ltx25::text_token_ids_digest(ids);
    h3::NativeText made;
    made.tokens = encoded->run.tokens;
    made.states = std::move(encoded->run.states);
    pjob.text = std::move(made);
    if (config_.log) {
      config_.log(strf("job %s core_text tokens=%u ids_sha256=%s layers_s=%.3f load_s=%.3f total_s=%.3f", job->id.c_str(), core_text_facts.tokens,
                       core_text_facts.token_ids_sha256.c_str(), core_text_facts.layer_run_seconds, core_text_facts.layer_load_seconds, core_text_facts.seconds));
    }
    if (core_tape) {
      // IPC 1.8 (Z-845): the tape the gateway did not stage - the same draw its draw_initial_noise makes (h3_torch_rng.hpp's generator is
      // the torch CPU RNG's port: zero conditioning draws, then the video, then the packed audio - parity to the golden's tolerance, not bit-exact).
      // The pipeline wants the output directory named when the tape is the core's (no staged file names a place for the latents).
      pjob.output_dir = config_.output_dir / "jobs" / job->id;
      callbacks.phase("noise_tape");
      const std::uint32_t latent_frames = h3::video_latent_frames(pjob.frames, pjob.frame_step, pjob.frame_offset);
      const std::uint32_t aligned_frames = h3::video_frames_aligned(pjob.frames, pjob.frame_step, pjob.frame_offset);
      const std::uint32_t audio_latents = h3::audio_latent_count(aligned_frames, pjob.fps);
      // the same grid arithmetic validate_h3_job uses (the manifest's own snap, else 16: one latent cell)
      const std::uint32_t snap = fields.size_snap != 0 ? fields.size_snap : 16;
      const std::uint32_t tape_grid_h = (pjob.height + snap - 1) / snap;
      const std::uint32_t tape_grid_w = (pjob.width + snap - 1) / snap;
      Result<h3::NoiseTape> drawn = h3::draw_noise_tape(static_cast<std::uint64_t>(seed), latent_frames, tape_grid_h, tape_grid_w, audio_latents, 0);
      if (!drawn) {
        fail("the noise tape (the core's own) failed: " + drawn.error().message);
        return;
      }
      h3::NativeTape tape;
      tape.latent_frames = latent_frames;
      tape.latent_height = tape_grid_h;
      tape.latent_width = tape_grid_w;
      tape.audio_latents = audio_latents;
      tape.video_noise = std::move(drawn->video);
      tape.audio_noise = std::move(drawn->audio);
      pjob.tape = std::move(tape);
      if (config_.log) {
        config_.log(strf("job %s core_tape frames=%u grid=%ux%u audio=%u", job->id.c_str(), latent_frames, tape_grid_h, tape_grid_w, audio_latents));
      }
    }
  }

  Result<h3::PipelineResult> done = runner->run(pjob, callbacks);
  if (!done) {
    if (done.error().code == Errc::Cancelled) {
      const std::optional<Clock::time_point> flagged = cancelled_at();
      finish_cancelled(flagged.value_or(Clock::now()));
      return;
    }
    fail("the native pipeline failed: " + done.error().message);
    return;
  }

  // IPC 1.5: the clip's decode, on the job's own context. The transformer's weights, its resident bank and its buffers are given back first (the runner dies
  // here: the decoders want the card to themselves), then the video VAE and the audio VAE run over the two latents the denoise just wrote, and the frames and the
  // waveform are two files beside them. A cancel raised while it runs stops it between windows and layers and leaves no file.
  std::optional<h3::DecodedClip> decoded_clip;
  if (spec.decode_outputs) {
    callbacks.phase("decode");
    { Result<h3::H3PipelineRunner> released = std::move(runner); }
    h3::ClipDecodeJob decode_job;
    decode_job.video_latent = done->video.path;
    decode_job.audio_latent = done->audio.path;
    decode_job.video_vae = video_vae_file;
    decode_job.audio_vae = audio_vae_file;
    decode_job.out_dir = done->video.path.parent_path();
    decode_job.frames = pjob.frames;
    decode_job.fps = pjob.fps;
    const std::function<bool()> asked = callbacks.cancelled;
    Result<h3::DecodedClip> clip = config_.h3_decode ? config_.h3_decode(*context, decode_job, asked) : h3::decode_clip(*context, decode_job, &asked);
    if (!clip) {
      if (clip.error().code == Errc::Cancelled) {
        finish_cancelled(cancelled_at().value_or(Clock::now()));
        return;
      }
      fail("the clip decode (the core's own) failed: " + clip.error().message);
      return;
    }
    decoded_clip = std::move(clip).value();
    done->timings.total_ms += decoded_clip->total_ms;
    if (config_.log) {
      config_.log(strf("job %s core_decode frames=%u %ux%u audio_samples=%u video_s=%.3f audio_s=%.3f", job->id.c_str(), decoded_clip->frames, decoded_clip->width,
                       decoded_clip->height, decoded_clip->audio_samples, decoded_clip->video_ms / 1000.0, decoded_clip->audio_ms / 1000.0));
    }
  }

  const double wall_s = wall();
  // The core's own text stage is part of the job's set-up and of its pipeline clock's span though the runner's clock began after it.
  if (core_text) {
    done->timings.text_encode_ms += core_text_facts.seconds * 1000.0;
    done->timings.total_ms += core_text_facts.seconds * 1000.0;
  }
  const h3::PipelineTimings& t = done->timings;
  const bool veda = done->attention == h3::AttentionChoice::Veda;
  const bool vsa = done->attention == h3::AttentionChoice::Vsa;
  json::Writer w(false);
  w.begin_object();
  w.key("wall_s").raw(json_number(wall_s));
  w.key("result").begin_object();
  w.key("family").value(job->model.family);
  w.key("model_id").value(spec.model_id);
  w.key("seed").value(seed);
  w.key("steps").value(done->steps);
  w.key("steps_requested").value(pjob.steps);
  w.key("frames").value(pjob.frames);
  w.key("width").value(spec.width);
  w.key("height").value(spec.height);
  w.key("execution_mode").value("hybrid");
  w.key("engine").value("zethus-core");
  w.key("workload").value(fields.scheduler);
  // The top of the schedule's grid the run scaled by (FastH3 Omni: 0.999, 1 for FL2VA) and the PDD plans its steps were run with, per stream.
  w.key("grid_max_t").raw(json_number(done->grid_max_t));
  if (done->pdd_plans != 0) w.key("pdd_plans").value(done->pdd_plans);
  w.key("qualification").value(qualification_for(job->model.family));
  // The core's product is the two latents (and, when the job asked, the clip's frames and waveform decoded from them, IPC 1.5); the gateway's post-stage
  // muxes them into the media that job_completed finally reports, so this half of the route produced none.
  w.key("produced_media").value(false);
  w.key("backend").begin_object();
  w.key("name").value(config_.backend);
  w.key("vendor").value(description_.vendor);
  w.key("version").value(description_.version);
  w.key("device").value(description_.device);
  w.end_object();
  w.key("kernel_ids").begin_array().value(config_.backend + ".gemm").value(config_.backend + ".ops").value(config_.backend + "." + done->kernel).end_array();
  w.key("component_routes").begin_object();
  w.key("transformer").value("native");
  w.key("veda_predictor").value(veda ? "native" : "not_used");
  if (core_text) w.key("text_encoder").value("native");  // IPC 1.4: the core encoded the prompt itself; a staged job has no such entry
  if (core_pictures) w.key("picture_encode").value("native");  // IPC 1.6: the core drew the tape and encoded the pictures itself
  if (decoded_clip) {  // IPC 1.5: the core decoded the clip itself; a job that left that to the gateway has no such entries
    w.key("video_vae").value("native");
    w.key("audio_vae").value("native");
  }
  w.end_object();
  w.key("activation").value(pjob.activation == DType::F32 ? "f32" : "bf16");
  w.key("engine_call_casts").value(pjob.engine_call_casts && pjob.activation == DType::BF16);
  w.key("attention").begin_object();
  w.key("requested").value(h3::attention_choice_name(*attention));
  w.key("ran").value(h3::attention_choice_name(done->attention));
  w.key("kernel").value(done->kernel);
  // The Sol-Attn tau schedule belongs to the Veda module; VSA has none.
  if (!vsa) {
    w.key("tau_start").raw(json_number(done->tau_start));
    w.key("tau_end").raw(json_number(h3::kAttentionTauEnd));
  }
  // An `auto` request that ran flash says why (the sparse module's budget for this clip, or that the build has none); one that ran the
  // family's own sparse mode says that.
  if (*attention == h3::AttentionChoice::Auto && !done->attention_note.empty()) w.key("auto_reason").value(done->attention_note);
  if (*attention == h3::AttentionChoice::Auto && auto_resolved != h3::AttentionChoice::Auto) {
    w.key("auto_reason").value(std::string("this family declares only the sparse attention mode '") + h3::attention_choice_name(auto_resolved) +
                               "' (its manifest's attention_modes), so `auto` is that mode");
  }
  if (done->attention_budget_tiles > 0.0) w.key("auto_budget_tiles").raw(json_number(rounded(done->attention_budget_tiles, 100.0)));
  // What the sparse module made of the job (for Veda: the tile plan, the share of tile pairs it kept, where it scored them).
  if (!done->attention_report.empty()) w.key("sparse").raw(done->attention_report);
  w.end_object();
  w.key("timing").begin_object();
  w.key("prestage_ms").raw(json_number(rounded(t.prestage_ms(), 1000.0)));
  w.key("denoise_ms").raw(json_number(rounded(t.denoise_ms, 1000.0)));
  w.key("total_ms").raw(json_number(rounded(t.total_ms, 1000.0)));
  w.key("cold_load_ms").raw(json_number(rounded(t.cold_load_ms, 1000.0)));
  w.key("setup_ms").raw(json_number(rounded(t.text_encode_ms, 1000.0)));
  w.key("latent_export_ms").raw(json_number(rounded(t.export_ms, 1000.0)));
  w.key("step_times_s").begin_array();
  for (const double seconds : done->step_seconds) w.raw(json_number(rounded(seconds, 1e6)));
  w.end_array();
  if (decoded_clip) {
    w.key("decode_ms").raw(json_number(rounded(decoded_clip->total_ms, 1000.0)));
    w.key("video_decode_ms").raw(json_number(rounded(decoded_clip->video_ms, 1000.0)));
    w.key("audio_decode_ms").raw(json_number(rounded(decoded_clip->audio_ms, 1000.0)));
  }
  w.key("embed_s").raw(json_number(rounded(t.embed_s, 1e6)));
  w.key("decode_s").raw(json_number(rounded(t.decode_s, 1e6)));
  w.key("compute_s").raw(json_number(rounded(t.compute_s, 1e6)));
  w.key("head_s").raw(json_number(rounded(t.head_s, 1e6)));
  // Where the streamed layers' weights were decoded: "device" (DEQUANT_INT8, the int8 rows uploaded as the checkpoint stores them), "host",
  // or "mixed" (a layer or the backend fell back), with the layer counts summed over the steps.
  w.key("weight_decode").value(t.device_decoded_layers != 0 && t.host_decoded_layers == 0   ? "device"
                               : t.device_decoded_layers == 0                              ? "host"
                                                                                           : "mixed");
  w.key("device_decoded_layers").raw(json_number(static_cast<double>(t.device_decoded_layers)));
  w.key("host_decoded_layers").raw(json_number(static_cast<double>(t.host_decoded_layers)));
  w.end_object();
  w.key("phases").begin_array();
  for (const char* name : {"cold_load", "text_encode", "denoise", "export", "end_to_end"}) w.value(name);
  if (decoded_clip) w.value("decode");
  w.end_array();
  w.key("phase_ms").begin_object();
  w.key("cold_load").raw(json_number(rounded(t.cold_load_ms, 1000.0)));
  w.key("text_encode").raw(json_number(rounded(t.text_encode_ms, 1000.0)));
  w.key("denoise").raw(json_number(rounded(t.denoise_ms, 1000.0)));
  w.key("export").raw(json_number(rounded(t.export_ms, 1000.0)));
  if (decoded_clip) w.key("decode").raw(json_number(rounded(decoded_clip->total_ms, 1000.0)));
  w.key("end_to_end").raw(json_number(rounded(t.total_ms, 1000.0)));
  w.end_object();
  w.key("vram_dedicated_peak_mb").raw(json_number(rounded(done->vram_dedicated_peak_mb, 10.0)));
  if (!description_.device) w.key("vram_shared_mb").raw("0.0");
  // What this job's copies cost by the plugin's own count (zethus/abi/copy_stats.h). This family's context is made for the job and dies
  // with it, so its counters are the job's whole; a backend that does not count writes no copy key. The op profile, when it is on,
  // drained every copy as the job went, and overlap is not scored from the record.
  if (const Result<host::CopyStats> copies = context.value().copy_stats()) {
    w.key("copy").begin_object();
    ipc::write_copy_stats(w, copies.value());
    w.end_object();
  }
  ipc::write_op_profile(w);
  // Where the two latents are (the gateway's post-stage reads `path`) and what they are; the same two refs ride on the event's typed
  // fields (JobOutcome 7 and 8) for a client that reads those.
  w.key("output_video_latent");
  write_latent_ref(w, done->video);
  w.key("output_audio_latent");
  write_latent_ref(w, done->audio);
  if (decoded_clip) {
    // IPC 1.5: the clip the core decoded. The gateway's post-stage reads the two files and muxes them (nothing of the decode is left to do there).
    w.key("output_video_frames").begin_object();
    w.key("path").value(path_to_utf8(decoded_clip->frames_file));
    w.key("format").value("rgb24");
    w.key("frames").value(decoded_clip->frames);
    w.key("width").value(decoded_clip->width);
    w.key("height").value(decoded_clip->height);
    w.key("bytes").value(decoded_clip->frames_bytes);
    w.end_object();
    w.key("output_audio_wave").begin_object();
    w.key("path").value(path_to_utf8(decoded_clip->audio_file));
    w.key("format").value("f32le");
    w.key("channels").value(2);
    w.key("samples").value(decoded_clip->audio_samples);
    w.key("sample_rate").value(decoded_clip->audio_sample_rate);
    w.key("bytes").value(static_cast<std::uint64_t>(decoded_clip->audio_samples) * 2u * sizeof(float));
    w.end_object();
    w.key("core_decode").begin_object();
    w.key("video_decode_ms").raw(json_number(rounded(decoded_clip->video_ms, 1000.0)));
    w.key("audio_decode_ms").raw(json_number(rounded(decoded_clip->audio_ms, 1000.0)));
    w.key("video_read_ms").raw(json_number(rounded(decoded_clip->video_report.read_ms, 1000.0)));
    w.key("video_create_ms").raw(json_number(rounded(decoded_clip->video_report.create_ms, 1000.0)));
    w.key("video_blocks_ms").raw(json_number(rounded(decoded_clip->video_report.decode_ms, 1000.0)));
    w.key("latent_frames").value(decoded_clip->video_report.latent_frames);
    w.key("video_linear").value(decoded_clip->video_linear);
    w.key("video_attention").value(decoded_clip->video_attention);
    w.end_object();
  }
  w.key("latents").begin_object();
  w.key("video");
  write_latent_ref(w, done->video);
  w.key("audio");
  write_latent_ref(w, done->audio);
  w.end_object();
  if (core_text) {
    // what the core's own encoder did (no file was staged): the prompt's tokens, and where its time went
    w.key("staged_text").begin_object();
    w.key("source").value("core_qwen3vl");
    w.key("encoder_tokens").value(core_text_facts.tokens);
    w.key("token_ids_sha256").value(core_text_facts.token_ids_sha256);
    w.key("encoder_ms").raw(json_number(rounded(core_text_facts.seconds * 1000.0, 1000.0)));
    w.key("encoder_made_ms").raw(json_number(rounded(core_text_facts.made_seconds * 1000.0, 1000.0)));
    w.key("encoder_load_ms").raw(json_number(rounded(core_text_facts.layer_load_seconds * 1000.0, 1000.0)));
    w.key("encoder_run_ms").raw(json_number(rounded(core_text_facts.layer_run_seconds * 1000.0, 1000.0)));
    w.end_object();
  }
  if (core_pictures) {
    // what the core's picture stage did (no file was staged): the pictures and the rows each took in the prompt, the prompt as the encoder read it, where the time went
    w.key("core_pictures").begin_object();
    w.key("pictures").value(picture_facts.pictures);
    w.key("picture_tokens").begin_array();
    for (const std::uint32_t rows : picture_facts.picture_tokens) w.value(rows);
    w.end_array();
    w.key("expanded_tokens").value(picture_facts.expanded_tokens);
    w.key("expanded_ids_sha256").value(picture_facts.expanded_ids_sha256);
    w.key("tape_ms").raw(json_number(rounded(picture_facts.tape_seconds * 1000.0, 1000.0)));
    w.key("latent_ms").raw(json_number(rounded(picture_facts.latent_seconds * 1000.0, 1000.0)));
    w.key("latent_cache_hits").value(picture_facts.latent_cache_hits);
    w.key("tower_ms").raw(json_number(rounded(picture_facts.tower_seconds * 1000.0, 1000.0)));
    w.key("text_ms").raw(json_number(rounded(picture_facts.text_seconds * 1000.0, 1000.0)));
    w.key("total_ms").raw(json_number(rounded(picture_facts.seconds * 1000.0, 1000.0)));
    w.end_object();
  }
  w.key("staged").begin_object();
  w.key("text_tokens").value(done->text_tokens);
  w.key("packed_tokens").value(done->packed_tokens);
  w.key("keyframes").value(done->keyframes);
  w.key("latent_frames").value(done->latent_frames);
  w.key("latent_height").value(done->latent_height);
  w.key("latent_width").value(done->latent_width);
  w.key("audio_latents").value(done->audio_latents);
  w.end_object();
  w.key("features").begin_object();
  w.key("prompt_enhancer_applied").value(false);
  w.key("rgba_applied").value(false);
  w.key("inpaint_applied").value(false);
  w.key("notes").begin_array();
  w.value(core_pictures ? "the core drew the noise tape from the job's seed, encoded the first and last pictures into latents and showed them to its own text encoder with the "
                          "prompt (the vision tower and the language model); nothing of the job's inputs was staged; the core ran the token refiner, the transformer and the "
                          "Euler sampler"
          : core_text ? "the core encoded the prompt itself from its token ids; the noise tape was staged by the gateway and the two VAEs are its post-stage; "
                        "the core ran the text encoder, the token refiner, the transformer and the Euler sampler"
                      : "the text encoder, the noise tape and the keyframe latents were staged by the gateway and the two VAEs are its post-stage; "
                        "the core ran the token refiner, the transformer and the Euler sampler");
  w.value(core_pictures ? "the noise is the engine's own tape, drawn by the core with the job's seed (the pictures' noises first, then the video's, then the audio's)"
                        : "the core draws no random numbers in this route: the noise is the gateway's tape, drawn with the job's seed");
  if (veda) {
    w.value("attention: the learned sparse module (veda): each query tile attended to the key tiles its predictor scored highest, the budget the "
            "predictor bundle carries; the Sol-Attn tau schedule is not Veda's and was not applied");
  } else if (vsa) {
    w.value("attention: the trained video sparse attention (vsa): each video query tile attended to the prefix tiles (text, audio, keyframe "
            "references) and to its own best tiles of every video region by the pooled-feature scores, plus the gated coarse branch over all tiles; "
            "the family has no Veda predictor, so that route is not_used");
  } else {
    w.value(std::string("attention: ") + (done->attention == h3::AttentionChoice::Flash ? "dense flash" : "the dense reference (sdpa)") +
            "; the learned sparse module did not run, so the veda predictor route is not_used");
    if (*attention == h3::AttentionChoice::Auto && !done->attention_note.empty()) w.value("attention auto: " + done->attention_note);
  }
  w.end_array();
  w.end_object();
  w.end_object();
  w.end_object();

  Event completed = make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall_s);
  if (JobOutcome* outcome = std::get_if<JobOutcome>(&completed.body)) {
    outcome->output_video_latent = PayloadRef{std::nullopt, std::nullopt, done->video.path.string()};
    outcome->output_audio_latent = PayloadRef{std::nullopt, std::nullopt, done->audio.path.string()};
  }
  finish(std::move(completed));
}

void JobEngine::run_ph3_image(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                              const std::function<void(const std::string&)>& fail,
                              const std::function<std::optional<Clock::time_point>()>& cancelled_at,
                              const std::function<void(Clock::time_point)>& finish_cancelled, std::int64_t seed,
                              const SettingsRequest& applied) {
  const GenerateSpec& spec = job->spec;
  const auto begun = Clock::now();
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };

  const models::Manifest* manifest = nullptr;
  for (const models::Manifest& m : config_.manifests) {
    if (models::canonical_family(m.family) == job->model.family) manifest = &m;
  }
  if (manifest == nullptr || !manifest->family_fields) {
    fail("the ph3_image manifest is gone or declares no family fields");
    return;
  }
  const models::ManifestFamilyFields& fields = *manifest->family_fields;
  const auto component_file = [&](std::string_view id) -> std::optional<std::filesystem::path> {
    const models::ManifestComponent* component = manifest->find(id);
    return component != nullptr ? models::locate_checkpoint(config_.checkpoint_root, component->path) : std::nullopt;
  };
  const auto transformer = component_file("transformer");
  const auto text_encoder = component_file("text_encoder");
  const auto video_vae = component_file("video_vae");
  const auto tokenizer = models::locate_checkpoint(config_.checkpoint_root, "Qwen3-VL-4B-Instruct/tokenizer.json");
  const auto text_config = models::locate_checkpoint(config_.checkpoint_root, "Qwen3-VL-4B-Instruct/config.json");
  if (!transformer || !text_encoder || !video_vae || !tokenizer || !text_config) {
    fail("a ph3_image checkpoint is missing under '" + config_.checkpoint_root.string() +
         "' (transformer, text_encoder, video_vae, or the Qwen3-VL-4B tokenizer/config)");
    return;
  }

  core::ph3::Ph3ImageFiles files;
  files.transformer = *transformer;
  files.text_encoder = *text_encoder;
  files.tokenizer = *tokenizer;
  files.config = *text_config;
  files.video_vae = *video_vae;

  const Result<h3::AttentionChoice> asked = h3::parse_attention_choice(spec.attention_mode);
  if (!asked) {
    fail(asked.error().message);
    return;
  }
  DType activation = DType::BF16;
  if (const char* requested = std::getenv("ZETHUS_H3_ACTIVATION"); requested != nullptr && *requested != '\0') {
    const std::string_view named(requested);
    if (named == "f32" || named == "F32") {
      activation = DType::F32;
    } else if (named != "bf16" && named != "BF16") {
      fail("ZETHUS_H3_ACTIVATION is '" + std::string(named) + "'; it is bf16 (the default) or f32");
      return;
    }
  }
  h3::AttentionChoice attention = *asked;
  if (attention == h3::AttentionChoice::Auto) attention = activation == DType::F32 ? h3::AttentionChoice::Dense : h3::AttentionChoice::Flash;
  if (attention == h3::AttentionChoice::Flash && activation != DType::BF16) {
    fail("attention 'flash' runs on bfloat16 activations; ask for 'sdpa'");
    return;
  }

  core::ph3::Ph3ImageJob job_spec;
  job_spec.prompt = spec.prompt;
  job_spec.width = spec.width;
  job_spec.height = spec.height;
  job_spec.size_snap = fields.size_snap != 0 ? fields.size_snap : 32;
  job_spec.sigmas.assign(fields.stage_1_sigmas.begin(), fields.stage_1_sigmas.end());
  job_spec.seed = seed;
  job_spec.attention = attention;
  job_spec.activation = activation;
  job_spec.engine_call_casts = true;
  if (const char* casts = std::getenv("ZETHUS_H3_ENGINE_CASTS"); casts != nullptr && *casts != '\0') {
    const std::string_view named(casts);
    if (named == "0") {
      job_spec.engine_call_casts = false;
    } else if (named != "1") {
      fail("ZETHUS_H3_ENGINE_CASTS is '" + std::string(named) + "'; it is 1 (the default) or 0");
      return;
    }
  }
  job_spec.resident_budget_mb = applied.resident_budget_mb;
  job_spec.output_file = config_.output_dir / "images" / (job->id + ".png");
  job_spec.denoise = static_cast<float>(spec.denoising_strength > 0.0 && spec.denoising_strength <= 1.0 ? spec.denoising_strength : 1.0);
  std::uint32_t start_run_steps = 0;  // img2img runs the ladder's tail; 0 = text-to-image (the full ladder)
  if (spec.image_start) {
    // img2img: the start image rides the spec as inline bytes or a path, is decoded and resized to the job's own
    // sides here, and goes to the pipeline as [3, height, width] float planes in [0, 1] for the in-core VAE encoder.
    const auto decode_start = [&]() -> Result<media::RgbaImage> {
      std::vector<std::uint8_t> bytes_buf;
      std::span<const std::uint8_t> raw;
      if (spec.image_start->inline_bytes.has_value() && !spec.image_start->inline_bytes->empty()) {
        raw = *spec.image_start->inline_bytes;
      } else if (!spec.image_start->path.empty()) {
        // the Studio names a picture it serves itself ("/outputs/images/<job>.png"): resolve that against the
        // core's own outputs directory; anything else is a plain filesystem path
        std::filesystem::path image_path(spec.image_start->path);
        const std::string& named = spec.image_start->path;
        if (named.rfind("/outputs/", 0) == 0) {
          image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("/outputs/").size()));
        } else if (named.rfind("outputs/", 0) == 0) {
          image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("outputs/").size()));
        }
        auto read = read_file_bytes(image_path);
        if (!read) return std::move(read).take_error();
        bytes_buf = std::move(read).value();
        raw = bytes_buf;
      } else {
        return make_error(Errc::InvalidArgument, "the start image carries neither bytes nor a path");
      }
      auto decoded = media::decode_image_bytes(raw, /*keep_alpha=*/false);
      if (!decoded) return make_error(Errc::InvalidArgument, "the start image could not be decoded: " + decoded.error().message);
      if (decoded->image.width != static_cast<int>(spec.width) || decoded->image.height != static_cast<int>(spec.height)) {
        auto resized = media::resize_rgba_pil_bicubic(decoded->image, static_cast<int>(spec.width), static_cast<int>(spec.height));
        if (!resized) return std::move(resized).take_error();
        return std::move(resized).value();
      }
      return std::move(decoded->image);
    }();
    if (!decode_start) {
      fail("the start image could not be used: " + decode_start.error().message);
      return;
    }
    job_spec.start_rgb.resize(static_cast<std::size_t>(3) * spec.width * spec.height);
    const std::size_t plane = static_cast<std::size_t>(spec.width) * spec.height;
    for (std::uint32_t y = 0; y < spec.height; ++y) {
      for (std::uint32_t x = 0; x < spec.width; ++x) {
        const std::size_t src = (static_cast<std::size_t>(y) * spec.width + x) * 4;
        for (int c = 0; c < 3; ++c) {
          job_spec.start_rgb[static_cast<std::size_t>(c) * plane + static_cast<std::size_t>(y) * spec.width + x] =
              static_cast<float>(decode_start->pixels[src + static_cast<std::size_t>(c)]) / 255.0F;
        }
      }
    }
    start_run_steps = static_cast<std::uint32_t>(std::lround(job_spec.denoise * static_cast<double>(job_spec.sigmas.size() - 1)));
    if (start_run_steps < 1) start_run_steps = 1;
  }

  Result<host::Context> context = plugin_->create_context(0);
  if (!context) {
    fail("the backend could not create a context: " + context.error().message);
    return;
  }

  const auto publish_progress = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, const char* phase_name,
                                    std::optional<double> step_s) {
    StepProgress progress;
    progress.step = step;
    progress.total_steps = total;
    progress.step_time_s = step_s;
    progress.phase = phase_name;
    progress.status = phase_name;
    progress.pass_no = pass_no;
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };
  std::uint32_t current_step = 0;
  std::uint32_t current_total = start_run_steps != 0
                                    ? start_run_steps
                                    : (job_spec.sigmas.size() > 1 ? static_cast<std::uint32_t>(job_spec.sigmas.size()) - 1u : 0u);
  std::string last_phase = "start";
  core::ph3::Ph3Callbacks callbacks;
  callbacks.phase = [&](const char* name) {
    last_phase = name;
    publish_progress(current_step, current_total, 1, name, std::nullopt);
  };
  callbacks.step = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double seconds) {
    current_step = step;
    current_total = total;
    publish_progress(step, total, pass_no, "denoise", rounded(seconds, 1e6));
  };
  callbacks.vram = [&](double dedicated_mb) {
    VramSample sample;
    sample.vram_dedicated_mb = rounded(dedicated_mb, 10.0);
    if (!description_.device) sample.vram_shared_mb = 0.0;
    Event event;
    event.name = "vram";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(sample);
    publish(job->owner, std::move(event));
  };
  callbacks.cancelled = [&cancelled_at] { return cancelled_at().has_value(); };

  std::optional<Result<core::ph3::Ph3ImageResult>> done;
  try {
    done = core::ph3::generate_image(*context, files, job_spec, callbacks);
  } catch (const std::exception& e) {
    fail("ph3 pipeline threw in phase '" + last_phase + "': " + e.what());
    return;
  }
  if (!*done) {
    if ((*done).error().code == Errc::Cancelled) {
      finish_cancelled(cancelled_at().value_or(Clock::now()));
      return;
    }
    fail("the native ph3_image pipeline failed: " + (*done).error().message);
    return;
  }
  const core::ph3::Ph3ImageResult& result = **done;

  json::Writer w(false);
  w.begin_object();
  w.key("wall_s").raw(json_number(wall()));
  w.key("result").begin_object();
  w.key("family").value(job->model.family);
  w.key("model_id").value(spec.model_id);
  w.key("seed").value(seed);
  w.key("steps").value(result.steps);
  w.key("frames").value(1);
  w.key("width").value(spec.width);
  w.key("height").value(spec.height);
  w.key("width_out").value(result.width_out);
  w.key("height_out").value(result.height_out);
  w.key("execution_mode").value("native");
  w.key("engine").value("zethus-core");
  w.key("workload").value(fields.scheduler);
  w.key("qualification").value(qualification_for(job->model.family));
  w.key("produced_media").value(true);
  w.key("output_file").value(result.output_file.string());
  w.key("video_url").null();
  w.key("image_url").null();
  w.key("file_size_bytes").value(result.file_size_bytes);
  w.key("codec").value("png");
  w.key("duration_s").raw(json_number(wall()));
  w.key("backend").begin_object();
  w.key("name").value(config_.backend);
  w.key("vendor").value(description_.vendor);
  w.key("version").value(description_.version);
  w.key("device").value(description_.device);
  w.end_object();
  w.key("kernel_ids").begin_array().value(config_.backend + ".gemm").value(config_.backend + ".ops").value(config_.backend + "." + result.kernel)
      .end_array();
  w.key("component_routes").begin_object();
  w.key("text_encoder").value("native");
  w.key("transformer").value("native");
  w.key("video_vae").value("native");
  w.key("audio_vae").value("not_used");
  w.key("noise").value("native");
  w.key("media_export").value("native");
  w.end_object();
  w.key("activation").value(activation == DType::F32 ? "f32" : "bf16");
  w.key("engine_call_casts").value(job_spec.engine_call_casts && activation == DType::BF16);
  w.key("attention").begin_object();
  w.key("requested").value(h3::attention_choice_name(*asked));
  w.key("ran").value(h3::attention_choice_name(result.attention));
  w.key("kernel").value(result.kernel);
  if (!result.attention_note.empty()) w.key("auto_reason").value(result.attention_note);
  w.end_object();
  w.key("timing").begin_object();
  w.key("text_encode_ms").raw(json_number(rounded(result.text_encode_ms, 1000.0)));
  w.key("denoise_ms").raw(json_number(rounded(result.denoise_ms, 1000.0)));
  w.key("vae_decode_ms").raw(json_number(rounded(result.vae_decode_ms, 1000.0)));
  w.key("export_ms").raw(json_number(rounded(result.export_ms, 1000.0)));
  w.key("total_ms").raw(json_number(rounded(result.total_ms, 1000.0)));
  w.end_object();
  w.key("phases").begin_array();
  for (const char* name : {"ph3_text_encode", "cold_load", "text_encode", "denoise", "ph3_vae_decode", "image_export", "end_to_end"}) {
    w.value(name);
  }
  w.end_array();
  w.key("vram_dedicated_peak_mb").raw(json_number(rounded(result.vram_dedicated_peak_mb, 10.0)));
  if (!description_.device) w.key("vram_shared_mb").raw("0.0");
  w.key("staged").begin_object();
  w.key("text_tokens").value(result.text_tokens);
  w.key("packed_tokens").value(result.packed_tokens);
  w.key("latent_frames").value(1);
  w.key("latent_height").value(result.latent_height);
  w.key("latent_width").value(result.latent_width);
  w.end_object();
  w.key("features").begin_object();
  w.key("prompt_enhancer_applied").value(false);
  w.key("rgba_applied").value(false);
  w.key("inpaint_applied").value(false);
  w.key("notes").begin_array();
  w.value("100% in-core: the Qwen3-VL-4B PH3 text encoder, the seeded noise draw, the H3 transformer, the PH3 VAE and the PNG writer all "
          "ran in zethus-core; no gateway pre-stage or post-stage took part");
  w.value("the eight model calls used the checkpoint's pinned manual sigma ladder, not the H3 shift-based schedule");
  if (!spec.negative_prompt.empty())
    w.value("the negative prompt was not applied: this is a CFG-free route (guide 1.0, one model call per step), so the negative has no effect");
  w.end_array();
  w.end_object();
  w.end_object();
  w.end_object();
  finish(make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall()));
}

// ------------------------------------------------------------------------------------ wan22 (Z-832)

void JobEngine::run_wan22(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                          const std::function<void(const std::string&)>& fail,
                          const std::function<std::optional<Clock::time_point>()>& cancelled_at,
                          const std::function<void(Clock::time_point)>& finish_cancelled, std::int64_t seed,
                          const SettingsRequest& applied) {
  if (applied.memory_profile != 0 && applied.memory_profile != 4) {
    fail("the wan22 route runs Profile 4 only");
    return;
  }
  // A resident block-bank budget is not refused: it was, and that failed every WAN job that came through the Studio,
  // because the gateway sends its flat budget before every native job. This route has no bank - its transformer
  // streams its blocks - so the budget is received, not applied, and the log and the receipt say so.

  const GenerateSpec& spec = job->spec;
  const auto begun = Clock::now();
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };
  const auto note = [this](const std::string& line) { if (config_.log) config_.log(line); };
  if (applied.resident_budget_mb != 0) {
    note(strf("job %s: a resident budget of %u MB was sent and not applied; the wan22 route streams its blocks",
              job->id.c_str(), applied.resident_budget_mb));
  }

  const models::Manifest* manifest = nullptr;
  for (const models::Manifest& m : config_.manifests)
    if (models::canonical_family(m.family) == job->model.family) manifest = &m;
  if (!manifest || !manifest->family_fields) {
    fail("the manifest of family 'wan22' is gone or declares no family fields");
    return;
  }
  const models::ManifestFamilyFields& fields = *manifest->family_fields;

  const auto component_file = [&](std::string_view id) -> std::optional<std::filesystem::path> {
    const models::ManifestComponent* c = manifest->find(id);
    return c ? models::locate_checkpoint(config_.checkpoint_root, c->path) : std::nullopt;
  };
  wan22::PipelineFiles files;
  const auto high = component_file("high");
  const auto low = component_file("low");
  const auto text_enc = component_file("text_encoder");
  if (!high || !low || !text_enc) {
    fail("the wan22 checkpoint files (high, low, text_encoder) were not all found under '" +
         config_.checkpoint_root.string() + "'");
    return;
  }
  files.high_expert = *high;
  files.low_expert = *low;
  files.text_encoder = *text_enc;
  // The VAE is not a manifest component (the engine loads it separately); locate by its known name.
  const auto vae = models::locate_checkpoint(config_.checkpoint_root, "Wan2.1_VAE.safetensors");
  if (!vae) {
    fail("the Wan2.1 VAE checkpoint was not found under '" + config_.checkpoint_root.string() + "'");
    return;
  }
  files.vae = *vae;

  std::unique_ptr<StackAdapterProvider> adapters;
  if (!spec.loras.empty()) {
    Result<std::unique_ptr<StackAdapterProvider>> opened =
        open_job_adapters(job->model.family, config_.checkpoint_root, spec.loras,
                          models::find_adapter_declaration(config_.adapters, job->model.family));
    if (!opened) {
      fail("the adapters could not be opened: " + opened.error().message);
      return;
    }
    adapters = std::move(opened).value();
  }

  const auto decode_picture = [&](const PayloadRef& image_ref, std::uint32_t target_w, std::uint32_t target_h,
                                  const std::string& guide_mode, const char* label) -> Result<models::wan22::VaeTensor> {
    const bool has_inline = image_ref.inline_bytes.has_value() && !image_ref.inline_bytes->empty();
    const bool looks_safetensors = !image_ref.path.empty() &&
                                   image_ref.path.size() >= 12 &&
                                   image_ref.path.compare(image_ref.path.size() - 12, 12, ".safetensors") == 0;

    if (!has_inline && looks_safetensors) {
      auto image_file = SafetensorsFile::open(image_ref.path);
      if (!image_file) {
        return make_error(Errc::InvalidArgument, std::string(label) + " could not be opened: " + image_file.error().message);
      }
      const TensorInfo* pixels = image_file->index().find("pixel_values");
      if (!pixels || pixels->dtype != DType::F32 || pixels->rank != 4 || pixels->dims[0] != 1 || pixels->dims[1] != 3 ||
          pixels->dims[2] != target_h || pixels->dims[3] != target_w) {
        return make_error(Errc::InvalidArgument, std::string(label) + " must hold a 'pixel_values' F32 tensor [1,3,H,W] matching the requested size");
      }
      auto image_bytes = image_file->tensor_bytes(*pixels);
      if (!image_bytes) {
        return make_error(Errc::InvalidArgument, std::string(label) + " payload could not be read: " + image_bytes.error().message);
      }
      models::wan22::VaeTensor out;
      out.shape = {3, 1, target_h, target_w};
      out.values.resize(3 * target_h * target_w);
      std::memcpy(out.values.data(), image_bytes->data(), 3 * target_h * target_w * sizeof(float));
      return out;
    }

    std::vector<std::uint8_t> bytes_buf;
    std::span<const std::uint8_t> raw_bytes;
    if (has_inline) {
      raw_bytes = *image_ref.inline_bytes;
    } else {
      auto read_res = read_file_bytes(image_ref.path);
      if (!read_res) {
        return make_error(Errc::InvalidArgument, std::string(label) + " could not be opened: " + read_res.error().message);
      }
      bytes_buf = std::move(*read_res);
      raw_bytes = bytes_buf;
    }

    auto resample_mode = media::pil_staging_resample(raw_bytes);
    if (!resample_mode) {
      return make_error(Errc::InvalidArgument, std::string(label) + " could not be preprocessed: " + resample_mode.error().message);
    }
    auto decoded = media::decode_image_bytes(raw_bytes, /*keep_alpha=*/false);
    if (!decoded) {
      return make_error(Errc::InvalidArgument, std::string(label) + " could not be decoded: " + decoded.error().message);
    }

    media::RgbaImage final_rgba;
    bool outpainted = false;
    if (!guide_mode.empty()) {
      media::OutpaintRequest req;
      req.source_width = decoded->image.width;
      req.source_height = decoded->image.height;
      req.guide_mode = guide_mode;
      req.width = static_cast<int>(target_w);
      req.height = static_cast<int>(target_h);
      req.grid_snap = 16;
      req.expand_outward = true;
      auto placement = media::outpaint_placement(req);
      if (placement) {
        auto canvas = media::compose_outpaint_canvas_rgba(decoded->image, *placement, {127, 127, 127, 255});
        if (!canvas) {
          return make_error(Errc::InvalidArgument, std::string(label) + " outpaint canvas composition failed: " + canvas.error().message);
        }
        final_rgba = std::move(*canvas);
        outpainted = true;
      }
    }
    if (!outpainted) {
      auto resized = (*resample_mode == media::PilResample::Nearest)
                         ? media::resize_rgba_pil_nearest(decoded->image, static_cast<int>(target_w), static_cast<int>(target_h))
                         : media::resize_rgba_pil_bicubic(decoded->image, static_cast<int>(target_w), static_cast<int>(target_h));
      if (!resized) {
        return make_error(Errc::InvalidArgument, std::string(label) + " could not be resized: " + resized.error().message);
      }
      final_rgba = std::move(*resized);
    }

    auto chw = media::rgba_to_chw_f32(final_rgba, /*include_alpha=*/false);
    if (!chw) {
      return make_error(Errc::InvalidArgument, std::string(label) + " could not be normalized: " + chw.error().message);
    }
    models::wan22::VaeTensor out;
    out.shape = {3, 1, target_h, target_w};
    out.values = std::move(*chw);
    return out;
  };

  wan22::PipelineJob pjob;
  if (spec.image_start && has_payload_ref(*spec.image_start)) {
    auto img = decode_picture(*spec.image_start, spec.width, spec.height, spec.guide_mode, "the input image");
    if (!img) {
      fail(img.error().message);
      return;
    }
    pjob.image = std::move(*img);
    pjob.has_image_start = true;
  }
  if (spec.image_end && has_payload_ref(*spec.image_end)) {
    auto img = decode_picture(*spec.image_end, spec.width, spec.height, spec.guide_mode, "the end image");
    if (!img) {
      fail(img.error().message);
      return;
    }
    pjob.image_end = std::move(*img);
    pjob.has_image_end = true;
  }

  const auto read_tokens = [](const PayloadRef& ref, std::vector<std::int64_t>& ids,
                              std::vector<std::uint8_t>& mask) -> Status {
    auto file = SafetensorsFile::open(ref.path);
    if (!file) return make_error(Errc::InvalidArgument, "the staged token IDs could not be opened: " + file.error().message);
    const TensorInfo* ids_info = file->index().find("input_ids");
    const TensorInfo* mask_info = file->index().find("attention_mask");
    if (!ids_info || ids_info->dtype != DType::I64 || ids_info->rank != 1 || ids_info->dims[0] == 0 || ids_info->dims[0] > 512 ||
        !mask_info || mask_info->rank != 1 || mask_info->dims[0] != ids_info->dims[0] ||
        (mask_info->dtype != DType::U8 && mask_info->dtype != DType::I64)) {
      return make_error(Errc::InvalidArgument,
          "the staged token IDs must hold 'input_ids' I64 [1..512 tokens] and an aligned 'attention_mask' U8 or I64");
    }
    auto ids_bytes = file->tensor_bytes(*ids_info);
    auto mask_bytes = file->tensor_bytes(*mask_info);
    if (!ids_bytes || !mask_bytes)
      return make_error(Errc::InvalidArgument, "the staged token ID payloads could not be read");
    const std::size_t n_tokens = static_cast<std::size_t>(ids_info->dims[0]);
    ids.resize(n_tokens);
    std::memcpy(ids.data(), ids_bytes->data(), n_tokens * sizeof(std::int64_t));
    mask.resize(n_tokens);
    for (std::size_t i = 0; i < n_tokens; ++i) {
      std::int64_t value = 0;
      if (mask_info->dtype == DType::U8) value = static_cast<std::uint8_t>(mask_bytes->data()[i]);
      else std::memcpy(&value, mask_bytes->data() + i * sizeof(value), sizeof(value));
      if (value != 0 && value != 1)
        return make_error(Errc::InvalidArgument, "the staged attention_mask must contain only 0 or 1");
      mask[i] = static_cast<std::uint8_t>(value);
    }
    return {};
  };
  if (staged_by_path(spec.text_hidden_states)) {
    if (Status s = read_tokens(*spec.text_hidden_states, pjob.prompt_ids, pjob.prompt_mask); !s) {
      fail(s.error().message);
      return;
    }
    if (Status s = read_tokens(*spec.negative_text_hidden_states, pjob.negative_ids, pjob.negative_mask); !s) {
      fail(s.error().message);
      return;
    }
  } else {
    // Raw prompts (Z-842 increment 2a): the Wan staging preprocessing and the UMT5 encode, native.
    const auto tokenizer_file = models::locate_checkpoint(config_.checkpoint_root, "umt5-xxl/tokenizer.json");
    if (!tokenizer_file) {
      fail("the UMT5 tokenizer (umt5-xxl/tokenizer.json) was not found under '" +
           config_.checkpoint_root.string() + "'");
      return;
    }
    auto tokenizer = tokenizers::Tokenizer::from_file(*tokenizer_file);
    if (!tokenizer) {
      fail("the UMT5 tokenizer could not be loaded: " + tokenizer.error().message);
      return;
    }
    const auto fill_tokens = [&](const std::string& raw, std::vector<std::int64_t>& ids,
                                 std::vector<std::uint8_t>& mask, const char* which) -> bool {
      auto cleaned = tokenizers::clean_wan_prompt(raw);
      if (!cleaned) {
        fail(std::string(which) + " could not be preprocessed: " + cleaned.error().message);
        return false;
      }
      auto encoded = tokenizer->encode(*cleaned, /*add_special_tokens=*/true);
      if (!encoded) {
        fail(std::string(which) + " could not be tokenized: " + encoded.error().message);
        return false;
      }
      // HF truncation(max_length=512) truncates the content before the template tail is appended, so
      // an overlong prompt keeps the first 511 pieces plus the final special token.
      if (encoded->ids.size() > 512) {
        const std::int64_t tail = encoded->ids.back();
        encoded->ids.resize(511);
        encoded->ids.push_back(tail);
      }
      ids = std::move(encoded->ids);
      mask.assign(ids.size(), 1);
      return true;
    };
    if (!fill_tokens(spec.prompt, pjob.prompt_ids, pjob.prompt_mask, "the prompt")) return;
    if (!fill_tokens(spec.negative_prompt, pjob.negative_ids, pjob.negative_mask, "the negative prompt")) return;
  }
  Result<host::Context> context = plugin_->create_context(0);
  if (!context) {
    fail("the backend could not create a context: " + context.error().message);
    return;
  }

  auto runner = wan22::Wan22PipelineRunner::from_checkpoints(*context, files,
      [&cancelled_at] { return cancelled_at().has_value(); });
  if (!runner) {
    if (runner.error().code == Errc::Cancelled) {
      finish_cancelled(cancelled_at().value_or(Clock::now()));
    } else {
      fail("the wan22 native pipeline could not be built: " + runner.error().message);
    }
    return;
  }

  pjob.width = spec.width;
  pjob.height = spec.height;
  pjob.frames = spec.frames != 0 ? spec.frames : fields.frame_min;
  pjob.fps = fields.fps > 0.0 ? fields.fps : 16.0;
  pjob.seed = seed;
  pjob.sampler.steps = spec.steps != 0 ? spec.steps : 16;
  pjob.sampler.shift = fields.shift > 0.0 ? fields.shift : 5.0;
  pjob.sampler.high_guidance = spec.cfg > 0.0 ? static_cast<float>(spec.cfg) : 3.5f;
  pjob.sampler.low_guidance = pjob.sampler.high_guidance;
  pjob.work_dir = config_.output_dir / "jobs" / job->id;
  pjob.output_file = config_.output_dir / "videos" / (job->id + ".mp4");
  pjob.ffmpeg = config_.ffmpeg;
  // The attention the gateway declared for the family (validated against the manifest's attention_modes in validate_wan22_job).
  pjob.attention = spec.attention_mode.empty() ? std::string("auto") : spec.attention_mode;
  // The adapters this job opened, applied unmerged beside every block's linears; the
  // provider (and its stack) outlives the runner, which the receipt below reports from.
  pjob.adapters = adapters ? &adapters->stack() : nullptr;

  const std::uint32_t total_steps = pjob.sampler.steps;
  wan22::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) {
    StepProgress progress;
    progress.phase = name;
    progress.status = name;
    progress.total_steps = total_steps;
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };
  callbacks.step = [&](std::uint32_t step, std::uint32_t total, double seconds) {
    StepProgress progress;
    progress.step = step;
    progress.total_steps = total;
    progress.step_time_s = rounded(seconds, 1e6);
    progress.phase = "denoise";
    progress.status = "denoise";
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };
  callbacks.vram = [&](double dedicated_mb) {
    VramSample sample;
    sample.vram_dedicated_mb = rounded(dedicated_mb, 10.0);
    if (!description_.device) sample.vram_shared_mb = 0.0;
    Event event;
    event.name = "vram";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(sample);
    publish(job->owner, std::move(event));
  };
  callbacks.cancelled = [&cancelled_at] { return cancelled_at().has_value(); };

  note(strf("job %s wan22 native route open, %ux%u %u frames, %u steps", job->id.c_str(),
            pjob.width, pjob.height, pjob.frames, pjob.sampler.steps));

  auto done = runner->run(pjob, callbacks);
  if (!done) {
    const bool was_cancelled = done.error().code == Errc::Cancelled;
    if (was_cancelled) {
      finish_cancelled(cancelled_at().value_or(Clock::now()));
    } else {
      fail("the wan22 pipeline failed: " + done.error().message);
    }
    return;
  }

  note(strf("job %s wan22 completed in %.1f s, peak %.0f MB", job->id.c_str(),
            done->timings.total_ms / 1000.0, done->vram_dedicated_peak_mb));

  json::Writer w(false);
  w.begin_object();
  w.key("result").begin_object();
  w.key("output_file").value(done->output_file.string());
  w.key("file_size_bytes").raw(json_number(static_cast<double>(done->file_size_bytes)));
  w.key("frames").raw(json_number(done->frames_out));
  w.key("width").raw(json_number(done->width_out));
  w.key("height").raw(json_number(done->height_out));
  write_family_adapters(w, spec.loras, adapters ? &adapters->stack() : nullptr);
  w.key("timings").begin_object();
  w.key("text_encode_ms").raw(json_number(rounded(done->timings.text_encode_ms, 10.0)));
  w.key("image_encode_ms").raw(json_number(rounded(done->timings.image_encode_ms, 10.0)));
  w.key("denoise_ms").raw(json_number(rounded(done->timings.denoise_ms, 10.0)));
  w.key("vae_decode_ms").raw(json_number(rounded(done->timings.vae_decode_ms, 10.0)));
  w.key("export_ms").raw(json_number(rounded(done->timings.export_ms, 10.0)));
  w.key("total_ms").raw(json_number(rounded(done->timings.total_ms, 10.0)));
  w.end_object();
  // What the denoise ran, so the gateway's attention_that_ran receipt can name the core (the manifest only declares).
  w.key("attention_ran").value(done->attention_ran);
  w.key("vram_dedicated_peak_mb").raw(json_number(rounded(done->vram_dedicated_peak_mb, 10.0)));
  w.key("features").begin_object();
  write_loras_applied(w, spec.loras, adapters ? &adapters->stack() : nullptr);
  // No bank on this route: what the gateway sent is named here, so no reader takes it for a resident bank.
  w.key("resident_budget_mb").raw(json_number(static_cast<double>(applied.resident_budget_mb)));
  w.key("bank_kept").value(false);
  w.end_object();
  w.end_object();
  w.end_object();

  Event completed = make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall());
  finish(std::move(completed));
}

void JobEngine::run_dit2d(const std::shared_ptr<Job>& job, const std::function<void(Event)>& finish,
                          const std::function<void(const std::string&)>& fail,
                          const std::function<std::optional<Clock::time_point>()>& cancelled_at,
                          const std::function<void(Clock::time_point)>& finish_cancelled, std::int64_t seed,
                          const SettingsRequest& applied) {
  const GenerateSpec& spec = job->spec;
  const auto begun = Clock::now();
  const auto wall = [&] { return rounded(seconds_of(Clock::now() - begun), 1000.0); };
  const auto note = [this](const std::string& line) {
    if (config_.log) config_.log(line);
  };
  note(strf("dit2d: starting native 2D DiT job %s family '%s' %ux%u", job->id.c_str(), job->model.family.c_str(), spec.width, spec.height));

  const models::dit2d::FamilySpec* fam_spec = models::dit2d::find_family(job->model.family);
  if (!fam_spec) {
    fail("dit2d: unknown family spec for " + job->model.family);
    return;
  }

  const models::Manifest* manifest = nullptr;
  for (const models::Manifest& m : config_.manifests) {
    if (models::canonical_family(m.family) == job->model.family) manifest = &m;
  }
  const auto component_file = [&](std::string_view id) -> std::optional<std::filesystem::path> {
    if (!manifest) return std::nullopt;
    const models::ManifestComponent* c = manifest->find(id);
    return c ? models::locate_checkpoint(config_.checkpoint_root, c->path) : std::nullopt;
  };

  core::dit2d::PipelineFiles files;
  if (const auto tf = component_file("transformer")) files.transformer = *tf;
  if (const auto te = component_file("text_encoder")) files.text_encoder = *te;
  if (const auto va = component_file("vae")) files.vae = *va;
  // The two latent spaces differ by family: qwen21_* decode through the 64-channel
  // Qwen-Image-2.1 VAE; the Krea families decode through the 16-channel Wan-shaped VAE
  // (their DiT latents are the 16ch space patchified to 64). Keep the split.
  if (files.vae.empty() && std::string_view(fam_spec->id).starts_with("qwen21")) {
    files.vae = config_.checkpoint_root / "qwen_2_1" / "qwen_image_21_vae.safetensors";
  }
  if (files.vae.empty()) files.vae = config_.checkpoint_root / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = config_.plugin_dir;
  files.backend = config_.backend;
  files.checkpoint_root = config_.checkpoint_root;

  core::dit2d::Dit2dPipeline pipe(files, *fam_spec);
  core::dit2d::PipelineJob pjob;
  pjob.family = job->model.family;
  pjob.width = spec.width;
  pjob.height = spec.height;
  pjob.steps = spec.steps;
  pjob.guide_scale = static_cast<float>(spec.cfg > 0.0 ? spec.cfg : 1.0);
  pjob.seed = seed;
  pjob.prompt = spec.prompt;
  pjob.negative_prompt = spec.negative_prompt;
  for (const auto& lora : spec.loras) {
    pjob.adapters.push_back({lora.name, lora.path, lora.strength, lora.rank, lora.alpha});
  }
  pjob.resident_budget_mb = applied.resident_budget_mb;
  pjob.cache_model = true;  // the core keeps the loaded DiT for the next job of the same model
  if (spec.text_token_ids && spec.text_token_ids->inline_bytes) {
    const std::vector<std::uint8_t>& bytes = *spec.text_token_ids->inline_bytes;
    pjob.token_ids.resize(bytes.size() / 4);
    if (!pjob.token_ids.empty()) std::memcpy(pjob.token_ids.data(), bytes.data(), pjob.token_ids.size() * 4);
  }
  if (spec.negative_token_ids && spec.negative_token_ids->inline_bytes) {
    const std::vector<std::uint8_t>& bytes = *spec.negative_token_ids->inline_bytes;
    pjob.negative_token_ids.resize(bytes.size() / 4);
    if (!pjob.negative_token_ids.empty()) {
      std::memcpy(pjob.negative_token_ids.data(), bytes.data(), pjob.negative_token_ids.size() * 4);
    }
  }
  // img2img: the start image (image_start, or the first Krea reference slot riding it -
  // first_frame_pixels when the gateway prepared pixels, else the raw picture) is decoded
  // and resized to the job's own sides here, as [3, height, width] float planes in [0, 1]
  // for the pipeline's in-core VAE encoder. Same decode as the PH3 route.
  pjob.denoise = static_cast<float>(spec.denoising_strength > 0.0 && spec.denoising_strength <= 1.0 ? spec.denoising_strength : 1.0);
  const auto load_picture_planes = [&](const PayloadRef& ref, std::vector<float>& planes, bool resize_to_job,
                                       std::uint32_t* out_h = nullptr, std::uint32_t* out_w = nullptr) -> bool {
    std::vector<std::uint8_t> bytes_buf;
    std::span<const std::uint8_t> raw;
    if (ref.inline_bytes.has_value() && !ref.inline_bytes->empty()) {
      raw = *ref.inline_bytes;
    } else if (!ref.path.empty()) {
      std::filesystem::path image_path(ref.path);
      const std::string& named = ref.path;
      if (named.rfind("/outputs/", 0) == 0) {
        image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("/outputs/").size()));
      } else if (named.rfind("outputs/", 0) == 0) {
        image_path = config_.output_dir / std::filesystem::path(named.substr(std::string_view("outputs/").size()));
      }
      auto read = read_file_bytes(image_path);
      if (!read) {
        fail("a picture could not be read: " + read.error().message);
        return false;
      }
      bytes_buf = std::move(read).value();
      raw = bytes_buf;
    } else {
      fail("a picture carries neither bytes nor a path");
      return false;
    }
    auto decoded = media::decode_image_bytes(raw, /*keep_alpha=*/false);
    if (!decoded) {
      fail("a picture could not be decoded: " + decoded.error().message);
      return false;
    }
    media::RgbaImage img = std::move(decoded).value().image;
    const std::uint32_t tw = resize_to_job ? spec.width : static_cast<std::uint32_t>(img.width);
    const std::uint32_t th = resize_to_job ? spec.height : static_cast<std::uint32_t>(img.height);
    if (img.width != static_cast<int>(tw) || img.height != static_cast<int>(th)) {
      auto resized = media::resize_rgba_pil_bicubic(img, static_cast<int>(tw), static_cast<int>(th));
      if (!resized) {
        fail("a picture could not be resized: " + resized.error().message);
        return false;
      }
      img = std::move(resized).value();
    }
    if (out_h) *out_h = th;
    if (out_w) *out_w = tw;
    planes.resize(static_cast<std::size_t>(3) * tw * th);
    const std::size_t plane = static_cast<std::size_t>(tw) * th;
    for (std::uint32_t y = 0; y < th; ++y) {
      for (std::uint32_t x = 0; x < tw; ++x) {
        const std::size_t src = (static_cast<std::size_t>(y) * tw + x) * 4;
        for (int c = 0; c < 3; ++c) {
          planes[static_cast<std::size_t>(c) * plane + static_cast<std::size_t>(y) * tw + x] =
              static_cast<float>(img.pixels[src + static_cast<std::size_t>(c)]) / 255.0F;
        }
      }
    }
    return true;
  };
  {
    std::optional<PayloadRef> start_ref;
    if (spec.image_start) start_ref = spec.image_start;
    else if (core::dit2d::start_and_conditioning(false, spec.image_refs.size()).start_is_a_reference) start_ref = spec.image_refs.front();
    if (start_ref && spec.first_frame_pixels) start_ref = spec.first_frame_pixels;
    if (start_ref && !load_picture_planes(*start_ref, pjob.start_rgb, true)) return;
  }
  // Krea conditioning (edit/style/pose): every image_refs entry, in order, becomes a
  // conditioning picture at its own size - grounded in the text stage, prepended as tokens
  // in the denoise stage. The vision checkpoint sits beside the family's text checkpoint.
  if (!spec.image_refs.empty()) {
    const std::string fam = pjob.family;
    const bool krea_family = fam == "krea_noct" || fam == "krea2_turbo" || fam == "krea2_raw";
    if (!krea_family) {
      fail("reference pictures are not defined by this route (the core would refuse them: conditioning inputs are not defined by this route)");
      return;
    }
    for (const PayloadRef& ref : spec.image_refs) {
      core::dit2d::PipelineJob::CondPicture pic;
      if (!load_picture_planes(ref, pic.planes, false, &pic.height, &pic.width)) return;
      pjob.cond_pictures.push_back(std::move(pic));
    }
    const std::filesystem::path text_dir = files.text_encoder.parent_path();
    pjob.vision_checkpoint = text_dir / "Qwen3-VL-4B-Instruct_vision_bf16.safetensors";
  }
  pjob.output_file = config_.output_dir / "images" / (job->id + ".png");

  const auto cancel_fn = [&cancelled_at]() {
    return cancelled_at().has_value();
  };

  std::uint32_t current_step = 0;
  std::uint32_t total_steps = spec.steps != 0 ? spec.steps : fam_spec->steps;
  const auto publish_progress = [&](std::uint32_t step, std::uint32_t total, const char* phase_name,
                                    std::optional<double> step_s) {
    StepProgress progress;
    progress.step = step;
    progress.total_steps = total;
    progress.step_time_s = step_s;
    progress.phase = phase_name;
    progress.status = phase_name;
    progress.pass_no = 1;
    Event event;
    event.name = "step_progress";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(progress);
    publish(job->owner, std::move(event));
  };

  core::dit2d::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* phase_name) {
    publish_progress(current_step, total_steps, phase_name, std::nullopt);
  };
  callbacks.step = [&](std::uint32_t step, std::uint32_t total, double step_s) {
    current_step = step;
    total_steps = total;
    publish_progress(step, total, "denoise", rounded(step_s, 1e6));
  };
  callbacks.vram = [&](double dedicated_mb) {
    VramSample sample;
    sample.vram_dedicated_mb = rounded(dedicated_mb, 10.0);
    if (!description_.device) sample.vram_shared_mb = 0.0;
    Event event;
    event.name = "vram";
    event.job_id = job->id;
    event.ts_unix_ns = unix_time_ns();
    event.mode = "native";
    event.body = std::move(sample);
    publish(job->owner, std::move(event));
  };

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(pjob, cancel_fn, callbacks);
  if (!res) {
    if (res.error().code == Errc::Cancelled) {
      finish_cancelled(cancelled_at().value_or(Clock::now()));
      return;
    }
    fail(res.error().message);
    return;
  }

  json::Writer w(false);
  w.begin_object();
  w.key("result").begin_object();
  write_dit2d_result_identity(w, job->model.family);  // the engine and the family, as the video lanes write them
  w.key("output_file").value(pjob.output_file.string());
  w.key("frames").raw("1");
  w.key("width").raw(json_number(res.value().served_width));
  w.key("height").raw(json_number(res.value().served_height));
  w.key("steps").raw(json_number(res.value().steps_executed));
  w.key("blocks_resident").raw(json_number(res.value().blocks_resident));
  // How the Krea DiT's blocks sat for the job - "full", "partial" (a tail streamed through the last resident set) or "streaming" (the
  // born set alone) - how many blocks that tail counted, and its ledger: streamed blocks staged ahead of their run on the copy stream,
  // and streamed blocks reloaded in place.
  w.key("residency").value(residency_name(res.value().residency));
  w.key("blocks_streamed").raw(json_number(res.value().blocks_streamed));
  w.key("tail_prefetches").raw(json_number(static_cast<double>(res.value().tail_prefetches)));
  w.key("tail_reloads").raw(json_number(static_cast<double>(res.value().tail_reloads)));
  // What the job's steps kept on the card: the bytes of projected image and reference rows written straight into the stream. Each
  // was a byte that did not come down to the host and go up again, so twice as many bytes of copies were not made. 0 for a job
  // that is not Krea's.
  w.key("projected_row_bytes").raw(json_number(static_cast<double>(res.value().projected_row_bytes))),
      // the denoise steps whose two legs ran block-major (K2DiT::run_pair): 0 unless ZETHUS_CFG_BLOCK_MAJOR asked for it and a tail streamed
  w.key("cfg_block_major_steps").raw(json_number(static_cast<double>(res.value().cfg_block_major_steps))),
  w.key("model_cache_hit").raw(res.value().model_cache_hit ? "true" : "false");
  w.key("vram_resident_blocks_mb").raw(json_number(static_cast<double>(res.value().resident_weight_bytes) / (1024.0 * 1024.0)));
  w.key("format").value(res.value().format);
  w.key("duration_ms").raw(json_number(rounded(res.value().duration_ms, 10.0)));
  w.key("vram_dedicated_peak_mb").raw(json_number(static_cast<double>(res.value().peak_memory_bytes) / (1024.0 * 1024.0)));
  write_dit2d_stage_receipt(w, res.value());  // the stages that ran, from the pipeline's own record
  write_family_adapters(w, spec.loras, res.value().adapters);
  w.key("features").begin_object();
  write_loras_applied(w, spec.loras, res.value().adapters);
  w.end_object();
  w.end_object();
  w.end_object();

  Event completed = make_outcome_event("job_completed", job->id, w.str(), {}, 0.0, 0.0, wall());
  finish(std::move(completed));
}

}  // namespace zethus::ipc
