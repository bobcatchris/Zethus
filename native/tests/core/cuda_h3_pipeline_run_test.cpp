// The MiniMax H3 first/last-frame job end to end on the CUDA plugin: the real FL2VA transformer (int8 convrot, 31.7 GiB, streamed block by block
// and decoded on the device) through H3PipelineRunner - setup, the Euler steps over the shifted flow schedules, export - on the card, with the fused
// FLASH_ATTN or, in the second case, the Veda sparse attention over the real predictor bundle (TILE_SCORES, GATHER_TILES, TRIP_POOL,
// VEDA_SPARSE_ATTN and SCATTER_TILES of the plugin on real weights at the job's own size).
//
// What this is, and is not. It is the H3 twin of cuda_ltx25_distilled_run_test: a bring-up run of the whole denoise on a real device. The staged
// inputs are SYNTHETIC (the pre-stage's text encoder and keyframe encoder run outside the core and not on this side of the project: the text states
// and the keyframe latents are seeded noise, the noise tape is a seeded Gaussian), so there is no reference the latents can be held against and
// nothing here says the video is right. What it holds is what can be held without one:
//   * the run succeeds and leaves both latents (the runner exports nothing that is not finite, and the test checks it again),
//   * the latents have the grids the request implies, the model made the steps asked for, and the attention that ran is the one asked for,
//   * a second run of the same job gives byte-identical latents (sha256 of the float32 bytes): the kernels, cuBLAS and the streaming path are
//     deterministic on this cell,
//   * the device memory the run samples stays under what the card holds.
// The model call itself is judged elsewhere, against the engine's own tensors, by cuda_h3_block_test and cuda_h3_transformer_test; the sampler's
// arithmetic against the engine's by h3_pipeline_test on the mock plugin. What is new here is the composition on the card.
//
// The numbers it prints (phase times, seconds per step, the board's peak) are this machine's: an RTX 5070 Ti on a PCIe gen5 x4 link that also drives
// the desktop, beside whatever else the host is doing. They are not a benchmark: one run does not make a steady state.
//
// Size and repetition come from the environment, so the same binary walks from a smoke to the product's size without a rebuild:
//   ZETHUS_TEST_H3_WIDTH / _HEIGHT / _FRAMES   (default 832 x 480, 22 frames: 7 latent frames of 15 x 26 rows)
//   ZETHUS_TEST_H3_STEPS                       (default 3)
//   ZETHUS_TEST_H3_RUNS                        (default 2: the repeat is the determinism gate)
// Skipped without the checkpoint (and, for the Veda case, the predictor bundle), the CUDA plugin, or the lease-gated runner.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "../models/h3_synthetic.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_veda.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

std::filesystem::path component_file(std::string_view id) {
  const std::filesystem::path root = models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const models::h3::FileSpec& f : models::h3::fl2va_files()) {
    if (f.id != id) continue;
    if (const auto found = models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no component '" + std::string(id) + "'");
}

std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

// N(0, 1) from a seeded 64-bit generator (xorshift64*, Box-Muller): the noise tape the pre-stage would have drawn, same values for the same seed.
class Gaussian {
 public:
  explicit Gaussian(std::uint64_t seed) : state_(seed != 0 ? seed : 0x9E3779B97F4A7C15ULL) {}
  float next() {
    if (have_spare_) {
      have_spare_ = false;
      return spare_;
    }
    const double u1 = (static_cast<double>(bits() >> 11) + 1.0) / 9007199254740993.0;  // (0, 1]
    const double u2 = static_cast<double>(bits() >> 11) / 9007199254740992.0;          // [0, 1)
    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double angle = 6.283185307179586 * u2;
    spare_ = static_cast<float>(radius * std::sin(angle));
    have_spare_ = true;
    return static_cast<float>(radius * std::cos(angle));
  }

 private:
  std::uint64_t bits() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 2685821657736338717ULL;
  }
  std::uint64_t state_;
  bool have_spare_{false};
  float spare_{0.0F};
};

// What a request implies on the model's grids (the engine's formulas, from h3_pipeline.hpp).
struct Geometry {
  std::uint32_t width{0}, height{0}, frames{0};
  std::uint32_t latent_frames{0}, latent_height{0}, latent_width{0}, audio_latents{0};
};

Geometry geometry_of(std::uint32_t width, std::uint32_t height, std::uint32_t frames, double fps) {
  Geometry g;
  g.width = width;
  g.height = height;
  g.frames = frames;
  g.latent_width = (width + 15) / 16;
  g.latent_height = (height + 15) / 16;
  g.latent_frames = video_latent_frames(frames);
  g.audio_latents = audio_latent_count(video_frames_aligned(frames), fps);
  return g;
}

// The job's staged inputs: 256 text tokens of seeded states, the Gaussian tape for both streams and a first and a last keyframe.
StagedFiles stage_job(const TransformerDims& dims, const Geometry& g, const std::filesystem::path& dir) {
  ref::Scene scene = ref::make_scene(dims, 20261103, true, true, g.latent_frames, g.latent_height, g.latent_width, g.audio_latents,
                                     std::vector<std::uint8_t>(256, 1));
  Gaussian gauss(20261104);
  for (float& v : scene.video_noise) v = gauss.next();
  for (float& v : scene.audio_noise) v = gauss.next();
  for (ref::Scene::Frame* frame : {&scene.first, &scene.last}) {
    for (float& v : frame->latent) v = gauss.next();
    for (float& v : frame->noise) v = gauss.next();
  }
  return ref::stage_scene(dir, scene);
}

void check_facts(const LatentFacts& facts, const char* tensor, const std::vector<std::uint64_t>& shape) {
  ZT_CHECK_EQ(facts.tensor, std::string(tensor));
  ZT_CHECK(facts.shape == shape);
  ZT_CHECK(facts.finite);
  ZT_CHECK(facts.bytes > 0);
  ZT_CHECK(std::isfinite(facts.abs_max) && facts.abs_max > 0.0);
  ZT_CHECK(std::filesystem::exists(facts.path));
}

void run_job(AttentionChoice choice, const char* kernel_name) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::filesystem::path transformer = component_file("transformer");
  std::filesystem::path predictor;
  if (choice == AttentionChoice::Veda) predictor = component_file("veda_predictor");

  const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  if (!plugin) ZT_SKIP("no CUDA plugin in " + std::string(ZETHUS_BIN_DIR) + ": " + plugin.error().message);
  Result<host::Context> ctx = plugin.value().create_context(0);
  if (!ctx) ZT_SKIP("the CUDA plugin made no context: " + ctx.error().message);
  const auto info = ctx.value().info();
  ZT_REQUIRE_OK(info);
  std::printf("  device: %s (%s), %.0f MiB total, %.0f MiB free before the run\n", info.value().device_name.c_str(),
              info.value().architecture.c_str(), static_cast<double>(info.value().total_memory_bytes) / (1 << 20),
              static_cast<double>(info.value().free_memory_bytes) / (1 << 20));

  const std::uint32_t width = env_u32("ZETHUS_TEST_H3_WIDTH", 832);
  const std::uint32_t height = env_u32("ZETHUS_TEST_H3_HEIGHT", 480);
  const std::uint32_t frames = env_u32("ZETHUS_TEST_H3_FRAMES", 22);
  const std::uint32_t steps = std::max<std::uint32_t>(1, env_u32("ZETHUS_TEST_H3_STEPS", 3));
  const std::uint32_t runs = std::max<std::uint32_t>(1, env_u32("ZETHUS_TEST_H3_RUNS", 2));
  const double fps = 24.0;
  const Geometry g = geometry_of(width, height, frames, fps);
  std::printf("  job: %ux%u, %u frames (latent %u x %u x %u, %u audio latents), %u steps, attention %s, %u run(s)\n", width, height, frames,
              g.latent_frames, g.latent_height, g.latent_width, g.audio_latents, steps, kernel_name, runs);

  const TransformerDims dims;
  const std::filesystem::path dir = zt::scratch_dir() / (std::string("cuda_h3_pipeline_") + kernel_name);
  std::filesystem::remove_all(dir);
  const StagedFiles staged = stage_job(dims, g, dir / "staged");

  const auto built = std::chrono::steady_clock::now();
  SparseAttentionFactory sparse;
  if (choice == AttentionChoice::Veda) sparse = make_veda_factory(predictor);
  Result<H3PipelineRunner> runner = H3PipelineRunner::from_checkpoint(*ctx, dims, transformer, std::move(sparse));
  ZT_REQUIRE_OK(runner);
  std::printf("  the runner was built in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - built).count());

  std::vector<LatentFacts> first;
  for (std::uint32_t run_no = 0; run_no < runs; ++run_no) {
    PipelineJob job;
    job.staged = staged;
    job.steps = steps;
    job.shift = kDefaultVideoShift;
    job.audio_shift = kDefaultAudioShift;
    job.fps = fps;
    job.seed = 1234;
    job.attention = choice;
    job.activation = DType::BF16;
    job.width = width;
    job.height = height;
    job.frames = frames;
    job.output_dir = dir / ("out" + std::to_string(run_no + 1));
    std::filesystem::create_directories(job.output_dir);

    const auto begun = std::chrono::steady_clock::now();
    const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(); };
    double vram_peak = 0.0;
    PipelineCallbacks callbacks;
    callbacks.phase = [&](const char* name) { std::printf("    [%7.1f s] phase %s\n", since(), name); };
    callbacks.step = [&](std::uint32_t step, std::uint32_t total, std::uint32_t, double seconds) {
      std::printf("    [%7.1f s] step %u/%u: %.2f s\n", since(), step, total, seconds);
    };
    callbacks.vram = [&](double mb) { vram_peak = std::max(vram_peak, mb); };
    callbacks.cancelled = [] { return false; };

    Result<PipelineResult> result = runner.value().run(job, callbacks);
    const double wall_s = since();
    if (!result) zt::fatal(__FILE__, __LINE__, "run " + std::to_string(run_no + 1) + " failed: " + result.error().message);
    const PipelineResult& r = result.value();

    ZT_CHECK_EQ(r.steps, steps);
    ZT_CHECK_EQ(r.kernel, std::string(kernel_name));
    ZT_CHECK(r.attention == choice);
    ZT_CHECK_EQ(r.latent_frames, g.latent_frames);
    ZT_CHECK_EQ(r.latent_height, g.latent_height);
    ZT_CHECK_EQ(r.latent_width, g.latent_width);
    ZT_CHECK_EQ(r.audio_latents, g.audio_latents);
    ZT_CHECK_EQ(r.step_seconds.size(), static_cast<std::size_t>(steps));
    check_facts(r.video, "video_latent", {1, 24, g.latent_frames, g.latent_height, g.latent_width});
    check_facts(r.audio, "audio_latent", {1, 32, 2, g.audio_latents});
    // Every streamed layer of every step came up on the device (ABI 1.6 DEQUANT_INT8): a silent fall back to the host decode costs two thirds of the step.
    ZT_CHECK(r.timings.device_decoded_layers > 0);
    ZT_CHECK_EQ(r.timings.host_decoded_layers, std::uint64_t{0});

    const double board_peak = std::max(vram_peak, r.vram_dedicated_peak_mb);
    ZT_CHECK(board_peak <= static_cast<double>(info.value().total_memory_bytes) / (1 << 20));
    std::printf("  run %u: %u packed rows (%u text, %u keyframes), attention '%s'; wall %.1f s (cold %.1f, setup %.1f, denoise %.1f, export %.1f)\n",
                run_no + 1, r.packed_tokens, r.text_tokens, r.keyframes, r.kernel.c_str(), wall_s, r.timings.cold_load_ms / 1000.0,
                r.timings.text_encode_ms / 1000.0, r.timings.denoise_ms / 1000.0, r.timings.export_ms / 1000.0);
    const double total = std::accumulate(r.step_seconds.begin(), r.step_seconds.end(), 0.0);
    std::printf("  run %u: %zu steps, %.2f s each on average (min %.2f, max %.2f); decode+upload %.1f s, device wait %.1f s over the run; board peak %.0f MB\n",
                run_no + 1, r.step_seconds.size(), total / static_cast<double>(r.step_seconds.size()),
                *std::min_element(r.step_seconds.begin(), r.step_seconds.end()), *std::max_element(r.step_seconds.begin(), r.step_seconds.end()),
                r.timings.decode_s, r.timings.compute_s, board_peak);
    std::printf("  run %u: video latent |max| %.3f mean %.4f std %.4f sha256 %s\n", run_no + 1, r.video.abs_max, r.video.mean, r.video.std,
                r.video.sha256.c_str());
    std::printf("  run %u: audio latent |max| %.3f mean %.4f std %.4f sha256 %s\n", run_no + 1, r.audio.abs_max, r.audio.mean, r.audio.std,
                r.audio.sha256.c_str());
    if (!r.attention_report.empty() && run_no == 0) std::printf("  attention report: %.600s\n", r.attention_report.c_str());

    if (run_no == 0) {
      first = {r.video, r.audio};
    } else {
      ZT_CHECK_EQ(r.video.sha256, first[0].sha256);
      ZT_CHECK_EQ(r.audio.sha256, first[1].sha256);
      ZT_CHECK_EQ(r.video.bytes, first[0].bytes);
      ZT_CHECK_EQ(r.audio.bytes, first[1].bytes);
      std::printf("  latents identical across run 1 and run %u\n", run_no + 1);
    }
  }
}

}  // namespace

ZT_TEST(cuda_h3_pipeline, the_fused_attention_job_runs_on_the_card_and_repeats_bit_for_bit) { run_job(AttentionChoice::Flash, "flash"); }

ZT_TEST(cuda_h3_pipeline, the_veda_job_on_the_real_predictor_runs_on_the_card_and_repeats_bit_for_bit) { run_job(AttentionChoice::Veda, "veda"); }
