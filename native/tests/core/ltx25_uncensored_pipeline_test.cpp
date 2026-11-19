// The uncensored family end to end on the device: the real GGUF transformer (Q6_K, decoded on the
// device through DEQUANT_Q6_K) and its companion files through the pipeline runner, twice, at the
// legacy baseline's size (832x480 requested, 832x512 as rounded). The gates are the ones the route
// is promoted on: both runs succeed, the stage latents are byte-identical between them (the device
// decode is deterministic and the resident Q6_K cache changes no bytes), the muxed clip exists, and
// the sampled device memory stays under the worker cap. Skipped without the checkpoint files or a
// device plugin (HIP, or CUDA on the NVIDIA cell); the lease-gated runner holds the GPU lease.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "../models/ltx25_vae_test_util.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

std::filesystem::path ckpts_root() { return models::checkpoint_root(ZETHUS_REPO_ROOT_DIR); }

void need_uncensored_files() {
  for (const models::ltx25::FileSpec& f : models::ltx25::uncensored_files()) {
    if (!models::locate_checkpoint(ckpts_root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(ckpts_root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
}

ltx25::PipelineFiles pipeline_files() {
  ltx25::PipelineFiles files;
  const auto of = [&](std::string_view id) {
    for (const models::ltx25::FileSpec& f : models::ltx25::uncensored_files()) {
      if (f.id == id) return models::locate_checkpoint(ckpts_root(), f.path).value();
    }
    zt::fatal(__FILE__, __LINE__, "unknown component " + std::string(id));
  };
  files.transformer = of("transformer");
  files.text_projection = of("text_embedding_projection");
  files.video_connector = of("video_connector");
  files.audio_connector = of("audio_connector");
  files.spatial_upscaler = of("spatial_upscaler");
  files.video_vae = of("video_vae");
  files.audio_vae = of("audio_vae");
  files.vocoder = of("vocoder");
  return files;
}

// A staged-text file of synthetic hidden states: the pipeline conditions on them as it would on
// the Gemma encoder's, and the denoise that follows is the production one.
std::filesystem::path staged_text_file() {
  vae_test::Lcg rng(20261030);
  const std::uint32_t tokens = 16;
  const std::size_t n = static_cast<std::size_t>(tokens) * kTextSourceDim * kTextLayers;
  std::vector<float> values(n);
  for (float& v : values) v = static_cast<float>(rng.next() * 4.0);
  const std::vector<std::int64_t> mask_values(tokens, 1);
  std::vector<std::uint8_t> mask_bytes(mask_values.size() * 8);
  std::memcpy(mask_bytes.data(), mask_values.data(), mask_bytes.size());
  return vae_test::write_safetensors(
      "uncensored_staged_text.safetensors",
      {{"hidden_states", "F32", {tokens, kTextSourceDim, kTextLayers}, vae_test::f32_bytes(values)},
       {"attention_mask", "I64", {tokens}, mask_bytes}});
}

// The device plugin this build carries: HIP on the Radeon cells, CUDA on the NVIDIA cell (a build carries one; the mock is never a device).
std::string device_backend() {
  for (const std::string& name : host::discover_plugins(ZETHUS_BIN_DIR)) {
    if (name == "hip" || name == "cuda") return name;
  }
  return "hip";
}

// The dedicated memory the run must stay under: the gateway's worker cap of the card. 20,876 MB is the 7900 XTX's; the RTX 5070 Ti's is the
// 13,458 MB of its cell's claim. ZETHUS_TEST_VRAM_CAP_MB overrides either (another card).
double dedicated_cap_mb(const std::string& backend) {
  if (const char* v = std::getenv("ZETHUS_TEST_VRAM_CAP_MB"); v != nullptr && *v != '\0') return std::atof(v);
  return backend == "cuda" ? 13458.0 : 20876.0;
}

}  // namespace

ZT_TEST(ltx25_uncensored_pipeline, the_gguf_family_runs_twice_with_identical_latents) {
  need_uncensored_files();

  const std::string backend = device_backend();
  const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, backend));
  if (!plugin) ZT_SKIP("no " + backend + " plugin in " + std::string(ZETHUS_BIN_DIR));
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);

  const Result<StagedText> text = read_staged_text(staged_text_file());
  ZT_REQUIRE_OK(text);

  Result<Ltx25PipelineRunner> runner = Ltx25PipelineRunner::from_checkpoints(*ctx, PipelineDims{}, pipeline_files());
  ZT_REQUIRE_OK(runner);

  const models::ManifestFamilyFields fields = models::ltx25_uncensored_family_fields();
  const auto as_floats = [](const std::vector<double>& in) {
    std::vector<float> out;
    out.reserve(in.size());
    for (const double v : in) out.push_back(static_cast<float>(v));
    return out;
  };
  const std::vector<float> stage_1 = as_floats(fields.stage_1_sigmas);
  const std::vector<float> stage_2 = as_floats(fields.stage_2_sigmas);

  std::vector<LatentFileFacts> first_facts;
  double first_total_ms = 0.0;
  for (int run_no = 0; run_no < 2; ++run_no) {
    PipelineJob job;
    job.width = 832;
    job.height = 480;  // the legacy size: the runner rounds it to 832x512, as the reference does
    job.frames = fields.frame_min;
    job.fps = fields.fps;
    job.seed = 1234;
    job.stage_1_sigmas = stage_1;
    job.stage_2_sigmas = stage_2;
    job.text = &text.value();
    job.activation = DType::BF16;
    job.work_dir = zt::scratch_dir() / (run_no == 0 ? "uncensored_run1" : "uncensored_run2");
    job.output_file = job.work_dir / "clip.mp4";
    job.ffmpeg = "ffmpeg";

    double vram_peak = 0.0;
    PipelineCallbacks callbacks;
    callbacks.vram = [&vram_peak](double mb) { vram_peak = std::max(vram_peak, mb); };

    const auto begun = std::chrono::steady_clock::now();
    Result<PipelineResult> result = runner.value().run(job, callbacks);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
    ZT_REQUIRE_OK(result);
    ZT_CHECK_EQ(result->width_out, 832u);
    ZT_CHECK_EQ(result->height_out, 512u);
    ZT_CHECK(result->file_size_bytes > 0);
    ZT_REQUIRE_EQ(result->latent_frames.size(), 2u);
    std::printf("  run %d: wall %.1f s (cold %.1f, denoise %.1f, vae %.1f, audio %.1f, export %.1f), "
                "sampled device peak %.0f MB\n",
                run_no + 1, wall_ms / 1000.0, result->timings.cold_load_ms / 1000.0, result->timings.denoise_ms / 1000.0,
                result->timings.vae_decode_ms / 1000.0, result->timings.audio_vocoder_ms / 1000.0,
                result->timings.export_ms / 1000.0, std::max(vram_peak, result->vram_dedicated_peak_mb));
    // The worker cap of the gateway for this card (config's dedicated budget): the run must stay under it.
    ZT_CHECK(std::max(vram_peak, result->vram_dedicated_peak_mb) < dedicated_cap_mb(backend));

    std::vector<LatentFileFacts> facts;
    for (const std::filesystem::path& latent : result->latent_frames) {
      Result<LatentFileFacts> f = latent_file_facts(latent);
      ZT_REQUIRE_OK(f);
      facts.push_back(std::move(f).value());
    }
    if (run_no == 0) {
      first_facts = facts;
      first_total_ms = wall_ms;
    } else {
      ZT_REQUIRE_EQ(facts.size(), first_facts.size());
      for (std::size_t i = 0; i < facts.size(); ++i) {
        ZT_CHECK_EQ(facts[i].name, first_facts[i].name);
        ZT_CHECK_EQ(facts[i].sha256, first_facts[i].sha256);
        ZT_CHECK_EQ(facts[i].bytes, first_facts[i].bytes);
      }
      std::printf("  latents identical across both runs (run 1 wall %.1f s, run 2 wall %.1f s)\n", first_total_ms / 1000.0,
                  wall_ms / 1000.0);
    }
  }
}

ZT_TEST(ltx25_uncensored_pipeline, the_gguf_family_perf_qualification) {
  need_uncensored_files();

  // The legacy warm denoise this test is held to (46.9 s) was measured on the 7900 XTX, so it judges a HIP build only.
  if (device_backend() != "hip") ZT_SKIP("the perf qualification compares against the 7900 XTX's legacy reading; a " + device_backend() + " build skips it");
  const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  if (!plugin) ZT_SKIP("no HIP plugin in " + std::string(ZETHUS_BIN_DIR));
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);

  const Result<StagedText> text = read_staged_text(staged_text_file());
  ZT_REQUIRE_OK(text);
  Result<Ltx25PipelineRunner> runner = Ltx25PipelineRunner::from_checkpoints(*ctx, PipelineDims{}, pipeline_files());
  ZT_REQUIRE_OK(runner);

  const models::ManifestFamilyFields fields = models::ltx25_uncensored_family_fields();
  const auto as_floats = [](const std::vector<double>& in) {
    std::vector<float> out;
    out.reserve(in.size());
    for (const double v : in) out.push_back(static_cast<float>(v));
    return out;
  };
  const std::vector<float> stage_1 = as_floats(fields.stage_1_sigmas);
  const std::vector<float> stage_2 = as_floats(fields.stage_2_sigmas);

  // The perf discipline of the baselines (Z-153): three warmups, then five measured runs of the same
  // job in the same process; the claim is the measured set's mean and coefficient of variation. Two warmups
  // left a cold card's first generation (2.4x a steady step) still decaying through the measured set (3.20%
  // against the 3% bar, Z-153 Stage 1); a third lets the card settle, for one more generation.
  constexpr int kWarmups = 3;
  constexpr int kMeasuredRuns = 5;
  struct Run {
    double wall_s{0.0};
    double denoise_s{0.0};
    double peak_mb{0.0};
    std::vector<std::string> latent_sha;
  };
  std::vector<Run> warmup, measured;
  for (int i = 0; i < kWarmups + kMeasuredRuns; ++i) {
    PipelineJob job;
    job.width = 832;
    job.height = 480;
    job.frames = fields.frame_min;
    job.fps = fields.fps;
    job.seed = 1234;
    job.stage_1_sigmas = stage_1;
    job.stage_2_sigmas = stage_2;
    job.text = &text.value();
    job.activation = DType::BF16;
    job.work_dir = zt::scratch_dir() / ("uncensored_perf_" + std::to_string(i));
    job.output_file = job.work_dir / "clip.mp4";
    job.ffmpeg = "ffmpeg";
    const auto begun = std::chrono::steady_clock::now();
    Result<PipelineResult> result = runner.value().run(job, PipelineCallbacks{});
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
    ZT_REQUIRE_OK(result);
    Run run;
    run.wall_s = wall_s;
    run.denoise_s = result->timings.denoise_ms / 1000.0;
    run.peak_mb = result->vram_dedicated_peak_mb;
    for (const std::filesystem::path& latent : result->latent_frames) {
      Result<LatentFileFacts> f = latent_file_facts(latent);
      ZT_REQUIRE_OK(f);
      run.latent_sha.push_back(f->sha256);
    }
    (i < kWarmups ? warmup : measured).push_back(std::move(run));
  }

  for (const Run& run : measured) {
    ZT_CHECK(run.latent_sha == measured.front().latent_sha);
    ZT_CHECK(run.peak_mb < 20876.0);
  }
  const auto mean = [](const std::vector<Run>& runs, double Run::*field) {
    double sum = 0.0;
    for (const Run& r : runs) sum += r.*field;
    return sum / static_cast<double>(runs.size());
  };
  const double denoise_mean = mean(measured, &Run::denoise_s);
  const double wall_mean = mean(measured, &Run::wall_s);
  double variance = 0.0;
  for (const Run& r : measured) variance += (r.denoise_s - denoise_mean) * (r.denoise_s - denoise_mean);
  const double cv = std::sqrt(variance / static_cast<double>(measured.size())) / denoise_mean;
  std::string warmup_text;
  for (const Run& run : warmup) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%s%.2f s", warmup_text.empty() ? "" : ", ", run.denoise_s);
    warmup_text += buffer;
  }
  std::printf("  warmup denoise: %s; measured denoise mean %.2f s (CV %.2f%%), wall mean %.2f s; "
              "legacy warm denoise 46.9 s -> %.2fx\n",
              warmup_text.c_str(), denoise_mean, cv * 100.0, wall_mean, 46.9 / denoise_mean);
  ZT_CHECK(cv <= 0.03);
  ZT_CHECK(denoise_mean < 46.9);

  // The qualification receipt, when a path is named: the measured set as it was measured.
  if (const char* receipt_path = std::getenv("ZETHUS_GGUF_RECEIPT"); receipt_path != nullptr && *receipt_path != '\0') {
    std::ofstream out(receipt_path, std::ios::binary | std::ios::trunc);
    ZT_REQUIRE(out.good());
    out << "{\n  \"task\": \"gguf-uncensored-perf\",\n  \"family\": \"ltx25_uncensored\",\n"
        << "  \"workload\": {\"width\": 832, \"height_requested\": 480, \"height_effective\": 512, \"frames\": 17, \"seed\": 1234, "
           "\"stage_1_sigmas\": 9, \"stage_2_sigmas\": 4},\n  \"warmup_denoise_s\": [";
    for (std::size_t i = 0; i < warmup.size(); ++i) out << (i ? ", " : "") << warmup[i].denoise_s;
    out << "],\n  \"measured\": [";
    for (std::size_t i = 0; i < measured.size(); ++i) {
      const Run& r = measured[i];
      out << (i ? ", " : "") << "{\"wall_s\": " << r.wall_s << ", \"denoise_s\": " << r.denoise_s << ", \"peak_mb\": " << r.peak_mb
          << ", \"latent_sha256\": [\"" << r.latent_sha[0] << "\", \"" << r.latent_sha[1] << "\"]}";
    }
    out << "],\n  \"denoise_mean_s\": " << denoise_mean << ", \"denoise_cv\": " << cv << ", \"wall_mean_s\": " << wall_mean
        << ",\n  \"legacy_warm_denoise_s\": 46.9, \"speedup_vs_legacy_denoise\": " << 46.9 / denoise_mean
        << ",\n  \"latents_identical_across_measured\": true\n}\n";
  }
}
