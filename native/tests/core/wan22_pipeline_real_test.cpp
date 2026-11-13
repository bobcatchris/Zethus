// Z-832: the full 14B Wan 2.2 pipeline against the real checkpoints, under the GPU lease.
//
// This is the qualification leg the card's gates hang on: the production geometry of the legacy
// baseline (640x384, 17 frames, 16 steps, seed 424242, the baseline prompt and its exact start
// picture), the real quanto int8 experts, the real UMT5-XXL encoder and the real Wan2.1 VAE,
// through the same Wan22PipelineRunner the IPC engine drives. What it proves by running it:
// the streamed dual-expert pass runs all 16 steps inside the Profile 4 ceiling, the muxed MP4
// decodes to exactly the requested frames, and a cancel mid-denoise lands inside the 250 ms
// law. Speed against the 140.51 s legacy baseline is printed for the receipt to judge; the
// noise is the legacy torch stream (wan22_noise.hpp), so a later golden can diff the video.
//
// Skips without the checkpoints or the lease: catalogue machines and CPU CI never load 14B.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/wan22_pipeline.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/models/wan22.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace pipe = zethus::wan22;

namespace {

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }
std::filesystem::path data_file(const char* name) { return repo_file("native/tests/data") / name; }

host::Context real_context() {
#ifdef ZETHUS_WAN22_HIP_REAL
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held");
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, backend));
  ZT_REQUIRE_OK(p);
  auto c = p->create_context();
  ZT_REQUIRE_OK(c);
  return std::move(c).value();
}

bool ffmpeg_available() {
#ifdef _WIN32
  return std::system("ffmpeg -version >NUL 2>&1") == 0;
#else
  return std::system("ffmpeg -version >/dev/null 2>&1") == 0;
#endif
}

// The real checkpoints, or nothing: the family's own file table resolved under the repo's root.
bool real_files(pipe::PipelineFiles& files) {
  const std::filesystem::path root = models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const models::wan22::FileSpec& f : models::wan22::files()) {
    const auto located = models::locate_checkpoint(root, f.path);
    if (!located) return false;
    if (f.id == std::string_view("high")) files.high_expert = *located;
    if (f.id == std::string_view("low")) files.low_expert = *located;
    if (f.id == std::string_view("text_encoder")) files.text_encoder = *located;
  }
  const auto vae = models::locate_checkpoint(root, "Wan2.1_VAE.safetensors");
  if (!vae) return false;
  files.vae = *vae;
  return true;
}

struct RealInputs {
  std::vector<std::int64_t> positive_ids, negative_ids;
  std::vector<std::uint8_t> positive_mask, negative_mask;
  models::wan22::VaeTensor image;  // [3,1,H,W] in [-1,1]
};

RealInputs baseline_inputs() {
  RealInputs in;
  {
    std::ifstream in_stream(data_file("wan22_real_tokens.json"), std::ios::binary);
    ZT_REQUIRE(in_stream.good());
    const std::string text((std::istreambuf_iterator<char>(in_stream)), std::istreambuf_iterator<char>());
    Result<json::Value> doc = json::parse(text);
    ZT_REQUIRE_OK(doc);
    const auto ids = [&](const char* key) {
      std::vector<std::int64_t> out;
      for (const json::Value& v : doc->find(key)->as_array()) out.push_back(std::stoll(v.as_number().text));
      return out;
    };
    const auto mask = [&](const char* key) {
      std::vector<std::uint8_t> out;
      for (const json::Value& v : doc->find(key)->as_array()) out.push_back(static_cast<std::uint8_t>(v.as_number().u64));
      return out;
    };
    in.positive_ids = ids("positive_ids");
    in.positive_mask = mask("positive_mask");
    in.negative_ids = ids("negative_ids");
    in.negative_mask = mask("negative_mask");
    ZT_REQUIRE_EQ(in.positive_ids.size(), std::size_t{512});
    ZT_REQUIRE_EQ(in.negative_ids.size(), std::size_t{512});
  }
  {
    auto file = SafetensorsFile::open(data_file("wan22_real_image.safetensors"));
    ZT_REQUIRE_OK(file);
    const TensorInfo* pixels = file->index().find("pixel_values");
    ZT_REQUIRE(pixels != nullptr && pixels->dtype == DType::F32 && pixels->rank == 4);
    ZT_REQUIRE_EQ(pixels->dims[0], 1ll);
    ZT_REQUIRE_EQ(pixels->dims[1], 3ll);
    ZT_REQUIRE_EQ(pixels->dims[2], 384ll);
    ZT_REQUIRE_EQ(pixels->dims[3], 640ll);
    auto bytes = file->tensor_bytes(*pixels);
    ZT_REQUIRE_OK(bytes);
    in.image.shape = {3, 1, 384, 640};
    in.image.values.resize(3ull * 384 * 640);
    std::memcpy(in.image.values.data(), bytes->data(), in.image.values.size() * sizeof(float));
  }
  return in;
}

pipe::PipelineJob baseline_job(const std::string& tag) {
  pipe::PipelineJob job;
  job.width = 640;
  job.height = 384;
  job.frames = 17;
  job.fps = 16.0;
  job.seed = 424242;
  job.sampler.steps = 16;
  job.work_dir = zt::scratch_dir() / (tag + "_work");
  job.output_file = zt::scratch_dir() / (tag + ".mp4");
  return job;
}

}  // namespace

ZT_TEST(wan22_real, the_full_14b_pipeline_runs_the_legacy_geometry) {
  if (!ffmpeg_available()) ZT_SKIP("ffmpeg is not on this machine");
  pipe::PipelineFiles files;
  if (!real_files(files)) ZT_SKIP("the wan22 14B checkpoints are not under this repo's root");
  const RealInputs inputs = baseline_inputs();

  auto ctx = real_context();
  const auto build_begun = std::chrono::steady_clock::now();
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, files);
  ZT_REQUIRE_OK(runner);
  const double build_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_begun).count();

  pipe::PipelineJob job = baseline_job("wan22_real_full");
  job.image = inputs.image;
  job.prompt_ids = inputs.positive_ids;
  job.prompt_mask = inputs.positive_mask;
  job.negative_ids = inputs.negative_ids;
  job.negative_mask = inputs.negative_mask;

  std::vector<std::string> phases;
  std::vector<double> step_seconds;
  double vram_peak = 0.0;
  pipe::PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) { phases.emplace_back(name); };
  callbacks.step = [&](std::uint32_t, std::uint32_t, double seconds) { step_seconds.push_back(seconds); };
  callbacks.vram = [&](double dedicated_mb) { vram_peak = std::max(vram_peak, dedicated_mb); };

  auto result = runner->run(job, callbacks);
  ZT_REQUIRE_OK(result);
  ZT_CHECK_EQ(result->frames_out, 17u);
  ZT_CHECK_EQ(result->width_out, 640u);
  ZT_CHECK_EQ(result->height_out, 384u);
  ZT_CHECK_EQ(result->file_size_bytes > 0, true);
  ZT_CHECK_EQ(step_seconds.size(), std::size_t{16});
  ZT_CHECK(vram_peak <= 20876.0);

  const auto& t = result->timings;
  std::printf("[wan22-real] build_ms %.1f total_ms %.1f text_encode %.1f image_encode %.1f denoise %.1f "
              "vae_decode %.1f export %.1f vram_dedicated_peak_mb %.1f\n",
              build_ms, t.total_ms, t.text_encode_ms, t.image_encode_ms, t.denoise_ms, t.vae_decode_ms,
              t.export_ms, result->vram_dedicated_peak_mb);
  for (std::size_t i = 0; i < step_seconds.size(); ++i)
    std::printf("[wan22-real] step %zu %.3f s\n", i + 1, step_seconds[i]);
  std::printf("[wan22-real] legacy baseline 140.51 s; this run %.2f s (%.2fx)\n", t.total_ms / 1000.0,
              140.51 / (t.total_ms / 1000.0));
  std::printf("[wan22-real] resident active=%d bytes=%llu activations=%llu streamed=%llu\n",
              result->resident.resident_active ? 1 : 0,
              static_cast<unsigned long long>(result->resident.resident_bytes),
              static_cast<unsigned long long>(result->resident.resident_activations),
              static_cast<unsigned long long>(result->resident.streamed_activations));

  const std::vector<std::string> expected{"text_encode", "image_encode", "denoise", "vae_decode", "export", "done"};
  ZT_CHECK_EQ(phases.size(), expected.size());

  const std::filesystem::path decoded = job.work_dir / "decoded.rgb24";
  const std::vector<std::string> decode_args{"-y", "-i", job.output_file.string(), "-f", "rawvideo",
                                             "-pix_fmt", "rgb24", decoded.string()};
  ZT_REQUIRE_OK(ltx25::run_mux_program(job.ffmpeg, decode_args, nullptr, std::chrono::seconds(60)));
  ZT_CHECK_EQ(std::filesystem::file_size(decoded), 17ull * 384 * 640 * 3);
  std::error_code ec;
  std::filesystem::remove(decoded, ec);
  std::filesystem::remove(job.output_file, ec);
}

ZT_TEST(wan22_real, a_cancel_mid_denoise_lands_inside_the_law) {
  pipe::PipelineFiles files;
  if (!real_files(files)) ZT_SKIP("the wan22 14B checkpoints are not under this repo's root");
  const RealInputs inputs = baseline_inputs();

  auto ctx = real_context();
  auto runner = pipe::Wan22PipelineRunner::from_checkpoints(ctx, files);
  ZT_REQUIRE_OK(runner);

  pipe::PipelineJob job = baseline_job("wan22_real_cancel");
  job.image = inputs.image;
  job.prompt_ids = inputs.positive_ids;
  job.prompt_mask = inputs.positive_mask;
  job.negative_ids = inputs.negative_ids;
  job.negative_mask = inputs.negative_mask;

  std::chrono::steady_clock::time_point cancelled_at{};
  std::uint32_t seen_steps = 0;
  pipe::PipelineCallbacks callbacks;
  callbacks.step = [&](std::uint32_t step, std::uint32_t, double) {
    seen_steps = std::max(seen_steps, step);
    if (step >= 3 && cancelled_at.time_since_epoch().count() == 0) cancelled_at = std::chrono::steady_clock::now();
  };
  callbacks.cancelled = [&] { return cancelled_at.time_since_epoch().count() != 0; };

  auto result = runner->run(job, callbacks);
  const auto answered_at = std::chrono::steady_clock::now();
  ZT_REQUIRE(!result);
  ZT_CHECK_EQ(result.error().code, Errc::Cancelled);
  ZT_CHECK(seen_steps >= 3);
  ZT_REQUIRE(cancelled_at.time_since_epoch().count() != 0);
  const double latency_ms =
      std::chrono::duration<double, std::milli>(answered_at - cancelled_at).count();
  std::printf("[wan22-real] cancel raised after step %u; answered %.1f ms later\n", seen_steps, latency_ms);
  ZT_CHECK(latency_ms < 250.0);
  std::error_code ec;
  std::filesystem::remove(job.output_file, ec);
}
