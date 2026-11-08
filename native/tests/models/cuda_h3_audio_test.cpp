// The core's own MiniMax H3 audio VAE decoder (h3_audio_vae.hpp: dec_in_proj and the BigVGAN generator, in float32) on the GPU with the REAL checkpoint
// (MiniMax-H3-audio_vae_fp32.safetensors), run on a seeded latent and judged against what the engine's own audio VAE made of the same latent: a golden file
// (native/tools/h3_audio_golden.py writes Temp/golden/h3_audio_<name>.safetensors on the CPU; never committed): `latent` (float32, [1, 32, 2, T]) and the engine's
// `waveform` (float32, [2, T * 800], clamped to [-1, 1]).
//
// Inputs (a case without them is skipped before the device is touched):
//   the checkpoint                        minimax_h3/MiniMax-H3-audio_vae_fp32.safetensors under ZETHUS_CKPTS_DIR
//   the goldens                           h3_audio_beach.safetensors (required) and h3_audio_quiet.safetensors (a second, off the clamp) in ZETHUS_GOLDEN_DIR or Temp/golden/
//   ZETHUS_TEST_H3_AUDIO_BOUND            the largest relative L2 distance of the core's waveform from the engine's that passes (default 1e-4)
//
// What it asserts: the waveform is finite, inside [-1, 1] and not silent; it is the engine's within the bound, over both channels together and for each channel;
// a second decode on a fresh decoder gives the same bits; the stage the route runs (decode_audio_latent) gives the same bits as the decoder made by hand, and its
// trim is the first samples of the whole. It prints where the time goes.
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it skipped, never passed.
// The same source is built a second time as hip_h3_audio_test (ZETHUS_H3_TEST_HIP) with the AMD plugin for the context; the case is the same.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_audio_vae.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::strf;
using Clock = std::chrono::steady_clock;
using namespace zethus::h3::audio;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

#if defined(ZETHUS_H3_TEST_HIP)
#define ZETHUS_H3_TEST_PLUGIN "hip"
#else
#define ZETHUS_H3_TEST_PLUGIN "cuda"
#endif

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_H3_TEST_PLUGIN));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::filesystem::path need_audio_vae() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::h3::FileSpec& f : zethus::models::h3::fl2va_files()) {
    if (f.id != "audio_vae") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no audio_vae component");
}

// The golden of `name` (h3_audio_<name>.safetensors in ZETHUS_GOLDEN_DIR or Temp/golden/), or an empty path when it is not there.
std::filesystem::path golden_path(const char* name) {
  const char* dir = std::getenv("ZETHUS_GOLDEN_DIR");
  const std::filesystem::path path =
      (dir != nullptr && *dir != '\0' ? std::filesystem::path(dir) : std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden") / (std::string("h3_audio_") + name + ".safetensors");
  return std::filesystem::is_regular_file(path) ? path : std::filesystem::path();
}

double env_double(const char* name, double fallback) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !(value > 0.0)) zt::fatal(__FILE__, __LINE__, std::string(name) + " must be a positive number");
  return value;
}

struct Golden {
  std::vector<float> latent;    // [32][2][T]
  std::vector<float> waveform;  // [2][T * 800]
  std::uint32_t frames{0};
};

Golden read_golden(const std::filesystem::path& path) {
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const zethus::TensorInfo* latent = file.value().index().find("latent");
  const zethus::TensorInfo* wave = file.value().index().find("waveform");
  ZT_REQUIRE(latent != nullptr && wave != nullptr);
  ZT_REQUIRE(latent->dtype == DType::F32 && wave->dtype == DType::F32);
  ZT_REQUIRE_EQ(latent->rank, 4u);
  ZT_REQUIRE_EQ(wave->rank, 2u);
  Golden g;
  g.frames = static_cast<std::uint32_t>(latent->dims[3]);
  g.latent.resize(static_cast<std::size_t>(latent->element_count));
  ZT_REQUIRE_OK(file.value().copy_tensor_range(*latent, 0, std::as_writable_bytes(std::span(g.latent))));
  g.waveform.resize(static_cast<std::size_t>(wave->element_count));
  ZT_REQUIRE_OK(file.value().copy_tensor_range(*wave, 0, std::as_writable_bytes(std::span(g.waveform))));
  ZT_REQUIRE_EQ(wave->dims[1], static_cast<std::uint64_t>(g.frames) * 800);
  return g;
}

struct Distance {
  double rel_l2{0.0};
  double max_abs{0.0};
};

// The core's interleaved [samples, 2] against the engine's [2, samples]: channel `c` only (0 or 1), or both when c == 2.
Distance distance(const AudioResult& got, const Golden& golden, int c) {
  const std::size_t samples = got.samples;
  double diff = 0.0, norm = 0.0, worst = 0.0;
  for (int ch = 0; ch < 2; ++ch) {
    if (c != 2 && c != ch) continue;
    for (std::size_t t = 0; t < samples; ++t) {
      const double a = got.waveform[t * 2 + static_cast<std::size_t>(ch)];
      const double b = golden.waveform[static_cast<std::size_t>(ch) * samples + t];
      diff += (a - b) * (a - b);
      norm += b * b;
      worst = std::max(worst, std::fabs(a - b));
    }
  }
  return {norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff), worst};
}

// One golden: the decoder made by hand and the stage the route runs, against the engine's waveform.
void judge(zethus::host::Context& ctx, const std::filesystem::path& checkpoint, const char* name, const std::filesystem::path& golden_file, double bound) {
  const Golden golden = read_golden(golden_file);
  std::printf("H3 audio VAE decoder, float32, golden '%s', %u latent frames (%u samples a channel)\n", name, golden.frames, golden.frames * 800);

  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(checkpoint);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());
  const auto made_at = Clock::now();
  zethus::Result<H3AudioDecoder> decoder = H3AudioDecoder::create(ctx, h3_audio_vae_dims(), DType::F32, source);
  ZT_REQUIRE_OK(decoder);
  const double create_s = seconds_since(made_at);
  const zethus::Result<AudioResult> first = decoder.value().decode(golden.latent, golden.frames);
  ZT_REQUIRE_OK(first);
  const zethus::Result<AudioResult> warm = decoder.value().decode(golden.latent, golden.frames);
  ZT_REQUIRE_OK(warm);
  std::printf("  made in %.3f s; first decode %.3f s, second %.3f s\n", create_s, first->seconds, warm->seconds);

  ZT_REQUIRE_EQ(first->samples, golden.frames * 800u);
  std::size_t not_finite = 0, clamped = 0;
  double peak = 0.0;
  for (float v : first->waveform) {
    if (!std::isfinite(v)) ++not_finite;
    peak = std::max(peak, static_cast<double>(std::fabs(v)));
    if (std::fabs(v) >= 1.0F) ++clamped;
  }
  ZT_CHECK_EQ(not_finite, std::size_t{0});
  ZT_CHECK(peak <= 1.0);
  ZT_CHECK(peak > 1e-3);
  const Distance both = distance(*first, golden, 2);
  const Distance left = distance(*first, golden, 0);
  const Distance right = distance(*first, golden, 1);
  std::printf("  against the engine's waveform: both channels rel L2 %.4e (max abs %.4e), left %.4e, right %.4e (bound %.0e); %zu of %zu values at the clamp\n",
              both.rel_l2, both.max_abs, left.rel_l2, right.rel_l2, bound, clamped, first->waveform.size());
  if (!(both.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("'%s': the waveform is %.4e from the engine's, over the bound %.0e", name, both.rel_l2, bound));
  if (!(left.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("'%s': the left channel is %.4e from the engine's, over the bound %.0e", name, left.rel_l2, bound));
  if (!(right.rel_l2 <= bound)) zt::record_failure(__FILE__, __LINE__, strf("'%s': the right channel is %.4e from the engine's, over the bound %.0e", name, right.rel_l2, bound));
  ZT_CHECK(first->waveform.size() == warm->waveform.size() &&
           std::memcmp(first->waveform.data(), warm->waveform.data(), first->waveform.size() * sizeof(float)) == 0);

  // the stage the route runs makes the same waveform, and its trim is the first samples of the whole
  const auto stage_at = Clock::now();
  const zethus::Result<AudioResult> stage = decode_audio_latent(ctx, checkpoint, golden.latent, golden.frames);
  ZT_REQUIRE_OK(stage);
  std::printf("  the stage for a job (file opened, decoder made, decoded, memory given back): %.3f s\n", seconds_since(stage_at));
  ZT_CHECK(stage->waveform.size() == first->waveform.size() &&
           std::memcmp(stage->waveform.data(), first->waveform.data(), first->waveform.size() * sizeof(float)) == 0);
  const std::uint32_t keep = golden.frames * 800 - 1234;
  const zethus::Result<AudioResult> cut = decode_audio_latent(ctx, checkpoint, golden.latent, golden.frames, keep);
  ZT_REQUIRE_OK(cut);
  ZT_CHECK_EQ(cut->samples, keep);
  ZT_CHECK(cut->waveform.size() == static_cast<std::size_t>(keep) * 2 &&
           std::memcmp(cut->waveform.data(), first->waveform.data(), cut->waveform.size() * sizeof(float)) == 0);
}

}  // namespace

ZT_TEST(cuda_h3_audio, the_real_decoder_matches_the_engines_waveform_and_repeats) {
  const std::filesystem::path checkpoint = need_audio_vae();
  const std::filesystem::path beach = golden_path("beach");
  if (beach.empty()) ZT_SKIP("the golden file h3_audio_beach.safetensors is absent (run native/tools/h3_audio_golden.py)");
  const double bound = env_double("ZETHUS_TEST_H3_AUDIO_BOUND", 1e-4);
  zethus::host::Context ctx = cuda_context();
  judge(ctx, checkpoint, "beach", beach, bound);
  if (const std::filesystem::path quiet = golden_path("quiet"); !quiet.empty()) judge(ctx, checkpoint, "quiet", quiet, bound);
}
