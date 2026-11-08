// The distilled LTX 2.5 route end to end on the CUDA plugin: the real int8 (convrot) transformer, the connectors, the projection, both VAEs, the
// vocoder and the spatial upscaler through the pipeline runner, on the card, with the transformer streamed block by block through the copy
// stream (ABI 1.10) and the device memory counted by the plugin itself (ABI 1.16).
//
// What this is, and is not. It is a bring-up run of the whole route on a real device: the text conditioning is SYNTHETIC by default (the Gemma encoder
// runs outside the core, in the engine's Python worker), so there is no reference the latents or the clip can be held against, and nothing here says
// the picture is right. With ZETHUS_TEST_LTX_TEXT the conditioning is a real prompt's states, staged by the engine's own encoder: the clip is then
// prompt-driven and a person can judge it against the prompt, but there is still no reference to hold the latents against. What it holds is what
// can be held without one:
//   * the run succeeds (the runner itself refuses to export a decode with a non-finite pixel or sample, so a clip that exists is finite),
//   * the size comes out as the family rounds it, the clip has the frames asked for and is not empty, both stage latents are written,
//   * a second run of the same job gives byte-identical latents (the kernels and cuBLAS are deterministic on this cell, and the resident/stream
//     path changes no bytes),
//   * the device memory the plugin counts stays under what the card holds.
// The numbers it prints (phase times, seconds per step, the plugin's live and peak MB against the board's) are this machine's: an RTX 5070 Ti on
// a PCIe gen5 x4 link that also drives the desktop.
//
// Size and repetition come from the environment, so the same binary walks up from a first smoke to the HIP baseline's size without a rebuild:
//   ZETHUS_TEST_LTX_WIDTH / _HEIGHT / _FRAMES   (default 512 x 320, 17 frames: the family's smallest)
//                                               The pictures of a job (the pixel files below) are read and encoded at the SERVED size, as the job engine is handed it: a
//                                               multiple of 64 on both sides (the gateway asks for 832x480 and stages 832x512; the pipeline rounds a 480 up itself).
//   ZETHUS_TEST_LTX_RUNS                        (default 2: the repeat is the determinism gate)
//   ZETHUS_TEST_LTX_RESIDENT_MB                 (default 0: every pass streams every block)
//   ZETHUS_TEST_LTX_TEXT                        (default: the synthetic states below) a staged-text safetensors file as the gateway's hybrid
//                                               pre-stage writes it (hidden_states [tokens, 3840, 49] f32 + attention_mask), i.e. the
//                                               engine's own Gemma encoder's states for a real prompt; the determinism gate still applies
//   ZETHUS_TEST_LTX_GEMMA_IDS                   (default: unset) the prompt's token ids, comma separated (<bos> and the prompt's tokens, as gemma_tokens.py
//                                               makes them): the conditioning is then the CORE's own Gemma 4 encode of them (ltx25::encode_text_from_ids, the
//                                               call the job engine makes for a job that carries text_token_ids), before the runner is made. It wins over
//                                               ZETHUS_TEST_LTX_TEXT. The run prints "text conditioning ids: N ids, sha256 H" where the staged file's line would be.
//   ZETHUS_TEST_LTX_FIRST_FRAME_LATENT / _END_FRAME_LATENT
//                                               (default: unset, a job without pictures) the staged latent of the picture the clip is held at (the first
//                                               frame) and of the one it is guided by (the last frame): the safetensors the gateway's video encoder stages for
//                                               a job and the core's picture cache keeps (Temp/ipc_text_cache/<family>/<key>/first_frame_latent.safetensors and
//                                               last_frame_latent.safetensors). They are read the way the job engine reads them (ltx25::read_job_pictures) and the
//                                               run prints "first frame latent file: N bytes, sha256 H" (and "last frame ...") so that a judge can hold the digest
//                                               against the one the session recorded for the same picture. ZETHUS_TEST_LTX_PICTURE_STRENGTH is the strength both
//                                               are held at (default 1: through the whole denoise, as a job that names no denoising strength).
//   ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS / _END_FRAME_PIXELS
//                                               (default: unset) the same two pictures as prepared PIXELS (IPC 1.7: the safetensors backend/app/engine/picture_pixels.py
//                                               writes, float32 stage_1 [1, h/2, w/2, 3] and stage_2 [1, h, w, 3]; tools/ops/make_picture_pixels.py makes them from a
//                                               picture) in place of their staged latents: the core encodes them with its own video VAE encoder (ltx25::encode_job_pictures,
//                                               the call the job engine makes, after the runner is made and before the clip is run), and the run prints the stage's facts and the
//                                               digest of each file. A run's pictures come all by staged latents or all by prepared pixels (the job engine's door refuses the
//                                               mix: it encodes every picture of a job or none). The picture strength above applies to them too.
//   ZETHUS_TEST_LTX_SEED                        (default 1234)
//   ZETHUS_TEST_LTX_KEEP / _NAME                (default: nothing kept) a directory, and a file stem, the clip of the last run is copied to
// Skipped without the checkpoint files, the CUDA plugin, or the lease-gated runner.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../models/ltx25_vae_test_util.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_picture_stage.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

// The same source is the HIP twin of the harness (hip_ltx25_distilled_run_test): that target defines these three, the CUDA one takes the defaults.
#ifndef ZETHUS_RUN_BACKEND
#define ZETHUS_RUN_BACKEND "cuda"
#endif
#ifndef ZETHUS_RUN_LABEL
#define ZETHUS_RUN_LABEL "CUDA"
#endif
#ifndef ZETHUS_RUN_SUITE
#if defined(ZETHUS_RUN_TEST_UNCENSORED)
#define ZETHUS_RUN_SUITE cuda_ltx25_uncensored
#else
#define ZETHUS_RUN_SUITE cuda_ltx25_distilled
#endif
#endif
#define ZETHUS_RUN_TEST_(suite, name) ZT_TEST(suite, name)
#define ZETHUS_RUN_TEST(suite, name) ZETHUS_RUN_TEST_(suite, name)

namespace {

std::filesystem::path ckpts_root() { return models::checkpoint_root(ZETHUS_REPO_ROOT_DIR); }

// The family this build of the harness drives. The distilled route is the default; the same source built with ZETHUS_RUN_TEST_UNCENSORED=1 is
// cuda_ltx25_uncensored_run_test, the Q6_K GGUF family through the same pipeline runner and the same knobs (same text, same sizes, same repeat), so
// that its runs leave the receipts and logs a gateway session holds its jobs against, as the distilled harness's do.
#if defined(ZETHUS_RUN_TEST_UNCENSORED)
std::span<const models::ltx25::FileSpec> family_files() { return models::ltx25::uncensored_files(); }
models::ManifestFamilyFields family_fields() { return models::ltx25_uncensored_family_fields(); }
constexpr const char* kWorkDirStem = ZETHUS_RUN_BACKEND "_uncensored_run";
constexpr const char* kClipStem = "ltx25_uncensored";
#else
std::span<const models::ltx25::FileSpec> family_files() { return models::ltx25::distilled_files(); }
models::ManifestFamilyFields family_fields() { return models::ltx25_distilled_family_fields(); }
constexpr const char* kWorkDirStem = ZETHUS_RUN_BACKEND "_distilled_run";
constexpr const char* kClipStem = "ltx25_distilled";
#endif

constexpr const char* kNeeded[] = {"transformer", "text_embedding_projection", "video_connector", "audio_connector",
                                   "spatial_upscaler", "video_vae", "audio_vae", "vocoder"};

void need_distilled_files() {
  for (const models::ltx25::FileSpec& f : family_files()) {
    bool needed = false;
    for (const char* id : kNeeded) needed = needed || f.id == id;
    if (needed && !models::locate_checkpoint(ckpts_root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(ckpts_root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
}

ltx25::PipelineFiles pipeline_files() {
  ltx25::PipelineFiles files;
  const auto of = [&](std::string_view id) {
    for (const models::ltx25::FileSpec& f : family_files()) {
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

std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

// A staged-text file of synthetic hidden states: the pipeline conditions on them as it would on the Gemma encoder's, and the denoise that
// follows is the production one. Sixteen real tokens, front-padded by the reader to the engine's fixed length.
std::filesystem::path staged_text_file() {
  // a real prompt's states, staged by the engine's own encoder (ZETHUS_TEST_LTX_TEXT), instead of the stand-in below
  if (const char* real = std::getenv("ZETHUS_TEST_LTX_TEXT"); real != nullptr && *real != '\0') {
    std::printf("  text conditioning: the staged states of %s\n", real);
    return std::filesystem::path(real);
  }
  vae_test::Lcg rng(20261103);
  const std::uint32_t tokens = 16;
  const std::size_t n = static_cast<std::size_t>(tokens) * kTextSourceDim * kTextLayers;
  std::vector<float> values(n);
  for (float& v : values) v = static_cast<float>(rng.next() * 4.0);
  const std::vector<std::int64_t> mask_values(tokens, 1);
  std::vector<std::uint8_t> mask_bytes(mask_values.size() * 8);
  std::memcpy(mask_bytes.data(), mask_values.data(), mask_bytes.size());
  return vae_test::write_safetensors(
      ZETHUS_RUN_BACKEND "_distilled_staged_text.safetensors",
      {{"hidden_states", "F32", {tokens, kTextSourceDim, kTextLayers}, vae_test::f32_bytes(values)},
       {"attention_mask", "I64", {tokens}, mask_bytes}});
}

// ZETHUS_TEST_LTX_GEMMA_IDS: the prompt's token ids, when the conditioning is to be the core's own encode of them.
std::optional<std::vector<std::int32_t>> gemma_ids_from_environment() {
  const char* text = std::getenv("ZETHUS_TEST_LTX_GEMMA_IDS");
  if (text == nullptr || *text == '\0') return std::nullopt;
  std::vector<std::int32_t> ids;
  const char* p = text;
  while (*p != '\0') {
    char* end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p) zt::fatal(__FILE__, __LINE__, std::string("ZETHUS_TEST_LTX_GEMMA_IDS is not a list of integers near '") + p + "'");
    ids.push_back(static_cast<std::int32_t>(value));
    p = end;
    while (*p == ',' || *p == ' ') ++p;
  }
  if (ids.empty() || ids.size() > kGemmaMaxTokens) zt::fatal(__FILE__, __LINE__, "ZETHUS_TEST_LTX_GEMMA_IDS holds no ids or more than the encoder's window");
  return ids;
}

// The core's own text stage over `ids` with the family's text_encoder component (a skip when the checkpoint is not there).
Result<StagedText> gemma_conditioning(host::Context& ctx, const std::vector<std::int32_t>& ids) {
  std::filesystem::path encoder;
  for (const models::ltx25::FileSpec& f : family_files()) {
    if (f.id != "text_encoder") continue;
    const auto found = models::locate_checkpoint(ckpts_root(), f.path);
    if (!found) ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(ckpts_root()) + " (set ZETHUS_CKPTS_DIR)");
    encoder = *found;
  }
  if (encoder.empty()) zt::fatal(__FILE__, __LINE__, "the family has no component 'text_encoder'");
  Result<EncodedText> encoded = encode_text_from_ids(ctx, encoder, ids);
  if (!encoded) return std::move(encoded).take_error();
  std::printf("  text conditioning: the core's own Gemma 4 encode of %zu token ids (%.2f s: made %.2f, layers read and uploaded %.2f, run %.2f)\n", ids.size(),
              encoded->seconds, encoded->made_seconds, encoded->run.layer_load_seconds, encoded->run.layer_run_seconds);
  std::printf("  text conditioning ids: %zu ids, sha256 %s\n", ids.size(), text_token_ids_digest(ids).c_str());
  return std::move(encoded->staged);
}

std::vector<float> as_floats(const std::vector<double>& in) {
  std::vector<float> out;
  out.reserve(in.size());
  for (const double v : in) out.push_back(static_cast<float>(v));
  return out;
}

// Size and SHA-256 of a whole file as it lies on disk, so a run that conditions on a staged-text file records WHICH states it was given.
bool file_digest(const std::filesystem::path& path, std::uint64_t& bytes, std::string& hex) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  Sha256 hash;
  bytes = 0;
  std::array<char, 1 << 16> buffer;
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize got = in.gcount();
    if (got <= 0) break;
    hash.update(buffer.data(), static_cast<std::size_t>(got));
    bytes += static_cast<std::uint64_t>(got);
  }
  hex = digest_hex(hash.finish());
  return !in.bad();
}

}  // namespace

#if defined(ZETHUS_RUN_TEST_UNCENSORED)
ZETHUS_RUN_TEST(ZETHUS_RUN_SUITE, the_uncensored_route_runs_on_the_card_and_repeats_bit_for_bit) {
#else
ZETHUS_RUN_TEST(ZETHUS_RUN_SUITE, the_distilled_route_runs_on_the_card_and_repeats_bit_for_bit) {
#endif
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  need_distilled_files();

  const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_RUN_BACKEND));
  if (!plugin) ZT_SKIP("no " ZETHUS_RUN_LABEL " plugin in " + std::string(ZETHUS_BIN_DIR) + ": " + plugin.error().message);
  Result<host::Context> ctx = plugin.value().create_context(0);
  if (!ctx) ZT_SKIP("the " ZETHUS_RUN_LABEL " plugin made no context: " + ctx.error().message);
  const auto info = ctx.value().info();
  ZT_REQUIRE_OK(info);
  std::printf("  device: %s (%s), %.0f MiB total, %.0f MiB free before the run\n", info.value().device_name.c_str(),
              info.value().architecture.c_str(), static_cast<double>(info.value().total_memory_bytes) / (1 << 20),
              static_cast<double>(info.value().free_memory_bytes) / (1 << 20));

  const std::optional<std::vector<std::int32_t>> gemma_ids = gemma_ids_from_environment();
  Result<StagedText> text = Error{};
  if (gemma_ids) {
    text = gemma_conditioning(*ctx, *gemma_ids);
  } else {
    const std::filesystem::path text_path = staged_text_file();
    std::uint64_t text_bytes = 0;
    std::string text_sha;
    ZT_REQUIRE(file_digest(text_path, text_bytes, text_sha));
    std::printf("  text conditioning file: %llu bytes, sha256 %s\n", static_cast<unsigned long long>(text_bytes), text_sha.c_str());
    text = read_staged_text(text_path);
  }
  ZT_REQUIRE_OK(text);

  const auto load_began = std::chrono::steady_clock::now();
  Result<Ltx25PipelineRunner> runner = Ltx25PipelineRunner::from_checkpoints(*ctx, PipelineDims{}, pipeline_files());
  ZT_REQUIRE_OK(runner);
  std::printf("  the runner was built in %.1f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - load_began).count());

  const models::ManifestFamilyFields fields = family_fields();
  const std::vector<float> stage_1 = as_floats(fields.stage_1_sigmas);
  const std::vector<float> stage_2 = as_floats(fields.stage_2_sigmas);

  const std::uint32_t width = env_u32("ZETHUS_TEST_LTX_WIDTH", 512);
  const std::uint32_t height = env_u32("ZETHUS_TEST_LTX_HEIGHT", 320);
  const std::uint32_t frames = env_u32("ZETHUS_TEST_LTX_FRAMES", fields.frame_min);
  const std::uint32_t runs = std::max<std::uint32_t>(1, env_u32("ZETHUS_TEST_LTX_RUNS", 2));
  const std::uint32_t resident_mb = env_u32("ZETHUS_TEST_LTX_RESIDENT_MB", 0);
  std::printf("  job: %ux%u, %u frames, %zu + %zu steps, resident budget %u MB, %u run(s)\n", width, height, frames, stage_1.size() - 1,
              stage_2.size() - 1, resident_mb, runs);

  // The pictures, read once the way the job engine reads them: the conditions' spans point into this object, which outlives every run below.
  const auto picture_path = [](const char* name) -> std::optional<std::filesystem::path> {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return std::nullopt;
    return std::filesystem::path(value);
  };
  const std::optional<std::filesystem::path> first_latent = picture_path("ZETHUS_TEST_LTX_FIRST_FRAME_LATENT");
  const std::optional<std::filesystem::path> end_latent = picture_path("ZETHUS_TEST_LTX_END_FRAME_LATENT");
  const std::optional<std::filesystem::path> first_pixels_file = picture_path("ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS");
  const std::optional<std::filesystem::path> end_pixels_file = picture_path("ZETHUS_TEST_LTX_END_FRAME_PIXELS");
  const bool core_pictures = first_pixels_file.has_value() || end_pixels_file.has_value();
  if (core_pictures && (first_latent || end_latent))
    zt::fatal(__FILE__, __LINE__, "a run's pictures come all by staged latents or all by prepared pixels (the core encodes every picture of a job or none)");
  double picture_strength = 1.0;
  if (const char* strength_text = std::getenv("ZETHUS_TEST_LTX_PICTURE_STRENGTH"); strength_text != nullptr && *strength_text != '\0') {
    char* end = nullptr;
    picture_strength = std::strtod(strength_text, &end);
    if (end == strength_text || *end != '\0')
      zt::fatal(__FILE__, __LINE__, std::string("ZETHUS_TEST_LTX_PICTURE_STRENGTH is not a number: '") + strength_text + "'");
  }
  const struct {
    const char* label;
    const std::optional<std::filesystem::path>& path;
  } picture_files[] = {{"first frame latent file", first_latent}, {"last frame latent file", end_latent},
                       {"first frame pixels file", first_pixels_file}, {"last frame pixels file", end_pixels_file}};
  for (const auto& file : picture_files) {
    if (!file.path) continue;
    std::uint64_t bytes = 0;
    std::string sha;
    ZT_REQUIRE(file_digest(*file.path, bytes, sha));
    std::printf("  %s: %llu bytes, sha256 %s\n", file.label, static_cast<unsigned long long>(bytes), sha.c_str());
  }
  // The pictures path takes the served size, the one the job engine is handed (ipc_engine refuses a size that is not a multiple of 64): the gateway stages the pixels at
  // 832x512 for a job that asked for 832x480, and the pipeline rounds a 480 up itself (job_latent_extent), so the staged pixels and the encoder are judged against the
  // size they were made for, not the size the environment names. (Found on the card: a job of 832x480 was refused, 'stage_1 is [256, 416, 3] and this job's stage is [240, 416, 3]'.)
  const std::uint32_t served_width = (width + 63) / 64 * 64;
  const std::uint32_t served_height = (height + 63) / 64 * 64;
  Result<JobPictures> pictures = Error{};
  if (core_pictures) {
    // IPC 1.7, as the job engine does it: the pixel files are read first (a file that does not fit is refused by name before the device is touched), then the core's own
    // video VAE encoder makes the pictures' latents on this context, and gives its device memory back before the clip is run.
    std::optional<PicturePixels> first_pixels;
    std::optional<PicturePixels> last_pixels;
    if (first_pixels_file) {
      Result<PicturePixels> read = read_staged_pixels(*first_pixels_file, served_height, served_width);
      ZT_REQUIRE_OK(read);
      first_pixels = std::move(read).value();
    }
    if (end_pixels_file) {
      Result<PicturePixels> read = read_staged_pixels(*end_pixels_file, served_height, served_width);
      ZT_REQUIRE_OK(read);
      last_pixels = std::move(read).value();
    }
    PictureStageFacts picture_facts;
    pictures = encode_job_pictures(*ctx, pipeline_files().video_vae, DType::BF16, first_pixels, last_pixels, served_width, served_height, frames, PipelineDims{}.joint.video.in_channels,
                                   picture_strength, {}, &picture_facts);
    ZT_REQUIRE_OK(pictures);
    std::printf("  core pictures: %u picture(s) encoded by the core's own video VAE encoder (%s activations), weights %.0f MiB, made in %.2f s, whole stage %.2f s\n",
                picture_facts.pictures, picture_facts.activation == DType::BF16 ? "bf16" : "other", static_cast<double>(picture_facts.weight_bytes) / (1 << 20),
                picture_facts.made_seconds, picture_facts.seconds);
    if (picture_facts.first) std::printf("  core pictures: first frame encoded at stage 1 in %.3f s, at stage 2 in %.3f s\n", picture_facts.first->stage_1_seconds, picture_facts.first->stage_2_seconds);
    if (picture_facts.last) std::printf("  core pictures: last frame encoded at stage 1 in %.3f s, at stage 2 in %.3f s\n", picture_facts.last->stage_1_seconds, picture_facts.last->stage_2_seconds);
  } else {
    pictures = read_job_pictures(first_latent, end_latent, width, height, frames, PipelineDims{}.joint.video.in_channels, picture_strength);
    ZT_REQUIRE_OK(pictures);
  }
  if (!pictures.value().conditions.empty())
    std::printf("  first frame: held at latent frame %u, strength %g\n", pictures.value().conditions.front().latent_frame, pictures.value().conditions.front().strength);
  if (!pictures.value().keyframes.empty())
    std::printf("  last frame: guided at pixel frame %u, strength %g\n", pictures.value().keyframes.front().pixel_frame, pictures.value().keyframes.front().strength);

  std::vector<LatentFileFacts> first_facts;
  for (std::uint32_t run_no = 0; run_no < runs; ++run_no) {
    PipelineJob job;
    job.width = width;
    job.height = height;
    job.frames = frames;
    job.fps = fields.fps;
    job.seed = env_u32("ZETHUS_TEST_LTX_SEED", 1234);
    job.stage_1_sigmas = stage_1;
    job.stage_2_sigmas = stage_2;
    job.text = &text.value();
    job.activation = DType::BF16;
    job.work_dir = zt::scratch_dir() / (kWorkDirStem + std::to_string(run_no + 1));
    job.output_file = job.work_dir / "clip.mp4";
    job.ffmpeg = "ffmpeg";
    job.resident_budget_mb = resident_mb;
    job.conditions = pictures.value().conditions;
    job.keyframes = pictures.value().keyframes;

    const auto begun = std::chrono::steady_clock::now();
    const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(); };
    double vram_peak = 0.0, counted_live_peak = 0.0, counted_peak = 0.0;
    std::vector<double> step_seconds;
    PipelineCallbacks callbacks;
    callbacks.phase = [&](const char* name) { std::printf("    [%7.1f s] phase %s\n", since(), name); };
    callbacks.step = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double seconds) {
      step_seconds.push_back(seconds);
      std::printf("    [%7.1f s] pass %u step %u/%u: %.2f s\n", since(), pass_no, step, total, seconds);
    };
    callbacks.vram = [&](double mb) { vram_peak = std::max(vram_peak, mb); };
    callbacks.device_memory = [&](const DeviceMemorySample& sample) {
      counted_live_peak = std::max(counted_live_peak, sample.live_mb);
      counted_peak = std::max(counted_peak, sample.peak_mb);
    };

    const StageLayerCounts layers_before = stage_layer_counts();
    Result<PipelineResult> result = runner.value().run(job, callbacks);
    const StageLayerCounts layers_after = stage_layer_counts();
    const double wall_s = since();
    if (!result) zt::fatal(__FILE__, __LINE__, "run " + std::to_string(run_no + 1) + " failed: " + result.error().message);

    // The family rounds a size to its snap; a size that is already on it comes back as asked.
    const std::uint32_t snap = fields.size_snap != 0 ? fields.size_snap : 1;
    ZT_CHECK_EQ(result->width_out % snap, 0u);
    ZT_CHECK_EQ(result->height_out % snap, 0u);
    ZT_CHECK_EQ(result->frames_out, frames);
    ZT_CHECK(result->file_size_bytes > 0);
    ZT_CHECK(std::filesystem::exists(result->output_file));
    ZT_REQUIRE_EQ(result->latent_frames.size(), 2u);
    ZT_CHECK(result->audio_samples > 0);
    std::printf("  run %u: %ux%u, %u frames, %llu bytes of clip, %u audio samples; wall %.1f s (cold %.1f, text %.1f, denoise %.1f, vae %.1f, "
                "audio %.1f, export %.1f)\n",
                run_no + 1, result->width_out, result->height_out, result->frames_out,
                static_cast<unsigned long long>(result->file_size_bytes), result->audio_samples, wall_s, result->timings.cold_load_ms / 1000.0,
                result->timings.text_encode_ms / 1000.0, result->timings.denoise_ms / 1000.0, result->timings.vae_decode_ms / 1000.0,
                result->timings.audio_vocoder_ms / 1000.0, result->timings.export_ms / 1000.0);
    // The form the transformer's linears were held in, as the job result of the same job on the core says it (result.ltx_layers): a session's receipt and this log
    // then name the same numerics.
    std::printf("  run %u: stage layers: int8 rows %llu, decoded %llu\n", run_no + 1, static_cast<unsigned long long>(layers_after.int8_rows - layers_before.int8_rows),
                static_cast<unsigned long long>(layers_after.decoded - layers_before.decoded));
    if (!step_seconds.empty()) {
      const double total = std::accumulate(step_seconds.begin(), step_seconds.end(), 0.0);
      std::printf("  run %u: %zu steps, %.2f s each on average (min %.2f, max %.2f); resident blocks %u (%.0f MB)\n", run_no + 1, step_seconds.size(),
                  total / static_cast<double>(step_seconds.size()), *std::min_element(step_seconds.begin(), step_seconds.end()),
                  *std::max_element(step_seconds.begin(), step_seconds.end()), result->blocks_resident, result->vram_resident_blocks_mb);
    }
    const double board_peak = std::max(vram_peak, result->vram_dedicated_peak_mb);
    std::printf("  run %u: device memory: the plugin counted a peak of %.0f MB (live at most %.0f MB in the samples); the board's own reading "
                "peaked at %.0f MB\n",
                run_no + 1, counted_peak, counted_live_peak, board_peak);
    // What the plugin counts can never exceed what the card holds; and the card's reading includes the desktop and the context, so it is larger.
    ZT_CHECK(counted_peak > 0.0);
    ZT_CHECK(counted_peak <= static_cast<double>(info.value().total_memory_bytes) / (1 << 20));

    std::vector<LatentFileFacts> facts;
    for (const std::filesystem::path& latent : result->latent_frames) {
      Result<LatentFileFacts> f = latent_file_facts(latent);
      ZT_REQUIRE_OK(f);
      std::printf("  run %u: %s: %llu bytes, sha256 %s\n", run_no + 1, f.value().name.c_str(), static_cast<unsigned long long>(f.value().bytes),
                  f.value().sha256.c_str());
      facts.push_back(std::move(f).value());
    }
    if (run_no == 0) {
      first_facts = facts;
    } else {
      ZT_REQUIRE_EQ(facts.size(), first_facts.size());
      for (std::size_t i = 0; i < facts.size(); ++i) {
        ZT_CHECK_EQ(facts[i].name, first_facts[i].name);
        ZT_CHECK_EQ(facts[i].sha256, first_facts[i].sha256);
        ZT_CHECK_EQ(facts[i].bytes, first_facts[i].bytes);
      }
      std::printf("  latents identical across run 1 and run %u\n", run_no + 1);
    }

    // Keep the clip of the last run, with the numbers that made it, where the caller can open it (the build tree's scratch is not a place to look).
    if (run_no + 1 == runs) {
      const char* keep = std::getenv("ZETHUS_TEST_LTX_KEEP");
      if (keep != nullptr && *keep != '\0') {
        const char* stem_env = std::getenv("ZETHUS_TEST_LTX_NAME");
        const std::string stem = (stem_env != nullptr && *stem_env != '\0') ? stem_env : kClipStem;
        std::error_code ec;
        std::filesystem::create_directories(keep, ec);
        const std::filesystem::path target = std::filesystem::path(keep) / (stem + ".mp4");
        std::filesystem::copy_file(result->output_file, target, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
          std::printf("  could not keep the clip at %s: %s\n", target.string().c_str(), ec.message().c_str());
        } else {
          std::printf("  clip kept at %s (%llu bytes)\n", target.string().c_str(), static_cast<unsigned long long>(result->file_size_bytes));
        }
      }
    }
  }
}
