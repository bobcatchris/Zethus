// Support for the tests that run the LTX 2.5 audio decoder with the REAL checkpoint file (ltx-2.5-22b_audio_vae_bf16.safetensors) and
// compare every stage against the golden tensors the engine's own AudioDecoder produced (native/tools/ltx_audio_vae_golden.py). Shared by
// the host-reference test and the device test, so both judge by the same rules.
//
// The input is a seeded normal latent of 6 frames (6 tokens of 128 values, 8 channels x 16 mel positions; a labelled test input, not a
// sampler result); it decodes to 21 x 64 mel bins of 2 channels. The golden holds the latent, the un-normalised latent, the output of
// conv_in, of the two middle blocks, of every residual block and upsample of the three levels (up2_0 ... up0_2), of the PixelNorm + SiLU
// ("act"), of conv_out and the spectrogram ("final"), in float32, and the engine's own bfloat16 spectrogram. Its summary (committed) holds
// the engine's own noise per stage: float32 against float64 and bfloat16 against float32.
//
// The rules are the video decoder's, written down before any native number of this decoder was looked at (the stage rules shared with
// the block and connector goldens, with the engine's own noise taking the place of their fixed floors where this decoder's stages differ):
//
//   float32, teacher-forced   each step run alone from the engine's own input (step 0 from the engine's un-normalised latent, step i from
//                             the engine's output of step i - 1): relative L2 <= max(2e-5, 3 * the engine's own float32-vs-float64 error
//                             of that stage) and largest absolute error <= 1e-4 * the stage's peak (the engine's own float32 error is
//                             at most 3.1e-7 relative, so the bound is 65 times above it)
//   float32, free-running     the whole decode from the latent, every stage from what the native steps before it produced: relative
//                             L2 <= max(1.5e-4, 3 * the engine's float32-vs-float64 error of that stage)
//   bfloat16                  the whole decode in bfloat16, every stage against the float32 golden: relative L2 <= max(3 * the engine's
//                             own bfloat16-vs-float32 error of that stage, 2e-3)
//
// The un-normalised latent (the decoder's first operation) is judged by the float32 rule of its own in the float32 cases.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_audio_vae.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace golden::audio_vae {

inline constexpr const char* kName = "ltx25_audio_vae_t6";
inline constexpr const char* kSchema = "zethus.native.ltx_audio_vae_golden/1";
inline constexpr const char* kSummary = "ltx25_audio_vae_golden.json";
inline constexpr const char* kTool = "native/tools/ltx_audio_vae_golden.py";
inline constexpr std::uint32_t kFrames = 6;
inline constexpr zethus::ltx25::AudioExtent kSpectrogram{21, 64};  // 4 * 6 - 3 rows, 64 mel bins

inline constexpr double kStrictRelL2 = 2e-5;          // the stage rule, shared with the block goldens
inline constexpr double kStrictMaxAbsOfPeak = 1e-4;
inline constexpr double kChainRelL2 = 1.5e-4;         // free-running float32
inline constexpr double kNoiseMultiple = 3.0;         // times the engine's own noise, float32 and bfloat16 alike
inline constexpr double kBf16Floor = 2e-3;

// The checkpoint of the decoder, or a skip of the calling case.
inline std::filesystem::path need_checkpoint() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != "audio_vae") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no component 'audio_vae'");
}

// The golden tensors of the decoder, as float32.
class File {
 public:
  File() {
    path_ = golden_dir() / (std::string(kName) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + kTool + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* schema = file_->index().find_metadata("schema");
    ZT_REQUIRE(schema != nullptr);
    ZT_REQUIRE_EQ(*schema, std::string(kSchema));
    const std::string* frames = file_->index().find_metadata("latent_frames");
    ZT_REQUIRE(frames != nullptr);
    ZT_REQUIRE_EQ(*frames, std::to_string(kFrames));
  }

  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }

  std::vector<float> get(const std::string& name) const {
    const zethus::TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    zethus::Result<std::span<const std::byte>> bytes = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<float> out(static_cast<std::size_t>(info->element_count));
    if (info->dtype == zethus::DType::F32) {
      std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(float));
    } else if (info->dtype == zethus::DType::BF16) {
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, bytes.value().data() + 2 * i, sizeof h);
        out[i] = zethus::bf16_to_f32(h);
      }
    } else {
      zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is neither float32 nor bfloat16");
    }
    return out;
  }

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// The engine's own noise per stage from the committed summary: `group` is "engine_f32_vs_f64" or "engine_bf16_vs_f32".
inline std::map<std::string, double> engine_noise(const char* group) {
  std::map<std::string, double> out;
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / kSummary;
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " is missing");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(kName);
  ZT_REQUIRE(entry != nullptr);
  const zethus::json::Value* noise = entry->find(group);
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const zethus::json::Member& stage : noise->as_object()) {
    const zethus::json::Value* rel = stage.value.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out[stage.key] = rel->as_number().f64;
  }
  return out;
}

inline double noise_of(const std::map<std::string, double>& noise, const std::string& stage) {
  const auto found = noise.find(stage);
  if (found == noise.end()) zt::fatal(__FILE__, __LINE__, "the committed summary has no noise for the stage '" + stage + "'");
  return found->second;
}

// How one stage is judged: relative L2 always; the largest absolute error against a share of the peak when `abs_of_peak` is not zero.
struct Rule {
  double rel_l2;
  double abs_of_peak{0.0};
};

// Judges one stage, prints its line and records a failure when it is outside the rule. Returns whether it passed.
inline bool judge(const std::string& label, const std::vector<float>& got, const std::vector<float>& want, const Rule& rule) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, zethus::strf("%s has %zu values, the golden %zu", label.c_str(), got.size(), want.size()));
    return false;
  }
  const Distance d = distance(got, want);
  const double bound_abs = rule.abs_of_peak * d.peak;
  const bool ok = d.rel_l2 <= rule.rel_l2 && (rule.abs_of_peak == 0.0 || d.max_abs <= bound_abs);
  std::printf("  %-10s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e%s %s\n", label.c_str(), d.rel_l2, d.max_abs, d.peak, rule.rel_l2,
              rule.abs_of_peak != 0.0 ? zethus::strf(" / %.3e", bound_abs).c_str() : "", ok ? "ok" : "FAIL");
  if (!ok) {
    zt::record_failure(__FILE__, __LINE__,
                       zethus::strf("%s: rel_l2 %.3e (bound %.3e), max_abs %.3e%s", label.c_str(), d.rel_l2, rule.rel_l2, d.max_abs,
                                    rule.abs_of_peak != 0.0 ? zethus::strf(" (bound %.3e)", bound_abs).c_str() : ""));
  }
  return ok;
}

// The decoder of the 22B model with the checkpoint's weights uploaded in `activation`. Reports the time the upload took.
inline zethus::Result<zethus::ltx25::AudioDecoder> make_decoder(zethus::host::Context& ctx, zethus::DType activation, double& load_seconds) {
  const std::filesystem::path path = need_checkpoint();
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  if (!file) return std::move(file).take_error();
  zethus::ltx25::CheckpointAudioVaeSource source(file.value());
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::AudioDecoder> decoder =
      zethus::ltx25::AudioDecoder::create(ctx, zethus::ltx25::ltx25_audio_decoder_plan(), activation, source);
  load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return decoder;
}

// Every file and the golden are checked before a device context exists.
inline void require_files() {
  (void)need_checkpoint();
  { const File present; }
}

// ------------------------------------------------------------------------------------------------------- float32, teacher-forced

// Each step alone from the engine's own input. Returns the steps' summed wall time.
inline double verify_teacher_forced(zethus::host::Context& ctx) {
  const File gold;
  const std::map<std::string, double> noise = engine_noise("engine_f32_vs_f64");
  double load_seconds = 0.0;
  zethus::Result<zethus::ltx25::AudioDecoder> decoder = make_decoder(ctx, zethus::DType::F32, load_seconds);
  ZT_REQUIRE_OK(decoder);
  const zethus::ltx25::AudioDecoderPlan& plan = decoder.value().plan();
  ZT_REQUIRE_EQ(plan.steps.size(), 16U);
  const auto rule_for = [&](const std::string& stage) { return Rule{std::max(kStrictRelL2, kNoiseMultiple * noise_of(noise, stage)), kStrictMaxAbsOfPeak}; };
  std::printf("audio decoder (f32, teacher-forced): load %.2fs, %.1f MiB of weights\n", load_seconds,
              static_cast<double>(decoder.value().weight_bytes()) / (1024.0 * 1024.0));

  const std::vector<float> latent = gold.get("latent");
  zethus::Result<std::vector<float>> unnorm = decoder.value().un_normalise(latent, kFrames);
  ZT_REQUIRE_OK(unnorm);
  judge("unnorm", unnorm.value(), gold.get("unnorm"), rule_for("unnorm"));

  zethus::ltx25::AudioExtent extent{kFrames, plan.latent_bins};
  std::vector<float> input = gold.get("unnorm");
  double seconds = 0.0;
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    const std::string& name = plan.steps[i].name;
    zethus::Result<zethus::ltx25::AudioStepResult> step = decoder.value().run_step(i, extent, input);
    ZT_REQUIRE_OK(step);
    seconds += step.value().seconds;
    extent = plan.step_output_extent(i, extent);
    ZT_CHECK(step.value().extent == extent);
    std::vector<float> want = gold.get(name);
    judge(name, step.value().values, want, rule_for(name));
    input = std::move(want);  // the engine's output is the next step's input
  }
  ZT_CHECK(extent == kSpectrogram);
  ZT_CHECK(plan.output_extent(kFrames) == kSpectrogram);
  std::printf("  steps: %.2fs\n", seconds);
  return seconds;
}

// ----------------------------------------------------------------------------------------------------------------- the whole decode

// The whole decode from the latent: float32 free-running (Mode::F32) or bfloat16 against the float32 golden (Mode::Bf16). Returns the
// decode's wall time.
inline double verify_decode(zethus::host::Context& ctx, zethus::DType activation, Mode mode) {
  const File gold;
  const std::map<std::string, double> noise = engine_noise(mode == Mode::F32 ? "engine_f32_vs_f64" : "engine_bf16_vs_f32");
  double load_seconds = 0.0;
  zethus::Result<zethus::ltx25::AudioDecoder> decoder = make_decoder(ctx, activation, load_seconds);
  ZT_REQUIRE_OK(decoder);
  const zethus::ltx25::AudioDecoderPlan& plan = decoder.value().plan();
  const auto rule_for = [&](const std::string& stage) {
    return mode == Mode::F32 ? Rule{std::max(kChainRelL2, kNoiseMultiple * noise_of(noise, stage))}
                             : Rule{std::max(kNoiseMultiple * noise_of(noise, stage), kBf16Floor)};
  };

  zethus::ltx25::AudioDecodeOptions options;
  options.capture_stages = true;
  options.time_steps = true;
  const std::vector<float> latent = gold.get("latent");
  zethus::Result<zethus::ltx25::AudioDecodeResult> run = decoder.value().decode(latent, kFrames, options);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::AudioDecodeResult& result = run.value();
  std::printf("audio decoder (%s, free-running): load %.2fs (%.1f MiB of weights), decode %.3fs\n", mode == Mode::F32 ? "f32" : "bf16",
              load_seconds, static_cast<double>(decoder.value().weight_bytes()) / (1024.0 * 1024.0), result.seconds);
  ZT_CHECK(result.extent == kSpectrogram);
  ZT_CHECK_EQ(result.channels, 2U);
  ZT_REQUIRE_EQ(result.stages.size(), plan.steps.size() + 2);  // the un-normalised latent, every step, the cropped result
  ZT_REQUIRE_EQ(result.step_seconds.size(), plan.steps.size());

  for (std::size_t i = 0; i < result.stages.size(); ++i) {
    const zethus::ltx25::BlockStage& stage = result.stages[i];
    judge(stage.name, stage.values, gold.get(stage.name), rule_for(stage.name));
  }
  // where the time went
  std::printf("  step seconds:");
  for (std::size_t i = 0; i < plan.steps.size(); ++i) std::printf(" %s %.4f", plan.steps[i].name.c_str(), result.step_seconds[i]);
  std::printf("\n");
  // the engine's own bfloat16 spectrogram, for the reader: the native bfloat16 decode and the engine's land in the same neighbourhood of
  // the float32 one (information, not a bound: the engine's bfloat16 rounds where the engine's kernels do, which differs from ours)
  if (mode == Mode::Bf16 && gold.has("final_bf16")) {
    const std::vector<float> engine_bf16 = gold.get("final_bf16");
    const std::vector<float> f32 = gold.get("final");
    if (engine_bf16.size() == result.spectrogram.size()) {
      const Distance native_vs_f32 = distance(result.spectrogram, f32);
      const Distance engine_vs_f32 = distance(engine_bf16, f32);
      const Distance native_vs_engine = distance(result.spectrogram, engine_bf16);
      std::printf("  spectrogram: native bf16 vs f32 %.3e, engine bf16 vs f32 %.3e, native bf16 vs engine bf16 %.3e\n", native_vs_f32.rel_l2,
                  engine_vs_f32.rel_l2, native_vs_engine.rel_l2);
    }
  }
  return result.seconds;
}

}  // namespace golden::audio_vae
