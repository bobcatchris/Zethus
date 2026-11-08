// Support for the tests that run the LTX 2.5 video ENCODER with the REAL checkpoint file (ltx-2.5-22b_video_vae_bf16.safetensors) and
// compare every stage against the golden tensors the engine's own VideoEncoder produced (native/tools/ltx_video_encoder_golden.py). Shared
// by the host-reference test and the device test, so both judge by the same rules.
//
// Two seeded inputs (labelled test inputs, not pictures): a clip of 9 x 64 x 96 pixels (latent 2 x 2 x 3) and a picture of 1 x 96 x 64
// (latent 1 x 3 x 2), neither square, so a swapped height and width cannot hide. The golden holds the pixels, the patchified pixels, the
// output of conv_in, of the nine down blocks (d0 ... d8), of the PixelNorm + SiLU ("act"), of conv_out (128 means and the log-variance) and
// the latent, in float32, and the engine's own bfloat16 latent. Its summary (committed) holds the engine's own noise per stage: float32
// against float64 and bfloat16 against float32.
//
// The checkpoint's own padding (zeros on the spatial axes, the first frame repeated on the temporal one) is what the engine builds from
// the checkpoint's config and what the native encoder does; the engine's worker route builds the encoder with reflect padding instead
// (docs/AMD_LINUX_CELL.md section 2.8 has what that costs).
//
// The rules are the decoder's, written down before any native number is looked at (the stage rules shared with the block and connector
// goldens, with the engine's own noise taking the place of their fixed floors where this encoder's stages differ):
//
//   float32, teacher-forced   each step run alone from the engine's own input (step 0 from the engine's pixels, step i from the engine's
//                             output of step i - 1): relative L2 <= max(2e-5, 3 * the engine's own float32-vs-float64 error of that stage)
//                             and largest absolute error <= 1e-4 * the stage's peak (the engine's own float32 error is at most 2e-6
//                             relative and 4e-6 of the peak, so the bounds are 10 and 25 times above it)
//   float32, free-running     the whole encode from the pixels, every stage from what the native steps before it produced: relative
//                             L2 <= max(1.5e-4, 3 * the engine's float32-vs-float64 error of that stage)
//   bfloat16                  the whole encode in bfloat16, every stage against the float32 golden: relative L2 <= max(3 * the engine's
//                             own bfloat16-vs-float32 error of that stage, 2e-3)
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
#include "zethus/core/ltx25_video_encoder.hpp"
#include "zethus/core/ltx25_video_vae.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace golden::video_encoder {

// One seeded input and its golden file.
struct Case {
  const char* name;
  zethus::ltx25::VideoExtent pixels;
  zethus::ltx25::VideoExtent latent;
};

inline constexpr Case kClip{"ltx25_video_encoder_f9_h64_w96", {9, 64, 96}, {2, 2, 3}};
inline constexpr Case kPicture{"ltx25_video_encoder_f1_h96_w64", {1, 96, 64}, {1, 3, 2}};

inline constexpr const char* kSchema = "zethus.native.ltx_video_encoder_golden/1";
inline constexpr const char* kSummary = "ltx25_video_encoder_golden.json";
inline constexpr const char* kTool = "native/tools/ltx_video_encoder_golden.py";

inline constexpr double kStrictRelL2 = 2e-5;          // the stage rule, shared with the block goldens
inline constexpr double kStrictMaxAbsOfPeak = 1e-4;
inline constexpr double kChainRelL2 = 1.5e-4;         // free-running float32
inline constexpr double kNoiseMultiple = 3.0;         // times the engine's own noise, float32 and bfloat16 alike
inline constexpr double kBf16Floor = 2e-3;

// The checkpoint of the encoder (the video VAE file holds both halves), or a skip of the calling case.
inline std::filesystem::path need_checkpoint() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != "video_vae") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no component 'video_vae'");
}

// The golden tensors of one case, as float32.
class File {
 public:
  explicit File(const Case& which) {
    path_ = golden_dir() / (std::string(which.name) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + kTool + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* schema = file_->index().find_metadata("schema");
    ZT_REQUIRE(schema != nullptr);
    ZT_REQUIRE_EQ(*schema, std::string(kSchema));
    const char* const keys[3] = {"frames", "height", "width"};
    const std::uint32_t want[3] = {which.pixels.frames, which.pixels.height, which.pixels.width};
    for (int i = 0; i < 3; ++i) {
      const std::string* value = file_->index().find_metadata(keys[i]);
      ZT_REQUIRE(value != nullptr);
      ZT_REQUIRE_EQ(*value, std::to_string(want[i]));
    }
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

// The engine's own noise per stage of one case from the committed summary: `group` is "engine_f32_vs_f64" or "engine_bf16_vs_f32".
inline std::map<std::string, double> engine_noise(const Case& which, const char* group) {
  std::map<std::string, double> out;
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / kSummary;
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " is missing");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(which.name);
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

// The encoder of the 22B model with the checkpoint's weights uploaded in `activation`. Reports the time the upload took.
inline zethus::Result<zethus::ltx25::VideoEncoder> make_encoder(zethus::host::Context& ctx, zethus::DType activation, double& load_seconds) {
  const std::filesystem::path path = need_checkpoint();
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  if (!file) return std::move(file).take_error();
  zethus::ltx25::CheckpointVideoVaeSource source(file.value(), "encoder.");
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::VideoEncoder> encoder =
      zethus::ltx25::VideoEncoder::create(ctx, zethus::ltx25::ltx25_video_encoder_plan(), activation, source);
  load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return encoder;
}

// Every file and both goldens are checked before a device context exists.
inline void require_files() {
  (void)need_checkpoint();
  { const File present(kClip); }
  { const File present(kPicture); }
}

// ------------------------------------------------------------------------------------------------------- float32, teacher-forced

// Each step alone from the engine's own input. Returns the steps' summed wall time.
inline double verify_teacher_forced(zethus::host::Context& ctx, const Case& which) {
  const File gold(which);
  const std::map<std::string, double> noise = engine_noise(which, "engine_f32_vs_f64");
  double load_seconds = 0.0;
  zethus::Result<zethus::ltx25::VideoEncoder> encoder = make_encoder(ctx, zethus::DType::F32, load_seconds);
  ZT_REQUIRE_OK(encoder);
  const zethus::ltx25::VideoEncoderPlan& plan = encoder.value().plan();
  ZT_REQUIRE_EQ(plan.steps.size(), 14U);
  const auto rule_for = [&](const std::string& stage) { return Rule{std::max(kStrictRelL2, kNoiseMultiple * noise_of(noise, stage)), kStrictMaxAbsOfPeak}; };
  std::printf("video encoder (f32, teacher-forced, %s): load %.2fs, %.1f MiB of weights\n", which.name, load_seconds,
              static_cast<double>(encoder.value().weight_bytes()) / (1024.0 * 1024.0));

  zethus::ltx25::VideoExtent extent = which.pixels;
  std::vector<float> input = gold.get("pixels");
  double seconds = 0.0;
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    const std::string& name = plan.steps[i].name;
    zethus::Result<zethus::ltx25::VideoStepResult> step = encoder.value().run_step(i, extent, input);
    ZT_REQUIRE_OK(step);
    seconds += step.value().seconds;
    extent = plan.step_output_extent(i, extent);
    ZT_CHECK(step.value().extent == extent);
    std::vector<float> want = gold.get(name);
    judge(name, step.value().values, want, rule_for(name));
    input = std::move(want);  // the engine's output is the next step's input (the last step, the statistics, takes the engine's 129 channels of conv_out)
  }
  ZT_CHECK(extent == which.latent);
  std::printf("  steps: %.2fs\n", seconds);
  return seconds;
}

// ----------------------------------------------------------------------------------------------------------------- the whole encode

// The whole encode from the pixels: float32 free-running (Mode::F32) or bfloat16 against the float32 golden (Mode::Bf16). Returns the encode's wall
// time.
inline double verify_encode(zethus::host::Context& ctx, const Case& which, zethus::DType activation, Mode mode) {
  const File gold(which);
  const std::map<std::string, double> noise = engine_noise(which, mode == Mode::F32 ? "engine_f32_vs_f64" : "engine_bf16_vs_f32");
  double load_seconds = 0.0;
  zethus::Result<zethus::ltx25::VideoEncoder> encoder = make_encoder(ctx, activation, load_seconds);
  ZT_REQUIRE_OK(encoder);
  const zethus::ltx25::VideoEncoderPlan& plan = encoder.value().plan();
  const auto rule_for = [&](const std::string& stage) {
    return mode == Mode::F32 ? Rule{std::max(kChainRelL2, kNoiseMultiple * noise_of(noise, stage))}
                             : Rule{std::max(kNoiseMultiple * noise_of(noise, stage), kBf16Floor)};
  };

  zethus::ltx25::VideoEncodeOptions options;
  options.capture_stages = true;
  options.time_steps = true;
  const std::vector<float> pixels = gold.get("pixels");
  zethus::Result<zethus::ltx25::VideoEncodeResult> run = encoder.value().encode(pixels, which.pixels, options);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::VideoEncodeResult& result = run.value();
  std::printf("video encoder (%s, free-running, %s): load %.2fs (%.1f MiB of weights), encode %.2fs\n", mode == Mode::F32 ? "f32" : "bf16", which.name,
              load_seconds, static_cast<double>(encoder.value().weight_bytes()) / (1024.0 * 1024.0), result.seconds);
  ZT_CHECK(result.extent == which.latent);
  ZT_REQUIRE_EQ(result.stages.size(), plan.steps.size());
  ZT_REQUIRE_EQ(result.step_seconds.size(), plan.steps.size());

  for (std::size_t i = 0; i < result.stages.size(); ++i) {
    const zethus::ltx25::BlockStage& stage = result.stages[i];
    judge(stage.name, stage.values, gold.get(stage.name), rule_for(stage.name));
  }
  // where the time went
  std::printf("  step seconds:");
  for (std::size_t i = 0; i < plan.steps.size(); ++i) std::printf(" %s %.3f", plan.steps[i].name.c_str(), result.step_seconds[i]);
  std::printf("\n");
  // the engine's own bfloat16 latent, for the reader: the native bfloat16 encode and the engine's land in the same neighbourhood of the float32
  // latent (information, not a bound: the engine's bfloat16 rounds where the engine's kernels do, which differs from ours)
  if (mode == Mode::Bf16 && gold.has("latent_bf16")) {
    const std::vector<float> engine_bf16 = gold.get("latent_bf16");
    const std::vector<float> f32 = gold.get("latent");
    if (engine_bf16.size() == result.latent.size()) {
      const Distance native_vs_f32 = distance(result.latent, f32);
      const Distance engine_vs_f32 = distance(engine_bf16, f32);
      const Distance native_vs_engine = distance(result.latent, engine_bf16);
      std::printf("  latent: native bf16 vs f32 %.3e, engine bf16 vs f32 %.3e, native bf16 vs engine bf16 %.3e\n", native_vs_f32.rel_l2,
                  engine_vs_f32.rel_l2, native_vs_engine.rel_l2);
    }
  }
  return result.seconds;
}

}  // namespace golden::video_encoder
