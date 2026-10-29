// Support for the tests that run the LTX 2.5 vocoder with the REAL checkpoint file (ltx-2.5-22b_vocoder_bf16.safetensors)
// and compare against the golden tensors the engine's own VocoderWithBWE produced (native/tools/ltx_vocoder_golden.py).
// Shared by the host-reference test and the device test, so both judge by the same rules.
//
// The input is a seeded normal mel of 9 frames ([9, 64 bins, 2 channels], a labelled test input, not a decoder result);
// it vocodes to 1440 base samples at 16 kHz and 4320 at 48 kHz. The golden holds the mel, the base waveform, the
// log-mel the second generator consumes, the final waveform in float32, and the engine's own bfloat16 base and final
// waveforms. Its summary (committed) holds the engine's own noise per stage: float32 against float64 and bfloat16
// against float32.
//
// The rules are the family's, written down before any native number of this vocoder was looked at:
//
//   float32   the whole run free-running, each judged stage: relative L2 <= max(1.5e-4, 3 * the engine's own
//             float32-vs-float64 error of that stage) (the vocoder exposes no per-stage entry point, so there is no
//             teacher-forced case; the base waveform and the final waveform are the two judged stages)
//   bfloat16  the whole run in bfloat16 against the float32 golden: relative L2 <= max(3 * the engine's own
//             bfloat16-vs-float32 error of that stage, 2e-3)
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
#include <string>
#include <vector>

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_vocoder.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace golden::vocoder {

inline constexpr const char* kName = "ltx25_vocoder_t9";
inline constexpr const char* kSchema = "zethus.native.ltx_vocoder_golden/1";
inline constexpr const char* kSummary = "ltx25_vocoder_golden.json";
inline constexpr const char* kTool = "native/tools/ltx_vocoder_golden.py";
inline constexpr std::uint32_t kFrames = 9;

inline constexpr double kChainRelL2 = 1.5e-4;   // free-running float32
inline constexpr double kNoiseMultiple = 3.0;   // times the engine's own noise, float32 and bfloat16 alike
inline constexpr double kBf16Floor = 2e-3;

// The checkpoint of the vocoder, or a skip of the calling case.
inline std::filesystem::path need_checkpoint() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != "vocoder") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no component 'vocoder'");
}

// The golden tensors of the vocoder, as float32.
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
    const std::string* frames = file_->index().find_metadata("mel_frames");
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

// Judges one stage, prints its line and records a failure when it is outside the rule. Returns whether it passed.
inline bool judge(const std::string& label, const std::vector<float>& got, const std::vector<float>& want, double rel_bound) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, zethus::strf("%s has %zu values, the golden %zu", label.c_str(), got.size(), want.size()));
    return false;
  }
  const Distance d = distance(got, want);
  const bool ok = d.rel_l2 <= rel_bound;
  std::printf("  %-8s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e %s\n", label.c_str(), d.rel_l2, d.max_abs, d.peak, rel_bound,
              ok ? "ok" : "FAIL");
  if (!ok) {
    zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: rel_l2 %.3e (bound %.3e), max_abs %.3e", label.c_str(), d.rel_l2, rel_bound, d.max_abs));
  }
  return ok;
}

// The vocoder of the 22B model with the checkpoint's weights uploaded in `activation`. Reports the time the upload took.
inline zethus::Result<zethus::ltx25::Ltx25Vocoder> make_vocoder(zethus::host::Context& ctx, zethus::DType activation, double& load_seconds) {
  const std::filesystem::path path = need_checkpoint();
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  if (!file) return std::move(file).take_error();
  zethus::ltx25::CheckpointVocoderSource source(file.value());
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25Vocoder> vocoder =
      zethus::ltx25::Ltx25Vocoder::create(ctx, zethus::ltx25::ltx25_vocoder_dims(), activation, source);
  load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return vocoder;
}

// Every file and the golden are checked before a device context exists.
inline void require_files() {
  (void)need_checkpoint();
  { const File present; }
}

// The whole run from the golden mel: float32 against the noise-scaled chain rule, or bfloat16 against the engine's own
// bfloat16 noise. Judges the captured base waveform and the final waveform. Returns the run's wall time.
inline double verify(zethus::host::Context& ctx, zethus::DType activation, Mode mode) {
  const File gold;
  const std::map<std::string, double> noise = engine_noise(mode == Mode::F32 ? "engine_f32_vs_f64" : "engine_bf16_vs_f32");
  double load_seconds = 0.0;
  zethus::Result<zethus::ltx25::Ltx25Vocoder> vocoder = make_vocoder(ctx, activation, load_seconds);
  ZT_REQUIRE_OK(vocoder);
  const auto bound_for = [&](const std::string& stage) {
    return mode == Mode::F32 ? std::max(kChainRelL2, kNoiseMultiple * noise_of(noise, stage))
                             : std::max(kNoiseMultiple * noise_of(noise, stage), kBf16Floor);
  };

  const std::vector<float> mel = gold.get("mel");
  zethus::Result<zethus::ltx25::VocoderResult> run = vocoder.value().run(mel, kFrames, true);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::VocoderResult& result = run.value();
  std::printf("vocoder (%s): load %.2fs, run %.3fs, %u samples at %u Hz\n", mode == Mode::F32 ? "f32" : "bf16", load_seconds, result.seconds,
              result.samples, result.sample_rate);
  ZT_CHECK_EQ(result.sample_rate, 48000U);
  ZT_CHECK_EQ(result.samples, kFrames * 480U);
  judge("base", result.base_waveform, gold.get("base"), bound_for("base"));
  judge("final", result.waveform, gold.get("final"), bound_for("final"));
  // the engine's own bfloat16 waveform, for the reader (information, not a bound)
  if (mode == Mode::Bf16 && gold.has("final_bf16")) {
    const std::vector<float> engine_bf16 = gold.get("final_bf16");
    const std::vector<float> f32 = gold.get("final");
    if (engine_bf16.size() == result.waveform.size()) {
      const Distance native_vs_f32 = distance(result.waveform, f32);
      const Distance engine_vs_f32 = distance(engine_bf16, f32);
      const Distance native_vs_engine = distance(result.waveform, engine_bf16);
      std::printf("  final: native bf16 vs f32 %.3e, engine bf16 vs f32 %.3e, native bf16 vs engine bf16 %.3e\n", native_vs_f32.rel_l2,
                  engine_vs_f32.rel_l2, native_vs_engine.rel_l2);
    }
  }
  return result.seconds;
}

}  // namespace golden::vocoder
