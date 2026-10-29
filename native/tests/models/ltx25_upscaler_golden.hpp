// Support for the tests that run the LTX 2.5 latent upscalers with the REAL checkpoint files
// (ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors and ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors) and
// compare against the golden tensors the engine's own LatentUpsampler produced (native/tools/ltx_upscaler_golden.py).
// Shared by the host-reference test and the device test, so both judge by the same rules.
//
// The input is a seeded normal latent of 3 x 4 x 5 x 128 (a labelled test input, not a stage-one result); the
// spatial upscaler produces 3 x 8 x 10 x 128, the temporal one 5 x 4 x 5 x 128. Each golden holds the latent, the
// upscaled latent in float32 and the engine's own bfloat16 output. The summary (committed) holds the engine's own
// noise: float32 against float64 and bfloat16 against float32.
//
// The rules are the family's, written down before any native number of these upscalers was looked at:
//
//   float32   the whole run free-running: relative L2 <= max(1.5e-4, 3 * the engine's own float32-vs-float64 error)
//   bfloat16  the whole run in bfloat16 against the float32 golden: relative L2 <= max(3 * the engine's own
//             bfloat16-vs-float32 error, 2e-3)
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
#include "zethus/core/ltx25_upscaler.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace golden::upscaler {

inline constexpr const char* kSpatialName = "ltx25_spatial_upscaler_f3";
inline constexpr const char* kTemporalName = "ltx25_temporal_upscaler_f3";
inline constexpr const char* kSchema = "zethus.native.ltx_upscaler_golden/1";
inline constexpr const char* kSummary = "ltx25_upscaler_golden.json";
inline constexpr const char* kTool = "native/tools/ltx_upscaler_golden.py";
inline constexpr zethus::ltx25::UpscalerGrid kGrid{3, 4, 5};

inline constexpr double kChainRelL2 = 1.5e-4;   // free-running float32
inline constexpr double kNoiseMultiple = 3.0;   // times the engine's own noise, float32 and bfloat16 alike
inline constexpr double kBf16Floor = 2e-3;

// One upscaler of the family: its manifest id, its golden, its dimensions.
struct Which {
  const char* component_id;
  const char* golden_name;
  bool spatial;
};

inline constexpr Which kSpatial{"spatial_upscaler", kSpatialName, true};
inline constexpr Which kTemporal{"temporal_upscaler", kTemporalName, false};

inline zethus::ltx25::LatentUpscalerDims dims_of(const Which& which) {
  return which.spatial ? zethus::ltx25::ltx25_spatial_upscaler_dims() : zethus::ltx25::ltx25_temporal_upscaler_dims();
}

// The checkpoint of one upscaler, or a skip of the calling case.
inline std::filesystem::path need_checkpoint(const Which& which) {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != which.component_id) continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no upscaler component");
}

// The golden tensors of one upscaler, as float32.
class File {
 public:
  explicit File(const Which& which) : which_(which) {
    path_ = golden_dir() / (std::string(which.golden_name) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + kTool + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* schema = file_->index().find_metadata("schema");
    ZT_REQUIRE(schema != nullptr);
    ZT_REQUIRE_EQ(*schema, std::string(kSchema));
    const std::string* component = file_->index().find_metadata("component");
    ZT_REQUIRE(component != nullptr);
    ZT_REQUIRE_EQ(*component, std::string(which.component_id));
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
  const Which& which() const noexcept { return which_; }

 private:
  Which which_;
  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// The engine's own noise of one golden from the committed summary.
inline double engine_noise(const Which& which, const char* group) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / kSummary;
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " is missing");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(which.golden_name);
  ZT_REQUIRE(entry != nullptr);
  const zethus::json::Value* noise = entry->find(group);
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  const zethus::json::Value* final_stage = noise->find("final");
  ZT_REQUIRE(final_stage != nullptr);
  const zethus::json::Value* rel = final_stage->find("rel_l2");
  ZT_REQUIRE(rel != nullptr && rel->is_number());
  return rel->as_number().f64;
}

// Judges the upscaled latent, prints its line and records a failure when it is outside the rule.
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

// Every file and golden are checked before a device context exists.
inline void require_files() {
  for (const Which& which : {kSpatial, kTemporal}) {
    (void)need_checkpoint(which);
    const File present(which);
    (void)present;
  }
}

// The whole run from the golden latent of one upscaler. Returns the run's wall time.
inline double verify(zethus::host::Context& ctx, const Which& which, zethus::DType activation, Mode mode) {
  const File gold(which);
  const double noise = engine_noise(which, mode == Mode::F32 ? "engine_f32_vs_f64" : "engine_bf16_vs_f32");
  const double bound = mode == Mode::F32 ? std::max(kChainRelL2, kNoiseMultiple * noise) : std::max(kNoiseMultiple * noise, kBf16Floor);

  const std::filesystem::path path = need_checkpoint(which);
  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  zethus::ltx25::CheckpointUpscalerSource source(file.value());
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::LatentUpscaler> upscaler = zethus::ltx25::LatentUpscaler::create(ctx, dims_of(which), activation, source);
  const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ZT_REQUIRE_OK(upscaler);

  const std::vector<float> latent = gold.get("latent");
  const auto begun = std::chrono::steady_clock::now();
  zethus::Result<std::vector<float>> run = upscaler.value().run(latent, kGrid);
  const double run_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
  ZT_REQUIRE_OK(run);
  std::printf("%s (%s): load %.2fs, run %.3fs\n", which.component_id, mode == Mode::F32 ? "f32" : "bf16", load_seconds, run_seconds);
  judge("final", run.value(), gold.get("final"), bound);
  if (mode == Mode::Bf16 && gold.has("final_bf16")) {
    const std::vector<float> engine_bf16 = gold.get("final_bf16");
    const std::vector<float> f32 = gold.get("final");
    if (engine_bf16.size() == run.value().size()) {
      std::printf("  final: native bf16 vs f32 %.3e, engine bf16 vs f32 %.3e, native bf16 vs engine bf16 %.3e\n",
                  distance(run.value(), f32).rel_l2, distance(engine_bf16, f32).rel_l2, distance(run.value(), engine_bf16).rel_l2);
    }
  }
  return run_seconds;
}

}  // namespace golden::upscaler
