// Support for the tests that run the LTX 2.5 text conditioning head with the REAL files (the bfloat16 projection file and the two int8
// ConvRot connector files) and compare every stage against the golden tensors the engine's own feature extractor and embeddings
// connectors produced (native/tools/ltx_connector_golden.py). Shared by the host-reference test and the device test, so both judge by the
// same rules.
//
// The input is a seeded synthetic prompt (the golden tool's docstring says how): 256 tokens of which the last 77 are real (left padded),
// 49 hidden states of 3840 values per token, every layer at its own magnitude and three heavy channels at 40 times that. The Gemma
// encoder itself is outside Z-091; what is judged is everything after it. The rules are written down before any native number is looked at:
//
//   normalisation   the per-(token, layer) scale factors and the flattened, masked rows of three sample tokens (one padded, the first and
//                   the last real one): relative L2 <= 2e-5 and largest absolute error <= 1e-4 * the peak, the padded row exactly zero
//   projection      float32, the features of a stream against the engine's float32 features: relative L2 <= 2e-5 and largest absolute
//                   error <= 1e-4 * the peak (the engine's own float32 error against float64 is 7.6e-7, 26 times below the bound);
//                   bfloat16: relative L2 <= max(3 * the engine's own bfloat16-vs-float32 error of that stage, 2e-3)
//   registers       the sequence the blocks start from is the engine's, value for value (data movement only)
//   connector,      each block run alone from the engine's own input (block 0 from the registered sequence, block i from the engine's
//   teacher-forced  output of block i - 1): the attention output, the stream after the attention, the feed-forward output, the block's
//   float32         output and the final norm, each relative L2 <= 2e-5 and largest absolute error <= 1e-4 * the peak
//   connector,      every block starting from what the native blocks produced: every stage relative L2 <= 1.5e-4
//   free-running
//   float32
//   connector,      every stage against the float32 golden: relative L2 <= max(3 * the engine's own bfloat16-vs-float32 error of that
//   bfloat16        stage, 2e-3); the tables (cos, sin) stay float32 and are judged by the float32 rule
//
// The engine ran with its production RoPE setting (set_use_fp32_rope_freqs(True)), which the golden's summary records.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_text.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace golden::connector {

inline constexpr std::uint32_t kTokens = 256;
inline constexpr std::uint32_t kValid = 77;
inline constexpr std::uint32_t kSampleRows = 3;
inline constexpr const char* kName = "ltx25_connectors_t256_v77";
inline constexpr const char* kSchema = "zethus.native.ltx_connector_golden/1";
inline constexpr const char* kSummary = "ltx25_connector_golden.json";
inline constexpr const char* kTool = "native/tools/ltx_connector_golden.py";

inline constexpr double kStrictRelL2 = 2e-5;          // the stage rule, shared with the block goldens
inline constexpr double kStrictMaxAbsOfPeak = 1e-4;
inline constexpr double kChainRelL2 = 1.5e-4;         // free-running float32
inline constexpr double kBf16Multiple = 3.0;
inline constexpr double kBf16Floor = 2e-3;

// What differs between the video stream's head and the audio stream's.
struct Kind {
  const char* name;                          // "video" or "audio": the golden's tensor prefix
  zethus::ltx25::Stream stream;
  zethus::ltx25::ProjectionDims projection;
  zethus::ltx25::ConnectorDims connector;
  const char* component;                     // the family's file id of the connector
};

inline const Kind& video() {
  static const Kind kind{"video", zethus::ltx25::Stream::Video, zethus::ltx25::video_projection_dims(), zethus::ltx25::video_connector_dims(),
                         "video_connector"};
  return kind;
}

inline const Kind& audio() {
  static const Kind kind{"audio", zethus::ltx25::Stream::Audio, zethus::ltx25::audio_projection_dims(), zethus::ltx25::audio_connector_dims(),
                         "audio_connector"};
  return kind;
}

// A file of the distilled family by id, or a skip of the calling case.
inline std::filesystem::path need_component(const char* id) {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != id) continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, std::string("the family has no component '") + id + "'");
}

// The golden tensors of the head, as float32 (the hidden states and the bfloat16 variants are stored in bfloat16).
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
    const std::string* tokens = file_->index().find_metadata("tokens");
    const std::string* valid = file_->index().find_metadata("valid");
    ZT_REQUIRE(tokens != nullptr && valid != nullptr);
    ZT_REQUIRE_EQ(*tokens, std::to_string(kTokens));
    ZT_REQUIRE_EQ(*valid, std::to_string(kValid));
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

  // The prompt's mask, 0 for a padded token and 1 for a real one.
  std::vector<std::uint8_t> mask() const {
    const zethus::TensorInfo* info = file_->index().find("attention_mask");
    if (info == nullptr || info->dtype != zethus::DType::U8) zt::fatal(__FILE__, __LINE__, "the golden file has no uint8 'attention_mask'");
    zethus::Result<std::span<const std::byte>> bytes = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(info->element_count));
    std::memcpy(out.data(), bytes.value().data(), out.size());
    return out;
  }

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// The engine's own bfloat16-vs-float32 error per stage, from the committed summary: keys "video.b3.attn", "audio.final",
// "projection.video_features", ...
inline std::map<std::string, double> engine_floors() {
  std::map<std::string, double> out;
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / kSummary;
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " is missing");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* head = parsed.value().find("text_head");
  ZT_REQUIRE(head != nullptr);
  const zethus::json::Value* floors = head->find("engine_bf16_vs_f32");
  ZT_REQUIRE(floors != nullptr && floors->is_object());
  for (const zethus::json::Member& group : floors->as_object()) {
    ZT_REQUIRE(group.value.is_object());
    for (const zethus::json::Member& stage : group.value.as_object()) {
      const zethus::json::Value* rel = stage.value.find("rel_l2");
      ZT_REQUIRE(rel != nullptr && rel->is_number());
      out[group.key + "." + stage.key] = rel->as_number().f64;
    }
  }
  return out;
}

inline double bf16_bound(const std::map<std::string, double>& floors, const std::string& key) {
  const auto found = floors.find(key);
  if (found == floors.end()) zt::fatal(__FILE__, __LINE__, "the committed summary has no bfloat16 noise for '" + key + "'");
  return std::max(kBf16Multiple * found->second, kBf16Floor);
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
  std::printf("  %-22s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e%s %s\n", label.c_str(), d.rel_l2, d.max_abs, d.peak, rule.rel_l2,
              rule.abs_of_peak != 0.0 ? zethus::strf(" / %.3e", bound_abs).c_str() : "", ok ? "ok" : "FAIL");
  if (!ok) {
    zt::record_failure(__FILE__, __LINE__,
                       zethus::strf("%s: rel_l2 %.3e (bound %.3e), max_abs %.3e%s", label.c_str(), d.rel_l2, rule.rel_l2, d.max_abs,
                                    rule.abs_of_peak != 0.0 ? zethus::strf(" (bound %.3e)", bound_abs).c_str() : ""));
  }
  return ok;
}

enum class Feed { TeacherForced, FreeRunning };

// The names of the stages a connector reports for one block, in the golden's spelling after the stream's prefix.
inline constexpr const char* kBlockStages[] = {"attn", "mid", "ff", "out"};

// The hidden states of the golden prompt as float32, [tokens, 3840, 49].
inline std::vector<float> hidden_states(const File& gold) { return gold.get("hidden_states"); }

// ---------------------------------------------------------------------------------------------------------- normalisation

// The normalisation step alone, no backend: the engine's scale factors and sample rows.
inline void verify_normalisation() {
  const File gold;
  const std::vector<float> hidden = hidden_states(gold);
  const std::vector<std::uint8_t> mask = gold.mask();
  const zethus::ltx25::ProjectionDims dims = zethus::ltx25::video_projection_dims();
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::NormalisedStates> n = zethus::ltx25::normalise_hidden_states(dims, kTokens, hidden, mask);
  ZT_REQUIRE_OK(n);
  std::printf("normalisation of %u tokens: %.2fs\n", kTokens, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  const Rule strict{kStrictRelL2, kStrictMaxAbsOfPeak};
  judge("inv_rms", n.value().inv_rms, gold.get("inv_rms"), strict);

  // sample rows: a padded token, the first real token and the last token
  const std::uint32_t rows[kSampleRows] = {kTokens - kValid - 1, kTokens - kValid, kTokens - 1};
  const std::vector<float> want = gold.get("normed_rows");
  const std::size_t flat = dims.flat();
  ZT_REQUIRE_EQ(want.size(), static_cast<std::size_t>(kSampleRows) * flat);
  for (std::uint32_t i = 0; i < kSampleRows; ++i) {
    const std::vector<float> got(n.value().rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows[i]) * flat),
                                 n.value().rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows[i] + 1) * flat));
    const std::vector<float> reference(want.begin() + static_cast<std::ptrdiff_t>(i * flat), want.begin() + static_cast<std::ptrdiff_t>((i + 1) * flat));
    if (i == 0) {
      ZT_CHECK_EQ(mask[rows[i]], 0);
      const bool zero = std::all_of(got.begin(), got.end(), [](float v) { return v == 0.0F; });
      const bool golden_zero = std::all_of(reference.begin(), reference.end(), [](float v) { return v == 0.0F; });
      ZT_CHECK(zero && golden_zero);
      std::printf("  padded row %-11u exactly zero in both: %s\n", rows[i], zero && golden_zero ? "ok" : "FAIL");
    } else {
      judge(zethus::strf("row %u", rows[i]), got, reference, strict);
    }
  }
}

// ------------------------------------------------------------------------------------------------------------- projection

// The projection of one stream with its layer uploaded; the host copy of the layer (3 GB in float32 for the video stream) is gone when
// this returns.
inline zethus::Result<zethus::ltx25::Ltx25TextProjection> make_projection(zethus::host::Context& ctx, const zethus::SafetensorsFile& file,
                                                                          const Kind& kind, zethus::DType activation) {
  zethus::Result<zethus::ltx25::LinearWeights> layer = zethus::ltx25::read_projection_layer(file, kind.stream);
  if (!layer) return std::move(layer).take_error();
  return zethus::ltx25::Ltx25TextProjection::create(ctx, kind.projection, activation, layer.value());
}

// The feature projection of one stream on `ctx`, judged against the engine's features.
inline double verify_projection(zethus::host::Context& ctx, const Kind& kind, zethus::DType activation, Mode mode) {
  const std::filesystem::path projection_path = need_component("text_embedding_projection");
  const File gold;
  const std::map<std::string, double> floors = mode == Mode::Bf16 ? engine_floors() : std::map<std::string, double>{};
  const std::vector<float> hidden = hidden_states(gold);
  const std::vector<std::uint8_t> mask = gold.mask();

  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(projection_path);
  ZT_REQUIRE_OK(file);
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25TextProjection> projection = make_projection(ctx, file.value(), kind, activation);
  ZT_REQUIRE_OK(projection);
  const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  zethus::Result<zethus::ltx25::ProjectionResult> run = projection.value().run(kTokens, hidden, mask);
  ZT_REQUIRE_OK(run);
  std::printf("%s projection (%s): load %.2fs, normalise %.2fs, run %.2fs\n", kind.name, mode == Mode::F32 ? "f32" : "bf16", load_seconds,
              run.value().normalise_seconds, run.value().seconds);
  const std::string stage = std::string(kind.name) + "_features";
  const Rule rule = mode == Mode::F32 ? Rule{kStrictRelL2, kStrictMaxAbsOfPeak} : Rule{bf16_bound(floors, "projection." + stage)};
  judge(stage, run.value().features, gold.get(stage), rule);
  return run.value().seconds;
}

// ------------------------------------------------------------------------------------------------------------- the connector

// The connector of one stream on `ctx` (weights from the connector file, the input the golden's features of that stream), every stage
// judged by the rule of its mode and feed.
inline double verify_connector(zethus::host::Context& ctx, const Kind& kind, zethus::DType activation, Mode mode, Feed feed) {
  const std::filesystem::path connector_path = need_component(kind.component);
  const File gold;
  const std::string prefix = std::string(kind.name) + ".";
  const std::map<std::string, double> floors = mode == Mode::Bf16 ? engine_floors() : std::map<std::string, double>{};
  const std::vector<std::uint8_t> mask = gold.mask();
  const std::vector<float> features = gold.get(std::string(kind.name) + "_features");

  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(connector_path);
  ZT_REQUIRE_OK(file);
  zethus::ltx25::CheckpointConnectorSource source(file.value(), kind.stream);
  zethus::Result<zethus::ltx25::Ltx25Connector> connector = zethus::ltx25::Ltx25Connector::create(ctx, kind.connector, activation, source);
  ZT_REQUIRE_OK(connector);

  zethus::ltx25::ConnectorInputs inputs;
  inputs.tokens = kTokens;
  inputs.features = features;
  inputs.mask = mask;
  std::vector<std::vector<float>> forced;
  if (feed == Feed::TeacherForced) {
    forced.push_back(gold.get(prefix + "registered"));
    for (std::uint32_t b = 0; b + 1 < kind.connector.layers; ++b) forced.push_back(gold.get(prefix + "b" + std::to_string(b) + ".out"));
    inputs.forced_inputs = &forced;
  }

  zethus::Result<zethus::ltx25::ConnectorResult> run = connector.value().run(inputs, true);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::ConnectorResult& result = run.value();
  std::printf("%s connector (%s, %s): run %.2fs (weights %.2fs, blocks %.2fs), %u real tokens\n", kind.name, mode == Mode::F32 ? "f32" : "bf16",
              feed == Feed::TeacherForced ? "teacher-forced" : "free-running", result.seconds, result.block_load_seconds,
              result.block_run_seconds, result.real_tokens);
  ZT_CHECK_EQ(result.real_tokens, kValid);

  const auto stage_of = [&](const std::string& name) -> const std::vector<float>& {
    for (const zethus::ltx25::BlockStage& s : result.stages) {
      if (s.name == name) return s.values;
    }
    zt::fatal(__FILE__, __LINE__, "the connector reported no stage '" + name + "'");
  };
  const auto rule_for = [&](const std::string& stage) -> Rule {
    if (mode == Mode::Bf16) return Rule{bf16_bound(floors, prefix + stage)};
    if (feed == Feed::TeacherForced) return Rule{kStrictRelL2, kStrictMaxAbsOfPeak};
    return Rule{kChainRelL2};
  };

  // the sequence the blocks start from: float32 data movement, so exactly the engine's; judged by the mode's rule in bfloat16
  if (mode == Mode::F32) {
    const std::vector<float> want = gold.get(prefix + "registered");
    const std::vector<float>& got = stage_of("registered");
    ZT_REQUIRE_EQ(got.size(), want.size());
    ZT_CHECK(got == want);
    std::printf("  %-22s identical to the engine's: %s\n", "registered", got == want ? "yes" : "NO");
  } else {
    judge("registered", stage_of("registered"), gold.get(prefix + "registered"), rule_for("registered"));
  }
  for (std::uint32_t b = 0; b < kind.connector.layers; ++b) {
    for (const char* name : kBlockStages) {
      const std::string stage = "b" + std::to_string(b) + "." + name;
      judge(prefix + stage, stage_of(stage), gold.get(prefix + stage), rule_for(stage));
    }
  }
  judge(prefix + "final", stage_of("final"), gold.get(prefix + "final"), rule_for("final"));
  // the RoPE tables are float32 whatever the activation type is
  judge(prefix + "cos", stage_of("cos"), gold.get(prefix + "cos"), Rule{kStrictRelL2, kStrictMaxAbsOfPeak});
  judge(prefix + "sin", stage_of("sin"), gold.get(prefix + "sin"), Rule{kStrictRelL2, kStrictMaxAbsOfPeak});
  return result.seconds;
}

// ----------------------------------------------------------------------------------------------------------------- the head

// Hidden states to context, all native: the projection, then the connector fed what the projection produced.
inline void verify_head(zethus::host::Context& ctx, const Kind& kind, zethus::DType activation, Mode mode) {
  const std::filesystem::path projection_path = need_component("text_embedding_projection");
  const std::filesystem::path connector_path = need_component(kind.component);
  const File gold;
  const std::map<std::string, double> floors = mode == Mode::Bf16 ? engine_floors() : std::map<std::string, double>{};
  const std::vector<float> hidden = hidden_states(gold);
  const std::vector<std::uint8_t> mask = gold.mask();
  const std::string prefix = std::string(kind.name) + ".";

  std::vector<float> features;
  {
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(projection_path);
    ZT_REQUIRE_OK(file);
    zethus::Result<zethus::ltx25::Ltx25TextProjection> projection = make_projection(ctx, file.value(), kind, activation);
    ZT_REQUIRE_OK(projection);
    zethus::Result<zethus::ltx25::ProjectionResult> run = projection.value().run(kTokens, hidden, mask);
    ZT_REQUIRE_OK(run);
    features = std::move(run).value().features;
  }
  const std::string stage = std::string(kind.name) + "_features";
  judge(stage, features, gold.get(stage), mode == Mode::F32 ? Rule{kStrictRelL2, kStrictMaxAbsOfPeak} : Rule{bf16_bound(floors, "projection." + stage)});

  zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(connector_path);
  ZT_REQUIRE_OK(file);
  zethus::ltx25::CheckpointConnectorSource source(file.value(), kind.stream);
  zethus::Result<zethus::ltx25::Ltx25Connector> connector = zethus::ltx25::Ltx25Connector::create(ctx, kind.connector, activation, source);
  ZT_REQUIRE_OK(connector);
  zethus::ltx25::ConnectorInputs inputs;
  inputs.tokens = kTokens;
  inputs.features = features;
  inputs.mask = mask;
  zethus::Result<zethus::ltx25::ConnectorResult> run = connector.value().run(inputs, false);
  ZT_REQUIRE_OK(run);
  std::printf("%s head (%s): connector run %.2fs\n", kind.name, mode == Mode::F32 ? "f32" : "bf16", run.value().seconds);
  judge(prefix + "final", run.value().out, gold.get(prefix + "final"),
        mode == Mode::F32 ? Rule{kChainRelL2} : Rule{bf16_bound(floors, prefix + "final")});
}

}  // namespace golden::connector
