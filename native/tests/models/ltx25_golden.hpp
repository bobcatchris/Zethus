// Support for the tests that run one LTX 2.5 block with the real checkpoint's weights and compare every stage against the
// golden tensors the engine's own block produced (native/tools/ltx_block_golden.py). Shared by the host-reference test and
// the device test, so both judge by the same rules.
//
// The rules are written down before any native number is looked at:
//
//   float32 run against the golden float32 tensors, every stage:   relative L2 error <= 2e-5   and
//                                                                  largest absolute error <= 1e-4 * the stage's largest |value|
//   bfloat16 run against the same float32 golden, every stage:    relative L2 error <= max(3 * the engine's own bfloat16-vs-
//                                                                  float32 error for that stage, 2e-3)
//
// The bfloat16 allowance is therefore "no worse than three times the noise the engine itself has when it runs in bfloat16";
// the stages the golden derives (q and k after their norm and RoPE, the probabilities) take the allowance of the engine
// tensor they come from.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace golden {

// These tests judge the reference path of the LTX stages' linears (W8A16: the int8 rows decoded to the activation type): the engine's tensors are that path's
// and the bars above are made for it. The stages' Auto is W8A8 on an NVIDIA device (BlockOptions::int8_linear), so the binary pins the reference unless the
// environment already names a form (ZETHUS_LTX_LINEAR=w8a8 runs the same bars under W8A8, which they are not made for). On any other backend Auto is the
// reference already and this changes nothing.
inline const bool kReferenceLinear = [] {
#if defined(_WIN32)
  if (std::getenv("ZETHUS_LTX_LINEAR") == nullptr) (void)_putenv_s("ZETHUS_LTX_LINEAR", "w8a16");
#else
  (void)setenv("ZETHUS_LTX_LINEAR", "w8a16", 0);
#endif
  return true;
}();

inline constexpr std::uint32_t kTokens = 64;
inline constexpr std::uint32_t kContext = 32;
inline constexpr double kF32RelL2 = 2e-5;
inline constexpr double kF32MaxAbsOfPeak = 1e-4;
inline constexpr double kBf16Multiple = 3.0;
inline constexpr double kBf16Floor = 2e-3;

inline std::filesystem::path golden_dir() {
  const char* env = std::getenv("ZETHUS_GOLDEN_DIR");
  if (env != nullptr && *env != '\0') return std::filesystem::path(env);
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "Temp" / "golden";
}

// What differs between the golden of one stream of the model and the golden of another: the stream's weights and size, the tokens
// the golden pass runs on, the files (the golden tensors under golden_dir(), never committed; their summary under
// native/tests/data/, committed) and the tools that write them. The whole-transformer and the sampler tests (the headers
// ltx25_transformer_golden.hpp and ltx25_sampler_golden.hpp) take one as their last argument and default to the video stream's, so
// the tests written for the video stream are unchanged; the audio stream's tests pass audio_spec() and are judged by the same rules.
struct StreamSpec {
  const char* label;                // for the log: "video" or "audio"
  zethus::ltx25::Stream stream;     // whose weights
  zethus::ltx25::ModelDims dims;    // the stream's shape
  std::uint32_t tokens;             // latent tokens of the golden pass
  std::uint32_t context;            // context tokens
  std::uint32_t channels;           // channels of one latent token
  const char* forward_name;         // the forward golden: its file's stem and its key in the summary
  const char* forward_schema;
  const char* forward_summary;      // the summary's file name under native/tests/data/
  const char* forward_tool;         // what writes it, named in the skip message
  const char* chain_name;           // the chain golden's file stem
  const char* chain_schema;
  const char* chain_summary;
  const char* chain_tool;
};

// The video stream: 64 latent tokens (a 2 x 4 x 8 grid) and 32 context tokens.
inline const StreamSpec& video_spec() {
  static const StreamSpec spec{"video",
                               zethus::ltx25::Stream::Video,
                               zethus::ltx25::video_stream_dims(),
                               kTokens,
                               kContext,
                               128,
                               "ltx25_transformer_t64_s32",
                               "zethus.native.ltx_transformer_golden/1",
                               "ltx25_transformer_golden.json",
                               "native/tools/ltx_transformer_golden.py",
                               "ltx25_sampler_t64_s32",
                               "zethus.native.ltx_sampler_golden/1",
                               "ltx25_sampler_golden.json",
                               "native/tools/ltx_sampler_golden.py --what chain --bf16"};
  return spec;
}

// The audio stream: 125 latent tokens (5 seconds at 25 per second) and 32 context tokens, already at the stream's width.
inline const StreamSpec& audio_spec() {
  static const StreamSpec spec{"audio",
                               zethus::ltx25::Stream::Audio,
                               zethus::ltx25::audio_stream_dims(),
                               125,
                               32,
                               128,
                               "ltx25_audio_t125_s32",
                               "zethus.native.ltx_audio_golden/1",
                               "ltx25_audio_golden.json",
                               "native/tools/ltx_audio_golden.py --what forward",
                               "ltx25_audio_chain_t125_s32",
                               "zethus.native.ltx_audio_golden/1",
                               "ltx25_audio_golden.json",
                               "native/tools/ltx_audio_golden.py --what chain"};
  return spec;
}

inline std::string golden_name(std::uint32_t block) {
  return zethus::strf("ltx25_block%02u_t%u_s%u", block, kTokens, kContext);
}

// The distilled transformer checkpoint, or a skip of the calling case.
inline std::filesystem::path need_checkpoint() {
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const zethus::models::ltx25::FileSpec& f : zethus::models::ltx25::distilled_files()) {
    if (f.id != "transformer") continue;
    if (const auto found = zethus::models::locate_checkpoint(root, f.path)) return *found;
    ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
  }
  zt::fatal(__FILE__, __LINE__, "the family has no transformer component");
}

// All tensors of one golden file, as float32.
class GoldenFile {
 public:
  explicit GoldenFile(std::uint32_t block) : block_(block) {
    path_ = golden_dir() / (golden_name(block) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run native/tools/ltx_block_golden.py --blocks " +
              std::to_string(block) + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* block_meta = file_->index().find_metadata("block");
    ZT_REQUIRE(block_meta != nullptr);
    ZT_REQUIRE_EQ(*block_meta, std::to_string(block));
  }

  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }

  std::vector<float> get(const std::string& name) const {
    const zethus::TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    if (info->dtype != zethus::DType::F32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float32");
    zethus::Result<std::span<const std::byte>> bytes = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<float> out(static_cast<std::size_t>(info->element_count));
    std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(float));
    return out;
  }

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::uint32_t block_;
  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// The engine's own bfloat16-vs-float32 error per stage for one golden, from the committed summary.
inline std::map<std::string, double> engine_noise(std::uint32_t block) {
  std::map<std::string, double> out;
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_block_golden.json";
  std::ifstream in(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(golden_name(block));
  ZT_REQUIRE(entry != nullptr);
  const zethus::json::Value* noise = entry->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const zethus::json::Member& m : noise->as_object()) {
    const zethus::json::Value* rel = m.value.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out[m.key] = rel->as_number().f64;
  }
  return out;
}

// The stage whose engine noise bounds a stage the golden derives.
inline std::string noise_stage(const std::string& stage) {
  const char tag = stage.back();
  if (stage.rfind("qn", 0) == 0 || stage.rfind("qr", 0) == 0) return std::string("q_proj") + tag;
  if (stage.rfind("kn", 0) == 0 || stage.rfind("kr", 0) == 0) return std::string("k_proj") + tag;
  if (stage.rfind("probs", 0) == 0) return std::string("core") + tag;
  return stage;
}

struct Distance {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};  // the reference's largest |value|
};

inline Distance distance(const std::vector<float>& got, const std::vector<float>& want) {
  Distance d;
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double e = static_cast<double>(got[i]) - w;
    diff += e * e;
    norm += w * w;
    d.max_abs = std::max(d.max_abs, std::fabs(e));
    d.peak = std::max(d.peak, std::fabs(w));
  }
  d.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  return d;
}

inline const char* const kStages[] = {"n1",           "q_proj1", "k_proj1", "v_proj1", "gate_logits1", "qn1",     "kn1",     "qr1",   "kr1",
                                      "probs1",       "core1",   "a1",      "x1",      "ctx_mod",      "n2",      "q_proj2", "k_proj2",
                                      "v_proj2",      "gate_logits2", "qn2", "kn2",     "probs2",       "core2",   "a2",      "x2",    "nf",
                                      "h1",           "f",       "out"};

enum class Mode { F32, Bf16 };

// Runs the block on the golden inputs and judges every stage. Returns the run's wall time.
inline double verify(zethus::host::Context& ctx, std::uint32_t block_index, zethus::DType activation, Mode mode,
                     const zethus::ltx25::BlockOptions& options = {}) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const GoldenFile gold(block_index);
  std::map<std::string, double> noise;
  if (mode == Mode::Bf16) noise = engine_noise(block_index);

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointBlockSource source(checkpoint.value(), block_index);
  const zethus::ltx25::BlockDims dims{};  // the 22B model's

  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25Block> block = zethus::ltx25::Ltx25Block::create(ctx, dims, activation, source, options);
  ZT_REQUIRE_OK(block);
  const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> x = gold.get("x"), context = gold.get("context"), mod = gold.get("mod"), prompt_mod = gold.get("prompt_mod"),
                           cos = gold.get("cos"), sin = gold.get("sin");
  zethus::ltx25::BlockInputs inputs;
  inputs.tokens = kTokens;
  inputs.context_tokens = kContext;
  inputs.x = x;
  inputs.context = context;
  inputs.mod = mod;
  inputs.prompt_mod = prompt_mod;
  inputs.cos = cos;
  inputs.sin = sin;

  zethus::Result<zethus::ltx25::BlockResult> run = block.value().run(inputs, true);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::BlockResult& result = run.value();
  ZT_REQUIRE_EQ(result.stages.size(), std::size(kStages));

  const char* label = mode == Mode::F32 ? "f32" : "bf16";
  std::printf("block %u (%s): load %.2fs, run %.2fs\n", block_index, label, load_seconds, result.seconds);
  for (std::size_t i = 0; i < std::size(kStages); ++i) {
    const zethus::ltx25::BlockStage& stage = result.stages[i];
    ZT_CHECK_EQ(stage.name, std::string(kStages[i]));
    const std::vector<float> want = gold.get(kStages[i]);
    if (want.size() != stage.values.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("stage %s has %zu values, the golden %zu", kStages[i], stage.values.size(), want.size()));
      continue;
    }
    const Distance d = distance(stage.values, want);
    bool ok;
    double bound_rel;
    double bound_abs = 0.0;
    if (mode == Mode::F32) {
      bound_rel = kF32RelL2;
      bound_abs = kF32MaxAbsOfPeak * d.peak;
      ok = d.rel_l2 <= bound_rel && d.max_abs <= bound_abs;
    } else {
      const auto found = noise.find(noise_stage(kStages[i]));
      const double engine = found != noise.end() ? found->second : 0.0;
      bound_rel = std::max(kBf16Multiple * engine, kBf16Floor);
      ok = d.rel_l2 <= bound_rel;
    }
    std::printf("  %-13s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e%s %s\n", kStages[i], d.rel_l2, d.max_abs, d.peak, bound_rel,
                mode == Mode::F32 ? zethus::strf(" / %.3e", bound_abs).c_str() : "", ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("block %u %s stage %s: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", block_index, label,
                                      kStages[i], d.rel_l2, bound_rel, d.max_abs, bound_abs));
    }
  }
  return result.seconds;
}

// The block as the pipeline runs it: bfloat16 activations, no capture, and the attention kernel the options name (the fused one for the check below). A capture
// reads the probabilities, which only the dense form has, so `verify` above always runs dense; this is the check that the fused form lands where the engine's
// block does. Only the block's output is visible without a capture, so it is judged against the golden "out" under the bfloat16 policy (three times the
// engine's own error for that stage, floor kBf16Floor), and printed beside how far the dense form's output is from the same golden and from the fused one.
inline void verify_fused(zethus::host::Context& ctx, std::uint32_t block_index) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const GoldenFile gold(block_index);
  const std::map<std::string, double> noise = engine_noise(block_index);

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointBlockSource source(checkpoint.value(), block_index);
  const zethus::ltx25::BlockDims dims{};  // the 22B model's

  const std::vector<float> x = gold.get("x"), context = gold.get("context"), mod = gold.get("mod"), prompt_mod = gold.get("prompt_mod"),
                           cos = gold.get("cos"), sin = gold.get("sin"), want = gold.get("out");
  zethus::ltx25::BlockInputs inputs;
  inputs.tokens = kTokens;
  inputs.context_tokens = kContext;
  inputs.x = x;
  inputs.context = context;
  inputs.mod = mod;
  inputs.prompt_mod = prompt_mod;
  inputs.cos = cos;
  inputs.sin = sin;

  const auto run_with = [&](zethus::ltx25::BlockOptions::AttentionKernel kernel) {
    zethus::ltx25::BlockOptions options;
    options.attention_kernel = kernel;
    zethus::Result<zethus::ltx25::Ltx25Block> block = zethus::ltx25::Ltx25Block::create(ctx, dims, zethus::DType::BF16, source, options);
    ZT_REQUIRE_OK(block);
    zethus::Result<zethus::ltx25::BlockResult> run = block.value().run(inputs, false);
    ZT_REQUIRE_OK(run);
    return run.value();
  };
  const zethus::ltx25::BlockResult dense = run_with(zethus::ltx25::BlockOptions::AttentionKernel::Dense);
  const zethus::ltx25::BlockResult fused = run_with(zethus::ltx25::BlockOptions::AttentionKernel::Flash);
  ZT_REQUIRE_EQ(fused.x.size(), want.size());
  ZT_REQUIRE_EQ(dense.x.size(), want.size());

  const auto found = noise.find("out");
  const double engine = found != noise.end() ? found->second : 0.0;
  const double bound = std::max(kBf16Multiple * engine, kBf16Floor);
  const Distance fused_vs_golden = distance(fused.x, want);
  const Distance dense_vs_golden = distance(dense.x, want);
  const Distance fused_vs_dense = distance(fused.x, dense.x);
  std::printf("block %u (bf16, fused attention, no capture): out rel_l2 against the golden %.3e (dense form %.3e), fused against dense %.3e, bound %.3e, run %.3fs (dense %.3fs)\n",
              block_index, fused_vs_golden.rel_l2, dense_vs_golden.rel_l2, fused_vs_dense.rel_l2, bound, fused.seconds, dense.seconds);
  ZT_CHECK(fused_vs_golden.rel_l2 <= bound);
  ZT_CHECK(dense_vs_golden.rel_l2 <= bound);
}

}  // namespace golden
