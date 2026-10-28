// Support for the tests that run the JOINT forward of the LTX 2.5 transformer (the video stream and the audio stream, 48 blocks of
// both with the audio/video cross attention between them, the two output heads) with the real checkpoint's weights and compare
// every stage against the golden tensors the engine's own audio/video model produced (native/tools/ltx_joint_golden.py). Shared by
// the host-reference test and the device test, so both judge by the same rules, which are the single-stream tests' (ltx25_golden.hpp,
// ltx25_transformer_golden.hpp):
//
//   float32 run against the golden float32 tensors, every stage:   relative L2 error <= 2e-5   and
//                                                                  largest absolute error <= 1e-4 * the stage's largest |value|
//   bfloat16 run against the same float32 golden, every stage:    relative L2 error <= max(3 * the engine's own bfloat16-vs-
//                                                                  float32 error for that stage, 2e-3)
//
// where the engine's error for a stage is the largest over the realisations of its own bfloat16 rounding that the golden tool ran
// (the chain on the golden's inputs and chains on slightly perturbed ones), see engine_noise below.
//
// except that the tensors the runner forms on the host in float32 whatever the activation type is (each stream's timestep sinusoids
// and position tables: t_proj, cs_proj, cg_proj, cos, sin, cross_cos, cross_sin) are held to the float32 rule in a bfloat16 run too.
//
// A stage is a tensor of the forward: each stream's input projection and conditioning (the main AdaLN, the prompt AdaLN, the two
// cross AdaLN heads, the self and the cross position tables), and for every block the eight tensors the block's phases make
// (v_pre_cross, a_pre_cross: the streams after their text cross-attention; a2v_out, v2a_out: the two cross attentions' outputs
// before the gates; v_post_cross, a_post_cross: the streams after taking the updates; v_block, a_block: the streams after the
// block), then each stream's output head. Every stage is compared against the engine's own value of that stage, not against a value
// derived from the stage before it, so an error that enters at block 7 is seen at block 7.
//
// Three views of the same forward, as in the single-stream tests:
//   the free-running chain      what the runner produces from the inputs, against the engine's stage after stage; the stages that
//                               depend on the chain are judged against the chain's own measured sensitivity (below)
//   every block given the       each block fed the engine's own two streams and conditioning, so there is nothing upstream to
//   engine's inputs             amplify: the strict float32 rule at every depth, for all eight stages of every block
//   the heads given the         each output head fed the engine's last stream: the strict float32 rule
//   engine's streams
//
// ZETHUS_JOINT_GOLDEN_LAYERS=<n> runs the n-block smoke golden (ltx_joint_golden.py --layers n) instead of the 48-block one: a few
// seconds instead of several minutes, for bring-up. The committed summary and its bfloat16 noise figures are the 48-block run's, so
// the bfloat16 case needs all 48.
#pragma once

#include <algorithm>
#include <array>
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
#include <string_view>
#include <vector>

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_model.hpp"

namespace golden::joint {

inline constexpr std::uint32_t kVideoTokens = 64;  // a 8 x 2 x 4 latent grid
inline constexpr std::uint32_t kAudioTokens = 67;
inline constexpr std::uint32_t kContextTokens = 32;
inline constexpr std::uint32_t kFullLayers = 48;
inline constexpr const char* kSchema = "zethus.native.ltx_joint_golden/1";
inline constexpr const char* kFullName = "ltx25_joint_v64_a67_s32";
inline constexpr const char* kTool = "native/tools/ltx_joint_golden.py";

// How many blocks the golden has: all 48, or what ZETHUS_JOINT_GOLDEN_LAYERS asks for.
inline std::uint32_t layers() {
  const char* env = std::getenv("ZETHUS_JOINT_GOLDEN_LAYERS");
  if (env == nullptr || *env == '\0') return kFullLayers;
  const long value = std::strtol(env, nullptr, 10);
  if (value < 1 || value > static_cast<long>(kFullLayers)) zt::fatal(__FILE__, __LINE__, "ZETHUS_JOINT_GOLDEN_LAYERS must be between 1 and 48");
  return static_cast<std::uint32_t>(value);
}

inline std::string golden_name(std::uint32_t blocks = layers()) {
  return blocks == kFullLayers ? std::string(kFullName) : zethus::strf("%s_L%u", kFullName, blocks);
}

// The 22B model's two streams and cross attention, with the golden's number of blocks.
inline zethus::ltx25::JointDims dims() {
  zethus::ltx25::JointDims d;
  d.video.layers = layers();
  d.audio.layers = layers();
  return d;
}

inline std::filesystem::path summary_path() {
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_joint_golden.json";
}

inline zethus::json::Value load_summary() {
  std::ifstream in(summary_path(), std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

inline const zethus::json::Value& golden_entry(const zethus::json::Value& root) {
  const zethus::json::Value* goldens = root.find("golden");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(kFullName);
  ZT_REQUIRE(entry != nullptr);
  return *entry;
}

// The engine's own bfloat16-vs-float32 error per stage (the 48-block run's; the eight position tables have none): the largest
// relative L2 error among several rounding realisations of the engine's bfloat16 chain, which the summary lists one by one
// (rel_l2_by_realization). One chain is one draw of the noise, and at the deep blocks' cross attention outputs the draws differ
// by a factor of three, so a bound taken from a single draw would be a coin toss for every other implementation.
inline std::map<std::string, double> engine_noise(const zethus::json::Value& root) {
  std::map<std::string, double> out;
  const zethus::json::Value* noise = golden_entry(root).find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const zethus::json::Member& m : noise->as_object()) {
    const zethus::json::Value* rel = m.value.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out[m.key] = rel->as_number().f64;
  }
  return out;
}

// The eight tensors a joint block makes, in the order the golden records them.
inline constexpr std::array<const char*, 8> kBlockKinds = {"v_pre_cross", "a_pre_cross", "a2v_out", "v2a_out", "v_post_cross", "a_post_cross", "v_block", "a_block"};

inline std::string block_stage(const char* kind, std::uint32_t index) { return zethus::strf("%s%02u", kind, index); }

// Every stage of the forward, in the order the runner reports them (the 48-block golden's summary holds the same list).
inline std::vector<std::string> stage_order(std::uint32_t blocks) {
  std::vector<std::string> names;
  for (const char* prefix : {"v_", "a_"}) {
    for (const char* n : {"x0", "t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod", "cos", "sin", "cs_proj", "cs_h1", "cs_emb", "cs_mod", "cg_proj",
                          "cg_h1", "cg_emb", "cg_mod", "cross_cos", "cross_sin"}) {
      names.push_back(std::string(prefix) + n);
    }
  }
  for (std::uint32_t i = 0; i < blocks; ++i) {
    for (const char* kind : kBlockKinds) names.push_back(block_stage(kind, i));
  }
  for (const char* prefix : {"v_", "a_"}) {
    for (const char* n : {"out_shift", "out_scale", "out_norm", "velocity"}) names.push_back(std::string(prefix) + n);
  }
  return names;
}

// The tensors the runner forms on the host in float32 in every run.
inline bool formed_in_float32(const std::string& stage) {
  if (stage.size() < 3 || stage[1] != '_' || (stage[0] != 'v' && stage[0] != 'a')) return false;
  const std::string_view rest = std::string_view(stage).substr(2);
  return rest == "t_proj" || rest == "cos" || rest == "sin" || rest == "cs_proj" || rest == "cg_proj" || rest == "cross_cos" || rest == "cross_sin";
}

// All tensors of the golden file, as float32.
class File {
 public:
  File() {
    path_ = golden_dir() / (golden_name() + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      const std::uint32_t n = layers();
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + kTool + (n == kFullLayers ? "" : " --layers " + std::to_string(n)) + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", kSchema);
    expect_metadata("layers", std::to_string(layers()));
    expect_metadata("video_tokens", std::to_string(kVideoTokens));
    expect_metadata("audio_tokens", std::to_string(kAudioTokens));
    expect_metadata("context", std::to_string(kContextTokens));
  }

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
  void expect_metadata(const char* key, const std::string& value) const {
    const std::string* found = file_->index().find_metadata(key);
    if (found == nullptr || *found != value) {
      zt::fatal(__FILE__, __LINE__,
                zethus::strf("the golden file's metadata '%s' is '%s', the tests need '%s'", key, found ? found->c_str() : "(absent)", value.c_str()));
    }
  }

  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// Everything a block is given besides the two streams: the engine's own conditioning and tables.
struct Conditioning {
  std::vector<float> v_context, v_mod, v_prompt_mod, v_cos, v_sin, v_cs_mod, v_cg_mod, v_cross_cos, v_cross_sin;
  std::vector<float> a_context, a_mod, a_prompt_mod, a_cos, a_sin, a_cs_mod, a_cg_mod, a_cross_cos, a_cross_sin;

  explicit Conditioning(const File& gold)
      : v_context(gold.get("v_context")), v_mod(gold.get("v_mod")), v_prompt_mod(gold.get("v_prompt_mod")), v_cos(gold.get("v_cos")),
        v_sin(gold.get("v_sin")), v_cs_mod(gold.get("v_cs_mod")), v_cg_mod(gold.get("v_cg_mod")), v_cross_cos(gold.get("v_cross_cos")),
        v_cross_sin(gold.get("v_cross_sin")), a_context(gold.get("a_context")), a_mod(gold.get("a_mod")), a_prompt_mod(gold.get("a_prompt_mod")),
        a_cos(gold.get("a_cos")), a_sin(gold.get("a_sin")), a_cs_mod(gold.get("a_cs_mod")), a_cg_mod(gold.get("a_cg_mod")),
        a_cross_cos(gold.get("a_cross_cos")), a_cross_sin(gold.get("a_cross_sin")) {}

  zethus::ltx25::JointBlockInputs inputs(std::span<const float> video_x, std::span<const float> audio_x) const {
    zethus::ltx25::JointBlockInputs in;
    in.video = zethus::ltx25::BlockInputs{kVideoTokens, kContextTokens, video_x, v_context, v_mod, v_prompt_mod, v_cos, v_sin, {}};
    in.audio = zethus::ltx25::BlockInputs{kAudioTokens, kContextTokens, audio_x, a_context, a_mod, a_prompt_mod, a_cos, a_sin, {}};
    in.video_cross = {v_cs_mod, v_cg_mod, v_cross_cos, v_cross_sin};
    in.audio_cross = {a_cs_mod, a_cg_mod, a_cross_cos, a_cross_sin};
    return in;
  }
};

// Block `index` of the checkpoint: both streams' blocks and the cross attention.
inline zethus::Result<zethus::ltx25::Ltx25JointBlock> make_block(zethus::host::Context& ctx, const zethus::SafetensorsFile& checkpoint,
                                                                 const zethus::ltx25::JointDims& d, std::uint32_t index, zethus::DType activation,
                                                                 const zethus::ltx25::BlockOptions& options) {
  zethus::ltx25::CheckpointBlockSource video(checkpoint, index, zethus::ltx25::Stream::Video);
  zethus::ltx25::CheckpointBlockSource audio(checkpoint, index, zethus::ltx25::Stream::Audio);
  zethus::ltx25::CheckpointCrossSource cross(checkpoint, index);
  return zethus::ltx25::Ltx25JointBlock::create(ctx, d.video.block, d.audio.block, d.cross, activation, video, audio, cross, options);
}

inline const std::vector<float>& stage_values(const std::vector<zethus::ltx25::BlockStage>& stages, const char* name) {
  for (const zethus::ltx25::BlockStage& s : stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, std::string("the joint block reported no stage '") + name + "'");
}

// The eight tensors of a block run that captured its stages, in kBlockKinds order.
inline std::array<const std::vector<float>*, 8> block_tensors(const zethus::ltx25::JointBlockResult& r) {
  return {&stage_values(r.video_stages, "x2"),   &stage_values(r.audio_stages, "x2"),  &stage_values(r.video_stages, "a_a2v"),
          &stage_values(r.audio_stages, "a_v2a"), &stage_values(r.video_stages, "x3"), &stage_values(r.audio_stages, "x3"),
          &r.video,                              &r.audio};
}

struct Report {
  double load_seconds{0.0};  // creating the model: reading and uploading the heads' layers
  double run_seconds{0.0};   // the forward, block loading included
  double block_load_seconds{0.0};
  double block_run_seconds{0.0};
  double video_velocity_rel_l2{0.0};
  double audio_velocity_rel_l2{0.0};
};

// ----------------------------------------------------------------------------------- the chain's own sensitivity
//
// As in the single-stream tests (ltx25_transformer_golden.hpp): the blocks amplify differences, so the free-running float32 rule
// for the stages that depend on the chain cannot be a fixed number written before the data. It is measured on the native chain
// itself. The 48 joint blocks are run from the golden streams and conditioning once as given and `kNoiseSeeds` times with noise
// injected into BOTH streams after every block, each element multiplied by (1 + e) with e uniform in +/- kNoiseAmplitude; the
// drift at a stage is the largest relative L2 distance, over the seeds, between a noisy chain's tensor and the clean one's. The
// amplitude is the single-stream tests' value (a relative RMS of 2.5e-7 per element), which those tests took from the largest local
// error of their blocks; it is not a tuning knob. The joint blocks' own largest local error, which
// verify_blocks_given_the_engines_inputs prints for every block, is larger (1.692e-6 at stage v2a_out10 on the host reference,
// 4.175e-6 on the device), so the drift measured here is smaller than the drift of a chain whose blocks each erred by that much.
// What stands between that and a defect is the factor kDriftMultiple and the strict local rule that every block must still meet;
// the host and the device runs met the bounds this gives (the closest stage at 0.54 and at 0.81 of its bound).
//
// A free-running float32 stage then passes when its distance from the engine's golden is at most max(2e-5, kDriftMultiple * the
// drift at that stage), and its absolute limit scales by the same factor. The conditioning, the tables, the shift and the scale
// do not depend on the chain and keep the strict rule, and so does every block's local error.
inline constexpr std::uint32_t kNoiseSeeds = 3;
inline constexpr double kNoiseAmplitude = 4.33e-7;
inline constexpr double kDriftMultiple = 3.0;

// The measured drift of every chain-dependent stage, by stage name.
using Drift = std::map<std::string, double>;

inline std::optional<double> drift_of(const Drift& drift, const std::string& stage) {
  const auto found = drift.find(stage);
  if (found == drift.end()) return std::nullopt;
  return found->second;
}

class NoiseSource {
 public:
  explicit NoiseSource(std::uint64_t seed) : state_(seed * 2862933555777941757ULL + 3037000493ULL) {}
  // Uniform in (-1, 1).
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }

 private:
  std::uint64_t state_;
};

inline void perturb(std::vector<float>& values, NoiseSource& noise) {
  for (float& v : values) v = static_cast<float>(static_cast<double>(v) * (1.0 + kNoiseAmplitude * noise.next()));
}

// Runs the chain clean and noisy as described above, on the golden streams and conditioning. Each head is applied to every chain's
// last stream, with the golden embedded timestep.
inline Drift measure_chain_sensitivity(zethus::host::Context& ctx, const zethus::ltx25::BlockOptions& options = {}) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const File gold;
  const Conditioning conditioning(gold);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::JointDims d = dims();

  std::vector<std::vector<float>> video(1 + kNoiseSeeds, gold.get("v_x0")), audio(1 + kNoiseSeeds, gold.get("a_x0"));
  std::vector<NoiseSource> noise;
  for (std::uint32_t s = 0; s < kNoiseSeeds; ++s) noise.emplace_back(101 + s);
  Drift drift;
  for (std::uint32_t i = 0; i < d.video.layers; ++i) {
    for (const char* kind : kBlockKinds) drift[block_stage(kind, i)] = 0.0;
  }
  for (const char* name : {"v_out_norm", "v_velocity", "a_out_norm", "a_velocity"}) drift[name] = 0.0;

  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < d.video.layers; ++i) {
    zethus::Result<zethus::ltx25::Ltx25JointBlock> block = make_block(ctx, checkpoint.value(), d, i, zethus::DType::F32, options);
    ZT_REQUIRE_OK(block);
    std::array<std::vector<float>, 8> clean;
    for (std::uint32_t c = 0; c <= kNoiseSeeds; ++c) {
      zethus::Result<zethus::ltx25::JointBlockResult> run = block.value().run(conditioning.inputs(video[c], audio[c]), true);
      ZT_REQUIRE_OK(run);
      const std::array<const std::vector<float>*, 8> tensors = block_tensors(run.value());
      if (c == 0) {
        for (std::size_t k = 0; k < tensors.size(); ++k) clean[k] = *tensors[k];
        video[0] = run.value().video;
        audio[0] = run.value().audio;
        continue;
      }
      video[c] = run.value().video;
      audio[c] = run.value().audio;
      // the stages inside the block, seen through the noise injected by the blocks before it
      for (std::size_t k = 0; k + 2 < tensors.size(); ++k) {
        double& slot = drift[block_stage(kBlockKinds[k], i)];
        slot = std::max(slot, golden::distance(*tensors[k], clean[k]).rel_l2);
      }
      // the streams leaving the block, with this block's noise added
      perturb(video[c], noise[c - 1]);
      perturb(audio[c], noise[c - 1]);
      double& v_slot = drift[block_stage("v_block", i)];
      double& a_slot = drift[block_stage("a_block", i)];
      v_slot = std::max(v_slot, golden::distance(video[c], clean[6]).rel_l2);
      a_slot = std::max(a_slot, golden::distance(audio[c], clean[7]).rel_l2);
    }
  }

  const std::vector<float> v_t_emb = gold.get("v_t_emb"), a_t_emb = gold.get("a_t_emb");
  zethus::ltx25::CheckpointModelSource video_source(checkpoint.value(), zethus::ltx25::Stream::Video);
  zethus::ltx25::CheckpointModelSource audio_source(checkpoint.value(), zethus::ltx25::Stream::Audio);
  zethus::Result<zethus::ltx25::Ltx25Model> video_model = zethus::ltx25::Ltx25Model::create(ctx, d.video, zethus::DType::F32, video_source, options);
  ZT_REQUIRE_OK(video_model);
  zethus::Result<zethus::ltx25::Ltx25Model> audio_model = zethus::ltx25::Ltx25Model::create(ctx, d.audio, zethus::DType::F32, audio_source, options);
  ZT_REQUIRE_OK(audio_model);
  zethus::Result<zethus::ltx25::HeadResult> v_base = video_model.value().output_head(video[0], v_t_emb, kVideoTokens);
  ZT_REQUIRE_OK(v_base);
  zethus::Result<zethus::ltx25::HeadResult> a_base = audio_model.value().output_head(audio[0], a_t_emb, kAudioTokens);
  ZT_REQUIRE_OK(a_base);
  for (std::uint32_t c = 1; c <= kNoiseSeeds; ++c) {
    zethus::Result<zethus::ltx25::HeadResult> v_noisy = video_model.value().output_head(video[c], v_t_emb, kVideoTokens);
    ZT_REQUIRE_OK(v_noisy);
    zethus::Result<zethus::ltx25::HeadResult> a_noisy = audio_model.value().output_head(audio[c], a_t_emb, kAudioTokens);
    ZT_REQUIRE_OK(a_noisy);
    drift["v_out_norm"] = std::max(drift["v_out_norm"], golden::distance(v_noisy.value().normed, v_base.value().normed).rel_l2);
    drift["v_velocity"] = std::max(drift["v_velocity"], golden::distance(v_noisy.value().velocity, v_base.value().velocity).rel_l2);
    drift["a_out_norm"] = std::max(drift["a_out_norm"], golden::distance(a_noisy.value().normed, a_base.value().normed).rel_l2);
    drift["a_velocity"] = std::max(drift["a_velocity"], golden::distance(a_noisy.value().velocity, a_base.value().velocity).rel_l2);
  }

  std::printf("joint chain sensitivity (float32, %u noise seeds of relative RMS %.2e per block; %.1fs):\n", kNoiseSeeds, kNoiseAmplitude / std::sqrt(3.0),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  for (std::uint32_t i = 0; i < d.video.layers; ++i) {
    std::printf("  block%02u drift", i);
    for (const char* kind : kBlockKinds) std::printf("  %s %.2e", kind, drift[block_stage(kind, i)]);
    std::printf("\n");
  }
  std::printf("  heads drift  v_out_norm %.3e  v_velocity %.3e  a_out_norm %.3e  a_velocity %.3e\n", drift["v_out_norm"], drift["v_velocity"],
              drift["a_out_norm"], drift["a_velocity"]);
  return drift;
}

// Runs the forward on the golden inputs and judges every stage. In a float32 run, `drift` (when given) relaxes the stages that
// depend on the chain as described above.
inline Report verify(zethus::host::Context& ctx, zethus::DType activation, golden::Mode mode, const zethus::ltx25::BlockOptions& options = {},
                     const Drift* drift = nullptr) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const File gold;
  const zethus::json::Value summary = load_summary();
  const zethus::ltx25::JointDims d = dims();
  const std::vector<std::string> order = stage_order(d.video.layers);
  std::map<std::string, double> noise;
  if (mode == golden::Mode::Bf16) {
    if (d.video.layers != kFullLayers) ZT_SKIP("the engine's bfloat16 noise is recorded for the 48-block golden only (unset ZETHUS_JOINT_GOLDEN_LAYERS)");
    noise = engine_noise(summary);
  }

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointJointSource source(checkpoint.value());

  Report report;
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25JointModel> model = zethus::ltx25::Ltx25JointModel::create(ctx, d, activation, source, options);
  ZT_REQUIRE_OK(model);
  report.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> v_latent = gold.get("v_latent"), v_context = gold.get("v_context"), v_positions = gold.get("v_positions"),
                           v_sigma = gold.get("v_sigma"), a_latent = gold.get("a_latent"), a_context = gold.get("a_context"),
                           a_positions = gold.get("a_positions"), a_sigma = gold.get("a_sigma");
  ZT_REQUIRE_EQ(v_sigma.size(), 1U);
  ZT_REQUIRE_EQ(a_sigma.size(), 1U);
  zethus::ltx25::JointInputs inputs;
  inputs.video.tokens = kVideoTokens;
  inputs.video.context_tokens = kContextTokens;
  inputs.video.sigma = v_sigma[0];
  inputs.video.latent = v_latent;
  inputs.video.positions = v_positions;
  inputs.video.context = v_context;
  inputs.audio.tokens = kAudioTokens;
  inputs.audio.context_tokens = kContextTokens;
  inputs.audio.sigma = a_sigma[0];
  inputs.audio.latent = a_latent;
  inputs.audio.positions = a_positions;
  inputs.audio.context = a_context;

  zethus::Result<zethus::ltx25::JointResult> run = model.value().run(inputs, true);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::JointResult& result = run.value();
  report.run_seconds = result.seconds;
  report.block_load_seconds = result.block_load_seconds;
  report.block_run_seconds = result.block_run_seconds;
  ZT_REQUIRE_EQ(result.stages.size(), order.size());

  const char* label = mode == golden::Mode::F32 ? "f32" : "bf16";
  std::printf("joint transformer (%s, %u blocks): heads load %.2fs, forward %.2fs (blocks: load %.2fs, run %.2fs)\n", label, d.video.layers, report.load_seconds,
              report.run_seconds, report.block_load_seconds, report.block_run_seconds);
  double worst = 0.0;
  std::string worst_stage;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const zethus::ltx25::ModelStage& stage = result.stages[i];
    ZT_CHECK_EQ(stage.name, order[i]);
    const std::vector<float> want = gold.get(order[i]);
    if (want.size() != stage.values.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("stage %s has %zu values, the golden %zu", order[i].c_str(), stage.values.size(), want.size()));
      continue;
    }
    const golden::Distance dist = golden::distance(stage.values, want);
    bool ok;
    double bound_rel;
    double bound_abs = 0.0;
    const bool float_rule = mode == golden::Mode::F32 || formed_in_float32(order[i]);
    if (float_rule) {
      // the chain-dependent stages of a float32 run may be relaxed by the measured sensitivity, both limits by the same factor
      double relax = 1.0;
      if (mode == golden::Mode::F32 && drift != nullptr) {
        if (const std::optional<double> measured = drift_of(*drift, order[i])) relax = std::max(1.0, kDriftMultiple * *measured / golden::kF32RelL2);
      }
      bound_rel = golden::kF32RelL2 * relax;
      bound_abs = golden::kF32MaxAbsOfPeak * dist.peak * relax;
      ok = dist.rel_l2 <= bound_rel && dist.max_abs <= bound_abs;
    } else {
      const auto found = noise.find(order[i]);
      if (found == noise.end()) zt::fatal(__FILE__, __LINE__, "the summary has no bfloat16 noise figure for stage '" + order[i] + "'");
      bound_rel = std::max(golden::kBf16Multiple * found->second, golden::kBf16Floor);
      ok = dist.rel_l2 <= bound_rel;
    }
    if (dist.rel_l2 > worst) {
      worst = dist.rel_l2;
      worst_stage = order[i];
    }
    if (order[i] == "v_velocity") report.video_velocity_rel_l2 = dist.rel_l2;
    if (order[i] == "a_velocity") report.audio_velocity_rel_l2 = dist.rel_l2;
    std::printf("  %-15s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e%s %s\n", order[i].c_str(), dist.rel_l2, dist.max_abs, dist.peak, bound_rel,
                float_rule ? zethus::strf(" / %.3e", bound_abs).c_str() : "", ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("%s stage %s: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", label, order[i].c_str(), dist.rel_l2, bound_rel,
                                      dist.max_abs, bound_abs));
    }
  }
  std::printf("  worst stage %s, relative L2 error %.3e\n", worst_stage.c_str(), worst);
  return report;
}

// Each output head on its own, given the engine's stream after the last block and the engine's embedded timestep, against the
// engine's shift, scale, normed stream and velocity, under the strict float32 rule.
inline void verify_heads_given_the_engines_streams(zethus::host::Context& ctx, const zethus::ltx25::BlockOptions& options = {}) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const File gold;
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::JointDims d = dims();
  const struct {
    const char* prefix;
    zethus::ltx25::Stream stream;
    const zethus::ltx25::ModelDims* model;
    std::uint32_t tokens;
  } streams[] = {{"v_", zethus::ltx25::Stream::Video, &d.video, kVideoTokens}, {"a_", zethus::ltx25::Stream::Audio, &d.audio, kAudioTokens}};
  for (const auto& s : streams) {
    zethus::ltx25::CheckpointModelSource source(checkpoint.value(), s.stream);
    zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, *s.model, zethus::DType::F32, source, options);
    ZT_REQUIRE_OK(model);
    const std::string last = block_stage(s.stream == zethus::ltx25::Stream::Video ? "v_block" : "a_block", s.model->layers - 1);
    const std::vector<float> stream = gold.get(last), t_emb = gold.get(std::string(s.prefix) + "t_emb");
    zethus::Result<zethus::ltx25::HeadResult> head = model.value().output_head(stream, t_emb, s.tokens);
    ZT_REQUIRE_OK(head);
    std::printf("joint transformer output head of the %s stream given the engine's stream (f32)\n", s.stream == zethus::ltx25::Stream::Video ? "video" : "audio");
    const auto judge = [&](const char* name, const std::vector<float>& got) {
      const std::string full = std::string(s.prefix) + name;
      const std::vector<float> want = gold.get(full);
      if (want.size() != got.size()) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("head stage %s has %zu values, the golden %zu", full.c_str(), got.size(), want.size()));
        return;
      }
      const golden::Distance dist = golden::distance(got, want);
      const double bound_abs = golden::kF32MaxAbsOfPeak * dist.peak;
      const bool ok = dist.rel_l2 <= golden::kF32RelL2 && dist.max_abs <= bound_abs;
      std::printf("  %-12s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", full.c_str(), dist.rel_l2, dist.max_abs, dist.peak,
                  golden::kF32RelL2, bound_abs, ok ? "ok" : "FAIL");
      if (!ok) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("head stage %s given the engine's stream: rel_l2 %.3e, max_abs %.3e (bound %.3e)", full.c_str(),
                                                            dist.rel_l2, dist.max_abs, bound_abs));
      }
    };
    judge("out_shift", head.value().shift);
    judge("out_scale", head.value().scale);
    judge("out_norm", head.value().normed);
    judge("velocity", head.value().velocity);
  }
}

// Every block on its own, each given the ENGINE's two streams for it (the engine's streams after the block before, its
// conditioning tensors, its tables), all eight of its tensors judged against the engine's under the strict float32 rule. The free-
// running chain above compounds whatever differences two correct implementations have; this isolates what each block does by
// itself, the two cross attentions and their gated updates included.
inline Report verify_blocks_given_the_engines_inputs(zethus::host::Context& ctx, const zethus::ltx25::BlockOptions& options = {}) {
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const File gold;
  const Conditioning conditioning(gold);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::JointDims d = dims();

  std::vector<float> video = gold.get("v_x0"), audio = gold.get("a_x0");
  Report report;
  std::printf("joint transformer blocks given the engine's inputs (f32, %u blocks)\n", d.video.layers);
  double worst = 0.0;
  std::string worst_stage;
  for (std::uint32_t i = 0; i < d.video.layers; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    zethus::Result<zethus::ltx25::Ltx25JointBlock> block = make_block(ctx, checkpoint.value(), d, i, zethus::DType::F32, options);
    ZT_REQUIRE_OK(block);
    report.block_load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    zethus::Result<zethus::ltx25::JointBlockResult> run = block.value().run(conditioning.inputs(video, audio), true);
    ZT_REQUIRE_OK(run);
    report.block_run_seconds += run.value().seconds;
    const std::array<const std::vector<float>*, 8> tensors = block_tensors(run.value());
    for (std::size_t k = 0; k < tensors.size(); ++k) {
      const std::string name = block_stage(kBlockKinds[k], i);
      const std::vector<float> want = gold.get(name);
      if (want.size() != tensors[k]->size()) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("%s has %zu values, the golden %zu", name.c_str(), tensors[k]->size(), want.size()));
        continue;
      }
      const golden::Distance dist = golden::distance(*tensors[k], want);
      const double bound_abs = golden::kF32MaxAbsOfPeak * dist.peak;
      const bool ok = dist.rel_l2 <= golden::kF32RelL2 && dist.max_abs <= bound_abs;
      if (dist.rel_l2 > worst) {
        worst = dist.rel_l2;
        worst_stage = name;
      }
      std::printf("  %-15s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", name.c_str(), dist.rel_l2, dist.max_abs, dist.peak,
                  golden::kF32RelL2, bound_abs, ok ? "ok" : "FAIL");
      if (!ok) {
        zt::record_failure(__FILE__, __LINE__,
                           zethus::strf("f32 %s given the engine's input: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", name.c_str(), dist.rel_l2,
                                        golden::kF32RelL2, dist.max_abs, bound_abs));
      }
    }
    video = gold.get(block_stage("v_block", i));  // the next block is given the engine's own streams
    audio = gold.get(block_stage("a_block", i));
  }
  std::printf("  worst stage %s, relative L2 error %.3e\n", worst_stage.c_str(), worst);
  return report;
}

}  // namespace golden::joint
