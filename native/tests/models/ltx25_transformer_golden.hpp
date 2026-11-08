// Support for the tests that run one WHOLE stream of the LTX 2.5 transformer (input projection, timestep conditioning, position
// tables, 48 blocks, output head) with the real checkpoint's weights and compare every stage against the golden tensors the
// engine's own modules produced: the video stream (native/tools/ltx_transformer_golden.py, the default of every function here)
// or the audio stream on its own (native/tools/ltx_audio_golden.py, pass audio_spec() from ltx25_golden.hpp). Shared by the
// host-reference tests and the device tests, so all judge by the same rules, which are the block tests' (ltx25_golden.hpp):
//
//   float32 run against the golden float32 tensors, every stage:   relative L2 error <= 2e-5   and
//                                                                  largest absolute error <= 1e-4 * the stage's largest |value|
//   bfloat16 run against the same float32 golden, every stage:    relative L2 error <= max(3 * the engine's own bfloat16-vs-
//                                                                  float32 error for that stage, 2e-3)
//
// except that the three tensors the runner forms on the host in float32 whatever the activation type is (the timestep
// sinusoid and the two position tables) are held to the float32 rule in a bfloat16 run too.
//
// A stage here is a tensor of the forward (x0, the conditioning vectors, the tables, the stream after each block, the output
// head's tensors, the velocity). Every stage is compared against the engine's own value of that stage, not against a value
// derived from the stage before it, so an error that enters at block 7 is seen at block 7.
//
// Three views of the same forward, because they answer different questions:
//   the free-running chain      what the runner produces from the inputs, against the engine's stage after stage; the
//                               differences of two correct implementations compound through 48 blocks, so in float32 the
//                               stages that depend on the chain are judged against the chain's own measured sensitivity
//                               (see "the chain's own sensitivity" below)
//   every block given the       each block fed the engine's own stream, so there is nothing upstream to amplify: the strict
//   engine's input              float32 rule at every depth
//   the head given the          the output head fed the engine's last stream: the strict float32 rule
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
#include "zethus/core/ltx25_model.hpp"

namespace golden::transformer {

inline std::filesystem::path summary_path(const StreamSpec& spec = video_spec()) {
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / spec.forward_summary;
}

// The committed summary of the golden run, parsed.
inline zethus::json::Value load_summary(const StreamSpec& spec = video_spec()) {
  std::ifstream in(summary_path(spec), std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

inline const zethus::json::Value& golden_entry(const zethus::json::Value& root, const StreamSpec& spec = video_spec()) {
  const zethus::json::Value* goldens = root.find("golden");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(spec.forward_name);
  ZT_REQUIRE(entry != nullptr);
  return *entry;
}

// The stages the golden holds, in the order the runner reports them.
inline std::vector<std::string> stage_order(const zethus::json::Value& root, const StreamSpec& spec = video_spec()) {
  const zethus::json::Value* order = golden_entry(root, spec).find("stage_order");
  ZT_REQUIRE(order != nullptr && order->is_array());
  std::vector<std::string> out;
  for (const zethus::json::Value& name : order->as_array()) {
    ZT_REQUIRE(name.is_string());
    out.push_back(name.as_string());
  }
  return out;
}

// The engine's own bfloat16-vs-float32 error per stage.
inline std::map<std::string, double> engine_noise(const zethus::json::Value& root, const StreamSpec& spec = video_spec()) {
  std::map<std::string, double> out;
  const zethus::json::Value* noise = golden_entry(root, spec).find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const zethus::json::Member& m : noise->as_object()) {
    const zethus::json::Value* rel = m.value.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out[m.key] = rel->as_number().f64;
  }
  return out;
}

// All tensors of the golden file, as float32.
class File {
 public:
  explicit File(const StreamSpec& spec = video_spec()) {
    path_ = golden_dir() / (std::string(spec.forward_name) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + spec.forward_tool + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", spec.forward_schema);
    expect_metadata("layers", std::to_string(spec.dims.layers));
    expect_metadata("tokens", std::to_string(spec.tokens));
    expect_metadata("context", std::to_string(spec.context));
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

// The three tensors the runner forms in float32 on the host in every run.
inline bool formed_in_float32(const std::string& stage) { return stage == "t_proj" || stage == "cos" || stage == "sin"; }

struct Report {
  double load_seconds{0.0};   // creating the model: reading and uploading the head's layers
  double run_seconds{0.0};    // the forward, block loading included
  double block_load_seconds{0.0};
  double block_run_seconds{0.0};
  double velocity_rel_l2{0.0};
  // verify_blocks_given_the_engines_inputs: the largest local error (relative L2) of the blocks below the last two, the number kNoiseAmplitude stands for
  double block_noise{0.0};
};

// ----------------------------------------------------------------------------------- the chain's own sensitivity
//
// The 48 blocks amplify differences. Two correct float32 implementations of one block agree to about 1e-7 (the blocks given the
// engine's own inputs, below), yet their free-running chains drift apart by several 1e-5 in the deep blocks, where the stream
// carries activations a thousand times its typical size and a product of large terms that cancel turns a one-ulp difference
// into a relative difference of 1e-4. That is a property of the network, so the free-running float32 rule cannot be a fixed
// number written before the data. It is measured instead, on the native chain itself:
//
//   the 48 blocks are run from the golden stream and conditioning once as given and `kNoiseSeeds` times with noise injected
//   into the stream after every block, each element multiplied by (1 + e) with e uniform in +/- kNoiseAmplitude (a relative
//   RMS of 2.5e-7, the largest local error of the blocks below block 46); the drift at a stage is the largest relative L2
//   distance, over the seeds, between a noisy chain and the clean one.
//
// A free-running float32 stage then passes when its distance from the engine's golden is at most max(2e-5, kDriftMultiple *
// the drift at that stage). The tensors that do not depend on the chain (the conditioning, the tables, the shift and the
// scale) and every block's local error keep the strict rule, so the relaxation applies only where amplification does.
//
// The constant is the largest local error of the blocks on the host reference and on CUDA. A device whose float32 products differ
// more from the golden has a larger one (the RX 9070 XT's rocBLAS float32 GEMM: 2 to 5 times the 5070 Ti's error on the same block, and
// 2.9e-6 at block 45 against 2.5e-7), and a chain that adds that noise after every block drifts by that much more. Such a device
// passes its own measured noise to measure_chain_sensitivity (noise_amplitude_for, never below the constant), so the rule stays
// the one written above, "the largest local error of the blocks below block 46", read on the device under test. Every block still
// has to meet the strict local rule, so a kernel that is wrong in a block fails there and not here.
inline constexpr std::uint32_t kNoiseSeeds = 3;
inline constexpr double kNoiseAmplitude = 4.33e-7;
inline constexpr double kDriftMultiple = 3.0;

// The uniform amplitude whose relative RMS is the device's own largest local block error (RMS = amplitude / sqrt(3)), never less than the constant.
inline double noise_amplitude_for(double block_noise) { return std::max(kNoiseAmplitude, std::sqrt(3.0) * block_noise); }

struct Drift {
  std::vector<double> block;  // per block
  double out_norm{0.0};
  double velocity{0.0};
};

inline std::optional<double> drift_of(const Drift& drift, const std::string& stage) {
  if (stage == "out_norm") return drift.out_norm;
  if (stage == "velocity") return drift.velocity;
  if (stage.rfind("x_block", 0) == 0) {
    const std::size_t index = static_cast<std::size_t>(std::stoul(stage.substr(7)));
    if (index < drift.block.size()) return drift.block[index];
  }
  return std::nullopt;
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

// Runs the chain clean and noisy as described above, on the golden stream and conditioning. The head is applied to every
// chain's last stream, with the golden embedded timestep.
inline Drift measure_chain_sensitivity(zethus::host::Context& ctx, const zethus::ltx25::BlockOptions& options = {},
                                       const StreamSpec& spec = video_spec(), double noise_amplitude = kNoiseAmplitude) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(spec);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::ModelDims& dims = spec.dims;
  const std::vector<float> context = gold.get("context"), mod = gold.get("mod"), prompt_mod = gold.get("prompt_mod"), cos = gold.get("cos"),
                           sin = gold.get("sin"), t_emb = gold.get("t_emb");

  std::vector<std::vector<float>> stream(1 + kNoiseSeeds, gold.get("x0"));
  std::vector<NoiseSource> noise;
  for (std::uint32_t s = 0; s < kNoiseSeeds; ++s) noise.emplace_back(101 + s);
  Drift drift;
  drift.block.assign(dims.layers, 0.0);
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    zethus::ltx25::CheckpointBlockSource source(checkpoint.value(), i, spec.stream);
    zethus::Result<zethus::ltx25::Ltx25Block> block = zethus::ltx25::Ltx25Block::create(ctx, dims.block, zethus::DType::F32, source, options);
    ZT_REQUIRE_OK(block);
    std::vector<float> clean;
    for (std::uint32_t c = 0; c <= kNoiseSeeds; ++c) {
      zethus::ltx25::BlockInputs inputs;
      inputs.tokens = spec.tokens;
      inputs.context_tokens = spec.context;
      inputs.x = stream[c];
      inputs.context = context;
      inputs.mod = mod;
      inputs.prompt_mod = prompt_mod;
      inputs.cos = cos;
      inputs.sin = sin;
      zethus::Result<zethus::ltx25::BlockResult> run = block.value().run(inputs, false);
      ZT_REQUIRE_OK(run);
      stream[c] = std::move(run.value().x);
      if (c == 0) {
        clean = stream[0];
        continue;
      }
      for (float& v : stream[c]) v = static_cast<float>(static_cast<double>(v) * (1.0 + noise_amplitude * noise[c - 1].next()));
      drift.block[i] = std::max(drift.block[i], distance(stream[c], clean).rel_l2);
    }
  }

  zethus::ltx25::CheckpointModelSource model_source(checkpoint.value(), spec.stream);
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, zethus::DType::F32, model_source, options);
  ZT_REQUIRE_OK(model);
  zethus::Result<zethus::ltx25::HeadResult> base = model.value().output_head(stream[0], t_emb, spec.tokens);
  ZT_REQUIRE_OK(base);
  for (std::uint32_t c = 1; c <= kNoiseSeeds; ++c) {
    zethus::Result<zethus::ltx25::HeadResult> noisy = model.value().output_head(stream[c], t_emb, spec.tokens);
    ZT_REQUIRE_OK(noisy);
    drift.out_norm = std::max(drift.out_norm, distance(noisy.value().normed, base.value().normed).rel_l2);
    drift.velocity = std::max(drift.velocity, distance(noisy.value().velocity, base.value().velocity).rel_l2);
  }
  std::printf("%s chain sensitivity (float32, %u noise seeds of relative RMS %.2e per block; %.1fs):\n", spec.label, kNoiseSeeds,
              noise_amplitude / std::sqrt(3.0), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  for (std::uint32_t i = 0; i < dims.layers; ++i) std::printf("  x_block%02u  drift %.3e\n", i, drift.block[i]);
  std::printf("  out_norm    drift %.3e\n  velocity    drift %.3e\n", drift.out_norm, drift.velocity);
  return drift;
}

// Runs the forward on the golden inputs and judges every stage. In a float32 run, `drift` (when given) relaxes the stages that
// depend on the chain as described above.
inline Report verify(zethus::host::Context& ctx, zethus::DType activation, Mode mode, const zethus::ltx25::BlockOptions& options = {},
                     const Drift* drift = nullptr, const StreamSpec& spec = video_spec()) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(spec);
  const zethus::json::Value summary = load_summary(spec);
  const std::vector<std::string> order = stage_order(summary, spec);
  std::map<std::string, double> noise;
  if (mode == Mode::Bf16) noise = engine_noise(summary, spec);

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointModelSource source(checkpoint.value(), spec.stream);
  const zethus::ltx25::ModelDims& dims = spec.dims;  // the 22B model's stream

  Report report;
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, activation, source, options);
  ZT_REQUIRE_OK(model);
  report.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> latent = gold.get("latent"), context = gold.get("context"), positions = gold.get("positions"), sigma = gold.get("sigma");
  ZT_REQUIRE_EQ(sigma.size(), 1U);
  zethus::ltx25::ModelInputs inputs;
  inputs.tokens = spec.tokens;
  inputs.context_tokens = spec.context;
  inputs.sigma = sigma[0];
  inputs.latent = latent;
  inputs.positions = positions;
  inputs.context = context;

  zethus::Result<zethus::ltx25::ModelResult> run = model.value().run(inputs, true);
  ZT_REQUIRE_OK(run);
  const zethus::ltx25::ModelResult& result = run.value();
  report.run_seconds = result.seconds;
  report.block_load_seconds = result.block_load_seconds;
  report.block_run_seconds = result.block_run_seconds;
  ZT_REQUIRE_EQ(result.stages.size(), order.size());

  const char* label = mode == Mode::F32 ? "f32" : "bf16";
  std::printf("%s transformer (%s): head load %.2fs, forward %.2fs (blocks: load %.2fs, run %.2fs)\n", spec.label, label, report.load_seconds,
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
    const Distance d = distance(stage.values, want);
    bool ok;
    double bound_rel;
    double bound_abs = 0.0;
    const bool float_rule = mode == Mode::F32 || formed_in_float32(order[i]);
    if (float_rule) {
      // the chain-dependent stages of a float32 run may be relaxed by the measured sensitivity, both limits by the same factor
      double relax = 1.0;
      if (mode == Mode::F32 && drift != nullptr) {
        if (const std::optional<double> measured = drift_of(*drift, order[i])) relax = std::max(1.0, kDriftMultiple * *measured / kF32RelL2);
      }
      bound_rel = kF32RelL2 * relax;
      bound_abs = kF32MaxAbsOfPeak * d.peak * relax;
      ok = d.rel_l2 <= bound_rel && d.max_abs <= bound_abs;
    } else {
      const auto found = noise.find(order[i]);
      if (found == noise.end()) zt::fatal(__FILE__, __LINE__, "the summary has no bfloat16 noise figure for stage '" + order[i] + "'");
      bound_rel = std::max(kBf16Multiple * found->second, kBf16Floor);
      ok = d.rel_l2 <= bound_rel;
    }
    if (d.rel_l2 > worst) {
      worst = d.rel_l2;
      worst_stage = order[i];
    }
    if (order[i] == "velocity") report.velocity_rel_l2 = d.rel_l2;
    std::printf("  %-11s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e%s %s\n", order[i].c_str(), d.rel_l2, d.max_abs, d.peak, bound_rel,
                float_rule ? zethus::strf(" / %.3e", bound_abs).c_str() : "", ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("%s stage %s: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", label, order[i].c_str(), d.rel_l2, bound_rel,
                                      d.max_abs, bound_abs));
    }
  }
  std::printf("  worst stage %s, relative L2 error %.3e\n", worst_stage.c_str(), worst);
  return report;
}

// The output head on its own, given the engine's stream after the last block and the engine's embedded timestep, against the
// engine's shift, scale, normed stream and velocity, under the strict float32 rule.
inline void verify_head_given_the_engines_stream(zethus::host::Context& ctx, const zethus::ltx25::BlockOptions& options = {},
                                                 const StreamSpec& spec = video_spec()) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(spec);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointModelSource source(checkpoint.value(), spec.stream);
  const zethus::ltx25::ModelDims& dims = spec.dims;
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, zethus::DType::F32, source, options);
  ZT_REQUIRE_OK(model);
  const std::vector<float> stream = gold.get(zethus::strf("x_block%02u", dims.layers - 1)), t_emb = gold.get("t_emb");
  zethus::Result<zethus::ltx25::HeadResult> head = model.value().output_head(stream, t_emb, spec.tokens);
  ZT_REQUIRE_OK(head);
  std::printf("%s transformer output head given the engine's stream (f32)\n", spec.label);
  const auto judge = [&](const char* name, const std::vector<float>& got) {
    const std::vector<float> want = gold.get(name);
    if (want.size() != got.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("head stage %s has %zu values, the golden %zu", name, got.size(), want.size()));
      return;
    }
    const Distance d = distance(got, want);
    const double bound_abs = kF32MaxAbsOfPeak * d.peak;
    const bool ok = d.rel_l2 <= kF32RelL2 && d.max_abs <= bound_abs;
    std::printf("  %-11s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", name, d.rel_l2, d.max_abs, d.peak, kF32RelL2, bound_abs,
                ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("head stage %s given the engine's stream: rel_l2 %.3e, max_abs %.3e (bound %.3e)", name,
                                                          d.rel_l2, d.max_abs, bound_abs));
    }
  };
  judge("out_shift", head.value().shift);
  judge("out_scale", head.value().scale);
  judge("out_norm", head.value().normed);
  judge("velocity", head.value().velocity);
}

// Every block on its own, each given the ENGINE's input for it (the engine's stream after the block before, its conditioning
// tensors, its tables), judged against the engine's output of that block. The free-running chain above compounds whatever
// differences two correct implementations have; this isolates what each block does by itself.
inline Report verify_blocks_given_the_engines_inputs(zethus::host::Context& ctx, zethus::DType activation, Mode mode,
                                                     const zethus::ltx25::BlockOptions& options = {}, const StreamSpec& spec = video_spec()) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(spec);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::BlockDims& dims = spec.dims.block;

  const std::vector<float> context = gold.get("context"), mod = gold.get("mod"), prompt_mod = gold.get("prompt_mod"), cos = gold.get("cos"),
                           sin = gold.get("sin");
  std::vector<float> x = gold.get("x0");
  Report report;
  const char* label = mode == Mode::F32 ? "f32" : "bf16";
  std::printf("%s transformer blocks given the engine's inputs (%s)\n", spec.label, label);
  double worst = 0.0;
  std::uint32_t worst_block = 0;
  for (std::uint32_t i = 0; i < spec.dims.layers; ++i) {
    zethus::ltx25::CheckpointBlockSource source(checkpoint.value(), i, spec.stream);
    const auto t0 = std::chrono::steady_clock::now();
    zethus::Result<zethus::ltx25::Ltx25Block> block = zethus::ltx25::Ltx25Block::create(ctx, dims, activation, source, options);
    ZT_REQUIRE_OK(block);
    report.block_load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    zethus::ltx25::BlockInputs inputs;
    inputs.tokens = spec.tokens;
    inputs.context_tokens = spec.context;
    inputs.x = x;
    inputs.context = context;
    inputs.mod = mod;
    inputs.prompt_mod = prompt_mod;
    inputs.cos = cos;
    inputs.sin = sin;
    zethus::Result<zethus::ltx25::BlockResult> run = block.value().run(inputs, false);
    ZT_REQUIRE_OK(run);
    report.block_run_seconds += run.value().seconds;
    const std::string name = zethus::strf("x_block%02u", i);
    const std::vector<float> want = gold.get(name);
    if (want.size() != run.value().x.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("block %u has %zu values, the golden %zu", i, run.value().x.size(), want.size()));
      continue;
    }
    const Distance d = distance(run.value().x, want);
    const double bound_abs = kF32MaxAbsOfPeak * d.peak;
    const bool ok = d.rel_l2 <= kF32RelL2 && d.max_abs <= bound_abs;
    if (d.rel_l2 > worst) {
      worst = d.rel_l2;
      worst_block = i;
    }
    if (i + 2 < spec.dims.layers) report.block_noise = std::max(report.block_noise, d.rel_l2);
    std::printf("  %-11s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", name.c_str(), d.rel_l2, d.max_abs, d.peak, kF32RelL2, bound_abs,
                ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("%s block %u given the engine's input: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", label, i, d.rel_l2,
                                      kF32RelL2, d.max_abs, bound_abs));
    }
    x = want;  // the next block is given the engine's own output
  }
  std::printf("  worst block %u, relative L2 error %.3e\n", worst_block, worst);
  return report;
}

}  // namespace golden::transformer
