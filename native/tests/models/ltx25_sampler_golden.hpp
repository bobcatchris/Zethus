// Support for the tests that run the distilled SAMPLER of LTX 2.5 around the real checkpoint's video transformer and compare it,
// step by step, with the chain the engine's own sampler modules produced (native/tools/ltx_sampler_golden.py writes the golden
// file under Temp/golden/; it is never committed, its summary is). Shared by the host-reference test and the device test, so
// both are judged by the same rules. Every function here takes a StreamSpec (ltx25_golden.hpp) as its last argument and defaults to
// the video stream's; the audio stream's chain (native/tools/ltx_audio_golden.py) passes audio_spec() and is judged by the same rules.
//
// What the pass is: stage one of the route as the engine runs it. The schedule's 8 steps (1.0 down to 0.0), the ancestral Euler
// rule (eta 1, s_noise 1), noise scale 1.0, a 2 x 4 x 8 grid of 64 latent tokens of 128 channels (the audio stream: 125 tokens of
// 128 channels), 32 context tokens, no conditioning, one transformer call per step. The initial state, the text context, the
// positions and every noise draw are the golden's own (the engine draws on a device generator whose stream a CPU cannot
// reproduce; the sampler takes noise as input).
//
// Four views of the same pass, because they answer different questions:
//
//   the arithmetic          the sampler fed the engine's own velocities and noise (no transformer, no checkpoint): the engine's
//                           denoised estimates and latents after every step to the bit; relative L2 <= 1e-6 is the slack for a
//                           compiler that fuses or reorders
//   teacher-forced steps    each step run alone from the ENGINE's latent entering it: nothing upstream to amplify, so this is
//                           the transformer's and the sampler's local error at that noise level and on that latent
//   the free-running chain  every step starts from the latent the native sampler produced, the engine's noise draws in; what a
//                           job would produce, judged at every step against the engine's state at that step
//   bfloat16 chain          the free-running chain with bfloat16 activations and the sampler's state still float32
//
// The rules, written down before any native number of this chain was looked at (the golden's own log, the engine's chain
// sensitivity, was known: a first draft of these rules had a flat bound for the free-running float32 chain, and the engine's
// numbers showed it to be wrong before any native step was run, so the bound below follows the sensitivity instead):
//
//   float32, every step, either feed
//     the conditioning of the step's forward (t_proj, t_h1, t_emb, mod, p_h1, p_emb, prompt_mod) do not depend on the latent,
//       and the projected input x0 does not depend on the chain when the step is fed the engine's latent (teacher-forced
//       steps, and step 0 of a free-running chain): the strict float32 rule of the block and transformer tests, relative L2
//       <= 2e-5 and largest absolute error <= 1e-4 of the stage's peak
//   float32, teacher-forced
//     the step's velocity, denoised estimate and latent after the step: relative L2 <= kLocalRelL2 (1.5e-4), three times the
//       largest device velocity error of the whole-transformer test (4.9e-5)
//   float32, free-running
//     the same three quantities: relative L2 <= kLocalRelL2 * G(step), where G is the growth of a perturbation along the
//       engine's own chain: the engine's bfloat16-vs-float32 distance of its latent after each step divided by the same at step
//       0 (never below 1). For the 8 steps of the golden that is 1, 1.1, 1.2, 1.3, 1.5, 5.2, 55, 87: the chain is nearly
//       neutral for five steps and then amplifies a perturbation by two orders of magnitude, so two correct implementations
//       drift apart at the end of a pass by far more than they differ in one forward. The local checks above are what keep a
//       defect from hiding in that allowance.
//   bfloat16, either feed (sampler state float32, transformer bfloat16)
//     the step's velocity, denoised estimate and latent after the step: relative L2 <= max(3 x the engine's own bfloat16-vs-
//       float32 error of that step for that quantity (the summary records it), 2e-3), against the engine's float32 chain
//
// A step is judged against the engine's value of that step, not against a value derived from the step before it, so the first
// step that goes wrong is the one reported.
#pragma once

#include <algorithm>
#include <chrono>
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

#include "ltx25_golden.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_sampler.hpp"

namespace golden::sampler {

inline constexpr std::uint32_t kSteps = 8;
inline constexpr std::uint32_t kChannels = 128;
inline constexpr double kLocalRelL2 = 1.5e-4;      // velocity, denoised estimate and latent of a float32 step fed the engine's latent
inline constexpr double kArithmeticRelL2 = 1e-6;   // the sampler's own arithmetic against the engine's

enum class Feed {
  FreeRunning,   // each step starts from the native sampler's own latent
  TeacherForced  // each step starts from the engine's latent entering it
};

inline std::filesystem::path summary_path(const StreamSpec& spec = video_spec()) {
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / spec.chain_summary;
}

inline zethus::json::Value load_summary(const StreamSpec& spec = video_spec()) {
  std::ifstream in(summary_path(spec), std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

// The engine's own bfloat16-vs-float32 error, per step, of one quantity of its chain: "latent_after_step", "velocity" or
// "denoised".
inline std::vector<double> engine_noise(const zethus::json::Value& root, const char* quantity) {
  const zethus::json::Value* chain = root.find("chain");
  if (chain == nullptr) zt::fatal(__FILE__, __LINE__, "the summary holds no chain section (run native/tools/ltx_sampler_golden.py --what chain --bf16)");
  const zethus::json::Value* noise = chain->find("engine_bf16_vs_f32");
  if (noise == nullptr || !noise->is_object()) {
    zt::fatal(__FILE__, __LINE__, "the summary holds no engine_bf16_vs_f32 figures (regenerate with native/tools/ltx_sampler_golden.py --what chain --bf16)");
  }
  const zethus::json::Value* list = noise->find(quantity);
  ZT_REQUIRE(list != nullptr && list->is_array());
  std::vector<double> out;
  for (const zethus::json::Value& entry : list->as_array()) {
    const zethus::json::Value* rel = entry.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out.push_back(rel->as_number().f64);
  }
  return out;
}

// G(step): the growth of a perturbation along the engine's own chain, from its bfloat16-vs-float32 distances (see above).
inline std::vector<double> chain_growth(const std::vector<double>& latent_noise) {
  ZT_REQUIRE(!latent_noise.empty() && latent_noise[0] > 0.0);
  std::vector<double> growth;
  for (const double noise : latent_noise) growth.push_back(std::max(1.0, noise / latent_noise[0]));
  return growth;
}

// All tensors of the golden file, as float32.
class File {
 public:
  explicit File(const StreamSpec& spec = video_spec()) {
    path_ = golden_dir() / (std::string(spec.chain_name) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + spec.chain_tool + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", spec.chain_schema);
    expect_metadata("layers", std::to_string(spec.dims.layers));
    expect_metadata("steps", std::to_string(kSteps));
    expect_metadata("tokens", std::to_string(spec.tokens));
    expect_metadata("context", std::to_string(spec.context));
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

  std::vector<float> step(std::uint32_t index, const char* what) const { return get(zethus::strf("step%02u_%s", index, what)); }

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

// The number of steps a test runs: ZETHUS_SAMPLER_STEPS ("all" or a count) when set, else `fallback` (0 means all of them).
inline std::uint32_t steps_to_run(std::uint32_t fallback) {
  std::uint32_t wanted = fallback;
  if (const char* env = std::getenv("ZETHUS_SAMPLER_STEPS"); env != nullptr && *env != '\0') {
    wanted = std::string(env) == "all" ? 0U : static_cast<std::uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (wanted == 0 || wanted > kSteps) wanted = kSteps;
  return wanted;
}

// The conditioning stages of a forward: they depend on the step's sigma and the weights, not on the latent.
inline constexpr const char* kConditioningStages[] = {"t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod"};

struct StepReport {
  double conditioning_worst{0.0};  // float32 only
  double x0{-1.0};                 // float32, steps fed the engine's latent only; negative when not judged
  double velocity{0.0}, velocity_bound{0.0};
  double denoised{0.0}, denoised_bound{0.0};
  double latent{0.0}, latent_bound{0.0}, latent_max_abs{0.0}, latent_peak{0.0};
  double model_seconds{0.0}, step_seconds{0.0};
};

struct Report {
  double load_seconds{0.0};
  double run_seconds{0.0};
  double model_seconds{0.0};
  std::vector<StepReport> steps;
  double worst_velocity{0.0};
  double worst_latent{0.0};
  double final_rel_l2{0.0};
};

inline const std::vector<float>& stage_of(const zethus::ltx25::ModelResult& result, const std::string& name) {
  for (const zethus::ltx25::ModelStage& s : result.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the model reported no stage '" + name + "'");
}

// The pass's schedule as the golden holds it, and a check that it is the schedule this library ships.
inline std::vector<float> golden_schedule(const File& gold) {
  const std::vector<float> sigmas = gold.get("sigmas");
  ZT_REQUIRE_EQ(sigmas.size(), zethus::ltx25::kStage1Sigmas.size());
  for (std::size_t i = 0; i < sigmas.size(); ++i) ZT_CHECK_EQ(sigmas[i], zethus::ltx25::kStage1Sigmas[i]);
  return sigmas;
}

// ------------------------------------------------------------------ the sampler given the engine's velocities and noise

// No transformer: the engine's velocity and noise of every step go in, the engine's estimates and latents are compared on the way
// out. This isolates the sampler's arithmetic on real-sized tensors from everything the transformer does.
inline void verify_arithmetic_given_the_engines_velocities(const StreamSpec& spec = video_spec()) {
  const File gold(spec);
  const zethus::ltx25::Layout layout{spec.tokens, spec.channels};
  const std::vector<float> sigmas = golden_schedule(gold);
  const std::vector<float> latent_init = gold.get("latent_init");
  ZT_REQUIRE_EQ(latent_init.size(), layout.size());

  zethus::ltx25::SamplerPass pass;
  pass.sigmas = sigmas;
  pass.rule = zethus::ltx25::StepRule::EulerAncestral;
  zethus::ltx25::SamplerInputs inputs;
  inputs.layout = layout;
  inputs.latent = latent_init;
  std::vector<double> entering;  // the native latent entering each step against the engine's
  zethus::ltx25::SamplerCallbacks callbacks;
  callbacks.velocity = [&](const zethus::ltx25::StepInfo& info, std::span<const float> latent) -> zethus::Result<std::vector<float>> {
    entering.push_back(distance(std::vector<float>(latent.begin(), latent.end()), gold.step(info.index, "latent")).rel_l2);
    return gold.step(info.index, "velocity");
  };
  callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> out) -> zethus::Status {
    const std::vector<float> draw = gold.step(info.index, "noise");
    std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
    return {};
  };
  zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, inputs, callbacks, true);
  ZT_REQUIRE_OK(run);
  ZT_REQUIRE_EQ(run.value().trace.size(), static_cast<std::size_t>(kSteps));
  std::printf("%s sampler given the engine's own velocities and noise (arithmetic only)\n", spec.label);
  std::printf("  step  entering latent   denoised rel_l2   next rel_l2   elements not identical (denoised, next)\n");
  for (std::uint32_t i = 0; i < kSteps; ++i) {
    const std::vector<float> want_denoised = gold.step(i, "denoised"), want_next = gold.step(i, "next");
    const Distance d = distance(run.value().trace[i].denoised, want_denoised), n = distance(run.value().trace[i].next, want_next);
    std::size_t odd_denoised = 0, odd_next = 0;
    for (std::size_t k = 0; k < want_next.size(); ++k) {
      if (std::memcmp(&run.value().trace[i].denoised[k], &want_denoised[k], sizeof(float)) != 0) ++odd_denoised;
      if (std::memcmp(&run.value().trace[i].next[k], &want_next[k], sizeof(float)) != 0) ++odd_next;
    }
    std::printf("  %4u  %.2e          %.2e          %.2e      %zu, %zu of %zu\n", i, entering[i], d.rel_l2, n.rel_l2, odd_denoised, odd_next, want_next.size());
    if (entering[i] > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u starts from a latent %.3e from the engine's", i, entering[i]));
    if (d.rel_l2 > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u: denoised estimate rel_l2 %.3e (bound %.1e)", i, d.rel_l2, kArithmeticRelL2));
    if (n.rel_l2 > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u: latent after the step rel_l2 %.3e (bound %.1e)", i, n.rel_l2, kArithmeticRelL2));
  }
}

// ------------------------------------------------------------------------------------------------ around the transformer

// The bounds of one step under the rules at the top of this file.
struct Bounds {
  double velocity, denoised, latent;
};

inline Bounds bounds_for(Mode mode, Feed feed, std::uint32_t step, const std::vector<double>& growth, const std::vector<double>& velocity_noise,
                         const std::vector<double>& denoised_noise, const std::vector<double>& latent_noise) {
  if (mode == Mode::F32) {
    const double bound = kLocalRelL2 * (feed == Feed::FreeRunning ? growth[step] : 1.0);
    return {bound, bound, bound};
  }
  return {std::max(kBf16Multiple * velocity_noise[step], kBf16Floor), std::max(kBf16Multiple * denoised_noise[step], kBf16Floor),
          std::max(kBf16Multiple * latent_noise[step], kBf16Floor)};
}

// Runs the first `steps` steps of the pass (all of them when 0) around the real transformer, fed as `feed` says, and judges every
// step as described at the top of this file.
inline Report verify(zethus::host::Context& ctx, zethus::DType activation, Mode mode, Feed feed, std::uint32_t steps,
                     const zethus::ltx25::BlockOptions& options = {}, const StreamSpec& spec = video_spec()) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(spec);
  const std::uint32_t count = steps == 0 ? kSteps : std::min(steps, kSteps);
  const zethus::json::Value summary = load_summary(spec);
  const std::vector<double> latent_noise = engine_noise(summary, "latent_after_step"), velocity_noise = engine_noise(summary, "velocity"),
                            denoised_noise = engine_noise(summary, "denoised");
  ZT_REQUIRE_EQ(latent_noise.size(), static_cast<std::size_t>(kSteps));
  ZT_REQUIRE_EQ(velocity_noise.size(), static_cast<std::size_t>(kSteps));
  ZT_REQUIRE_EQ(denoised_noise.size(), static_cast<std::size_t>(kSteps));
  const std::vector<double> growth = chain_growth(latent_noise);

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointModelSource source(checkpoint.value(), spec.stream);
  const zethus::ltx25::ModelDims& dims = spec.dims;  // the 22B model's stream

  Report report;
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, activation, source, options);
  ZT_REQUIRE_OK(model);
  report.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> sigmas = golden_schedule(gold);
  const std::vector<float> latent_init = gold.get("latent_init"), context = gold.get("context"), positions = gold.get("positions");
  const zethus::ltx25::Layout layout{spec.tokens, spec.channels};
  const char* label = mode == Mode::F32 ? "f32" : "bf16";
  const char* feed_label = feed == Feed::FreeRunning ? "free-running" : "teacher-forced";

  // the conditioning stages and the projected input are kept as the steps go by (float32 chains only: a bfloat16 chain asks the
  // model for no stages)
  std::uint32_t current = 0;  // the step being run (a teacher-forced step is a pass of one step, whose own index is 0)
  std::vector<std::map<std::string, std::vector<float>>> kept(count);
  zethus::ltx25::ModelStepContext step_context{spec.tokens, spec.context, positions, context, mode == Mode::F32, {}};
  const auto global_step = [&](const zethus::ltx25::StepInfo& info) { return feed == Feed::FreeRunning ? info.index : current; };
  zethus::ltx25::ModelObserver observer;
  if (mode == Mode::F32) {
    observer = [&](const zethus::ltx25::StepInfo& info, const zethus::ltx25::ModelResult& result) {
      const std::uint32_t at = global_step(info);
      for (const char* name : kConditioningStages) kept[at][name] = stage_of(result, name);
      kept[at]["x0"] = stage_of(result, "x0");
    };
  }
  zethus::ltx25::SamplerCallbacks callbacks;
  callbacks.velocity = zethus::ltx25::model_velocity(model.value(), step_context, observer);
  callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> out) -> zethus::Status {
    const std::vector<float> draw = gold.step(global_step(info), "noise");
    std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
    return {};
  };
  callbacks.progress = [&](const zethus::ltx25::StepInfo& info, double seconds, double model_seconds) {
    std::printf("  [step %u of %u done in %.1fs (transformer %.1fs)]\n", global_step(info) + 1, count, seconds, model_seconds);
    std::fflush(stdout);
  };

  std::printf("%s sampler around the transformer (%s activations, %s), %u of %u steps\n", spec.label, label, feed_label, count, kSteps);
  std::vector<zethus::ltx25::StepTrace> traces;
  const auto run_started = std::chrono::steady_clock::now();
  if (feed == Feed::FreeRunning) {
    zethus::ltx25::SamplerPass pass;
    pass.sigmas = std::span<const float>(sigmas).first(count + 1);
    pass.rule = zethus::ltx25::StepRule::EulerAncestral;
    zethus::ltx25::SamplerInputs inputs;
    inputs.layout = layout;
    inputs.latent = latent_init;
    zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, inputs, callbacks, true);
    ZT_REQUIRE_OK(run);
    traces = std::move(run.value().trace);
  } else {
    for (current = 0; current < count; ++current) {
      zethus::ltx25::SamplerPass pass;
      pass.sigmas = std::span<const float>(sigmas).subspan(current, 2);
      pass.rule = zethus::ltx25::StepRule::EulerAncestral;
      const std::vector<float> entering = gold.step(current, "latent");
      zethus::ltx25::SamplerInputs inputs;
      inputs.layout = layout;
      inputs.latent = entering;
      zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, inputs, callbacks, true);
      ZT_REQUIRE_OK(run);
      traces.push_back(std::move(run.value().trace[0]));
    }
  }
  report.run_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_started).count();
  ZT_REQUIRE_EQ(traces.size(), static_cast<std::size_t>(count));
  for (const zethus::ltx25::StepTrace& t : traces) report.model_seconds += t.velocity_seconds;

  std::printf("  head load %.2fs, %u steps %.2fs (transformer %.2fs)\n", report.load_seconds, count, report.run_seconds, report.model_seconds);
  std::printf("  step  sigma -> next           velocity rel_l2 / bound    denoised rel_l2 / bound    latent rel_l2 / bound     latent max_abs / peak\n");
  for (std::uint32_t i = 0; i < count; ++i) {
    StepReport s;
    s.model_seconds = traces[i].velocity_seconds;
    s.step_seconds = traces[i].seconds;
    const Distance v = distance(traces[i].velocity, gold.step(i, "velocity"));
    const Distance d = distance(traces[i].denoised, gold.step(i, "denoised"));
    const Distance n = distance(traces[i].next, gold.step(i, "next"));
    const Bounds bound = bounds_for(mode, feed, i, growth, velocity_noise, denoised_noise, latent_noise);
    s.velocity = v.rel_l2;
    s.velocity_bound = bound.velocity;
    s.denoised = d.rel_l2;
    s.denoised_bound = bound.denoised;
    s.latent = n.rel_l2;
    s.latent_bound = bound.latent;
    s.latent_max_abs = n.max_abs;
    s.latent_peak = n.peak;

    if (mode == Mode::F32) {
      // the strict rule for what does not depend on the chain
      for (const char* name : kConditioningStages) {
        const std::vector<float> want = gold.step(i, name);
        const std::vector<float>& got = kept[i][name];
        if (got.size() != want.size()) {
          zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u stage %s has %zu values, the golden %zu", i, name, got.size(), want.size()));
          continue;
        }
        const Distance c = distance(got, want);
        s.conditioning_worst = std::max(s.conditioning_worst, c.rel_l2);
        if (c.rel_l2 > kF32RelL2 || c.max_abs > kF32MaxAbsOfPeak * c.peak) {
          zt::record_failure(__FILE__, __LINE__,
                             zethus::strf("step %u stage %s: rel_l2 %.3e (bound %.1e), max_abs %.3e (bound %.3e)", i, name, c.rel_l2, kF32RelL2, c.max_abs,
                                          kF32MaxAbsOfPeak * c.peak));
        }
      }
      if (feed == Feed::TeacherForced || i == 0) {
        const std::vector<float> want = gold.step(i, "x0");
        const Distance x = distance(kept[i]["x0"], want);
        s.x0 = x.rel_l2;
        if (x.rel_l2 > kF32RelL2 || x.max_abs > kF32MaxAbsOfPeak * x.peak) {
          zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u stage x0: rel_l2 %.3e (bound %.1e), max_abs %.3e", i, x.rel_l2, kF32RelL2, x.max_abs));
        }
      }
    }
    const bool velocity_ok = s.velocity <= s.velocity_bound, denoised_ok = s.denoised <= s.denoised_bound, latent_ok = s.latent <= s.latent_bound;
    report.worst_velocity = std::max(report.worst_velocity, s.velocity);
    report.worst_latent = std::max(report.worst_latent, s.latent);
    std::printf("  %4u  %.6f -> %.6f   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e", i, sigmas[i], sigmas[i + 1], s.velocity,
                s.velocity_bound, velocity_ok ? "ok" : "FAIL", s.denoised, s.denoised_bound, denoised_ok ? "ok" : "FAIL", s.latent, s.latent_bound,
                latent_ok ? "ok" : "FAIL", s.latent_max_abs, s.latent_peak);
    if (mode == Mode::F32) {
      std::printf("   conditioning worst %.2e", s.conditioning_worst);
      if (s.x0 >= 0.0) std::printf(", x0 %.2e", s.x0);
    }
    std::printf("\n");
    if (!velocity_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s step %u: velocity rel_l2 %.3e (bound %.3e)", label, feed_label, i, s.velocity, s.velocity_bound));
    if (!denoised_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s step %u: denoised estimate rel_l2 %.3e (bound %.3e)", label, feed_label, i, s.denoised, s.denoised_bound));
    if (!latent_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s step %u: latent after the step rel_l2 %.3e (bound %.3e)", label, feed_label, i, s.latent, s.latent_bound));
    report.steps.push_back(s);
  }
  report.final_rel_l2 = report.steps.back().latent;
  std::printf("  worst velocity %.3e, worst latent %.3e, after the last step run %.3e\n", report.worst_velocity, report.worst_latent, report.final_rel_l2);

  // what the engine's own bfloat16 chain did, for the record: the native latents against the engine's bfloat16 latents
  if (mode == Mode::Bf16 && feed == Feed::FreeRunning && gold.has("bf16_step00_next")) {
    std::printf("  against the engine's own bfloat16 chain (information only): latent rel_l2");
    for (std::uint32_t i = 0; i < count; ++i) std::printf(" %.2e", distance(traces[i].next, gold.get(zethus::strf("bf16_step%02u_next", i))).rel_l2);
    std::printf("\n");
  }
  return report;
}

}  // namespace golden::sampler
