// Support for the tests that run the distilled sampler of LTX 2.5 for a JOINT audio/video pass around the real checkpoint's joint
// transformer and compare it, step by step and stream by stream, with the pass the engine's own sampler modules produced (the golden
// tool of the pass writes the golden file under Temp/golden/; it is never committed, its summary is). Shared by the host-reference test
// and the device test, so both are judged by the same rules. The single-stream chains (ltx25_sampler_golden.hpp for the video stream,
// the audio stream's spec of the same file) are judged by the rules this file repeats for two streams.
//
// The pass judged is described by a Spec: its steps, token counts, schedule, step rule and the files that belong to it. chain() is the
// first, stage one of an audio plus video job; every function below takes the Spec it works for, so one harness serves every pass of
// the joint route and the passes are judged by one set of rules.
//
// What the chain is: stage one of the route as the engine runs it for an audio plus video job. The schedule's 8 steps (1.0 down to 0.0),
// the ancestral Euler rule (eta 1, s_noise 1), noise scale 1.0 in both streams, a 8 x 2 x 4 video grid of 64 latent tokens of 128
// channels and 67 audio latent tokens of 128 channels, 32 context tokens in each stream, no conditioning, ONE joint transformer call
// per step (both streams at the same sigma, each velocity formed from the two states as they enter the step). The initial states, the
// text contexts, the positions and every noise draw are the golden's own (the engine draws on a device generator whose stream a CPU
// cannot reproduce; the sampler takes noise as input); the engine's order of draws, the video tensor and then the audio tensor of each
// step, is what the golden's noise tensors are indexed by.
//
// Four views of the same pass, because they answer different questions:
//
//   the arithmetic          the sampler fed the engine's own velocities and noise (no transformer, no checkpoint): the engine's
//                           denoised estimates and states after every step to the bit, both streams; relative L2 <= 1e-6 is the slack
//                           for a compiler that fuses or reorders
//   teacher-forced steps    each step run alone from the ENGINE's states of both streams entering it: nothing upstream to amplify, so
//                           this is the joint transformer's and the sampler's local error at that noise level on those latents
//   the free-running chain  every step starts from the states the native sampler produced, the engine's noise draws in; what a job
//                           would produce, judged at every step against the engine's states of both streams at that step
//   bfloat16 chain          the free-running chain with bfloat16 activations and the sampler's states still float32
//
// The rules, written down before any native number of this chain was looked at. They are the single-stream chains' rules (the
// rationale of each is in ltx25_sampler_golden.hpp), applied to each stream separately; what this file adds is only that there are two
// streams whose quantities are judged side by side, each against its own engine figure:
//
//   float32, every step, either feed
//     the conditioning of the step's forward for each stream (the sinusoid, the embedders and modulations of the main, prompt and the two
//       cross AdaLN heads: t_proj ... cg_mod) does not depend on the latent, and the projected input x0 does not depend on the chain
//       when the step is fed the engine's latent (teacher-forced steps, and step 0 of a free-running chain): the strict float32 rule of
//       the block and transformer tests, relative L2 <= 2e-5 and largest absolute error <= 1e-4 of the stage's peak
//   float32, teacher-forced
//     each stream's velocity, denoised estimate and latent after the step: relative L2 <= kLocalRelL2 (1.5e-4), the local bound of the
//       single-stream chains (the joint forward's own largest float32 velocity error against the engine, in the joint golden's test,
//       is several times smaller)
//   float32, free-running
//     the same three quantities of a stream: relative L2 <= kLocalRelL2 * G_s(step), where G_s is the growth of a perturbation along the
//       engine's own joint chain as that stream sees it: the engine's bfloat16-vs-float32 distance of the stream's latent after each
//       step divided by the same at step 0 (never below 1). The chain is nearly neutral for the early steps and then amplifies a
//       perturbation by orders of magnitude, so two correct implementations drift apart at the end of a pass by far more than they
//       differ in one forward; the local checks are what keep a defect from hiding in that allowance. Each stream is given its own
//       growth, which already contains what the other stream does to it through the audio/video cross attention (the engine's own
//       perturbation is applied to both streams at once and measured in each).
//   bfloat16, either feed (sampler states float32, transformer bfloat16)
//     each stream's velocity, denoised estimate and latent after the step: relative L2 <= max(3 x the engine's own bfloat16-vs-float32
//       error of that stream, step and quantity (the summary records it), 2e-3), against the engine's float32 chain
//
// A step is judged against the engine's value of that step, not against a value derived from the step before it, so the first step that
// goes wrong is the one reported. For development, the layers variable of the Spec (ZETHUS_JOINT_CHAIN_LAYERS=<n> for the chain) runs
// the n-block model against a golden written with --layers n (its own file name), and the summary variable of the Spec
// (ZETHUS_JOINT_CHAIN_SUMMARY=<path> for the chain) names the summary that tool wrote for it; neither is set in a real run, and a run of
// fewer blocks is not evidence about the model.
#pragma once

#include <algorithm>
#include <array>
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
#include "ltx25_sampler_golden.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_joint_sampler.hpp"

namespace golden::joint_pass {

inline constexpr std::uint32_t kChannels = 128;
inline constexpr std::uint32_t kFullLayers = 48;

// One pass of the joint route as the harness judges it: what it runs and which files belong to it.
struct Spec {
  const char* what;                  // names the pass in messages
  std::uint32_t steps;               // the schedule's steps
  std::uint32_t video_tokens;
  std::uint32_t audio_tokens;
  std::uint32_t context_tokens;      // in each stream
  std::span<const float> schedule;   // the sigmas, steps + 1 of them
  zethus::ltx25::StepRule rule;
  const char* schema;                // the golden file's schema metadata
  const char* full_name;             // the golden file of the whole pass, without its extension
  const char* tool;                  // the command that writes the golden file and the summary
  const char* summary_file;          // the committed summary, under native/tests/data
  const char* summary_section;       // its section holding the engine's own bfloat16-vs-float32 figures of this pass
  const char* layers_env;            // development aids: fewer blocks, and the summary written for that run
  const char* summary_env;

  bool draws_noise() const noexcept { return rule == zethus::ltx25::StepRule::EulerAncestral; }
};

// Stage one of an audio plus video job: 8 ancestral steps from pure noise over a 8 x 2 x 4 video grid and 67 audio tokens.
inline Spec chain() {
  Spec s;
  s.what = "chain";
  s.steps = 8;
  s.video_tokens = 64;
  s.audio_tokens = 67;
  s.context_tokens = 32;
  s.schedule = zethus::ltx25::kStage1Sigmas;
  s.rule = zethus::ltx25::StepRule::EulerAncestral;
  s.schema = "zethus.native.ltx_joint_chain_golden/1";
  s.full_name = "ltx25_joint_chain_v64_a67_s32";
  s.tool = "native/tools/ltx_joint_chain_golden.py --what chain --bf16";
  s.summary_file = "ltx25_joint_chain_golden.json";
  s.summary_section = "chain";
  s.layers_env = "ZETHUS_JOINT_CHAIN_LAYERS";
  s.summary_env = "ZETHUS_JOINT_CHAIN_SUMMARY";
  return s;
}

inline constexpr std::array<const char*, 2> kTags = {"v", "a"};
inline constexpr std::array<const char*, 2> kNames = {"video", "audio"};

// The conditioning vectors of a stream's forward: the main and prompt AdaLN heads and the two cross heads. They depend on the step's
// sigma and the weights, not on the latent.
inline constexpr const char* kLaneStages[] = {"t_proj", "t_h1", "t_emb", "mod",     "p_h1",    "p_emb",   "prompt_mod", "cs_proj",
                                              "cs_h1",  "cs_emb", "cs_mod", "cg_proj", "cg_h1", "cg_emb", "cg_mod"};

// How many blocks the golden has: all 48, or what the Spec's layers variable asks for (a development aid, see above).
inline std::uint32_t layers(const Spec& spec) {
  const char* env = std::getenv(spec.layers_env);
  if (env == nullptr || *env == '\0') return kFullLayers;
  const long value = std::strtol(env, nullptr, 10);
  if (value < 1 || value > static_cast<long>(kFullLayers)) zt::fatal(__FILE__, __LINE__, std::string(spec.layers_env) + " must be between 1 and 48");
  return static_cast<std::uint32_t>(value);
}

inline std::string golden_name(const Spec& spec) {
  return layers(spec) == kFullLayers ? std::string(spec.full_name) : zethus::strf("%s_L%u_N%u", spec.full_name, layers(spec), spec.steps);
}

// The 22B model's two streams and cross attention, with the golden's number of blocks.
inline zethus::ltx25::JointDims dims(const Spec& spec) {
  zethus::ltx25::JointDims d;
  d.video.layers = layers(spec);
  d.audio.layers = layers(spec);
  return d;
}

inline std::filesystem::path summary_path(const Spec& spec) {
  const char* env = std::getenv(spec.summary_env);
  if (env != nullptr && *env != '\0') return std::filesystem::path(env);
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / spec.summary_file;
}

inline zethus::json::Value load_summary(const Spec& spec) {
  std::ifstream in(summary_path(spec), std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

// The engine's own bfloat16-vs-float32 error, per step, of one quantity of one stream of its pass: "latent_after_step", "velocity" or
// "denoised".
inline std::vector<double> engine_noise(const Spec& spec, const zethus::json::Value& root, const char* stream, const char* quantity) {
  const zethus::json::Value* chain = root.find(spec.summary_section);
  if (chain == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the summary holds no ") + spec.summary_section + " section (run " + spec.tool + ")");
  const zethus::json::Value* noise = chain->find("engine_bf16_vs_f32");
  if (noise == nullptr || !noise->is_object()) {
    zt::fatal(__FILE__, __LINE__, std::string("the summary holds no engine_bf16_vs_f32 figures (regenerate with ") + spec.tool + ")");
  }
  const zethus::json::Value* of_stream = noise->find(stream);
  ZT_REQUIRE(of_stream != nullptr && of_stream->is_object());
  const zethus::json::Value* list = of_stream->find(quantity);
  ZT_REQUIRE(list != nullptr && list->is_array());
  std::vector<double> out;
  for (const zethus::json::Value& entry : list->as_array()) {
    const zethus::json::Value* rel = entry.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out.push_back(rel->as_number().f64);
  }
  return out;
}

inline std::string step_name(std::uint32_t index, std::size_t lane, const char* what) { return zethus::strf("step%02u_%s_%s", index, kTags[lane], what); }

// All tensors of the golden file, as float32.
class File {
 public:
  explicit File(const Spec& spec) {
    path_ = golden::golden_dir() / (golden_name(spec) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      const std::uint32_t n = layers(spec);
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run " + spec.tool +
              (n == kFullLayers ? "" : " --layers " + std::to_string(n) + " --steps " + std::to_string(spec.steps)) + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", spec.schema);
    expect_metadata("layers", std::to_string(layers(spec)));
    expect_metadata("steps", std::to_string(spec.steps));
    expect_metadata("video_tokens", std::to_string(spec.video_tokens));
    expect_metadata("audio_tokens", std::to_string(spec.audio_tokens));
    expect_metadata("context", std::to_string(spec.context_tokens));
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

  // One tensor of a step of one stream: "latent" (entering), "velocity", "denoised" (after the blend), "noise", "next", "x0" and the
  // conditioning vectors of kLaneStages.
  std::vector<float> step(std::uint32_t index, std::size_t lane, const char* what) const { return get(step_name(index, lane, what)); }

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

inline std::array<zethus::ltx25::Layout, 2> layouts(const Spec& spec) { return {{{spec.video_tokens, kChannels}, {spec.audio_tokens, kChannels}}}; }

inline const std::vector<float>& stage_of(const zethus::ltx25::JointResult& result, const std::string& name) {
  for (const zethus::ltx25::ModelStage& s : result.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the joint model reported no stage '" + name + "'");
}

// The pass's schedule as the golden holds it, and a check that it is the schedule this library ships.
inline std::vector<float> golden_schedule(const Spec& spec, const File& gold) {
  const std::vector<float> sigmas = gold.get("sigmas");
  ZT_REQUIRE_EQ(sigmas.size(), spec.schedule.size());
  for (std::size_t i = 0; i < sigmas.size(); ++i) ZT_CHECK_EQ(sigmas[i], spec.schedule[i]);
  return sigmas;
}

// ------------------------------------------------------------------ the sampler given the engine's velocities and noise

// No transformer: the engine's two velocities and two noise draws of every step go in, the engine's estimates and states are compared
// on the way out. This isolates the sampler's arithmetic on real-sized tensors of both streams from everything the transformer does.
inline void verify_arithmetic_given_the_engines_velocities(const Spec& spec) {
  const File gold(spec);
  const std::array<zethus::ltx25::Layout, 2> layout = layouts(spec);
  const std::vector<float> sigmas = golden_schedule(spec, gold);
  const std::array<std::vector<float>, 2> latent_init = {gold.get("v_latent_init"), gold.get("a_latent_init")};
  ZT_REQUIRE_EQ(latent_init[0].size(), layout[0].size());
  ZT_REQUIRE_EQ(latent_init[1].size(), layout[1].size());

  zethus::ltx25::SamplerPass pass;
  pass.sigmas = sigmas;
  pass.rule = spec.rule;
  zethus::ltx25::JointSamplerInputs inputs;
  inputs.video.layout = layout[0];
  inputs.video.latent = latent_init[0];
  inputs.audio.layout = layout[1];
  inputs.audio.latent = latent_init[1];
  std::array<std::vector<double>, 2> entering;  // the native state entering each step against the engine's
  zethus::ltx25::JointSamplerCallbacks callbacks;
  callbacks.velocity = [&](const zethus::ltx25::StepInfo& info, std::span<const float> video,
                           std::span<const float> audio) -> zethus::Result<zethus::ltx25::JointVelocities> {
    entering[0].push_back(golden::distance(std::vector<float>(video.begin(), video.end()), gold.step(info.index, 0, "latent")).rel_l2);
    entering[1].push_back(golden::distance(std::vector<float>(audio.begin(), audio.end()), gold.step(info.index, 1, "latent")).rel_l2);
    return zethus::ltx25::JointVelocities{gold.step(info.index, 0, "velocity"), gold.step(info.index, 1, "velocity")};
  };
  if (spec.draws_noise()) {
    callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> video, std::span<float> audio) -> zethus::Status {
      const std::vector<float> video_draw = gold.step(info.index, 0, "noise"), audio_draw = gold.step(info.index, 1, "noise");
      std::memcpy(video.data(), video_draw.data(), video.size() * sizeof(float));
      std::memcpy(audio.data(), audio_draw.data(), audio.size() * sizeof(float));
      return {};
    };
  }
  zethus::Result<zethus::ltx25::JointSamplerResult> run = zethus::ltx25::run_joint_sampler(pass, inputs, callbacks, true);
  ZT_REQUIRE_OK(run);
  ZT_REQUIRE_EQ(run.value().trace.size(), static_cast<std::size_t>(spec.steps));
  std::printf("joint %s: the sampler given the engine's own velocities%s (arithmetic only)\n", spec.what, spec.draws_noise() ? " and noise" : "");
  std::printf("  step  stream  entering state    denoised rel_l2   next rel_l2   elements not identical (denoised, next)\n");
  for (std::uint32_t i = 0; i < spec.steps; ++i) {
    for (std::size_t k = 0; k < 2; ++k) {
      const zethus::ltx25::JointLaneTrace& trace = k == 0 ? run.value().trace[i].video : run.value().trace[i].audio;
      const std::vector<float> want_denoised = gold.step(i, k, "denoised"), want_next = gold.step(i, k, "next");
      const golden::Distance d = golden::distance(trace.denoised, want_denoised), n = golden::distance(trace.next, want_next);
      std::size_t odd_denoised = 0, odd_next = 0;
      for (std::size_t e = 0; e < want_next.size(); ++e) {
        if (std::memcmp(&trace.denoised[e], &want_denoised[e], sizeof(float)) != 0) ++odd_denoised;
        if (std::memcmp(&trace.next[e], &want_next[e], sizeof(float)) != 0) ++odd_next;
      }
      std::printf("  %4u  %-6s  %.2e          %.2e          %.2e      %zu, %zu of %zu\n", i, kNames[k], entering[k][i], d.rel_l2, n.rel_l2, odd_denoised, odd_next,
                  want_next.size());
      const double bound = golden::sampler::kArithmeticRelL2;
      if (entering[k][i] > bound) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u: the %s state entering it is %.3e from the engine's", i, kNames[k], entering[k][i]));
      }
      if (d.rel_l2 > bound) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u: %s denoised estimate rel_l2 %.3e (bound %.1e)", i, kNames[k], d.rel_l2, bound));
      }
      if (n.rel_l2 > bound) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u: %s state after the step rel_l2 %.3e (bound %.1e)", i, kNames[k], n.rel_l2, bound));
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ around the transformer

struct LaneStepReport {
  double conditioning_worst{0.0};  // float32 only
  double x0{-1.0};                 // float32, steps fed the engine's latent only; negative when not judged
  double velocity{0.0}, velocity_bound{0.0};
  double denoised{0.0}, denoised_bound{0.0};
  double latent{0.0}, latent_bound{0.0}, latent_max_abs{0.0}, latent_peak{0.0};
};

// One judged figure against its bound, for the report of how close the run came to a limit.
struct Judged {
  double figure;
  double bound;
  const char* what;
};

struct Report {
  double load_seconds{0.0};
  double run_seconds{0.0};
  double model_seconds{0.0};
  std::array<std::vector<LaneStepReport>, 2> lanes;
  std::array<double, 2> worst_velocity{0.0, 0.0};
  std::array<double, 2> worst_latent{0.0, 0.0};
  std::array<double, 2> final_rel_l2{0.0, 0.0};
  double closest_ratio{0.0};  // the largest figure/bound over every judged velocity, estimate and latent
  std::string closest_where;
};

// Runs the first `steps` steps of the pass (all of them when 0) around the real joint transformer, fed as `feed` says, and judges every
// step of both streams as described at the top of this file.
inline Report verify(zethus::host::Context& ctx, const Spec& spec, zethus::DType activation, golden::Mode mode, golden::sampler::Feed feed,
                     std::uint32_t steps, const zethus::ltx25::BlockOptions& options = {}) {
  using golden::sampler::Feed;
  const std::filesystem::path checkpoint_path = golden::need_checkpoint();
  const File gold(spec);
  const std::uint32_t count = steps == 0 ? spec.steps : std::min(steps, spec.steps);
  const zethus::json::Value summary = load_summary(spec);
  std::array<std::vector<double>, 2> latent_noise, velocity_noise, denoised_noise, growth;
  for (std::size_t k = 0; k < 2; ++k) {
    latent_noise[k] = engine_noise(spec, summary, kNames[k], "latent_after_step");
    velocity_noise[k] = engine_noise(spec, summary, kNames[k], "velocity");
    denoised_noise[k] = engine_noise(spec, summary, kNames[k], "denoised");
    ZT_REQUIRE_EQ(latent_noise[k].size(), static_cast<std::size_t>(spec.steps));
    ZT_REQUIRE_EQ(velocity_noise[k].size(), static_cast<std::size_t>(spec.steps));
    ZT_REQUIRE_EQ(denoised_noise[k].size(), static_cast<std::size_t>(spec.steps));
    growth[k] = golden::sampler::chain_growth(latent_noise[k]);
  }

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointJointSource source(checkpoint.value());

  Report report;
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25JointModel> model = zethus::ltx25::Ltx25JointModel::create(ctx, dims(spec), activation, source, options);
  ZT_REQUIRE_OK(model);
  report.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> sigmas = golden_schedule(spec, gold);
  const std::array<std::vector<float>, 2> latent_init = {gold.get("v_latent_init"), gold.get("a_latent_init")};
  const std::vector<float> v_context = gold.get("v_context"), a_context = gold.get("a_context"), v_positions = gold.get("v_positions"),
                           a_positions = gold.get("a_positions");
  const std::array<zethus::ltx25::Layout, 2> layout = layouts(spec);
  const char* label = mode == golden::Mode::F32 ? "f32" : "bf16";
  const char* feed_label = feed == Feed::FreeRunning ? "free-running" : "teacher-forced";

  // the conditioning stages and the projected input are kept as the steps go by (float32 chains only: a bfloat16 chain asks the model
  // for no stages)
  std::uint32_t current = 0;  // the step being run (a teacher-forced step is a pass of one step, whose own index is 0)
  std::vector<std::map<std::string, std::vector<float>>> kept(count);
  zethus::ltx25::JointStepContext step_context;
  step_context.video_tokens = spec.video_tokens;
  step_context.video_context_tokens = spec.context_tokens;
  step_context.video_positions = v_positions;
  step_context.video_context = v_context;
  step_context.audio_tokens = spec.audio_tokens;
  step_context.audio_context_tokens = spec.context_tokens;
  step_context.audio_positions = a_positions;
  step_context.audio_context = a_context;
  step_context.capture_stages = mode == golden::Mode::F32;
  const auto global_step = [&](const zethus::ltx25::StepInfo& info) { return feed == Feed::FreeRunning ? info.index : current; };
  zethus::ltx25::JointModelObserver observer;
  if (mode == golden::Mode::F32) {
    observer = [&](const zethus::ltx25::StepInfo& info, const zethus::ltx25::JointResult& result) {
      const std::uint32_t at = global_step(info);
      for (std::size_t k = 0; k < 2; ++k) {
        for (const char* name : kLaneStages) kept[at][std::string(kTags[k]) + "_" + name] = stage_of(result, std::string(kTags[k]) + "_" + name);
        kept[at][std::string(kTags[k]) + "_x0"] = stage_of(result, std::string(kTags[k]) + "_x0");
      }
    };
  }
  zethus::ltx25::JointSamplerCallbacks callbacks;
  callbacks.velocity = zethus::ltx25::joint_model_velocity(model.value(), step_context, observer);
  if (spec.draws_noise()) {
    callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> video, std::span<float> audio) -> zethus::Status {
      const std::vector<float> video_draw = gold.step(global_step(info), 0, "noise"), audio_draw = gold.step(global_step(info), 1, "noise");
      std::memcpy(video.data(), video_draw.data(), video.size() * sizeof(float));
      std::memcpy(audio.data(), audio_draw.data(), audio.size() * sizeof(float));
      return {};
    };
  }
  callbacks.progress = [&](const zethus::ltx25::StepInfo& info, double seconds, double model_seconds) {
    std::printf("  [step %u of %u done in %.1fs (joint transformer %.1fs)]\n", global_step(info) + 1, count, seconds, model_seconds);
    std::fflush(stdout);
  };

  std::printf("joint %s: the sampler around the transformer (%s activations, %s), %u of %u steps\n", spec.what, label, feed_label, count, spec.steps);
  std::vector<zethus::ltx25::JointStepTrace> traces;
  const auto run_started = std::chrono::steady_clock::now();
  const auto lane_input = [&](std::size_t k, std::span<const float> latent) {
    zethus::ltx25::JointLane lane;
    lane.layout = layout[k];
    lane.latent = latent;
    return lane;
  };
  if (feed == Feed::FreeRunning) {
    zethus::ltx25::SamplerPass pass;
    pass.sigmas = std::span<const float>(sigmas).first(count + 1);
    pass.rule = spec.rule;
    zethus::ltx25::JointSamplerInputs inputs;
    inputs.video = lane_input(0, latent_init[0]);
    inputs.audio = lane_input(1, latent_init[1]);
    zethus::Result<zethus::ltx25::JointSamplerResult> run = zethus::ltx25::run_joint_sampler(pass, inputs, callbacks, true);
    ZT_REQUIRE_OK(run);
    traces = std::move(run.value().trace);
  } else {
    for (current = 0; current < count; ++current) {
      zethus::ltx25::SamplerPass pass;
      pass.sigmas = std::span<const float>(sigmas).subspan(current, 2);
      pass.rule = spec.rule;
      const std::vector<float> video_entering = gold.step(current, 0, "latent"), audio_entering = gold.step(current, 1, "latent");
      zethus::ltx25::JointSamplerInputs inputs;
      inputs.video = lane_input(0, video_entering);
      inputs.audio = lane_input(1, audio_entering);
      zethus::Result<zethus::ltx25::JointSamplerResult> run = zethus::ltx25::run_joint_sampler(pass, inputs, callbacks, true);
      ZT_REQUIRE_OK(run);
      traces.push_back(std::move(run.value().trace[0]));
    }
  }
  report.run_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_started).count();
  ZT_REQUIRE_EQ(traces.size(), static_cast<std::size_t>(count));
  for (const zethus::ltx25::JointStepTrace& t : traces) report.model_seconds += t.velocity_seconds;

  std::printf("  joint head load %.2fs, %u steps %.2fs (joint transformer %.2fs)\n", report.load_seconds, count, report.run_seconds, report.model_seconds);
  std::printf("  step  stream  sigma -> next           velocity rel_l2 / bound    denoised rel_l2 / bound    latent rel_l2 / bound     latent max_abs / peak\n");
  for (std::uint32_t i = 0; i < count; ++i) {
    for (std::size_t k = 0; k < 2; ++k) {
      const zethus::ltx25::JointLaneTrace& trace = k == 0 ? traces[i].video : traces[i].audio;
      LaneStepReport s;
      const golden::Distance v = golden::distance(trace.velocity, gold.step(i, k, "velocity"));
      const golden::Distance d = golden::distance(trace.denoised, gold.step(i, k, "denoised"));
      const golden::Distance n = golden::distance(trace.next, gold.step(i, k, "next"));
      const golden::sampler::Bounds bound = golden::sampler::bounds_for(mode, feed, i, growth[k], velocity_noise[k], denoised_noise[k], latent_noise[k]);
      s.velocity = v.rel_l2;
      s.velocity_bound = bound.velocity;
      s.denoised = d.rel_l2;
      s.denoised_bound = bound.denoised;
      s.latent = n.rel_l2;
      s.latent_bound = bound.latent;
      s.latent_max_abs = n.max_abs;
      s.latent_peak = n.peak;

      if (mode == golden::Mode::F32) {
        // the strict rule for what does not depend on the chain
        for (const char* name : kLaneStages) {
          const std::vector<float> want = gold.step(i, k, name);
          const std::vector<float>& got = kept[i][std::string(kTags[k]) + "_" + name];
          if (got.size() != want.size()) {
            zt::record_failure(__FILE__, __LINE__, zethus::strf("step %u %s stage %s has %zu values, the golden %zu", i, kNames[k], name, got.size(), want.size()));
            continue;
          }
          const golden::Distance c = golden::distance(got, want);
          s.conditioning_worst = std::max(s.conditioning_worst, c.rel_l2);
          if (c.rel_l2 > golden::kF32RelL2 || c.max_abs > golden::kF32MaxAbsOfPeak * c.peak) {
            zt::record_failure(__FILE__, __LINE__,
                               zethus::strf("step %u %s stage %s: rel_l2 %.3e (bound %.1e), max_abs %.3e (bound %.3e)", i, kNames[k], name, c.rel_l2,
                                            golden::kF32RelL2, c.max_abs, golden::kF32MaxAbsOfPeak * c.peak));
          }
        }
        if (feed == Feed::TeacherForced || i == 0) {
          const std::vector<float> want = gold.step(i, k, "x0");
          const golden::Distance x = golden::distance(kept[i][std::string(kTags[k]) + "_x0"], want);
          s.x0 = x.rel_l2;
          if (x.rel_l2 > golden::kF32RelL2 || x.max_abs > golden::kF32MaxAbsOfPeak * x.peak) {
            zt::record_failure(__FILE__, __LINE__,
                               zethus::strf("step %u %s stage x0: rel_l2 %.3e (bound %.1e), max_abs %.3e", i, kNames[k], x.rel_l2, golden::kF32RelL2, x.max_abs));
          }
        }
      }
      const bool velocity_ok = s.velocity <= s.velocity_bound, denoised_ok = s.denoised <= s.denoised_bound, latent_ok = s.latent <= s.latent_bound;
      report.worst_velocity[k] = std::max(report.worst_velocity[k], s.velocity);
      report.worst_latent[k] = std::max(report.worst_latent[k], s.latent);
      const std::array<Judged, 3> judged = {{{s.velocity, s.velocity_bound, "velocity"}, {s.denoised, s.denoised_bound, "denoised estimate"}, {s.latent, s.latent_bound, "latent"}}};
      for (const Judged& j : judged) {
        if (j.bound > 0.0 && j.figure / j.bound > report.closest_ratio) {
          report.closest_ratio = j.figure / j.bound;
          report.closest_where = zethus::strf("step %u %s %s", i, kNames[k], j.what);
        }
      }
      std::printf("  %4u  %-6s  %.6f -> %.6f   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e", i, kNames[k], sigmas[i], sigmas[i + 1],
                  s.velocity, s.velocity_bound, velocity_ok ? "ok" : "FAIL", s.denoised, s.denoised_bound, denoised_ok ? "ok" : "FAIL", s.latent,
                  s.latent_bound, latent_ok ? "ok" : "FAIL", s.latent_max_abs, s.latent_peak);
      if (mode == golden::Mode::F32) {
        std::printf("   conditioning worst %.2e", s.conditioning_worst);
        if (s.x0 >= 0.0) std::printf(", x0 %.2e", s.x0);
      }
      std::printf("\n");
      if (!velocity_ok) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s step %u: %s velocity rel_l2 %.3e (bound %.3e)", label, feed_label, i, kNames[k], s.velocity, s.velocity_bound));
      }
      if (!denoised_ok) {
        zt::record_failure(__FILE__, __LINE__,
                           zethus::strf("%s %s step %u: %s denoised estimate rel_l2 %.3e (bound %.3e)", label, feed_label, i, kNames[k], s.denoised, s.denoised_bound));
      }
      if (!latent_ok) {
        zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s step %u: %s latent after the step rel_l2 %.3e (bound %.3e)", label, feed_label, i, kNames[k], s.latent, s.latent_bound));
      }
      report.lanes[k].push_back(s);
    }
  }
  for (std::size_t k = 0; k < 2; ++k) {
    report.final_rel_l2[k] = report.lanes[k].back().latent;
    std::printf("  %s: worst velocity %.3e, worst latent %.3e, after the last step run %.3e\n", kNames[k], report.worst_velocity[k], report.worst_latent[k],
                report.final_rel_l2[k]);
  }
  std::printf("  closest to its bound: %.3f (%s)\n", report.closest_ratio, report.closest_where.c_str());

  // what the engine's own bfloat16 chain did, for the record: the native latents against the engine's bfloat16 latents
  if (mode == golden::Mode::Bf16 && feed == Feed::FreeRunning && gold.has("bf16_step00_v_next")) {
    for (std::size_t k = 0; k < 2; ++k) {
      std::printf("  against the engine's own bfloat16 chain (information only), %s latent rel_l2:", kNames[k]);
      for (std::uint32_t i = 0; i < count; ++i) {
        const std::vector<float>& native = k == 0 ? traces[i].video.next : traces[i].audio.next;
        std::printf(" %.2e", golden::distance(native, gold.get(zethus::strf("bf16_step%02u_%s_next", i, kTags[k]))).rel_l2);
      }
      std::printf("\n");
    }
  }
  return report;
}

}  // namespace golden::joint_pass
