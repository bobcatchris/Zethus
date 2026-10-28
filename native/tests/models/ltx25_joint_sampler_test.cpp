// The distilled sampler of LTX 2.5 for a joint audio/video pass, with no checkpoint: its arithmetic against the engine's own two-state
// loop and its order of work against definitions written in this file.
//
//   the committed golden   native/tests/data/ltx25_joint_chain_math.safetensors holds what the engine's euler_denoising_loop (its
//                          step rules, noiser, to_denoised and post_process_latent) produced when it was given BOTH a video state
//                          (8 tokens) and an audio state (6 tokens) for three passes on seeded tensors: stage one with the
//                          ancestral rule, with the plain rule and with conditioned tokens in both streams. The velocities and the
//                          noise draws are inputs; the starting states, the denoised estimates and the states after every step are
//                          what the native sampler has to reproduce. The arithmetic is the single-stream sampler's, the same
//                          float32 operations in the same order, so the expectation is bit equality; the bound below is the slack
//                          for a build whose compiler fuses or reorders (relative L2 1e-6).
//   the loop               what is specific to two streams: both velocities come from the states as they ENTER a step (neither
//                          stream sees the other's update within a step), each stream is advanced as the single-stream sampler
//                          advances it, the noise arrives as the video tensor and then the audio tensor once per step but the
//                          last, and everything the pass can refuse is refused before a transformer call is spent.
//
// The same sampler around the real joint transformer, judged against the engine's chain, is ltx25_joint_chain_golden_test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/ltx25_joint_sampler.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr std::uint32_t kVideoTokens = 8;
constexpr std::uint32_t kAudioTokens = 6;
constexpr std::uint32_t kChannels = 128;
// The slack of the golden comparison. The expectation is exact equality; see the header.
constexpr double kGoldenRelL2 = 1e-6;
constexpr const char* kSchema = "zethus.native.ltx_joint_chain_golden/1";
constexpr std::array<const char*, 2> kTags{"v", "a"};

std::filesystem::path data_dir() { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data"; }

json::Value load_summary() {
  std::ifstream in(data_dir() / "ltx25_joint_chain_golden.json", std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

class MathGolden {
 public:
  MathGolden() {
    const std::filesystem::path path = data_dir() / "ltx25_joint_chain_math.safetensors";
    ZT_REQUIRE(std::filesystem::is_regular_file(path));
    // a committed fixture, not a weights file: it stays small (the tool writes under a megabyte)
    ZT_CHECK(std::filesystem::file_size(path) < (std::uintmax_t{1} << 20));
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", kSchema);
    expect_metadata("video_tokens", std::to_string(kVideoTokens));
    expect_metadata("audio_tokens", std::to_string(kAudioTokens));
    expect_metadata("channels", std::to_string(kChannels));
  }

  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }

  std::vector<float> get(const std::string& name) const {
    const TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the math golden has no tensor '" + name + "'");
    if (info->dtype != DType::F32) zt::fatal(__FILE__, __LINE__, "math golden tensor '" + name + "' is not float32");
    Result<std::span<const std::byte>> bytes = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<float> out(static_cast<std::size_t>(info->element_count));
    std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(float));
    return out;
  }

 private:
  void expect_metadata(const char* key, const std::string& value) const {
    const std::string* found = file_->index().find_metadata(key);
    if (found == nullptr || *found != value) {
      zt::fatal(__FILE__, __LINE__, strf("the math golden's metadata '%s' is '%s', the test needs '%s'", key, found ? found->c_str() : "(absent)", value.c_str()));
    }
  }

  std::optional<SafetensorsFile> file_;
};

struct Gap {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
  std::size_t differing{0};  // elements that are not the same float
};

Gap gap(std::span<const float> got, std::span<const float> want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  Gap g;
  double diff2 = 0.0, norm2 = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff2 += d * d;
    norm2 += static_cast<double>(want[i]) * static_cast<double>(want[i]);
    g.max_abs = std::max(g.max_abs, std::fabs(d));
    g.peak = std::max(g.peak, std::fabs(static_cast<double>(want[i])));
    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) ++g.differing;
  }
  g.rel_l2 = norm2 > 0.0 ? std::sqrt(diff2 / norm2) : std::sqrt(diff2);
  return g;
}

bool same_bits(std::span<const float> a, std::span<const float> b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

// Normal deviates for the property tests: xorshift64* and Box-Muller, deterministic.
class Normals {
 public:
  explicit Normals(std::uint64_t seed) : s_(seed * 0x9E3779B97F4A7C15ULL + 1ULL) {}
  double next() {
    const double u1 = std::max(uniform(), 1e-300), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
  }
  std::vector<float> fill(std::size_t n, double scale = 1.0) {
    std::vector<float> out(n);
    for (float& v : out) v = static_cast<float>(next() * scale);
    return out;
  }

 private:
  double uniform() {
    s_ ^= s_ >> 12;
    s_ ^= s_ << 25;
    s_ ^= s_ >> 27;
    return static_cast<double>((s_ * 0x2545F4914F6CDD1DULL) >> 11) / static_cast<double>(1ULL << 53);
  }
  std::uint64_t s_;
};

struct PassCase {
  const char* name;
  StepRule rule;
  bool conditioned;
};

const std::array<PassCase, 3> kPasses = {{
    {"stage1", StepRule::EulerAncestral, false},
    {"stage1_euler", StepRule::Euler, false},
    {"stage1_conditioned", StepRule::EulerAncestral, true},
}};

}  // namespace

// ============================================================================================ the schedule

ZT_TEST(ltx25_joint_sampler, the_golden_passes_run_the_schedule_this_library_ships) {
  const MathGolden gold;
  for (const PassCase& p : kPasses) {
    const std::vector<float> want = gold.get(strf("%s.sigmas", p.name));
    ZT_REQUIRE_EQ(want.size(), kStage1Sigmas.size());
    ZT_CHECK(same_bits(want, kStage1Sigmas));
  }
  // the committed summary records the engine's constant as written in its source; it rounds to the float32 constant here
  const json::Value summary = load_summary();
  const json::Value* reference = summary.find("reference");
  ZT_REQUIRE(reference != nullptr);
  const json::Value* schedules = reference->find("schedules");
  ZT_REQUIRE(schedules != nullptr);
  const json::Value* listed = schedules->find("DISTILLED_SIGMA_VALUES");
  ZT_REQUIRE(listed != nullptr && listed->is_array());
  ZT_REQUIRE_EQ(listed->as_array().size(), kStage1Sigmas.size());
  for (std::size_t i = 0; i < kStage1Sigmas.size(); ++i) {
    ZT_REQUIRE(listed->as_array()[i].is_number());
    ZT_CHECK_EQ(static_cast<float>(listed->as_array()[i].as_number().f64), kStage1Sigmas[i]);
  }
}

// ============================================================================ the engine's loop, pass by pass

ZT_TEST(ltx25_joint_sampler, every_pass_reproduces_the_engines_two_state_loop) {
  const MathGolden gold;
  const json::Value summary = load_summary();
  const json::Value* math = summary.find("math");
  ZT_REQUIRE(math != nullptr);
  const json::Value* passes = math->find("passes");
  ZT_REQUIRE(passes != nullptr);
  const std::array<Layout, 2> layouts{{{kVideoTokens, kChannels}, {kAudioTokens, kChannels}}};
  std::printf("  pass                  steps  start states    worst step: denoised rel_l2 / next rel_l2   elements not identical (denoised, next)\n");
  for (const PassCase& p : kPasses) {
    const std::string name = p.name;
    // the summary says the same about the pass as this test assumes
    const json::Value* described = passes->find(name);
    ZT_REQUIRE(described != nullptr);
    const json::Value* rule = described->find("rule");
    ZT_REQUIRE(rule != nullptr && rule->is_string());
    ZT_CHECK_EQ(rule->as_string(), std::string(p.rule == StepRule::EulerAncestral ? "ancestral" : "euler"));
    for (const char* key : {"video_mask", "audio_mask"}) {
      const json::Value* mask_entry = described->find(key);
      ZT_REQUIRE(mask_entry != nullptr);
      ZT_CHECK_EQ(mask_entry->is_array(), p.conditioned);
    }

    const std::vector<float> sigmas = gold.get(name + ".sigmas");
    const std::uint32_t steps = static_cast<std::uint32_t>(sigmas.size() - 1);
    std::array<std::vector<float>, 2> clean, noise_init, latent_init, mask;
    for (std::size_t k = 0; k < 2; ++k) {
      const std::string stem = name + "." + kTags[k] + ".";
      clean[k] = gold.get(stem + "clean");
      noise_init[k] = gold.get(stem + "noise_init");
      latent_init[k] = gold.get(stem + "latent_init");
      mask[k] = gold.has(stem + "mask") ? gold.get(stem + "mask") : std::vector<float>();
      ZT_CHECK_EQ(mask[k].empty(), !p.conditioned);
      ZT_REQUIRE_EQ(clean[k].size(), layouts[k].size());
    }

    // the states the pass starts from, formed by the sampler's own add_noise from the engine's draws: the engine's noiser makes the
    // video state first and then the audio state, each at noise scale 1.0
    std::size_t start_differing = 0;
    for (std::size_t k = 0; k < 2; ++k) {
      std::vector<float> start(layouts[k].size());
      ZT_REQUIRE_OK(add_noise(layouts[k], noise_init[k], clean[k], mask[k], 1.0F, start));
      const Gap g = gap(start, latent_init[k]);
      ZT_CHECK(g.rel_l2 <= kGoldenRelL2);
      start_differing += g.differing;
    }

    SamplerPass pass;
    pass.sigmas = sigmas;
    pass.rule = p.rule;
    JointSamplerInputs inputs;
    inputs.video = JointLane{layouts[0], latent_init[0], mask[0], clean[0]};  // the engine's own starting states, so that a starting-state difference cannot hide a step's
    inputs.audio = JointLane{layouts[1], latent_init[1], mask[1], clean[1]};
    std::vector<std::uint32_t> noise_requests;
    std::array<double, 2> entering_worst{0.0, 0.0};
    JointSamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      if (info.sigma != sigmas[info.index] || info.sigma_next != sigmas[info.index + 1] || info.steps != steps) {
        return make_error(Errc::Internal, "the step's information is not the schedule's");
      }
      // both streams enter the step in the engine's states of that step (free-running: these are the native states of the step before)
      const std::array<std::span<const float>, 2> entering{video, audio};
      for (std::size_t k = 0; k < 2; ++k) {
        const std::vector<float> want = info.index == 0 ? latent_init[k] : gold.get(strf("%s.s%u.%s.next", p.name, info.index - 1, kTags[k]));
        entering_worst[k] = std::max(entering_worst[k], gap(entering[k], want).rel_l2);
      }
      return JointVelocities{gold.get(strf("%s.s%u.v.velocity", p.name, info.index)), gold.get(strf("%s.s%u.a.velocity", p.name, info.index))};
    };
    callbacks.noise = [&](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
      noise_requests.push_back(info.index);
      if (video.size() != layouts[0].size() || audio.size() != layouts[1].size()) return make_error(Errc::Internal, "a noise buffer has the wrong size");
      const std::vector<float> video_draw = gold.get(strf("%s.s%u.v.noise", p.name, info.index));
      const std::vector<float> audio_draw = gold.get(strf("%s.s%u.a.noise", p.name, info.index));
      std::memcpy(video.data(), video_draw.data(), video.size() * sizeof(float));
      std::memcpy(audio.data(), audio_draw.data(), audio.size() * sizeof(float));
      return {};
    };

    // free-running: each step starts from the native states of the step before, which equal the engine's if the arithmetic is the
    // engine's, so a difference that starts at one step shows at every later one
    Result<JointSamplerResult> run = run_joint_sampler(pass, inputs, callbacks, true);
    ZT_REQUIRE_OK(run);
    ZT_REQUIRE_EQ(run.value().trace.size(), static_cast<std::size_t>(steps));
    double worst_denoised = 0.0, worst_next = 0.0;
    std::size_t odd_denoised = 0, odd_next = 0;
    for (std::uint32_t i = 0; i < steps; ++i) {
      for (std::size_t k = 0; k < 2; ++k) {
        const JointLaneTrace& trace = k == 0 ? run.value().trace[i].video : run.value().trace[i].audio;
        const std::string stem = strf("%s.s%u.%s.", p.name, i, kTags[k]);
        ZT_CHECK(same_bits(trace.velocity, gold.get(stem + "velocity")));  // handed through untouched
        const Gap d = gap(trace.denoised, gold.get(stem + "denoised"));
        const Gap n = gap(trace.next, gold.get(stem + "next"));
        worst_denoised = std::max(worst_denoised, d.rel_l2);
        worst_next = std::max(worst_next, n.rel_l2);
        odd_denoised += d.differing;
        odd_next += n.differing;
        ZT_CHECK(d.rel_l2 <= kGoldenRelL2);
        ZT_CHECK(n.rel_l2 <= kGoldenRelL2);
      }
    }
    for (std::size_t k = 0; k < 2; ++k) {
      ZT_CHECK(entering_worst[k] <= kGoldenRelL2);
      const std::span<const float> final_state = k == 0 ? std::span<const float>(run.value().video_latent) : std::span<const float>(run.value().audio_latent);
      const JointLaneTrace& last = k == 0 ? run.value().trace.back().video : run.value().trace.back().audio;
      ZT_CHECK(gap(final_state, gold.get(strf("%s.s%u.%s.next", p.name, steps - 1, kTags[k]))).rel_l2 <= kGoldenRelL2);
      ZT_CHECK(same_bits(final_state, last.next));
    }
    // the ancestral rule asks for a pair of draws at every step but the last, and no other rule asks for any
    if (p.rule == StepRule::EulerAncestral) {
      ZT_REQUIRE_EQ(noise_requests.size(), static_cast<std::size_t>(steps - 1));
      for (std::uint32_t i = 0; i + 1 < steps; ++i) ZT_CHECK_EQ(noise_requests[i], i);
    } else {
      ZT_CHECK(noise_requests.empty());
    }
    std::printf("  %-21s %5u  %-14s  %.2e / %.2e                                  %zu, %zu of %zu\n", p.name, steps,
                start_differing == 0 ? "bit-identical" : "within slack", worst_denoised, worst_next, odd_denoised, odd_next,
                static_cast<std::size_t>(steps) * (layouts[0].size() + layouts[1].size()));
  }
}

// The summary of the engine's chain run is committed, so what the golden tests assume of it is checked here, on every machine: the
// shape of the pass it describes and the engine's own bfloat16-vs-float32 figures that the bounds are built from. The comparison itself
// needs the checkpoint and the golden file (ltx25_joint_chain_golden_test).
ZT_TEST(ltx25_joint_sampler, the_committed_chain_summary_describes_the_pass_the_golden_tests_run) {
  const json::Value summary = load_summary();
  const json::Value* schema = summary.find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string(kSchema));
  const json::Value* chain = summary.find("chain");
  if (chain == nullptr) zt::fatal(__FILE__, __LINE__, "the summary holds no chain section (run native/tools/ltx_joint_chain_golden.py --what chain --bf16)");
  const json::Value* file = chain->find("golden_file");
  ZT_REQUIRE(file != nullptr);
  const json::Value* name = file->find("name");
  ZT_REQUIRE(name != nullptr && name->is_string());
  ZT_CHECK_EQ(name->as_string(), std::string("ltx25_joint_chain_v64_a67_s32.safetensors"));  // what the golden tests look for
  const json::Value* digest = file->find("sha256");
  ZT_REQUIRE(digest != nullptr && digest->is_string());
  ZT_CHECK_EQ(digest->as_string().size(), std::size_t{64});

  const json::Value* parameters = chain->find("parameters");
  ZT_REQUIRE(parameters != nullptr);
  const auto number = [&](const char* key) {
    const json::Value* v = parameters->find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("the chain summary has no number '") + key + "'");
    return v->as_number().f64;
  };
  ZT_CHECK_EQ(number("video_tokens"), 64.0);
  ZT_CHECK_EQ(number("audio_tokens"), 67.0);
  ZT_CHECK_EQ(number("context_tokens"), 32.0);
  ZT_CHECK_EQ(number("steps"), static_cast<double>(kStage1Sigmas.size() - 1));
  ZT_CHECK_EQ(number("layers"), 48.0);
  ZT_CHECK_EQ(number("noise_scale"), 1.0);
  const json::Value* grid = parameters->find("grid_frames_height_width");
  ZT_REQUIRE(grid != nullptr && grid->is_array() && grid->as_array().size() == 3);
  ZT_CHECK_EQ(grid->as_array()[0].as_number().f64 * grid->as_array()[1].as_number().f64 * grid->as_array()[2].as_number().f64, 64.0);
  const json::Value* rule = parameters->find("rule");
  ZT_REQUIRE(rule != nullptr && rule->is_string());
  ZT_CHECK(rule->as_string().find("ancestral") != std::string::npos);
  const json::Value* order = parameters->find("noise_order");
  ZT_REQUIRE(order != nullptr && order->is_string());
  ZT_CHECK(order->as_string().find("video tensor first") != std::string::npos);
  const json::Value* composition = chain->find("engine_manual_composition_matches_loop");
  ZT_REQUIRE(composition != nullptr && composition->is_bool());
  ZT_CHECK(composition->as_bool());  // the golden tool's own recomposition of the engine's loop agreed with the loop, for both streams

  // the engine's own bfloat16-vs-float32 figures: one finite positive number per step for each of the three quantities of each stream
  const json::Value* noise = chain->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const char* stream : {"video", "audio"}) {
    const json::Value* of_stream = noise->find(stream);
    ZT_REQUIRE(of_stream != nullptr && of_stream->is_object());
    for (const char* quantity : {"latent_after_step", "velocity", "denoised"}) {
      const json::Value* list = of_stream->find(quantity);
      ZT_REQUIRE(list != nullptr && list->is_array());
      ZT_REQUIRE_EQ(list->as_array().size(), kStage1Sigmas.size() - 1);
      for (const json::Value& entry : list->as_array()) {
        const json::Value* rel = entry.find("rel_l2");
        ZT_REQUIRE(rel != nullptr && rel->is_number());
        ZT_CHECK(std::isfinite(rel->as_number().f64) && rel->as_number().f64 > 0.0);
      }
    }
  }
}

// ==================================================================================================== the loop

namespace {

// A deterministic velocity and noise for the loop tests (the single-stream sampler's own).
std::vector<float> velocity_of(std::uint32_t step, std::span<const float> latent) {
  std::vector<float> v(latent.size());
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = 0.3F * latent[i] + 0.01F * static_cast<float>(step) + 0.002F * static_cast<float>(i % 7);
  return v;
}

Status noise_of(std::uint32_t seed, std::span<float> out) {
  Normals rng(1000 + seed);
  const std::vector<float> draw = rng.fill(out.size());
  std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
  return {};
}

float mean_of(std::span<const float> values) {
  double sum = 0.0;
  for (const float v : values) sum += static_cast<double>(v);
  return static_cast<float>(sum / static_cast<double>(values.size()));
}

// A joint velocity in which each stream's velocity depends on the OTHER stream's state, so that a loop that gave a stream a state the
// other has already advanced forms different numbers.
JointVelocities coupled_velocity(std::uint32_t step, std::span<const float> video, std::span<const float> audio) {
  const float video_mean = mean_of(video), audio_mean = mean_of(audio);
  JointVelocities out;
  out.video.resize(video.size());
  out.audio.resize(audio.size());
  for (std::size_t i = 0; i < video.size(); ++i) out.video[i] = 0.25F * video[i] + 0.9F * audio_mean + 0.01F * static_cast<float>(step) + 0.002F * static_cast<float>(i % 7);
  for (std::size_t i = 0; i < audio.size(); ++i) out.audio[i] = -0.2F * audio[i] + 0.7F * video_mean + 0.015F * static_cast<float>(step);
  return out;
}

struct Lanes {
  std::array<Layout, 2> layout;
  std::array<std::vector<float>, 2> start, clean, mask;
  JointSamplerInputs inputs(bool masked) const {
    JointSamplerInputs in;
    in.video = JointLane{layout[0], start[0], masked ? std::span<const float>(mask[0]) : std::span<const float>(), masked ? std::span<const float>(clean[0]) : std::span<const float>()};
    in.audio = JointLane{layout[1], start[1], masked ? std::span<const float>(mask[1]) : std::span<const float>(), masked ? std::span<const float>(clean[1]) : std::span<const float>()};
    return in;
  }
};

// Two streams of different sizes and widths, with held and partly held tokens.
Lanes make_lanes(std::uint64_t seed) {
  Lanes l;
  l.layout = {{{8, 128}, {6, 32}}};
  Normals rng(seed);
  for (std::size_t k = 0; k < 2; ++k) {
    l.start[k] = rng.fill(l.layout[k].size());
    l.clean[k] = rng.fill(l.layout[k].size());
    l.mask[k].assign(l.layout[k].tokens, 1.0F);
  }
  l.mask[0][2] = 0.0F;
  l.mask[0][5] = 0.6F;
  l.mask[1][1] = 0.0F;
  l.mask[1][4] = 0.3F;
  return l;
}

}  // namespace

ZT_TEST(ltx25_joint_sampler, with_streams_that_do_not_interact_the_loop_is_two_single_stream_loops) {
  const Lanes lanes = make_lanes(21);
  for (const StepRule rule : {StepRule::Euler, StepRule::EulerAncestral}) {
    for (const bool masked : {false, true}) {
      SamplerPass pass;
      pass.sigmas = kStage1Sigmas;
      pass.rule = rule;
      const JointSamplerInputs inputs = lanes.inputs(masked);
      JointSamplerCallbacks callbacks;
      callbacks.velocity = [](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
        return JointVelocities{velocity_of(info.index, video), velocity_of(info.index + 100, audio)};
      };
      callbacks.noise = [](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
        if (Status s = noise_of(info.index, video); !s.ok()) return s;
        return noise_of(info.index + 500, audio);
      };
      Result<JointSamplerResult> joint = run_joint_sampler(pass, inputs, callbacks, true);
      ZT_REQUIRE_OK(joint);

      for (std::size_t k = 0; k < 2; ++k) {
        const std::uint32_t velocity_offset = k == 0 ? 0 : 100, noise_offset = k == 0 ? 0 : 500;
        SamplerInputs single;
        single.layout = lanes.layout[k];
        single.latent = lanes.start[k];
        if (masked) {
          single.mask = lanes.mask[k];
          single.clean = lanes.clean[k];
        }
        SamplerCallbacks single_callbacks;
        single_callbacks.velocity = [velocity_offset](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
          return velocity_of(info.index + velocity_offset, latent);
        };
        single_callbacks.noise = [noise_offset](const StepInfo& info, std::span<float> out) { return noise_of(info.index + noise_offset, out); };
        Result<SamplerResult> alone = run_sampler(pass, single, single_callbacks, true);
        ZT_REQUIRE_OK(alone);
        ZT_REQUIRE_EQ(alone.value().trace.size(), joint.value().trace.size());
        for (std::size_t i = 0; i < alone.value().trace.size(); ++i) {
          const JointLaneTrace& got = k == 0 ? joint.value().trace[i].video : joint.value().trace[i].audio;
          ZT_CHECK(same_bits(got.velocity, alone.value().trace[i].velocity));
          ZT_CHECK(same_bits(got.denoised, alone.value().trace[i].denoised));
          ZT_CHECK(same_bits(got.next, alone.value().trace[i].next));
        }
        ZT_CHECK(same_bits(k == 0 ? joint.value().video_latent : joint.value().audio_latent, alone.value().latent));
      }
      ZT_CHECK(joint.value().seconds >= 0.0);

      // without a trace nothing is kept but the result
      Result<JointSamplerResult> lean = run_joint_sampler(pass, inputs, callbacks, false);
      ZT_REQUIRE_OK(lean);
      ZT_CHECK(lean.value().trace.empty());
      ZT_CHECK(same_bits(lean.value().video_latent, joint.value().video_latent));
      ZT_CHECK(same_bits(lean.value().audio_latent, joint.value().audio_latent));
    }
  }
}

ZT_TEST(ltx25_joint_sampler, both_streams_enter_every_step_in_the_states_the_step_before_left_them) {
  const Lanes lanes = make_lanes(34);
  const std::array<Layout, 2>& layout = lanes.layout;
  for (const StepRule rule : {StepRule::Euler, StepRule::EulerAncestral}) {
    for (const bool masked : {false, true}) {
      SamplerPass pass;
      pass.sigmas = kStage1Sigmas;
      pass.rule = rule;
      const JointSamplerInputs inputs = lanes.inputs(masked);
      std::vector<std::vector<float>> seen_video, seen_audio;
      JointSamplerCallbacks callbacks;
      callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
        seen_video.emplace_back(video.begin(), video.end());
        seen_audio.emplace_back(audio.begin(), audio.end());
        return coupled_velocity(info.index, video, audio);
      };
      callbacks.noise = [](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
        if (Status s = noise_of(info.index, video); !s.ok()) return s;
        return noise_of(info.index + 500, audio);
      };
      Result<JointSamplerResult> run = run_joint_sampler(pass, inputs, callbacks, true);
      ZT_REQUIRE_OK(run);
      ZT_REQUIRE_EQ(seen_video.size(), kStage1Sigmas.size() - 1);

      const auto mask_of_lane = [&](std::size_t k) { return masked ? std::span<const float>(lanes.mask[k]) : std::span<const float>(); };
      const auto clean_of_lane = [&](std::size_t k) { return masked ? std::span<const float>(lanes.clean[k]) : std::span<const float>(); };
      // one stream's step with the free functions: its estimate from its own velocity, then the rule with its draw
      const auto advance = [&](std::size_t k, std::span<const float> latent, std::span<const float> velocity, std::uint32_t i, std::span<const float> draw) {
        std::vector<float> denoised(layout[k].size()), next(layout[k].size());
        ZT_REQUIRE_OK(denoised_from_velocity(layout[k], latent, velocity, kStage1Sigmas[i], mask_of_lane(k), clean_of_lane(k), denoised));
        if (rule == StepRule::Euler) {
          ZT_REQUIRE_OK(euler_step(layout[k], latent, denoised, kStage1Sigmas[i], kStage1Sigmas[i + 1], next));
        } else {
          ZT_REQUIRE_OK(ancestral_step(layout[k], latent, denoised, draw, kStage1Sigmas[i], kStage1Sigmas[i + 1], AncestralParams{}, mask_of_lane(k), clean_of_lane(k), next));
        }
        return next;
      };

      // the same pass written out by hand: every step takes both velocities from the states entering it and only then advances either
      // stream; and, alongside, the other order, in which the video stream is advanced first and the audio velocity is formed from
      // the state it left
      std::array<std::vector<float>, 2> state = {lanes.start[0], lanes.start[1]};
      std::array<std::vector<float>, 2> moved = state;
      for (std::uint32_t i = 0; i + 1 < kStage1Sigmas.size(); ++i) {
        ZT_CHECK(same_bits(seen_video[i], state[0]));
        ZT_CHECK(same_bits(seen_audio[i], state[1]));
        std::array<std::vector<float>, 2> draw = {std::vector<float>(layout[0].size()), std::vector<float>(layout[1].size())};
        ZT_REQUIRE_OK(noise_of(i, draw[0]));
        ZT_REQUIRE_OK(noise_of(i + 500, draw[1]));

        const JointVelocities velocities = coupled_velocity(i, state[0], state[1]);
        std::array<std::vector<float>, 2> next = {advance(0, state[0], velocities.video, i, draw[0]), advance(1, state[1], velocities.audio, i, draw[1])};
        state = std::move(next);
        ZT_CHECK(same_bits(run.value().trace[i].video.next, state[0]));
        ZT_CHECK(same_bits(run.value().trace[i].audio.next, state[1]));

        const JointVelocities video_first = coupled_velocity(i, moved[0], moved[1]);
        std::vector<float> video_next = advance(0, moved[0], video_first.video, i, draw[0]);
        const JointVelocities audio_after = coupled_velocity(i, video_next, moved[1]);
        std::vector<float> audio_next = advance(1, moved[1], audio_after.audio, i, draw[1]);
        moved = {std::move(video_next), std::move(audio_next)};
      }
      ZT_CHECK(same_bits(run.value().video_latent, state[0]));
      ZT_CHECK(same_bits(run.value().audio_latent, state[1]));
      // the coupling is real: the other order gives other numbers, so the comparison above can tell the two apart
      ZT_CHECK(!same_bits(moved[1], state[1]));
    }
  }
}

ZT_TEST(ltx25_joint_sampler, the_noise_is_asked_once_per_step_but_the_last_as_the_video_tensor_then_the_audio_tensor) {
  const Lanes lanes = make_lanes(8);
  SamplerPass pass;
  pass.sigmas = kStage1Sigmas;
  pass.rule = StepRule::EulerAncestral;
  const JointSamplerInputs inputs = lanes.inputs(false);

  std::vector<std::string> log;
  JointSamplerCallbacks callbacks;
  callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
    log.push_back(strf("velocity %u", info.index));
    return JointVelocities{velocity_of(info.index, video), velocity_of(info.index + 100, audio)};
  };
  callbacks.noise = [&](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
    log.push_back(strf("noise %u (%zu, %zu)", info.index, video.size(), audio.size()));
    if (Status s = noise_of(info.index, video); !s.ok()) return s;
    return noise_of(info.index + 500, audio);
  };
  Result<JointSamplerResult> run = run_joint_sampler(pass, inputs, callbacks);
  ZT_REQUIRE_OK(run);
  std::vector<std::string> want;
  for (std::uint32_t i = 0; i + 1 < kStage1Sigmas.size(); ++i) {
    want.push_back(strf("velocity %u", i));
    if (i + 2 < kStage1Sigmas.size()) want.push_back(strf("noise %u (%zu, %zu)", i, lanes.layout[0].size(), lanes.layout[1].size()));
  }
  ZT_CHECK(log == want);

  // each stream takes its own draw: swapping the two tensors gives other states
  JointSamplerCallbacks swapped = callbacks;
  swapped.noise = [](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
    // each stream is given the draw the other stream gets in the run above, as many values as the stream holds
    std::vector<float> a(video.size()), b(audio.size());
    if (Status s = noise_of(info.index + 500, a); !s.ok()) return s;
    if (Status s = noise_of(info.index, b); !s.ok()) return s;
    std::memcpy(video.data(), a.data(), video.size() * sizeof(float));
    std::memcpy(audio.data(), b.data(), audio.size() * sizeof(float));
    return {};
  };
  Result<JointSamplerResult> other = run_joint_sampler(pass, inputs, swapped);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(!same_bits(other.value().video_latent, run.value().video_latent));
  ZT_CHECK(!same_bits(other.value().audio_latent, run.value().audio_latent));

  // eta 0 makes the ancestral rule deterministic: no draws are asked for, and no noise function is needed
  SamplerPass deterministic = pass;
  deterministic.ancestral.eta = 0.0F;
  JointSamplerCallbacks no_noise;
  no_noise.velocity = callbacks.velocity;
  log.clear();
  ZT_REQUIRE_OK(run_joint_sampler(deterministic, inputs, no_noise));
  ZT_CHECK_EQ(log.size(), kStage1Sigmas.size() - 1);
  for (const std::string& entry : log) ZT_CHECK(entry.rfind("velocity", 0) == 0);
}

ZT_TEST(ltx25_joint_sampler, the_loop_reports_progress_stops_when_asked_and_refuses_what_it_cannot_run) {
  const Lanes lanes = make_lanes(3);
  SamplerPass pass;
  pass.sigmas = kStage2Sigmas;
  pass.rule = StepRule::EulerAncestral;
  const JointSamplerInputs inputs = lanes.inputs(false);
  const auto velocity = [](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
    return JointVelocities{velocity_of(info.index, video), velocity_of(info.index + 100, audio)};
  };
  const auto noise = [](const StepInfo& info, std::span<float> video, std::span<float> audio) -> Status {
    if (Status s = noise_of(info.index, video); !s.ok()) return s;
    return noise_of(info.index + 500, audio);
  };

  {  // progress: once per step, in order, with the step's own sigmas
    std::vector<std::uint32_t> seen;
    JointSamplerCallbacks callbacks;
    callbacks.velocity = velocity;
    callbacks.noise = noise;
    callbacks.progress = [&](const StepInfo& info, double seconds, double velocity_seconds) {
      seen.push_back(info.index);
      ZT_CHECK_EQ(info.steps, 3U);
      ZT_CHECK_EQ(info.sigma, kStage2Sigmas[info.index]);
      ZT_CHECK_EQ(info.sigma_next, kStage2Sigmas[info.index + 1]);
      ZT_CHECK(seconds >= velocity_seconds);
      ZT_CHECK(velocity_seconds >= 0.0);
    };
    ZT_REQUIRE_OK(run_joint_sampler(pass, inputs, callbacks));
    const std::vector<std::uint32_t> want = {0, 1, 2};
    ZT_CHECK(seen == want);
  }
  {  // cancellation: asked before every step; the pass stops before spending a velocity call on the step that was refused
    std::uint32_t velocity_calls = 0;
    JointSamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      ++velocity_calls;
      return velocity(info, video, audio);
    };
    callbacks.noise = noise;
    callbacks.cancel = [](const StepInfo& info) { return info.index == 2; };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Cancelled, "before step 3 of 3");
    ZT_CHECK_EQ(velocity_calls, 2U);
  }
  {  // a failing transformer or noise source ends the pass with its own error
    JointSamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      if (info.index == 1) return make_error(Errc::Device, "the device is gone");
      return velocity(info, video, audio);
    };
    callbacks.noise = noise;
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Device, "the device is gone");
    callbacks.velocity = velocity;
    callbacks.noise = [](const StepInfo&, std::span<float>, std::span<float>) -> Status { return make_error(Errc::Io, "no more draws"); };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Io, "no more draws");
  }
  {  // a velocity of the wrong size or with a non-finite value is a defect upstream, reported as one, naming the stream
    JointSamplerCallbacks callbacks;
    callbacks.noise = noise;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      JointVelocities v = velocity(info, video, audio).value();
      v.audio.pop_back();
      return v;
    };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Internal, "audio velocity holds");
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      JointVelocities v = velocity(info, video, audio).value();
      v.video.pop_back();
      return v;
    };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Internal, "video velocity holds");
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      JointVelocities v = velocity(info, video, audio).value();
      if (info.index == 1) v.audio[3] = std::nanf("");
      return v;
    };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Internal, "step 2's audio velocity holds a non-finite");
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      JointVelocities v = velocity(info, video, audio).value();
      if (info.index == 0) v.video[0] = std::numeric_limits<float>::infinity();
      return v;
    };
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, callbacks), Errc::Internal, "step 1's video velocity holds a non-finite");
  }
  {  // what is refused before any transformer call is spent
    std::uint32_t velocity_calls = 0;
    JointSamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> video, std::span<const float> audio) -> Result<JointVelocities> {
      ++velocity_calls;
      return velocity(info, video, audio);
    };
    callbacks.noise = noise;
    const std::array<float, 3> ascending = {0.5F, 0.7F, 0.0F};
    const std::array<float, 3> starts_at_zero = {0.0F, 0.0F, 0.0F};
    const std::array<float, 1> single = {0.5F};
    const std::array<float, 3> too_high = {2.0F, 1.5F, 0.0F};  // the ancestral rule is undefined here
    SamplerPass bad = pass;
    bad.sigmas = ascending;
    ZT_CHECK_ERR_MSG(run_joint_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "must descend");
    bad.sigmas = starts_at_zero;
    ZT_CHECK_ERR_MSG(run_joint_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "must descend");
    bad.sigmas = single;
    ZT_CHECK_ERR_MSG(run_joint_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "at least two sigmas");
    bad.sigmas = too_high;
    ZT_CHECK_ERR_MSG(run_joint_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "sigma_down");

    // a stream's inputs that do not fit its layout, named by the stream
    {
      JointSamplerInputs wrong = inputs;
      wrong.video.latent = std::span<const float>(lanes.start[0]).first(lanes.start[0].size() - 1);
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "video stream's starting latent");
      wrong = inputs;
      wrong.audio.latent = std::span<const float>(lanes.start[1]).first(lanes.start[1].size() - 1);
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "audio stream's starting latent");
      std::vector<float> poisoned = lanes.start[1];
      poisoned[7] = std::nanf("");
      wrong = inputs;
      wrong.audio.latent = poisoned;
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "audio stream's starting latent holds a non-finite");
      wrong = inputs;
      wrong.video.layout = Layout{kVideoTokens, 0};
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "above zero");
      // a mask needs its clean latent, of the right size, with a mask of the right size and finite
      wrong = inputs;
      wrong.audio.mask = lanes.mask[1];
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "audio stream's mask needs the clean latent");
      wrong.audio.clean = std::span<const float>(lanes.clean[1]).first(lanes.clean[1].size() - 1);
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "audio stream's clean latent holds");
      wrong = inputs;
      wrong.video.mask = std::span<const float>(lanes.mask[0]).first(lanes.mask[0].size() - 1);
      wrong.video.clean = lanes.clean[0];
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "video stream's mask holds");
      std::vector<float> bad_mask = lanes.mask[0];
      bad_mask[1] = std::nanf("");
      wrong = inputs;
      wrong.video.mask = bad_mask;
      wrong.video.clean = lanes.clean[0];
      ZT_CHECK_ERR_MSG(run_joint_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "video stream's mask holds a non-finite");
    }
    JointSamplerCallbacks no_velocity;
    no_velocity.noise = noise;
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, no_velocity), Errc::InvalidArgument, "no velocity function");
    JointSamplerCallbacks no_noise;
    no_noise.velocity = callbacks.velocity;  // the counting one
    ZT_CHECK_ERR_MSG(run_joint_sampler(pass, inputs, no_noise), Errc::InvalidArgument, "needs a noise function");
    ZT_CHECK_EQ(velocity_calls, 0U);  // not one of the refusals above spent a transformer call

    // with eta 0 the ancestral rule is deterministic and needs no draws
    SamplerPass deterministic = pass;
    deterministic.ancestral.eta = 0.0F;
    ZT_REQUIRE_OK(run_joint_sampler(deterministic, inputs, no_noise));
    ZT_CHECK_EQ(velocity_calls, 3U);
    // and the plain rule has no limit on sigma_down, so the schedule the ancestral rule refused runs
    velocity_calls = 0;
    bad.rule = StepRule::Euler;
    ZT_REQUIRE_OK(run_joint_sampler(bad, inputs, no_noise));
    ZT_CHECK_EQ(velocity_calls, 2U);
  }
}
