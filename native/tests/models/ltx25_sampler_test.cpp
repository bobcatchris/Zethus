// The distilled sampler of LTX 2.5 with no checkpoint: its schedules, its arithmetic and its loop, against the engine's own
// loop and against definitions written in this file.
//
//   the committed golden   native/tests/data/ltx25_sampler_math.safetensors holds what the engine's euler_denoising_loop (its step
//                          rules, noiser, to_denoised and post_process_latent) produced for five passes on seeded tensors: stage
//                          one with the ancestral rule, with the plain rule and with conditioned tokens, and both stage-two
//                          schedules. The velocities and the noise draws are inputs; the starting state, the denoised estimate and
//                          the state after every step are what the native sampler has to reproduce. The arithmetic is the same
//                          float32 operations in the same order, so the expectation is bit equality; the bound below is the slack
//                          for a build whose compiler fuses or reorders (relative L2 1e-6).
//   definitions           the coefficients, the identities that hold for a straight flow with a perfect denoiser, and the
//                          ancestral step's defining property (it carries the flow's marginal from one noise level to the next),
//                          in float64, independent of the engine.
//   the loop               its order of work, its cancellation and its refusals, with synthetic velocities.
//
// The same sampler around the real transformer, judged against the engine's chain, is ltx25_sampler_golden_test.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/ltx25_sampler.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr std::uint32_t kTokens = 8;
constexpr std::uint32_t kChannels = 128;
// The slack of the golden comparison. The expectation is exact equality; see the header.
constexpr double kGoldenRelL2 = 1e-6;

std::filesystem::path data_dir() { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data"; }

json::Value load_summary() {
  std::ifstream in(data_dir() / "ltx25_sampler_golden.json", std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

class MathGolden {
 public:
  MathGolden() {
    const std::filesystem::path path = data_dir() / "ltx25_sampler_math.safetensors";
    ZT_REQUIRE(std::filesystem::is_regular_file(path));
    // a committed fixture, not a weights file: it stays small (the tool writes about half a megabyte)
    ZT_CHECK(std::filesystem::file_size(path) < (std::uintmax_t{1} << 20));
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", "zethus.native.ltx_sampler_golden/1");
    expect_metadata("tokens", std::to_string(kTokens));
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

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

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
  std::span<const float> schedule;
  bool from_clean;  // stage two: a latent noised by the first sigma; stage one: noise scale 1.0 over a zero latent
};

const std::array<PassCase, 5> kPasses = {{
    {"stage1", StepRule::EulerAncestral, kStage1Sigmas, false},
    {"stage1_euler", StepRule::Euler, kStage1Sigmas, false},
    {"stage1_conditioned", StepRule::EulerAncestral, kStage1Sigmas, false},
    {"stage2", StepRule::Euler, kStage2Sigmas, true},
    {"stage2_compact", StepRule::Euler, kStage2SigmasCompact, true},
}};

}  // namespace

// ============================================================================================ the schedules

ZT_TEST(ltx25_sampler, the_schedules_are_the_engines_to_the_bit) {
  const MathGolden gold;
  for (const PassCase& p : kPasses) {
    const std::vector<float> want = gold.get(strf("%s.sigmas", p.name));
    ZT_REQUIRE_EQ(want.size(), p.schedule.size());
    ZT_CHECK(same_bits(want, p.schedule));
  }
  // the committed summary records the engine's constants as written in its source; each rounds to the float32 constant here
  const json::Value summary = load_summary();
  const json::Value* reference = summary.find("reference");
  ZT_REQUIRE(reference != nullptr);
  const json::Value* schedules = reference->find("schedules");
  ZT_REQUIRE(schedules != nullptr);
  const std::array<std::pair<const char*, std::span<const float>>, 3> shipped = {{
      {"DISTILLED_SIGMA_VALUES", kStage1Sigmas},
      {"DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES", kStage2Sigmas},
      {"STAGE_2_DISTILLED_SIGMA_VALUES", kStage2SigmasCompact},
  }};
  for (const auto& [key, constants] : shipped) {
    const json::Value* listed = schedules->find(key);
    ZT_REQUIRE(listed != nullptr && listed->is_array());
    ZT_REQUIRE_EQ(listed->as_array().size(), constants.size());
    for (std::size_t i = 0; i < constants.size(); ++i) {
      ZT_REQUIRE(listed->as_array()[i].is_number());
      ZT_CHECK_EQ(static_cast<float>(listed->as_array()[i].as_number().f64), constants[i]);
    }
  }
  // structure: every schedule descends strictly and ends at zero; the two stage-two schedules differ (0.85 and 0.4219 are the
  // engine's own choices, not roundings of the compact one)
  for (const std::span<const float> s : {std::span<const float>(kStage1Sigmas), std::span<const float>(kStage2Sigmas), std::span<const float>(kStage2SigmasCompact)}) {
    ZT_CHECK_EQ(s.back(), 0.0F);
    for (std::size_t i = 1; i < s.size(); ++i) ZT_CHECK(s[i] < s[i - 1]);
  }
  ZT_CHECK(kStage2Sigmas[0] != kStage2SigmasCompact[0]);
  ZT_CHECK(kStage2Sigmas[2] != kStage2SigmasCompact[2]);
  ZT_CHECK_EQ(kStage1Sigmas.size() - 1, std::size_t{8});
}

// ============================================================================ the engine's loop, pass by pass

ZT_TEST(ltx25_sampler, every_pass_reproduces_the_engines_loop) {
  const MathGolden gold;
  const json::Value summary = load_summary();
  const json::Value* math = summary.find("math");
  ZT_REQUIRE(math != nullptr);
  const json::Value* passes = math->find("passes");
  ZT_REQUIRE(passes != nullptr);
  const Layout layout{kTokens, kChannels};
  const std::size_t count = layout.size();
  std::printf("  pass                  steps  start state     worst step: denoised rel_l2 / next rel_l2   elements not identical (denoised, next)\n");
  for (const PassCase& p : kPasses) {
    const std::string name = p.name;
    // the summary says the same about the pass as this test assumes
    const json::Value* described = passes->find(name);
    ZT_REQUIRE(described != nullptr);
    const json::Value* rule = described->find("rule");
    ZT_REQUIRE(rule != nullptr && rule->is_string());
    ZT_CHECK_EQ(rule->as_string(), std::string(p.rule == StepRule::EulerAncestral ? "ancestral" : "euler"));
    const json::Value* listed_steps = described->find("steps");
    ZT_REQUIRE(listed_steps != nullptr && listed_steps->is_number());
    ZT_CHECK_EQ(listed_steps->as_number().f64, static_cast<double>(p.schedule.size() - 1));

    const std::vector<float> sigmas = gold.get(name + ".sigmas");
    const std::uint32_t steps = static_cast<std::uint32_t>(sigmas.size() - 1);
    const std::vector<float> clean = gold.get(name + ".clean");
    const std::vector<float> noise_init = gold.get(name + ".noise_init");
    const std::vector<float> latent_init = gold.get(name + ".latent_init");
    const std::vector<float> mask = gold.has(name + ".mask") ? gold.get(name + ".mask") : std::vector<float>();
    ZT_REQUIRE_EQ(clean.size(), count);

    // the state the pass starts from, formed by the sampler from the engine's noise draw: stage one's noise scale is the
    // default 1.0, stage two's is the schedule's first sigma
    std::vector<float> start(count);
    ZT_REQUIRE_OK(add_noise(layout, noise_init, clean, mask, p.from_clean ? sigmas[0] : 1.0F, start));
    const Gap start_gap = gap(start, latent_init);
    ZT_CHECK(start_gap.rel_l2 <= kGoldenRelL2);

    SamplerPass pass;
    pass.sigmas = sigmas;
    pass.rule = p.rule;
    SamplerInputs inputs;
    inputs.layout = layout;
    inputs.latent = latent_init;  // the engine's own starting state, so that a starting-state difference cannot hide a step's
    inputs.mask = mask;
    inputs.clean = clean;
    std::vector<std::uint32_t> noise_requests;
    SamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float>) -> Result<std::vector<float>> {
      if (info.sigma != sigmas[info.index] || info.sigma_next != sigmas[info.index + 1] || info.steps != steps) {
        return make_error(Errc::Internal, "the step's information is not the schedule's");
      }
      return gold.get(strf("%s.s%u.velocity", p.name, info.index));
    };
    callbacks.noise = [&](const StepInfo& info, std::span<float> out) -> Status {
      noise_requests.push_back(info.index);
      const std::vector<float> draw = gold.get(strf("%s.s%u.noise", p.name, info.index));
      std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
      return {};
    };

    // free-running: each step starts from the native state of the step before, which equals the engine's if the arithmetic is
    // the engine's, so a difference that starts at one step shows at every later one
    Result<SamplerResult> run = run_sampler(pass, inputs, callbacks, true);
    ZT_REQUIRE_OK(run);
    ZT_REQUIRE_EQ(run.value().trace.size(), static_cast<std::size_t>(steps));
    double worst_denoised = 0.0, worst_next = 0.0;
    std::size_t odd_denoised = 0, odd_next = 0;
    for (std::uint32_t i = 0; i < steps; ++i) {
      const StepTrace& trace = run.value().trace[i];
      const std::vector<float> want_velocity = gold.get(strf("%s.s%u.velocity", p.name, i));
      ZT_CHECK(same_bits(trace.velocity, want_velocity));  // handed through untouched
      const Gap d = gap(trace.denoised, gold.get(strf("%s.s%u.denoised", p.name, i)));
      const Gap n = gap(trace.next, gold.get(strf("%s.s%u.next", p.name, i)));
      worst_denoised = std::max(worst_denoised, d.rel_l2);
      worst_next = std::max(worst_next, n.rel_l2);
      odd_denoised += d.differing;
      odd_next += n.differing;
      ZT_CHECK(d.rel_l2 <= kGoldenRelL2);
      ZT_CHECK(n.rel_l2 <= kGoldenRelL2);
    }
    const Gap final_gap = gap(run.value().latent, gold.get(strf("%s.s%u.next", p.name, steps - 1)));
    ZT_CHECK(final_gap.rel_l2 <= kGoldenRelL2);
    ZT_CHECK(same_bits(run.value().latent, run.value().trace.back().next));
    // the ancestral rule asks for a draw at every step but the last, and no other rule asks for any
    if (p.rule == StepRule::EulerAncestral) {
      ZT_REQUIRE_EQ(noise_requests.size(), static_cast<std::size_t>(steps - 1));
      for (std::uint32_t i = 0; i + 1 < steps; ++i) ZT_CHECK_EQ(noise_requests[i], i);
    } else {
      ZT_CHECK(noise_requests.empty());
    }
    std::printf("  %-21s %5u  %-14s  %.2e / %.2e                                  %zu, %zu of %zu\n", p.name, steps,
                start_gap.differing == 0 ? "bit-identical" : "within slack", worst_denoised, worst_next, odd_denoised, odd_next,
                static_cast<std::size_t>(steps) * count);
  }
}

// The summary of the engine's chain run is committed, so what the golden tests assume of it is checked here, on every machine:
// the shape of the pass it describes and the engine's own bfloat16-vs-float32 figures that the bounds are built from. The
// comparison itself needs the checkpoint and the golden file (ltx25_sampler_golden_test).
ZT_TEST(ltx25_sampler, the_committed_chain_summary_describes_the_pass_the_golden_tests_run) {
  const json::Value summary = load_summary();
  const json::Value* chain = summary.find("chain");
  ZT_REQUIRE(chain != nullptr);
  const json::Value* file = chain->find("golden_file");
  ZT_REQUIRE(file != nullptr);
  const json::Value* name = file->find("name");
  ZT_REQUIRE(name != nullptr && name->is_string());
  ZT_CHECK_EQ(name->as_string(), std::string("ltx25_sampler_t64_s32.safetensors"));  // what the golden tests look for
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
  ZT_CHECK_EQ(number("tokens"), 64.0);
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
  const json::Value* composition = chain->find("engine_manual_composition_matches_loop");
  ZT_REQUIRE(composition != nullptr && composition->is_bool());
  ZT_CHECK(composition->as_bool());  // the golden tool's own recomposition of the engine's loop agreed with the loop

  // the engine's own bfloat16-vs-float32 figures: one finite positive number per step for each of the three quantities
  const json::Value* noise = chain->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr && noise->is_object());
  for (const char* quantity : {"latent_after_step", "velocity", "denoised"}) {
    const json::Value* list = noise->find(quantity);
    ZT_REQUIRE(list != nullptr && list->is_array());
    ZT_REQUIRE_EQ(list->as_array().size(), kStage1Sigmas.size() - 1);
    for (const json::Value& entry : list->as_array()) {
      const json::Value* rel = entry.find("rel_l2");
      ZT_REQUIRE(rel != nullptr && rel->is_number());
      ZT_CHECK(std::isfinite(rel->as_number().f64) && rel->as_number().f64 > 0.0);
    }
  }
}

// The summary of the passes with held tokens and of the second pass is committed too: the shape of every case the golden tests run
// (ltx25_pass_golden.hpp has the same table), the schedule it was run with, and the engine's own bfloat16-vs-float32 figures that
// its bounds are built from. The comparison itself needs the checkpoint and the golden files (ltx25_pass_golden_test).
ZT_TEST(ltx25_sampler, the_committed_pass_summary_describes_the_cases_the_pass_golden_tests_run) {
  std::ifstream in(data_dir() / "ltx25_pass_golden.json", std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value& summary = parsed.value();
  const json::Value* schema = summary.find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string("zethus.native.ltx_pass_golden/1"));
  const json::Value* cases = summary.find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_object());

  struct Expected {
    const char* name;
    std::uint32_t frames, height, width, steps, runs;
    bool ancestral;
    bool stage_two;
    int forward_step;  // -1: none
  };
  const Expected expected[] = {{"cond1", 3, 4, 4, 8, 3, true, false, 5}, {"stage2", 2, 8, 16, 3, 1, false, true, -1}, {"stage2_cond", 2, 8, 16, 3, 2, false, true, -1}};
  for (const Expected& e : expected) {
    const json::Value* entry = cases->find(e.name);
    if (entry == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the pass summary has no case '") + e.name + "'");
    const json::Value* file = entry->find("golden_file");
    ZT_REQUIRE(file != nullptr);
    const json::Value* name = file->find("name");
    ZT_REQUIRE(name != nullptr && name->is_string());
    ZT_CHECK_EQ(name->as_string(), std::string("ltx25_pass_") + e.name + ".safetensors");  // what the golden tests look for
    const json::Value* digest = file->find("sha256");
    ZT_REQUIRE(digest != nullptr && digest->is_string());
    ZT_CHECK_EQ(digest->as_string().size(), std::size_t{64});

    const json::Value* parameters = entry->find("parameters");
    ZT_REQUIRE(parameters != nullptr);
    const auto number = [&](const char* key) {
      const json::Value* v = parameters->find(key);
      if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("case ") + e.name + " has no number '" + key + "'");
      return v->as_number().f64;
    };
    ZT_CHECK_EQ(number("tokens"), static_cast<double>(e.frames * e.height * e.width));
    ZT_CHECK_EQ(number("context_tokens"), 32.0);
    ZT_CHECK_EQ(number("steps"), static_cast<double>(e.steps));
    ZT_CHECK_EQ(number("layers"), 48.0);
    const json::Value* grid = parameters->find("grid_frames_height_width");
    ZT_REQUIRE(grid != nullptr && grid->is_array() && grid->as_array().size() == 3);
    ZT_CHECK_EQ(grid->as_array()[0].as_number().f64, static_cast<double>(e.frames));
    ZT_CHECK_EQ(grid->as_array()[1].as_number().f64, static_cast<double>(e.height));
    ZT_CHECK_EQ(grid->as_array()[2].as_number().f64, static_cast<double>(e.width));
    const json::Value* rule = parameters->find("rule");
    ZT_REQUIRE(rule != nullptr && rule->is_string());
    ZT_CHECK_EQ(rule->as_string().find("ancestral") != std::string::npos, e.ancestral);
    const json::Value* runs = parameters->find("runs_first_token_tokens_mask");
    ZT_REQUIRE(runs != nullptr && runs->is_array());
    ZT_CHECK_EQ(runs->as_array().size(), static_cast<std::size_t>(e.runs));

    // the schedule the case ran with is the one this library ships, value for value
    const json::Value* sigmas = parameters->find("sigmas");
    ZT_REQUIRE(sigmas != nullptr && sigmas->is_array());
    const std::vector<float> library = e.stage_two ? std::vector<float>(kStage2Sigmas.begin(), kStage2Sigmas.end())
                                                   : std::vector<float>(kStage1Sigmas.begin(), kStage1Sigmas.end());
    ZT_REQUIRE_EQ(sigmas->as_array().size(), library.size());
    for (std::size_t i = 0; i < library.size(); ++i) ZT_CHECK_EQ(static_cast<float>(sigmas->as_array()[i].as_number().f64), library[i]);

    const json::Value* composition = entry->find("engine_manual_composition_matches_loop");
    ZT_REQUIRE(composition != nullptr && composition->is_bool());
    ZT_CHECK(composition->as_bool());  // the golden tool's own recomposition of the engine's loop agreed with the loop

    const json::Value* token_scale = entry->find("token_scale");
    ZT_REQUIRE(token_scale != nullptr);
    const json::Value* distinct = token_scale->find("distinct_values");
    ZT_REQUIRE(distinct != nullptr && distinct->is_array());
    ZT_CHECK_EQ(distinct->as_array().size(), static_cast<std::size_t>(e.runs));  // every case's runs have their own value

    const json::Value* forward = entry->find("forward");
    ZT_REQUIRE(forward != nullptr);
    if (e.forward_step < 0) {
      ZT_CHECK(forward->is_null());
    } else {
      const json::Value* step = forward->find("step");
      ZT_REQUIRE(step != nullptr && step->is_number());
      ZT_CHECK_EQ(step->as_number().f64, static_cast<double>(e.forward_step));
      const json::Value* stages = forward->find("stages");
      ZT_REQUIRE(stages != nullptr && stages->is_array());
      ZT_CHECK_EQ(stages->as_array().size(), std::size_t{1 + 48 + 3});  // x0, the 48 blocks, the head's shift, scale and norm
    }

    // the engine's own bfloat16-vs-float32 figures: one finite positive number per step for each of the three quantities
    const json::Value* noise = entry->find("engine_bf16_vs_f32");
    ZT_REQUIRE(noise != nullptr && noise->is_object());
    for (const char* quantity : {"latent_after_step", "velocity", "denoised"}) {
      const json::Value* list = noise->find(quantity);
      ZT_REQUIRE(list != nullptr && list->is_array());
      ZT_REQUIRE_EQ(list->as_array().size(), static_cast<std::size_t>(e.steps));
      for (const json::Value& item : list->as_array()) {
        const json::Value* rel = item.find("rel_l2");
        ZT_REQUIRE(rel != nullptr && rel->is_number());
        ZT_CHECK(std::isfinite(rel->as_number().f64) && rel->as_number().f64 > 0.0);
      }
    }
  }
}

// The one place where a token's share of sigma is not simply its denoise mask: an image strength below one at a first sigma other
// than 1.0 (the engine caches the plan's per-frame timesteps divided by the pass's first sigma, which is the mask only when the
// two roundings agree). The golden cases never reach it, so the committed summary carries the engine's own base timestep, as
// float32 bit patterns, for eight frames of distinct masks at each first sigma of the routes (native/tools/ltx_pass_golden.py
// --scale-probes: the engine's plan and preprocessor, no blocks). Needs no checkpoint.
ZT_TEST(ltx25_sampler, the_token_scales_of_fractional_masks_at_each_first_sigma_are_the_engines_base_timestep_bit_for_bit) {
  std::ifstream in(data_dir() / "ltx25_pass_golden.json", std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* section = parsed.value().find("scale_probes");
  if (section == nullptr) zt::fatal(__FILE__, __LINE__, "the pass summary has no scale_probes (run native/tools/ltx_pass_golden.py --scale-probes)");
  const json::Value* probes = section->find("probes");
  ZT_REQUIRE(probes != nullptr && probes->is_array());
  ZT_REQUIRE_EQ(probes->as_array().size(), std::size_t{3});

  const auto bits_of = [](const json::Value& list, const char* key) {
    const json::Value* array = list.find(key);
    if (array == nullptr || !array->is_array()) zt::fatal(__FILE__, __LINE__, std::string("a probe has no list '") + key + "'");
    std::vector<std::uint32_t> out;
    for (const json::Value& v : array->as_array()) out.push_back(static_cast<std::uint32_t>(v.as_number().f64));
    return out;
  };
  std::size_t frames_that_discriminate = 0;
  for (const json::Value& probe : probes->as_array()) {
    const json::Value* grid = probe.find("grid_frames_height_width");
    ZT_REQUIRE(grid != nullptr && grid->is_array() && grid->as_array().size() == 3);
    const std::size_t frames = static_cast<std::size_t>(grid->as_array()[0].as_number().f64);
    const std::size_t per_frame = static_cast<std::size_t>(grid->as_array()[1].as_number().f64 * grid->as_array()[2].as_number().f64);
    const std::vector<std::uint32_t> mask_bits = bits_of(probe, "frame_mask_bits"), base_bits = bits_of(probe, "base_timestep_bits");
    ZT_REQUIRE_EQ(mask_bits.size(), frames);
    ZT_REQUIRE_EQ(base_bits.size(), frames);
    const json::Value* sigma = probe.find("first_sigma_bits");
    ZT_REQUIRE(sigma != nullptr && sigma->is_number());
    const float first_sigma = std::bit_cast<float>(static_cast<std::uint32_t>(sigma->as_number().f64));
    ZT_CHECK(first_sigma > 0.0F && first_sigma <= 1.0F);

    std::vector<float> mask;
    for (std::size_t f = 0; f < frames; ++f) mask.insert(mask.end(), per_frame, std::bit_cast<float>(mask_bits[f]));
    const Result<std::vector<float>> scale = token_scale_from_mask(mask, first_sigma);
    ZT_REQUIRE_OK(scale);
    ZT_REQUIRE_EQ(scale.value().size(), frames * per_frame);
    std::size_t differing_frames = 0, not_the_engines = 0;
    for (std::size_t f = 0; f < frames; ++f) {
      for (std::size_t t = 0; t < per_frame; ++t) {
        if (std::bit_cast<std::uint32_t>(scale.value()[f * per_frame + t]) != base_bits[f]) ++not_the_engines;
      }
      if (base_bits[f] != mask_bits[f]) ++differing_frames;
    }
    std::printf("  first sigma %.9g: %zu of %zu frames' base timestep is not the mask; %zu tokens' scales differ from the engine's\n",
                static_cast<double>(first_sigma), differing_frames, frames, not_the_engines);
    ZT_CHECK_EQ(not_the_engines, std::size_t{0});
    frames_that_discriminate += differing_frames;
  }
  // the fixture can tell the engine's formula from "the scale is the mask": at least one frame where they are not the same bits
  ZT_CHECK(frames_that_discriminate > 0);
}

// ============================================================================================== definitions

namespace {

struct Reference {
  double down_ratio, keep, rescale, renoise, alpha_down;
};

// The ancestral step's scalars from their definition, in float64.
Reference reference_coefficients(double sigma, double sigma_next, double eta) {
  const double sigma_down = sigma_next * (1.0 + (sigma_next / sigma - 1.0) * eta);
  Reference r{};
  r.down_ratio = sigma_down / sigma;
  r.keep = 1.0 - r.down_ratio;
  const double alpha_next = 1.0 - sigma_next, alpha_down = 1.0 - sigma_down;
  r.alpha_down = alpha_down;
  r.rescale = eta > 0.0 ? alpha_next / alpha_down : 1.0;
  r.renoise = eta > 0.0 ? std::sqrt(std::max(sigma_next * sigma_next - sigma_down * sigma_down * alpha_next * alpha_next / (alpha_down * alpha_down), 0.0)) : 0.0;
  return r;
}

}  // namespace

ZT_TEST(ltx25_sampler, the_ancestral_coefficients_follow_their_definition_and_the_last_step_is_the_estimate) {
  for (const float eta : {1.0F, 0.5F, 0.0F}) {
    for (std::size_t i = 0; i + 1 < kStage1Sigmas.size(); ++i) {
      const float sigma = kStage1Sigmas[i], next = kStage1Sigmas[i + 1];
      const Result<AncestralCoefficients> got = ancestral_coefficients(sigma, next, AncestralParams{eta, 1.0F});
      ZT_REQUIRE_OK(got);
      if (next == 0.0F) {
        ZT_CHECK(got.value().final_step);
        continue;
      }
      ZT_CHECK(!got.value().final_step);
      const Reference want = reference_coefficients(sigma, next, eta);
      // The scalars are float32 (the engine's), and 1 / alpha_down amplifies float32 rounding: sigma_down carries an ulp or two of
      // absolute error, which is a relative error of that over alpha_down in everything built on it. The first steps of the
      // schedule, where sigma_down is 0.99 and alpha_down 0.0125, are the worst (about 8e-6 relative, a few 1e-6 absolute in the
      // renoise scale); the engine's formula has it too, and every_pass_reproduces_the_engines_loop shows these values to be the
      // engine's to the last bit. The tolerance follows that conditioning: loose enough for it, and far tighter than any error in
      // the formula (a wrong term moves these numbers in the second digit).
      const double unit = 4e-7 * (1.0 + 1.0 / want.alpha_down);
      ZT_CHECK_NEAR(got.value().down_ratio, want.down_ratio, 5e-7);
      ZT_CHECK_NEAR(got.value().keep, want.keep, 5e-7);
      ZT_CHECK_NEAR(got.value().rescale, want.rescale, unit * std::max(1.0, std::fabs(want.rescale)));
      ZT_CHECK_NEAR(got.value().renoise, want.renoise, unit);
      // the weights of the latent and of the estimate add to one, as a convex mix of the two does
      ZT_CHECK_NEAR(static_cast<double>(got.value().down_ratio) + static_cast<double>(got.value().keep), 1.0, 1e-6);
      if (eta == 0.0F) {
        ZT_CHECK_EQ(got.value().rescale, 1.0F);
        ZT_CHECK_EQ(got.value().renoise, 0.0F);
      }
    }
  }
  // with eta 1 and the stage-one schedule the first step is worked out by hand: sigma_down = 0.99375^2, alpha_down = 1 - sigma_down
  const Result<AncestralCoefficients> first = ancestral_coefficients(1.0F, 0.99375F, AncestralParams{});
  ZT_REQUIRE_OK(first);
  const double sigma_down = 0.99375 * 0.99375;
  ZT_CHECK_NEAR(first.value().down_ratio, sigma_down, 5e-7);
  ZT_CHECK_NEAR(first.value().rescale, (1.0 - 0.99375) / (1.0 - sigma_down), 4e-7 * (1.0 + 1.0 / (1.0 - sigma_down)));

  // the domain: refused rather than turned into infinities
  ZT_CHECK_ERR_MSG(ancestral_coefficients(0.0F, 0.5F, AncestralParams{}), Errc::InvalidArgument, "sigma must be finite and above zero");
  ZT_CHECK_ERR_MSG(ancestral_coefficients(1.0F, -0.1F, AncestralParams{}), Errc::InvalidArgument, "next sigma");
  ZT_CHECK_ERR_MSG(ancestral_coefficients(1.0F, 0.5F, AncestralParams{-1.0F, 1.0F}), Errc::InvalidArgument, "eta");
  ZT_CHECK_ERR_MSG(ancestral_coefficients(2.0F, 1.5F, AncestralParams{}), Errc::InvalidArgument, "sigma_down");  // 1.5^2 / 2 > 1
  ZT_CHECK_ERR_MSG(ancestral_coefficients(std::nanf(""), 0.5F, AncestralParams{}), Errc::InvalidArgument, "sigma");
}

ZT_TEST(ltx25_sampler, the_arithmetic_of_the_pieces_follows_definitions) {
  Normals rng(11);
  const Layout layout{kTokens, kChannels};
  const std::size_t n = layout.size();
  const std::vector<float> x = rng.fill(n), v = rng.fill(n), noise = rng.fill(n), clean = rng.fill(n);
  std::vector<float> mask(kTokens, 1.0F);
  mask[0] = 0.0F;
  mask[1] = 0.4F;

  // denoised_from_velocity: x - v * sigma without a mask; per-token timesteps and the blend with a mask
  std::vector<float> got(n);
  ZT_REQUIRE_OK(denoised_from_velocity(layout, x, v, 0.725F, {}, {}, got));
  for (std::size_t i = 0; i < n; ++i) ZT_CHECK_NEAR(got[i], static_cast<double>(x[i]) - static_cast<double>(v[i]) * 0.725, 1e-6);
  ZT_REQUIRE_OK(denoised_from_velocity(layout, x, v, 0.725F, mask, clean, got));
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    for (std::uint32_t c = 0; c < kChannels; ++c) {
      const std::size_t i = static_cast<std::size_t>(t) * kChannels + c;
      const double m = mask[t];
      const double d = static_cast<double>(x[i]) - static_cast<double>(v[i]) * (m * 0.725);
      ZT_CHECK_NEAR(got[i], d * m + static_cast<double>(clean[i]) * (1.0 - m), 2e-6);
      if (t == 0) ZT_CHECK_EQ(got[i], clean[i]);  // a token with mask 0 is the clean latent whatever the velocity was
    }
  }
  // in place
  std::vector<float> aliased = x;
  ZT_REQUIRE_OK(denoised_from_velocity(layout, aliased, v, 0.5F, {}, {}, aliased));
  std::vector<float> separate(n);
  ZT_REQUIRE_OK(denoised_from_velocity(layout, x, v, 0.5F, {}, {}, separate));
  ZT_CHECK(same_bits(aliased, separate));

  // add_noise: scale 0 gives the clean latent, scale 1 over zeros gives the noise, in between is the mix; masks scale it per token
  std::vector<float> state(n);
  ZT_REQUIRE_OK(add_noise(layout, noise, clean, {}, 0.0F, state));
  ZT_CHECK(same_bits(state, clean));
  ZT_REQUIRE_OK(add_noise(layout, noise, {}, {}, 1.0F, state));
  ZT_CHECK(same_bits(state, noise));
  ZT_REQUIRE_OK(add_noise(layout, noise, clean, {}, 0.85F, state));
  for (std::size_t i = 0; i < n; ++i) ZT_CHECK_NEAR(state[i], static_cast<double>(noise[i]) * 0.85 + static_cast<double>(clean[i]) * 0.15, 2e-6);
  ZT_REQUIRE_OK(add_noise(layout, noise, clean, mask, 1.0F, state));
  for (std::uint32_t c = 0; c < kChannels; ++c) {
    ZT_CHECK_EQ(state[c], clean[c]);  // token 0, mask 0: stays the clean latent
    const std::size_t i = kChannels + c;
    ZT_CHECK_NEAR(state[i], static_cast<double>(noise[i]) * 0.4 + static_cast<double>(clean[i]) * 0.6, 2e-6);  // token 1, mask 0.4
  }

  // a straight flow x = (1 - s) x0 + s eps with a perfect denoiser (d = x0): every rule that is exact for it lands on the flow's
  // next point (1 - s') x0 + s' eps, the Euler step and the deterministic ancestral step alike
  const std::vector<float> x0 = rng.fill(n), eps = rng.fill(n);
  for (std::size_t i = 0; i + 1 < kStage1Sigmas.size(); ++i) {
    const double s = kStage1Sigmas[i], sn = kStage1Sigmas[i + 1];
    std::vector<float> flow(n), euler(n), det(n);
    for (std::size_t k = 0; k < n; ++k) flow[k] = static_cast<float>((1.0 - s) * x0[k] + s * eps[k]);
    ZT_REQUIRE_OK(euler_step(layout, flow, x0, kStage1Sigmas[i], kStage1Sigmas[i + 1], euler));
    ZT_REQUIRE_OK(ancestral_step(layout, flow, x0, {}, kStage1Sigmas[i], kStage1Sigmas[i + 1], AncestralParams{0.0F, 1.0F}, {}, {}, det));
    for (std::size_t k = 0; k < n; ++k) {
      const double want = (1.0 - sn) * x0[k] + sn * eps[k];
      ZT_CHECK_NEAR(euler[k], want, 1e-5);
      ZT_CHECK_NEAR(det[k], want, 1e-5);
    }
  }
  // the ancestral rule's last step is the denoised estimate; the Euler rule's lands near it
  std::vector<float> last(n), estimate = x0;
  ZT_REQUIRE_OK(ancestral_step(layout, x, estimate, {}, 0.421875F, 0.0F, AncestralParams{}, {}, {}, last));
  ZT_CHECK(same_bits(last, estimate));
  ZT_REQUIRE_OK(euler_step(layout, x, estimate, 0.421875F, 0.0F, last));
  double worst = 0.0;
  for (std::size_t k = 0; k < n; ++k) worst = std::max(worst, std::fabs(static_cast<double>(last[k]) - static_cast<double>(estimate[k])));
  ZT_CHECK(worst < 1e-5);
  ZT_CHECK(!same_bits(last, estimate) || worst == 0.0);  // (it may or may not be identical; it must not be far)

  // an ancestral step with conditioned tokens: the blend after it keeps a token of mask 0 at the clean latent
  std::vector<float> blended(n);
  ZT_REQUIRE_OK(ancestral_step(layout, x, x0, noise, 0.909375F, 0.725F, AncestralParams{}, mask, clean, blended));
  for (std::uint32_t c = 0; c < kChannels; ++c) ZT_CHECK_EQ(blended[c], clean[c]);

  // refusals
  std::vector<float> small(n - 1);
  ZT_CHECK_ERR_MSG(denoised_from_velocity(layout, x, v, 0.5F, {}, {}, small), Errc::InvalidArgument, "the output holds");
  ZT_CHECK_ERR_MSG(denoised_from_velocity(layout, x, v, 0.0F, {}, {}, got), Errc::InvalidArgument, "sigma");
  ZT_CHECK_ERR_MSG(denoised_from_velocity(layout, x, v, 0.5F, mask, {}, got), Errc::InvalidArgument, "clean latent");
  std::vector<float> short_mask(kTokens - 1, 1.0F);
  ZT_CHECK_ERR_MSG(denoised_from_velocity(layout, x, v, 0.5F, short_mask, clean, got), Errc::InvalidArgument, "the mask holds");
  ZT_CHECK_ERR_MSG(euler_step(layout, x, x0, 0.0F, 0.0F, got), Errc::InvalidArgument, "sigma");
  ZT_CHECK_ERR_MSG(ancestral_step(layout, x, x0, {}, 0.909375F, 0.725F, AncestralParams{}, {}, {}, got), Errc::InvalidArgument, "noise draw");
  ZT_CHECK_ERR_MSG(add_noise(Layout{0, kChannels}, noise, clean, {}, 1.0F, state), Errc::InvalidArgument, "above zero");
  ZT_CHECK_ERR_MSG(add_noise(layout, noise, {}, mask, 1.0F, state), Errc::InvalidArgument, "clean latent");
  ZT_CHECK_ERR_MSG(add_noise(layout, noise, clean, {}, std::nanf(""), state), Errc::InvalidArgument, "finite");
}

ZT_TEST(ltx25_sampler, the_token_timestep_scale_is_the_masks_timestep_over_the_first_sigma) {
  // A mask of zero or one is its own scale whatever the first sigma is: x * s / s is exactly x for x of 0 and 1.
  const std::vector<float> flags = {0.0F, 1.0F, 1.0F, 0.0F, 0.0F};
  for (const float sigma : {1.0F, 0.85F, 0.909375F, 0.4219F, 0.0001F, 7.0F}) {
    const Result<std::vector<float>> scale = token_scale_from_mask(flags, sigma);
    ZT_REQUIRE_OK(scale);
    ZT_CHECK(same_bits(scale.value(), flags));
  }

  // A fractional mask is the timestep at the first sigma divided by that sigma, float32 both ways: at a first sigma of one that
  // is the mask exactly, at another it can be a rounding off, never more.
  std::vector<float> fractions;
  for (int k = 1; k < 100; ++k) fractions.push_back(static_cast<float>(k) / 100.0F);
  std::size_t rounded = 0, total = 0;
  for (const float sigma : {1.0F, 0.85F, 0.725F, 0.4219F}) {
    const Result<std::vector<float>> scale = token_scale_from_mask(fractions, sigma);
    ZT_REQUIRE_OK(scale);
    ZT_REQUIRE_EQ(scale.value().size(), fractions.size());
    for (std::size_t i = 0; i < fractions.size(); ++i) {
      const float timestep = fractions[i] * sigma;
      ZT_CHECK_EQ(scale.value()[i], timestep / sigma);
      ZT_CHECK(std::fabs(static_cast<double>(scale.value()[i]) - static_cast<double>(fractions[i])) <= 2.5e-7 * static_cast<double>(fractions[i]));
      if (sigma == 1.0F) ZT_CHECK_EQ(scale.value()[i], fractions[i]);
      else {
        ++total;
        if (scale.value()[i] != fractions[i]) ++rounded;
      }
    }
  }
  std::printf("  token scales that come back a rounding off their mask (first sigma other than one): %zu of %zu\n", rounded, total);

  // nothing to scale is nothing; what cannot be scaled is refused
  const Result<std::vector<float>> none = token_scale_from_mask({}, 0.5F);
  ZT_REQUIRE_OK(none);
  ZT_CHECK(none.value().empty());
  ZT_CHECK_ERR_MSG(token_scale_from_mask(flags, 0.0F), Errc::InvalidArgument, "above zero");
  ZT_CHECK_ERR_MSG(token_scale_from_mask(flags, -0.5F), Errc::InvalidArgument, "above zero");
  ZT_CHECK_ERR_MSG(token_scale_from_mask(flags, std::nanf("")), Errc::InvalidArgument, "above zero");
  const std::vector<float> not_a_number = {0.0F, std::nanf("")};
  ZT_CHECK_ERR_MSG(token_scale_from_mask(not_a_number, 1.0F), Errc::InvalidArgument, "token 1");
}

ZT_TEST(ltx25_sampler, the_ancestral_step_carries_the_flows_marginal_to_the_next_noise_level) {
  // Rectified flow: the state at noise level s is x = (1 - s) x0 + s eps with eps standard normal. With a perfect denoiser
  // (d = x0) and a fresh standard normal draw, the ancestral step has to produce a state of the same form at the next level,
  //   x' = (1 - s') x0 + s' eps',   eps' standard normal, correlated with eps as the step's own algebra says.
  // So the residual r = x' - (1 - s') x0 has standard deviation s', and it carries eps with the weight sigma_down * alpha_next
  // / alpha_down (its correlation with eps is that over s'). This is the property that defines the rule, and it is checked
  // here for every non-final step of stage one, against numbers the engine does not enter.
  const Layout layout{64, 128};
  const std::size_t n = layout.size();
  Normals rng(5);
  const std::vector<float> x0 = rng.fill(n, 1.7);
  for (std::size_t i = 0; i + 2 < kStage1Sigmas.size(); ++i) {  // the last step (to zero) is the estimate itself
    const double s = kStage1Sigmas[i], sn = kStage1Sigmas[i + 1];
    const std::vector<float> eps = rng.fill(n), fresh = rng.fill(n);
    std::vector<float> flow(n), out(n);
    for (std::size_t k = 0; k < n; ++k) flow[k] = static_cast<float>((1.0 - s) * x0[k] + s * eps[k]);
    ZT_REQUIRE_OK(ancestral_step(layout, flow, x0, fresh, kStage1Sigmas[i], kStage1Sigmas[i + 1], AncestralParams{}, {}, {}, out));
    double sum = 0.0, sum2 = 0.0, cross = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      const double r = static_cast<double>(out[k]) - (1.0 - sn) * static_cast<double>(x0[k]);
      sum += r;
      sum2 += r * r;
      cross += r * static_cast<double>(eps[k]);
    }
    const double mean = sum / static_cast<double>(n), rms = std::sqrt(sum2 / static_cast<double>(n)), correlation = cross / static_cast<double>(n) / rms;
    const double sigma_down = sn * sn / s, alpha_next = 1.0 - sn, alpha_down = 1.0 - sigma_down;
    const double carried = sigma_down * alpha_next / alpha_down;  // the weight of eps in r
    ZT_CHECK(std::fabs(mean) < 0.05 * sn + 1e-3);
    ZT_CHECK_NEAR(rms / sn, 1.0, 0.04);
    ZT_CHECK_NEAR(correlation, carried / sn, 0.05);
  }
}

// ==================================================================================================== the loop

namespace {

// A deterministic velocity and noise for the loop tests.
std::vector<float> velocity_of(std::uint32_t step, std::span<const float> latent) {
  std::vector<float> v(latent.size());
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = 0.3F * latent[i] + 0.01F * static_cast<float>(step) + 0.002F * static_cast<float>(i % 7);
  return v;
}

Status noise_of(std::uint32_t step, std::span<float> out) {
  Normals rng(1000 + step);
  const std::vector<float> draw = rng.fill(out.size());
  std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
  return {};
}

}  // namespace

ZT_TEST(ltx25_sampler, the_loop_is_the_pieces_in_the_engines_order) {
  const Layout layout{kTokens, kChannels};
  const std::size_t n = layout.size();
  Normals rng(21);
  const std::vector<float> start = rng.fill(n), clean = rng.fill(n);
  std::vector<float> mask(kTokens, 1.0F);
  mask[2] = 0.0F;
  mask[5] = 0.6F;
  for (const StepRule rule : {StepRule::Euler, StepRule::EulerAncestral}) {
    for (const bool masked : {false, true}) {
      SamplerPass pass;
      pass.sigmas = kStage1Sigmas;
      pass.rule = rule;
      SamplerInputs inputs;
      inputs.layout = layout;
      inputs.latent = start;
      if (masked) {
        inputs.mask = mask;
        inputs.clean = clean;
      }
      SamplerCallbacks callbacks;
      callbacks.velocity = [](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> { return velocity_of(info.index, latent); };
      callbacks.noise = [](const StepInfo& info, std::span<float> out) { return noise_of(info.index, out); };
      Result<SamplerResult> run = run_sampler(pass, inputs, callbacks, true);
      ZT_REQUIRE_OK(run);

      // the same work done by hand with the free functions
      std::vector<float> latent = start, denoised(n), next(n), draw(n);
      for (std::uint32_t i = 0; i + 1 < kStage1Sigmas.size(); ++i) {
        const std::vector<float> velocity = velocity_of(i, latent);
        ZT_REQUIRE_OK(denoised_from_velocity(layout, latent, velocity, kStage1Sigmas[i], inputs.mask, inputs.clean, denoised));
        if (rule == StepRule::Euler) {
          ZT_REQUIRE_OK(euler_step(layout, latent, denoised, kStage1Sigmas[i], kStage1Sigmas[i + 1], next));
        } else {
          ZT_REQUIRE_OK(noise_of(i, draw));
          ZT_REQUIRE_OK(ancestral_step(layout, latent, denoised, draw, kStage1Sigmas[i], kStage1Sigmas[i + 1], AncestralParams{}, inputs.mask, inputs.clean, next));
        }
        latent = next;
        ZT_CHECK(same_bits(run.value().trace[i].velocity, velocity));
        ZT_CHECK(same_bits(run.value().trace[i].denoised, denoised));
        ZT_CHECK(same_bits(run.value().trace[i].next, latent));
      }
      ZT_CHECK(same_bits(run.value().latent, latent));
      ZT_CHECK(run.value().seconds >= 0.0);
      // without a trace nothing is kept but the result
      Result<SamplerResult> lean = run_sampler(pass, inputs, callbacks, false);
      ZT_REQUIRE_OK(lean);
      ZT_CHECK(lean.value().trace.empty());
      ZT_CHECK(same_bits(lean.value().latent, latent));
    }
  }
}

ZT_TEST(ltx25_sampler, the_loop_reports_progress_stops_when_asked_and_refuses_what_it_cannot_run) {
  const Layout layout{kTokens, kChannels};
  const std::size_t n = layout.size();
  Normals rng(3);
  const std::vector<float> start = rng.fill(n);
  SamplerPass pass;
  pass.sigmas = kStage2Sigmas;
  pass.rule = StepRule::EulerAncestral;
  SamplerInputs inputs;
  inputs.layout = layout;
  inputs.latent = start;
  const auto velocity = [](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> { return velocity_of(info.index, latent); };
  const auto noise = [](const StepInfo& info, std::span<float> out) { return noise_of(info.index, out); };

  {  // progress: once per step, in order, with the step's own sigmas
    std::vector<std::uint32_t> seen;
    SamplerCallbacks callbacks;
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
    ZT_REQUIRE_OK(run_sampler(pass, inputs, callbacks));
    const std::vector<std::uint32_t> want = {0, 1, 2};
    ZT_CHECK(seen == want);
  }
  {  // cancellation: asked before every step; the pass stops before spending a velocity call on the step that was refused
    std::uint32_t velocity_calls = 0;
    SamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
      ++velocity_calls;
      return velocity_of(info.index, latent);
    };
    callbacks.noise = noise;
    callbacks.cancel = [](const StepInfo& info) { return info.index == 2; };
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Cancelled, "before step 3 of 3");
    ZT_CHECK_EQ(velocity_calls, 2U);
  }
  {  // a failing transformer or noise source ends the pass with its own error
    SamplerCallbacks callbacks;
    callbacks.velocity = [](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
      if (info.index == 1) return make_error(Errc::Device, "the device is gone");
      return velocity_of(info.index, latent);
    };
    callbacks.noise = noise;
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Device, "the device is gone");
    callbacks.velocity = velocity;
    callbacks.noise = [](const StepInfo&, std::span<float>) -> Status { return make_error(Errc::Io, "no more draws"); };
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Io, "no more draws");
  }
  {  // a velocity of the wrong size or with a non-finite value is a defect upstream, reported as one
    SamplerCallbacks callbacks;
    callbacks.noise = noise;
    callbacks.velocity = [](const StepInfo&, std::span<const float> latent) -> Result<std::vector<float>> { return std::vector<float>(latent.size() - 1, 0.0F); };
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Internal, "velocity holds");
    callbacks.velocity = [](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
      std::vector<float> v = velocity_of(info.index, latent);
      if (info.index == 1) v[3] = std::nanf("");
      return v;
    };
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Internal, "step 2's velocity holds a non-finite");
  }
  {  // what is refused before any transformer call is spent
    std::uint32_t velocity_calls = 0;
    SamplerCallbacks callbacks;
    callbacks.velocity = [&](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
      ++velocity_calls;
      return velocity_of(info.index, latent);
    };
    callbacks.noise = noise;
    const std::array<float, 3> ascending = {0.5F, 0.7F, 0.0F};
    const std::array<float, 3> starts_at_zero = {0.0F, 0.0F, 0.0F};
    const std::array<float, 1> single = {0.5F};
    const std::array<float, 3> too_high = {2.0F, 1.5F, 0.0F};  // the ancestral rule is undefined here
    SamplerPass bad = pass;
    bad.sigmas = ascending;
    ZT_CHECK_ERR_MSG(run_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "must descend");
    bad.sigmas = starts_at_zero;
    ZT_CHECK_ERR_MSG(run_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "must descend");
    bad.sigmas = single;
    ZT_CHECK_ERR_MSG(run_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "at least two sigmas");
    bad.sigmas = too_high;
    ZT_CHECK_ERR_MSG(run_sampler(bad, inputs, callbacks), Errc::InvalidArgument, "sigma_down");

    SamplerInputs wrong = inputs;
    wrong.latent = std::span<const float>(start).first(n - 1);
    ZT_CHECK_ERR_MSG(run_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "starting latent");
    std::vector<float> poisoned = start;
    poisoned[7] = std::nanf("");
    wrong = inputs;
    wrong.latent = poisoned;
    ZT_CHECK_ERR_MSG(run_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "non-finite");
    wrong = inputs;
    wrong.layout = Layout{kTokens, 0};
    ZT_CHECK_ERR_MSG(run_sampler(pass, wrong, callbacks), Errc::InvalidArgument, "above zero");
    SamplerCallbacks no_velocity;
    no_velocity.noise = noise;
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, no_velocity), Errc::InvalidArgument, "no velocity function");
    SamplerCallbacks no_noise;
    no_noise.velocity = callbacks.velocity;  // the counting one
    ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, no_noise), Errc::InvalidArgument, "needs a noise function");
    ZT_CHECK_EQ(velocity_calls, 0U);  // not one of the refusals above spent a transformer call

    // with eta 0 the ancestral rule is deterministic and needs no draws
    SamplerPass deterministic = pass;
    deterministic.ancestral.eta = 0.0F;
    ZT_REQUIRE_OK(run_sampler(deterministic, inputs, no_noise));
    ZT_CHECK_EQ(velocity_calls, 3U);
    // and the plain rule has no limit on sigma_down, so the schedule the ancestral rule refused runs
    velocity_calls = 0;
    bad.rule = StepRule::Euler;
    ZT_REQUIRE_OK(run_sampler(bad, inputs, no_noise));
    ZT_CHECK_EQ(velocity_calls, 2U);
  }
}
