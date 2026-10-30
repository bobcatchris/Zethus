// The PDD arithmetic of FastH3 (Z-148 stage B): the fine time grid its output heads were trained on, the plan that fuses the heads for one
// sampler step, the sigma schedule scaled to the grid's last noise level, the initial noise scaled with it, and the fused head itself. The
// native port (native/core/src/h3_pdd.cpp and the grid_max_t lines of h3_pipeline.cpp) is judged against what the engine's own
// models.minimax_h3.pdd and pipeline.py produced (native/tests/data/h3_pdd_golden.json, written by native/tools/h3_pdd_golden.py): the
// float64 grids and plans and the float32 schedules bit for bit, the float32 head fusion to float32 rounding (the engine's einsum and the
// port add the same 31 terms in another order). Nothing here needs a checkpoint, a backend or torch.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/core/h3_pdd.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

json::Value load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_pdd_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* schema = parsed.value().find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_pdd_golden/1"));
  return std::move(parsed).value();
}

const json::Value& need(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (v == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the golden has no '") + key + "'");
  return *v;
}

double number(const json::Value& v) {
  ZT_REQUIRE(v.is_number());
  return v.as_number().f64;
}

std::uint32_t u32(const json::Value& v) {
  ZT_REQUIRE(v.is_number() && v.as_number().fits_u64);
  return static_cast<std::uint32_t>(v.as_number().u64);
}

std::vector<double> doubles_of(const json::Value& array) {
  std::vector<double> out;
  for (const json::Value& v : array.as_array()) out.push_back(number(v));
  return out;
}

// the golden holds float32 values as the doubles they are; the cast back is exact
std::vector<float> floats_of(const json::Value& array) {
  std::vector<float> out;
  for (const json::Value& v : array.as_array()) out.push_back(static_cast<float>(number(v)));
  return out;
}

// Equal to the last bit (every figure compared is finite, so == is the bit comparison); a difference is reported once, with 17 digits.
bool same_doubles(const std::vector<double>& got, const std::vector<double>& want, const std::string& what) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s: %zu values, the engine's has %zu", what.c_str(), got.size(), want.size()));
    return false;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: value %zu is %.17g, the engine's is %.17g", what.c_str(), i, got[i], want[i]));
      return false;
    }
  }
  return true;
}

bool same_floats(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s: %zu values, the engine's has %zu", what.c_str(), got.size(), want.size()));
    return false;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: value %zu is %.9g, the engine's is %.9g", what.c_str(), i, got[i], want[i]));
      return false;
    }
  }
  return true;
}

// |got - want| <= tolerance * (|want| + 0.1) for every value: float32 sums of a few dozen terms differ in their last bits by the order
bool close_floats(const std::vector<float>& got, const std::vector<float>& want, double tolerance, const std::string& what) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s: %zu values, the engine's has %zu", what.c_str(), got.size(), want.size()));
    return false;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double bound = tolerance * (std::fabs(static_cast<double>(want[i])) + 0.1);
    if (!(std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])) <= bound)) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: value %zu is %.9g, the engine's is %.9g (bound %.3g)", what.c_str(), i, got[i], want[i], bound));
      return false;
    }
  }
  return true;
}

std::vector<float> floats_from_doubles(const std::vector<double>& values) {
  std::vector<float> out;
  for (double v : values) out.push_back(static_cast<float>(v));
  return out;
}

// A plan row's mass inside [first, first + count).
double mass_in(const std::vector<double>& plan, std::size_t first, std::size_t count) {
  double total = 0.0;
  for (std::size_t i = first; i < first + count && i < plan.size(); ++i) total += plan[i];
  return total;
}

}  // namespace

ZT_TEST(h3_pdd, the_fine_grid_is_the_engines_to_the_last_bit) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& grids = need(golden, "grids").as_array();
  ZT_CHECK(grids.size() >= 8);
  for (const json::Value& entry : grids) {
    const double shift = number(need(entry, "shift")), max_t = number(need(entry, "max_t"));
    const std::uint32_t steps = u32(need(entry, "num_steps"));
    const std::vector<double> got = pdd_time_grid(shift, steps, max_t);
    ZT_CHECK_EQ(got.size(), static_cast<std::size_t>(steps) + 1);
    same_doubles(got, doubles_of(need(entry, "times")), strf("grid shift %g, %u intervals, max_t %g", shift, steps, max_t));
    // the shape of a grid whatever the engine says: from the noisiest node (1 - max_t) up to 1, increasing
    ZT_CHECK(got.front() < got.back());
    ZT_CHECK(std::is_sorted(got.begin(), got.end()));
    ZT_CHECK_EQ(got.back(), 1.0);
    ZT_CHECK(std::fabs(got.front() - (1.0 - max_t)) < 1e-15);
  }
}

ZT_TEST(h3_pdd, a_unit_grid_is_uniform_and_its_plans_are_the_shares_of_the_steps) {
  // shift 1 is the identity: four equal intervals on [0, 1]
  const std::vector<double> grid = pdd_time_grid(1.0, 4, 1.0);
  ZT_CHECK(grid == (std::vector<double>{0.0, 0.25, 0.5, 0.75, 1.0}));
  const std::vector<float> sigmas = {1.0F, 0.5F, 0.0F};
  const Result<std::vector<std::vector<double>>> plans = pdd_sampling_plans_for_sigmas(sigmas, 1.0, 4, 1.0);
  ZT_REQUIRE_OK(plans);
  ZT_REQUIRE_EQ(plans.value().size(), static_cast<std::size_t>(2));
  ZT_CHECK(plans.value()[0] == (std::vector<double>{0.5, 0.5, 0.0, 0.0}));
  ZT_CHECK(plans.value()[1] == (std::vector<double>{0.0, 0.0, 0.5, 0.5}));
  // a boundary inside a fine interval splits it: sigma 0.625 is time 0.375, halfway into the second interval, whose half the first step
  // takes and whose other half belongs to the second step
  const std::vector<float> inside = {1.0F, 0.625F, 0.0F};
  const Result<std::vector<std::vector<double>>> split = pdd_sampling_plans_for_sigmas(inside, 1.0, 4, 1.0);
  ZT_REQUIRE_OK(split);
  ZT_CHECK(split.value()[0] == (std::vector<double>{0.25 / 0.375, 0.125 / 0.375, 0.0, 0.0}));
  ZT_CHECK(split.value()[1] == (std::vector<double>{0.0, 0.125 / 0.625, 0.25 / 0.625, 0.25 / 0.625}));
}

ZT_TEST(h3_pdd, the_sampling_plans_are_the_engines_to_the_last_bit) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& plans = need(golden, "plans").as_array();
  ZT_CHECK(plans.size() >= 14);
  std::size_t rows = 0;
  for (const json::Value& entry : plans) {
    const std::string name = need(entry, "name").as_string();
    const std::vector<float> sigmas = floats_of(need(entry, "sigmas"));
    const double shift = number(need(entry, "shift")), max_t = number(need(entry, "max_t"));
    const std::uint32_t steps = u32(need(entry, "num_steps"));
    const Result<std::vector<std::vector<double>>> got = pdd_sampling_plans_for_sigmas(sigmas, shift, steps, max_t);
    ZT_REQUIRE_OK(got);
    const std::vector<json::Value>& want = need(entry, "plans").as_array();
    ZT_REQUIRE_EQ(got.value().size(), want.size());
    for (std::size_t k = 0; k < want.size(); ++k) {
      same_doubles(got.value()[k], doubles_of(want[k]), strf("%s plan %zu", name.c_str(), k));
      // whatever the engine says: the shares are non-negative and add up to one, as far as its own check allows (the overlaps add up to the
      // step's length within rtol 1e-6 and atol 1e-8, so a short step of a hundredth of the flow may be a few millionths off one)
      double total = 0.0;
      for (double share : got.value()[k]) {
        ZT_CHECK(share >= 0.0);
        total += share;
      }
      ZT_CHECK(std::fabs(total - 1.0) < 1e-5);
      ++rows;
    }
  }
  ZT_CHECK(rows >= 60);
}

ZT_TEST(h3_pdd, what_the_engine_refuses_is_refused) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& errors = need(golden, "errors").as_array();
  ZT_CHECK(errors.size() >= 4);
  for (const json::Value& entry : errors) {
    const std::string name = need(entry, "name").as_string();
    const std::vector<float> sigmas = floats_of(need(entry, "sigmas"));
    const Result<std::vector<std::vector<double>>> got =
        pdd_sampling_plans_for_sigmas(sigmas, number(need(entry, "shift")), u32(need(entry, "num_steps")), number(need(entry, "max_t")));
    ZT_CHECK(!got.ok());
    if (got.ok()) continue;
    ZT_CHECK(got.error().code == Errc::InvalidArgument);
    // the engine's own words are the port's: its message names the same failure
    const std::string engine = need(entry, "engine_message").as_string();
    const std::string key = engine.find("strictly descending") != std::string::npos ? "strictly descending" : "outside its trained grid";
    if (got.error().message.find(key) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: the port says '%s', the engine says '%s'", name.c_str(), got.error().message.c_str(), engine.c_str()));
    }
    if (key == "outside its trained grid") {
      ZT_CHECK_EQ(got.error().message, engine);  // the interval is printed the same way, to six places
    }
  }
  // no interval at all, and no fine grid
  const std::vector<float> one = {0.5F};
  ZT_CHECK(!pdd_sampling_plans_for_sigmas(one, 12.0, 32, 0.999).ok());
  const std::vector<float> two = {0.9F, 0.1F};
  ZT_CHECK(!pdd_sampling_plans_for_sigmas(two, 12.0, 0, 0.999).ok());
}

ZT_TEST(h3_pdd, the_fasth3_schedule_and_its_plans_are_the_engines) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& schedules = need(golden, "schedules").as_array();
  ZT_CHECK(schedules.size() >= 5);
  for (const json::Value& entry : schedules) {
    const std::uint32_t steps = u32(need(entry, "steps"));
    const double shift = number(need(entry, "shift")), audio_shift = number(need(entry, "audio_shift")), max_t = number(need(entry, "grid_max_t"));
    const std::string name = strf("%u steps, max_t %g", steps, max_t);
    const Result<Schedule> got = make_schedule(steps, shift, audio_shift, max_t);
    ZT_REQUIRE_OK(got);
    same_floats(got.value().video, floats_of(need(entry, "video")), name + " video sigmas");
    same_floats(got.value().audio, floats_of(need(entry, "audio")), name + " audio sigmas");

    // the plans the engine makes from those very sigmas
    const Result<std::vector<std::vector<double>>> video = pdd_sampling_plans_for_sigmas(got.value().video, shift, kPddNumSteps, max_t);
    const Result<std::vector<std::vector<double>>> audio = pdd_sampling_plans_for_sigmas(got.value().audio, audio_shift, kPddNumSteps, max_t);
    ZT_REQUIRE_OK(video);
    ZT_REQUIRE_OK(audio);
    const std::vector<json::Value>& want_video = need(entry, "plans_video").as_array();
    const std::vector<json::Value>& want_audio = need(entry, "plans_audio").as_array();
    ZT_REQUIRE_EQ(video.value().size(), want_video.size());
    ZT_REQUIRE_EQ(audio.value().size(), want_audio.size());
    for (std::size_t k = 0; k < want_video.size(); ++k) {
      same_doubles(video.value()[k], doubles_of(want_video[k]), name + strf(" video plan %zu", k));
      same_doubles(audio.value()[k], doubles_of(want_audio[k]), name + strf(" audio plan %zu", k));
    }

    // FastH3's contract: eight sampler steps over thirty-two fine intervals, each step the four intervals of its own block (the sampler's
    // sigmas land on the grid's nodes up to float32 rounding, which is the sliver the plan carries outside the block)
    if (steps == 8) {
      ZT_REQUIRE_EQ(video.value().size(), static_cast<std::size_t>(8));
      for (std::size_t k = 0; k < 8; ++k) {
        ZT_CHECK(mass_in(video.value()[k], 4 * k, 4) > 1.0 - 1e-5);
        ZT_CHECK(mass_in(audio.value()[k], 4 * k, 4) > 1.0 - 1e-5);
      }
    }
  }
}

ZT_TEST(h3_pdd, the_unscaled_schedule_is_the_old_one_and_the_scale_is_one_rounding) {
  // grid_max_t 1 changes nothing
  const Result<Schedule> plain = make_schedule(8, 12.0);
  const Result<Schedule> unit = make_schedule(8, 12.0, 3.0, 1.0);
  ZT_REQUIRE_OK(plain);
  ZT_REQUIRE_OK(unit);
  ZT_CHECK(plain.value().video == unit.value().video);
  ZT_CHECK(plain.value().audio == unit.value().audio);
  // and a smaller one multiplies every sigma by float32(max_t), the last one (0) staying 0
  const Result<Schedule> scaled = make_schedule(8, 12.0, 3.0, 0.999);
  ZT_REQUIRE_OK(scaled);
  ZT_REQUIRE_EQ(scaled.value().video.size(), plain.value().video.size());
  const float factor = static_cast<float>(0.999);
  for (std::size_t i = 0; i < plain.value().video.size(); ++i) {
    ZT_CHECK_EQ(scaled.value().video[i], plain.value().video[i] * factor);
    ZT_CHECK_EQ(scaled.value().audio[i], plain.value().audio[i] * factor);
  }
  ZT_CHECK_EQ(scaled.value().video.back(), 0.0F);
  ZT_CHECK_EQ(scaled.value().video.front(), 1.0F * factor);
  // a grid that ends beyond the flow, or never starts, is no grid
  ZT_CHECK(!make_schedule(8, 12.0, 3.0, 0.0).ok());
  ZT_CHECK(!make_schedule(8, 12.0, 3.0, 1.5).ok());
  ZT_CHECK(!make_schedule(8, 12.0, 3.0, -0.5).ok());
  ZT_CHECK(!make_schedule(8, 12.0, 3.0, std::nan("")).ok());
}

ZT_TEST(h3_pdd, the_initial_noise_is_scaled_as_the_engine_scales_it) {
  const json::Value golden = load_golden();
  for (const json::Value& entry : need(golden, "noise").as_array()) {
    const double max_t = number(need(entry, "grid_max_t"));
    std::vector<float> noise = floats_of(need(entry, "noise"));
    ZT_CHECK_EQ(noise.size(), static_cast<std::size_t>(64));
    scale_initial_noise(noise, max_t);
    same_floats(noise, floats_of(need(entry, "scaled")), strf("noise scaled by %g", max_t));
  }
  std::vector<float> untouched = {1.5F, -2.25F, 0.0F};
  scale_initial_noise(untouched, 1.0);
  ZT_CHECK(untouched == (std::vector<float>{1.5F, -2.25F, 0.0F}));
}

ZT_TEST(h3_pdd, the_fused_head_is_the_engines_to_float32_rounding) {
  const json::Value golden = load_golden();
  const json::Value& head = need(golden, "head");
  const std::uint32_t out = u32(need(head, "out")), in = u32(need(head, "in")), heads = u32(need(head, "num_steps")), rows = u32(need(head, "rows"));
  const std::vector<float> stacked_weight = floats_of(need(head, "stacked_weight"));
  const std::vector<float> stacked_bias = floats_of(need(head, "stacked_bias"));
  const std::vector<float> hidden = floats_of(need(head, "hidden"));
  ZT_REQUIRE_EQ(stacked_weight.size(), static_cast<std::size_t>(heads) * out * in);
  ZT_REQUIRE_EQ(hidden.size(), static_cast<std::size_t>(rows) * in);

  const Result<PddHead> made = make_pdd_head(stacked_weight, stacked_bias, heads, out, in);
  ZT_REQUIRE_OK(made);
  const PddHead& pdd = made.value();
  // the base is head 0 and a delta is exactly head n minus head 0 (one float32 subtraction)
  ZT_CHECK(std::equal(pdd.base_weight.begin(), pdd.base_weight.end(), stacked_weight.begin()));
  ZT_CHECK(std::equal(pdd.base_bias.begin(), pdd.base_bias.end(), stacked_bias.begin()));
  ZT_REQUIRE_EQ(pdd.delta_weight.size(), static_cast<std::size_t>(heads - 1) * out * in);
  for (std::uint32_t n = 1; n < heads; ++n) {
    const std::size_t at = static_cast<std::size_t>(n) * out * in + 7;
    ZT_CHECK_EQ(pdd.delta_weight[static_cast<std::size_t>(n - 1) * out * in + 7], stacked_weight[at] - stacked_weight[7]);
    ZT_CHECK_EQ(pdd.delta_bias[static_cast<std::size_t>(n - 1) * out + 3], stacked_bias[static_cast<std::size_t>(n) * out + 3] - stacked_bias[3]);
  }

  const std::vector<json::Value>& steps = need(head, "steps").as_array();
  ZT_REQUIRE_EQ(steps.size(), static_cast<std::size_t>(3));
  for (const json::Value& step : steps) {
    const std::string name = strf("head at step %u", u32(need(step, "step")));
    const std::vector<double> plan = doubles_of(need(step, "plan"));
    const Result<PddFused> fused = fuse_pdd_head(pdd, plan);
    ZT_REQUIRE_OK(fused);
    close_floats(fused.value().weight, floats_of(need(step, "fused_weight")), 2e-6, name + " fused weight");
    close_floats(fused.value().bias, floats_of(need(step, "fused_bias")), 2e-6, name + " fused bias");

    // the head's output, as the engine's forward forms it:  linear(h) + F.linear(h, fused weight, fused bias)  in float32
    std::vector<float> got(static_cast<std::size_t>(rows) * out);
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t o = 0; o < out; ++o) {
        float base = 0.0F, delta = 0.0F;
        for (std::uint32_t i = 0; i < in; ++i) {
          const float x = hidden[static_cast<std::size_t>(r) * in + i];
          base += pdd.base_weight[static_cast<std::size_t>(o) * in + i] * x;
          delta += fused.value().weight[static_cast<std::size_t>(o) * in + i] * x;
        }
        got[static_cast<std::size_t>(r) * out + o] = (base + pdd.base_bias[o]) + (delta + fused.value().bias[o]);
      }
    }
    close_floats(got, floats_of(need(step, "output")), 1e-5, name + " output");
  }
}

ZT_TEST(h3_pdd, the_first_step_of_a_plan_leaves_the_base_head_alone) {
  // a plan that puts everything on head 0 fuses to nothing: the output is the base Linear's
  const std::uint32_t out = 3, in = 4, heads = 4;
  std::vector<float> weights(static_cast<std::size_t>(heads) * out * in), biases(static_cast<std::size_t>(heads) * out);
  for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<float>(i % 7) - 3.0F;
  for (std::size_t i = 0; i < biases.size(); ++i) biases[i] = 0.5F * static_cast<float>(i);
  const Result<PddHead> made = make_pdd_head(weights, biases, heads, out, in);
  ZT_REQUIRE_OK(made);
  const Result<PddFused> none = fuse_pdd_head(made.value(), std::vector<double>{1.0, 0.0, 0.0, 0.0});
  ZT_REQUIRE_OK(none);
  ZT_CHECK(std::all_of(none.value().weight.begin(), none.value().weight.end(), [](float v) { return v == 0.0F; }));
  ZT_CHECK(std::all_of(none.value().bias.begin(), none.value().bias.end(), [](float v) { return v == 0.0F; }));
  // a plan that puts everything on head 2 fuses to head 2 minus head 0, so base + fused is head 2
  const Result<PddFused> two = fuse_pdd_head(made.value(), std::vector<double>{0.0, 0.0, 1.0, 0.0});
  ZT_REQUIRE_OK(two);
  for (std::size_t i = 0; i < two.value().weight.size(); ++i) {
    ZT_CHECK_EQ(made.value().base_weight[i] + two.value().weight[i], weights[2 * static_cast<std::size_t>(out) * in + i]);
  }
  for (std::size_t o = 0; o < out; ++o) ZT_CHECK_EQ(made.value().base_bias[o] + two.value().bias[o], biases[2 * static_cast<std::size_t>(out) + o]);
}

ZT_TEST(h3_pdd, a_head_stack_that_does_not_fit_is_refused) {
  std::vector<float> weights(4 * 3 * 2, 1.0F), biases(4 * 3, 1.0F);
  ZT_CHECK(make_pdd_head(weights, biases, 4, 3, 2).ok());
  ZT_CHECK(!make_pdd_head(weights, biases, 4, 3, 3).ok());   // the weights are another size
  ZT_CHECK(!make_pdd_head(weights, biases, 5, 3, 2).ok());   // so are they for five heads
  const std::vector<float> short_bias(11, 1.0F);
  ZT_CHECK(!make_pdd_head(weights, short_bias, 4, 3, 2).ok());
  ZT_CHECK(!make_pdd_head(weights, biases, 1, 3, 2).ok());   // one head is no stack
  ZT_CHECK(!make_pdd_head(weights, biases, 4, 0, 2).ok());
  const Result<PddHead> made = make_pdd_head(weights, biases, 4, 3, 2);
  ZT_REQUIRE_OK(made);
  ZT_CHECK(!fuse_pdd_head(made.value(), std::vector<double>{0.5, 0.5}).ok());  // a plan of another length
}
