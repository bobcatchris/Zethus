#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

#include "wan22_sampler_golden.hpp"
#include "zethus/models/wan22_sampler.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;

namespace {

Status velocity(const wan::SamplerStep& step, bool negative, std::span<const float> x, std::span<float> out) {
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] = x[i] * (step.expert == wan::Component::Low ? 0.15f : 0.1f) + step.sigma * 0.03f +
             static_cast<float>(i) * 0.007f + (negative ? -0.07f : 0.11f);
  }
  return {};
}

}  // namespace

ZT_TEST(wan22_sampler, schedule_matches_vendored_float32_sigmas_and_integer_timesteps) {
  for (const auto& golden : wan22_sampler_golden::cases) {
    const auto schedule = wan::sampler_schedule(golden.config);
    ZT_REQUIRE_OK(schedule);
    ZT_REQUIRE_EQ(schedule->size(), golden.timesteps.size());
    for (std::size_t i = 0; i < schedule->size(); ++i) {
      ZT_CHECK_EQ((*schedule)[i].sigma, golden.sigmas[i]);
      ZT_CHECK_EQ((*schedule)[i].sigma_next, golden.sigmas[i + 1]);
      ZT_CHECK_EQ((*schedule)[i].timestep, golden.timesteps[i]);
    }
  }
}

ZT_TEST(wan22_sampler, predictor_corrector_and_cfg_match_every_vendored_step) {
  for (const auto& golden : wan22_sampler_golden::cases) {
    wan::SamplerCallbacks callbacks;
    callbacks.denoise = velocity;
    std::size_t completed = 0;
    callbacks.progress = [&](const wan::SamplerStep& step, std::span<const float> x) {
      ZT_CHECK_EQ(step.index, completed);
      ZT_REQUIRE_EQ(x.size(), golden.trace[step.index].size());
      for (std::size_t i = 0; i < x.size(); ++i) ZT_CHECK_NEAR(x[i], golden.trace[step.index][i], 2e-6);
      ++completed;
    };
    const auto result = wan::sample_unipc(golden.config, golden.initial, callbacks);
    ZT_REQUIRE_OK(result);
    ZT_CHECK_EQ(completed, golden.config.steps);
    for (std::size_t i = 0; i < result->size(); ++i) ZT_CHECK_NEAR((*result)[i], golden.trace.back()[i], 2e-6);
  }
}

ZT_TEST(wan22_sampler, switch_is_inclusive_and_guidance_one_skips_negative) {
  wan::SamplerConfig config;
  auto normal = wan::sampler_schedule(config);
  ZT_REQUIRE_OK(normal);
  ZT_CHECK_EQ((*normal)[5].expert, wan::Component::High);
  ZT_CHECK_EQ((*normal)[6].expert, wan::Component::Low);
  config.switch_threshold = normal->front().timestep;
  config.low_guidance = 1.0f;
  auto inclusive = wan::sampler_schedule(config);
  ZT_REQUIRE_OK(inclusive);
  ZT_CHECK_EQ(inclusive->front().expert, wan::Component::Low);
  int positives = 0, negatives = 0;
  wan::SamplerCallbacks callbacks;
  callbacks.denoise = [&](const auto& step, bool negative, auto x, auto out) {
    if (negative) ++negatives; else ++positives;
    return velocity(step, negative, x, out);
  };
  const std::vector<float> initial{0.2f, -0.3f};
  ZT_REQUIRE_OK(wan::sample_unipc(config, initial, callbacks));
  ZT_CHECK_EQ(positives, 16);
  ZT_CHECK_EQ(negatives, 0);
}

ZT_TEST(wan22_sampler, cancellation_before_and_between_cfg_calls) {
  const std::vector<float> initial{0.2f, -0.3f};
  wan::SamplerCallbacks callbacks;
  int calls = 0;
  bool cancel = true;
  callbacks.cancel = [&]() { return cancel; };
  callbacks.denoise = [&](const auto& step, bool negative, auto x, auto out) {
    ++calls;
    cancel = true;
    return velocity(step, negative, x, out);
  };
  ZT_CHECK_ERR(wan::sample_unipc({}, initial, callbacks), Errc::Cancelled);
  ZT_CHECK_EQ(calls, 0);
  cancel = false;
  ZT_CHECK_ERR(wan::sample_unipc({}, initial, callbacks), Errc::Cancelled);
  ZT_CHECK_EQ(calls, 1);
}

ZT_TEST(wan22_sampler, denoiser_failure_and_nonfinite_velocity_are_not_smoothed_over) {
  const std::vector<float> initial{0.2f, -0.3f};
  wan::SamplerCallbacks callbacks;
  callbacks.denoise = [](const auto&, bool, auto, auto) -> Status { return make_error(Errc::Device, "denoiser failed"); };
  ZT_CHECK_ERR_MSG(wan::sample_unipc({}, initial, callbacks), Errc::Device, "denoiser failed");
  callbacks.denoise = [](const auto&, bool, auto, auto out) -> Status {
    std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
    return {};
  };
  ZT_CHECK_ERR(wan::sample_unipc({}, initial, callbacks), Errc::Corrupt);
}

ZT_TEST(wan22_sampler, invalid_inputs_and_degenerate_schedules_are_refused) {
  wan::SamplerConfig config;
  config.steps = 0;
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  config.steps = 1001;
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  config.steps = 16;
  config.shift = 1e30;
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  config.shift = -1;
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  config.shift = 5;
  config.low_guidance = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  config.low_guidance = 1;
  config.switch_threshold = 1001;
  ZT_CHECK_ERR(wan::sampler_schedule(config), Errc::InvalidArgument);
  wan::SamplerCallbacks callbacks;
  callbacks.denoise = velocity;
  ZT_CHECK_ERR(wan::sample_unipc({}, {}, callbacks), Errc::InvalidArgument);
  const std::vector<float> bad{std::numeric_limits<float>::quiet_NaN()};
  ZT_CHECK_ERR(wan::sample_unipc({}, bad, callbacks), Errc::InvalidArgument);
  const std::vector<float> initial{1.0f};
  ZT_CHECK_ERR(wan::sample_unipc({}, initial, {}), Errc::InvalidArgument);
}
