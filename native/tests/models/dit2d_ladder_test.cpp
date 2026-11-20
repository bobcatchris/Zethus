// Stage B3-A: the flow-match ladders + Euler update (docs/NATIVE_DIT2D_PLAN.md).
//
// The ladders are ported from the workers: the Qwen Image 2.1 Turbo ladder
// (models/qwen21/schedulers.py), the diffusers FlowMatchEulerDiscreteScheduler formula the
// base/noctq schedules run with (shift 1.0, port of scheduling_flow_match_euler_discrete.py),
// and the Krea 2 ladder (models/krea2/krea2_main.py _timesteps). The update is the worker's
// denoise step: x += (tprev - tcurr) * v.
#include <cmath>
#include <cstdint>
#include <vector>

#include "zethus/models/dit2d.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus::models::dit2d;

void decreasing(const std::vector<double>& s) {
  // Non-increasing: the diffusers ladder is linspace(1, 0, steps) plus the appended 0, so its
  // last two entries are both 0.
  for (std::size_t i = 1; i < s.size(); ++i) ZT_CHECK(s[i] <= s[i - 1]);
}

}  // namespace

ZT_TEST(dit2d_ladder, qwen21_turbo_ladder_is_the_shipped_table) {
  const std::span<const double> s = qwen21_turbo_sigmas();
  ZT_REQUIRE_EQ(s.size(), 9u);
  ZT_CHECK_NEAR(s[0], 1.0, 1e-9);
  ZT_CHECK_NEAR(s[8], 0.0, 1e-9);
  const double want[] = {1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0};
  for (std::size_t i = 0; i < 9; ++i) ZT_CHECK_NEAR(s[i], want[i], 1e-9);
}

ZT_TEST(dit2d_ladder, flowmatch_ladder_starts_at_one_ends_at_zero_and_decreases) {
  const std::vector<double> s = flowmatch_ladder(40);
  ZT_REQUIRE_EQ(s.size(), 41u);
  ZT_CHECK_NEAR(s[0], 1.0, 1e-9);
  ZT_CHECK_NEAR(s[40], 0.0, 1e-9);
  decreasing(s);
}

ZT_TEST(dit2d_ladder, krea2_ladder_starts_at_one_ends_at_zero_and_decreases) {
  // The worker's call for a 1024x1024 target: align = 8 * patch(2) = 16,
  // x1 = (256 // 16)^2 = 256, x2 = (1280 // 16)^2 = 6400.
  const std::vector<double> ts = krea2_ladder(4096, 8, 256, 6400);
  ZT_REQUIRE_EQ(ts.size(), 9u);
  ZT_CHECK_NEAR(ts[0], 1.0, 1e-9);
  ZT_CHECK_NEAR(ts[8], 0.0, 1e-9);
  decreasing(ts);
}

ZT_TEST(dit2d_ladder, euler_update_steps_the_sample_by_the_sigma_delta) {
  const float x0 = 1.0F, v = 2.0F;
  std::vector<float> x{x0};
  const std::vector<float> vel{v};
  euler_update(std::span<float>(x), std::span<const float>(vel), 1.0, 0.5);
  ZT_CHECK_NEAR(x[0], x0 + (0.5 - 1.0) * v, 1e-6);
}
