// The Krea 2 sigma ladder the pipeline runs (dit2d_pipeline.cpp's ladder_for), pinned against
// the reference's bend: krea2_main.py's _timesteps anchors it at x1 = (256 // align)^2 and
// x2 = (1280 // align)^2 with align = compression(8) * patch(2) = 16 - the same align the
// pipeline's own grid (width / 16) divides by, so seq_len and the anchors live on one scale.
// A 1024x1024 job patchifies to 4096 tokens; the reference bends that ladder at mu = 0.90625.
// The pipeline once hardcoded align-8 anchors ((256//8)^2 / (1280//8)^2 = 1024 / 25600), which
// bent the same job at mu = 0.58125 - every Krea job ran a ladder the reference never produces.
// This test is the refusal of that drift. Host code only: no checkpoint, no card, no plugin.
#include <cmath>
#include <cstdint>
#include <vector>

#include "zethus/core/dit2d_pipeline.hpp"
#include "zt_test.hpp"

namespace {

// The reference's formula, written out independently of the port (krea2_main.py's _timesteps):
// ts = linspace(1, 0, steps + 1), bent by mu = slope * seq_len + (y1 - slope * x1) with
// slope = (y2 - y1) / (x2 - x1) into ts = exp(mu) / (exp(mu) + (1/ts - 1)^sigma).
std::vector<double> reference_ladder(std::uint64_t seq_len, std::uint32_t steps,
                                     std::uint32_t x1, std::uint32_t x2) {
  const double y1 = 0.5, y2 = 1.15, sigma = 1.0;
  std::vector<double> ts(steps + 1);
  for (std::uint32_t i = 0; i <= steps; ++i) ts[i] = 1.0 - static_cast<double>(i) / steps;
  const double slope = (y2 - y1) / static_cast<double>(x2 - x1);
  const double mu = slope * static_cast<double>(seq_len) + (y1 - slope * static_cast<double>(x1));
  for (std::uint32_t i = 0; i <= steps; ++i) {
    ts[i] = std::exp(mu) / (std::exp(mu) + std::pow(1.0 / ts[i] - 1.0, sigma));
  }
  return ts;
}

}  // namespace

ZT_TEST(dit2d_pipeline_ladder, krea_ladder_bends_at_the_reference_anchors) {
  // A 1024x1024 job: gh = gw = 1024 / 16 = 64, so 4096 patchified tokens; 8 steps.
  const std::vector<double> got = zethus::core::dit2d::ladder_for("krea2_raw", 8, 4096);
  ZT_REQUIRE_EQ(got.size(), 9u);
  const std::vector<double> want = reference_ladder(4096, 8, 256, 6400);
  for (std::size_t i = 0; i < want.size(); ++i) ZT_CHECK_NEAR(got[i], want[i], 1e-12);
  // The bend's endpoints and one interior value, by hand: the reference's mu for this job is
  // 0.90625, so ts[1] = exp(0.90625) / (exp(0.90625) + 1/7) = 0.945430... The old align-8
  // anchors bend at mu = 0.58125, which reads ts[1] as 0.926024... - refused here.
  ZT_CHECK_NEAR(got[0], 1.0, 1e-9);
  ZT_CHECK_NEAR(got[8], 0.0, 1e-9);
  ZT_CHECK_NEAR(got[1], 0.945430, 1e-5);
}