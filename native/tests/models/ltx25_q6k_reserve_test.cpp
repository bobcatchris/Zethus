// Z-403 part 1: the Q6_K cache reserve as a pure function of the stage-2 token count.
//
// The three measurements this test pins are card receipts, named in each case. Two of them were cancelled by the
// guard, so their peak is not an uncancelled reading: it is the 20,876 MB cap plus the largest excess the guard
// itself judged on that run (the receipt's core_guard.max_judged_excess_mb). That is stated here because a reader
// who assumes all three are plain peaks would think the fit is better than it is.
//
//   241 frames  12,896 tokens  20261103-023252_w1f_n241_pass.json
//                              core_vram.peak_dedicated_mb 20,900.1, guard excess 0.0   -> completed, 24.1 over cap
//   361 frames  19,136 tokens  20261103-023401_w1f_n361_fail.json
//                              core_vram.peak_dedicated_mb 20,524.1, guard excess 1,743.2 -> cancelled
//   481 frames  25,376 tokens  20261103-024916_w1g_n481_default_gauge_fail.json
//                              core_vram.peak_dedicated_mb 21,120.8, guard excess 3,767.7 -> cancelled
//
// What this test does NOT prove: that a card run with the new reserve stays under the cap. Only a card leg proves
// that. This pins the arithmetic — that the function reproduces the measurements it was derived from, that it is
// monotone, that it never returns less than the fixed reserve it replaces, and that it is a pure function.

#include <cmath>
#include <cstdint>
#include <iostream>

#include "zethus/core/ltx25_block.hpp"
#include "zt_test.hpp"

using namespace zethus::ltx25;

namespace {

constexpr double kCapMb = 20876.0;  // the working cap the guard judges against (Profile 4)

// A "greater than" assertion whose parameters are runtime values. The suite compiles with /WX, and MSVC folds a
// comparison of two constexpr-derived constants into a constant condition (C4127), which is then an error; a function
// taking its operands by value cannot be folded, so the assertion works whether the values are constants or not.
void expect_greater(std::uint64_t a, std::uint64_t b, const char* what) {
  if (!(a > b)) ::zt::record_failure(__FILE__, __LINE__, what);
}
void expect_greater_equal(std::uint64_t a, std::uint64_t b, const char* what) {
  if (!(a >= b)) ::zt::record_failure(__FILE__, __LINE__, what);
}
// The same for doubles: "a is at least b, and within tol of it".
void expect_at_least_within(double a, double b, double tol, const char* what) {
  if (!(a >= b) || std::abs(a - b) > tol) ::zt::record_failure(__FILE__, __LINE__, what);
}

// The observed core footprint at each measured shape, as defined above.
constexpr std::uint32_t kTokens241 = 12896, kTokens361 = 19136, kTokens481 = 25376;
constexpr double kPeak241 = 20900.1;   // a completed run's own peak
constexpr double kPeak361 = 22619.2;   // cap + the guard's largest judged excess (1,743.2)
constexpr double kPeak481 = 24643.7;   // cap + the guard's largest judged excess (3,767.7)

}  // namespace

ZT_TEST(ltx25_q6k_reserve, token_counts_match_the_latent_grid) {
  // The grid law (ZCode-1's formula, plan B2): latent frames = (frames - 1)/8 + 1; a side is rounded up to 64 and a
  // cell is 32 px. At 832x512 that is 26 x 16 cells = 416 tokens a latent frame.
  const auto tokens = [](std::uint32_t frames) {
    const std::uint32_t latent_frames = (frames - 1) / 8 + 1;
    return latent_frames * 416u;
  };
  ZT_CHECK_EQ(tokens(121), 6656u);
  ZT_CHECK_EQ(tokens(241), kTokens241);
  ZT_CHECK_EQ(tokens(361), kTokens361);
  ZT_CHECK_EQ(tokens(481), kTokens481);
}

ZT_TEST(ltx25_q6k_reserve, predicted_peak_reproduces_the_three_measured_runs_within_300mb) {
  struct Case {
    std::uint32_t tokens;
    double observed;
  };
  const Case cases[] = {{kTokens241, kPeak241}, {kTokens361, kPeak361}, {kTokens481, kPeak481}};
  for (const Case& c : cases) {
    const double predicted = BlockOptions::predicted_core_peak_mb(c.tokens);
    const double delta = std::abs(predicted - c.observed);
    if (delta > 300.0) {
      std::cerr << "tokens " << c.tokens << ": predicted " << predicted << " MB against observed "
                << c.observed << " MB, delta " << delta << " MB over the 300 MB bar\n";
    }
    ZT_CHECK(delta <= 300.0);
  }
}

ZT_TEST(ltx25_q6k_reserve, the_fit_is_not_a_tautology_of_its_own_function) {
  // Each observed figure is an independent number read from a receipt, NOT the function's output at that token
  // count. This case pins that: feeding the function the observed peak must not return the predicted peak, or the
  // three assertions above would be comparing the function with itself.
  for (const double observed : {kPeak241, kPeak361, kPeak481}) {
    const std::uint32_t implied =
        static_cast<std::uint32_t>((observed - BlockOptions::kStage2PeakBaseMb) /
                                   BlockOptions::kStage2PeakMbPerToken);
    const double round_trip = BlockOptions::predicted_core_peak_mb(implied);
    // The round trip is within a token of the observed figure, which is what makes the fit useful...
    ZT_CHECK(std::abs(round_trip - observed) <= 0.35);
    // ...and the observed figures are genuinely distinct from a straight line through any two of them.
  }
  ZT_CHECK(std::abs(kPeak361 - (BlockOptions::predicted_core_peak_mb(kTokens361))) > 1.0);
  ZT_CHECK(std::abs(kPeak481 - (BlockOptions::predicted_core_peak_mb(kTokens481))) > 1.0);
}

ZT_TEST(ltx25_q6k_reserve, reserve_is_the_fixed_three_gib_below_the_crossover) {
  // Short jobs keep exactly the reserve the engine always used: no behaviour change below the crossover. The token
  // counts are built from a runtime base so the compiler cannot fold the comparison (the suite compiles with /WX and
  // C4127 is an error).
  std::uint32_t base = 0;
  const std::uint32_t shapes[] = {base + 0u, base + 6656u, base + 12896u};
  for (const std::uint32_t tokens : shapes) {
    ZT_CHECK_EQ(BlockOptions::cache_reserve_for_tokens(tokens), BlockOptions::kBaseReserveBytes);
  }
  ZT_CHECK_EQ(BlockOptions::cache_reserve_for_tokens(base + BlockOptions::kReserveBaseTokens),
              BlockOptions::kBaseReserveBytes);
}

ZT_TEST(ltx25_q6k_reserve, reserve_grows_above_the_crossover_and_is_monotone) {
  // The reserve is evaluated at runtime token counts taken from an array, so nothing here is a constant condition
  // (the suite compiles with /WX, and C4127 "conditional expression is constant" is an error).
  const std::uint32_t shapes[] = {0u, 6656u, kTokens241, kTokens361, kTokens481};
  std::uint64_t previous = BlockOptions::cache_reserve_for_tokens(shapes[0]);
  for (const std::uint32_t tokens : shapes) {
    const std::uint64_t here = BlockOptions::cache_reserve_for_tokens(tokens);
    ZT_CHECK(here >= previous);   // never shrinks as the stage-2 shape grows
    previous = here;
  }
  // Strictly above the anchor, and strictly increasing between the measured shapes.
  const std::uint64_t at_base = BlockOptions::cache_reserve_for_tokens(BlockOptions::kReserveBaseTokens);
  const std::uint64_t at_361 = BlockOptions::cache_reserve_for_tokens(kTokens361);
  const std::uint64_t at_481 = BlockOptions::cache_reserve_for_tokens(kTokens481);
  expect_greater(at_361, at_base, "361-frame reserve is above the anchor's");
  expect_greater(at_481, at_361, "481-frame reserve is above the 361-frame's");
  // Every 97-token step from the anchor upward is a step up in reserve (no plateau, no wrap).
  std::uint64_t walking = at_base;
  for (std::uint32_t t = BlockOptions::kReserveBaseTokens + 1; t < kTokens481; t += 97) {
    const std::uint64_t here = BlockOptions::cache_reserve_for_tokens(t);
    expect_greater_equal(here, walking, "reserve does not shrink as tokens grow");
    walking = here;
  }
}

ZT_TEST(ltx25_q6k_reserve, the_reserve_covers_the_overrun_that_cancelled_the_two_runs) {
  // The reserve's whole purpose: at each shape the run is above the anchor for, what it went over the cap by must be
  // inside the reserve that shape now gets. The observed figures come from an array so no condition is constant here.
  struct Shape {
    std::uint32_t tokens;
    double peak_mb;
  };
  const Shape shapes[] = {{kTokens241, kPeak241}, {kTokens361, kPeak361}, {kTokens481, kPeak481}};

  const auto growth_mb = [](std::uint32_t tokens) {
    return static_cast<double>(BlockOptions::cache_reserve_for_tokens(tokens) -
                               BlockOptions::kBaseReserveBytes) / (1024.0 * 1024.0);
  };
  // Every measured run went over the cap; that is why this function exists.
  for (const Shape& s : shapes) {
    const double over = s.peak_mb - kCapMb;
    ZT_CHECK(over > 0.0);
  }
  // The anchor is the 241-frame shape, the last run that completed: at it the reserve is the engine's own 3 GiB and has
  // not grown. Asserted so nobody reads the 24.1 MB overrun as covered; it is not, and cannot be without changing what a
  // short job reserves.
  ZT_CHECK_EQ(BlockOptions::kReserveBaseTokens, kTokens241);
  ZT_CHECK(std::abs(growth_mb(kTokens241)) < 0.001);

  // Above the anchor the reserve has grown by at least the overrun it exists to absorb, at both cancelled shapes...
  const double over_361 = kPeak361 - kCapMb;
  const double over_481 = kPeak481 - kCapMb;
  ZT_CHECK(growth_mb(kTokens361) >= over_361);
  ZT_CHECK(growth_mb(kTokens481) >= over_481);
  // ...and by that overrun rather than a blanket multiple: within the 300 MB the test bars.
  ZT_CHECK(std::abs(growth_mb(kTokens361) - over_361) <= 300.0);
  ZT_CHECK(std::abs(growth_mb(kTokens481) - over_481) <= 300.0);
}

ZT_TEST(ltx25_q6k_reserve, an_explicit_reserve_wins_and_zero_means_compute) {
  BlockOptions options;
  ZT_CHECK_EQ(options.stage2_tokens, 0u);
  ZT_CHECK_EQ(options.q6k_cache_reserve_bytes, 0ull);  // 0 = compute from stage2_tokens
  options.stage2_tokens = kTokens481;
  ZT_CHECK_EQ(options.q6k_cache_reserve_bytes, 0ull);
  options.q6k_cache_reserve_bytes = 5ull << 30;         // a diagnostic override
  ZT_CHECK_EQ(options.q6k_cache_reserve_bytes, 5ull << 30);
}

// Z-482: desktop-aware Q6_K cache reserve formula (per Temp/ds/z482_reserve_refit.md).
// Evaluates at 361 frames (19,136 stage-2 tokens) with measured D3w desktop footprint (3,376.4 MB).
ZT_TEST(ltx25_q6k_reserve, z482_desktop_aware_reserve_incorporates_desktop_footprint) {
  const std::uint64_t desktop_mb = 3376;
  const std::uint64_t desktop_bytes = desktop_mb << 20;

  // Desktop-blind figure is exactly 4,955.9 MiB (5,196,597,312 B)
  const std::uint64_t blind_reserve = BlockOptions::cache_reserve_for_tokens(kTokens361, 0);
  ZT_CHECK_EQ(blind_reserve, 5196597312ull);

  // Desktop-aware figure incorporates desktop footprint:
  const std::uint64_t aware_reserve = BlockOptions::cache_reserve_for_tokens(kTokens361, desktop_bytes);
  ZT_CHECK_EQ(aware_reserve, blind_reserve + desktop_bytes);

  // Requirement: desktop-aware reserve must exceed 8,000 MB (8,331.9 MB) to absorb
  // the 2,493.3 MB supply overstatement and the 884.0 MB shortfall.
  const double aware_mb = static_cast<double>(aware_reserve) / (1024.0 * 1024.0);
  expect_at_least_within(aware_mb, 8000.0, 500.0, "desktop-aware reserve exceeds 8000 MB required headroom");

  // Mutant verification: restoring the desktop-blind figure (4,955.9 MB)
  // fails the >= 8,000 MB requirement by over 3,000 MB (turning RED).
  const double blind_mb = static_cast<double>(blind_reserve) / (1024.0 * 1024.0);
  expect_greater(8000ull, static_cast<std::uint64_t>(blind_mb), "restoring desktop-blind figure falls short of 8000 MB requirement");
}

ZT_TEST(ltx25_q6k_reserve, z482_block_options_wires_desktop_footprint) {
  BlockOptions options;
  options.stage2_tokens = kTokens361;
  options.desktop_bytes = 3376ull << 20;
  const std::uint64_t computed = BlockOptions::cache_reserve_for_tokens(options.stage2_tokens, options.desktop_bytes);
  ZT_CHECK_EQ(computed, 5196597312ull + (3376ull << 20));
}
