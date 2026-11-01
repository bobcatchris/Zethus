// The run-ahead pacer (core/run_ahead.hpp) against a simulated device and host clock: how often a pass drains the device, that the longest a flag can go
// unread stays inside the target once the cost of a unit is known, that the cost is remembered by the shape of a pass and relearned when it changes, that a
// pass with no bound is never drained, and that a drain's error is the pass's. No backend, no GPU: the device is a number and the time is a number.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "zethus/core/run_ahead.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::RunAheadPacer;

namespace {

// A host that queues units of work for a device that runs them in order, and the clock they share, in seconds. Queueing a unit costs the host `host_s`; the
// device starts a unit when it has been queued and the device is free, and takes the unit's cost; a drain makes the host wait for the device. The host asks (polls
// the cancel flag) at the top of each unit and once more when the pass is over, and what a cancel could have waited for is the longest gap between two asks.
struct Sim {
  double now{0.0};
  double device_free_at{0.0};
  double host_s{0.0001};
  double drain_overhead_s{0.0};
  std::vector<double> unit_s;  // the cost of each unit of a pass, by its place in the pass; the last is repeated; empty: 10 ms
  std::uint32_t drains{0};
  bool fail_drain{false};
  std::vector<double> polls;  // the times the host asked

  double cost(std::uint32_t i) const { return unit_s.empty() ? 0.010 : unit_s[std::min<std::size_t>(i, unit_s.size() - 1)]; }
  void poll() { polls.push_back(now); }
  void queue(std::uint32_t i) {
    now += host_s;
    device_free_at = std::max(device_free_at, now) + cost(i);
  }
  void wait_idle() { now = std::max(now, device_free_at); }
  Status drain() {
    ++drains;
    wait_idle();
    now += drain_overhead_s;
    if (fail_drain) return make_error(Errc::Internal, "the simulated device failed");
    return {};
  }
  void forget() {
    drains = 0;
    polls.clear();
  }
  // The longest stretch the host went without asking, in milliseconds, counting from the ask at index `from`.
  double worst_gap_ms(std::size_t from = 0) const {
    double worst = 0.0;
    for (std::size_t i = std::max<std::size_t>(from, 1); i < polls.size(); ++i) worst = std::max(worst, (polls[i] - polls[i - 1]) * 1000.0);
    return worst;
  }
};

RunAheadPacer make_pacer(Sim& sim) {
  return RunAheadPacer([&sim] { return sim.drain(); }, [&sim] { return sim.now; });
}

// One pass of `units` units: the host asks before each, queues it and tells the pacer; when the last is queued it waits for the device (the pass's finish),
// asks once more (the next step's first ask) and ends the pass.
Status run_pass(Sim& sim, RunAheadPacer& pacer, std::uint32_t units, double target_ms, std::uint64_t shape) {
  pacer.begin_pass(target_ms, shape);
  for (std::uint32_t i = 0; i < units; ++i) {
    sim.poll();
    sim.queue(i);
    if (Status s = pacer.unit_queued(i + 1 == units); !s.ok()) return s;
  }
  sim.wait_idle();
  sim.poll();
  pacer.end_pass();
  return {};
}

}  // namespace

// Without a bound the host queues the pass in a few milliseconds and does not ask again until the device is done: the whole pass is what a cancel waits for.
ZT_TEST(run_ahead, a_pass_with_no_bound_is_never_drained_and_leaves_the_flag_unread_for_the_rest_of_the_pass) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 0.0, 1));
  ZT_CHECK_EQ(sim.drains, 0U);
  ZT_CHECK(sim.worst_gap_ms() > 400.0);
  ZT_CHECK_EQ(pacer.stats().units, 0U);
  ZT_CHECK_EQ(pacer.stats().drains, 0U);
  ZT_CHECK_EQ(pacer.stats().wait_seconds, 0.0);
  ZT_CHECK_EQ(pacer.stats().longest_window_ms, 0.0);
  ZT_CHECK_EQ(pacer.learned_unit_ms(1), 0.0);

  // a negative target is no bound either
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, -5.0, 1));
  ZT_CHECK_EQ(sim.drains, 0U);
}

// With a bound, the first unit of a shape teaches the cost (one drain), and the units after it go in windows as long as the target allows.
ZT_TEST(run_ahead, the_bound_keeps_every_gap_between_two_asks_inside_the_target) {
  Sim sim;  // 10 ms a unit
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  // one drain after the first unit, then one after every three (units 4, 7, ... 46); the last unit is waited for by the pass itself
  ZT_CHECK_EQ(sim.drains, 16U);
  ZT_CHECK_EQ(pacer.stats().drains, 16U);
  ZT_CHECK_EQ(pacer.stats().units, 48U);
  ZT_CHECK(sim.worst_gap_ms() <= 31.0);
  ZT_CHECK(sim.worst_gap_ms() > 25.0);  // the windows are the target's, not a unit's
  ZT_CHECK(pacer.stats().longest_window_ms <= 31.0);
  ZT_CHECK(pacer.stats().longest_window_ms > 25.0);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 10.0, 0.2);
  // the host's time in drains is the device's work it waited for: nearly the whole pass, less the last window and the launches
  ZT_CHECK(pacer.stats().wait_seconds > 0.40);
  ZT_CHECK(pacer.stats().wait_seconds < 0.50);

  // the next pass of the same shape starts at the learned stride: nothing is spent teaching it (drains after units 3, 6, ... 45)
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 15U);
  ZT_CHECK(sim.worst_gap_ms() <= 31.0);
  ZT_CHECK_EQ(pacer.stats().drains, 15U);  // the stats are the pass's own
}

// What a unit costs is learned for each shape of pass: another shape begins at one unit a window, and does not disturb what the first one learned.
ZT_TEST(run_ahead, the_cost_is_learned_for_each_shape_and_a_unit_longer_than_the_target_is_a_window_of_its_own) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 10.0, 0.2);

  sim.forget();
  sim.unit_s = {0.040};  // a pass four times the size
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 2));
  ZT_CHECK_EQ(sim.drains, 47U);  // a unit already runs longer than the target: every unit but the last is waited for
  ZT_CHECK(sim.worst_gap_ms() <= 41.0);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(2), 40.0, 0.5);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 10.0, 0.2);

  // and the first shape is where it was
  sim.forget();
  sim.unit_s.clear();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 15U);
}

// A unit that costs next to nothing is not made to wait: a window holds at most kMaxStride units, so a short pass is drained once, to learn.
ZT_TEST(run_ahead, units_that_cost_next_to_nothing_are_drained_once_to_learn_and_not_again) {
  Sim sim;
  sim.unit_s = {0.0002};
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 1U);
  ZT_CHECK(sim.worst_gap_ms() < 30.0);
  ZT_CHECK(pacer.learned_unit_ms(1) < 1.0);

  // a long pass of them is drained every kMaxStride units
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 200, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 3U);  // after units 64, 128 and 192
}

// The window follows the cost: one that rises mid-pass (a card that slows) is taken at once, and the windows after it are as long as fit.
ZT_TEST(run_ahead, a_cost_that_rises_is_taken_at_once) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));  // learns 10 ms a unit

  sim.forget();
  sim.unit_s.assign(20, 0.010);
  sim.unit_s.push_back(0.020);  // from unit 21 on, 20 ms a unit
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  // the window that held the change ran past the target by what the change cost it, once; then windows are one unit again
  ZT_CHECK(sim.worst_gap_ms() <= 55.0);
  ZT_CHECK(sim.worst_gap_ms(32) <= 21.0);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 20.0, 1.0);
}

// The same, steeply: units that go from 10 to 40 ms. The window that held the change is the one the host could not know about (60 ms for three units); the cost
// it says is believed at once, so the windows after it are one unit of 40 ms. Believed by halves, the window after it would be two units, 80 ms.
ZT_TEST(run_ahead, a_steep_rise_in_cost_is_believed_at_once_so_no_window_after_it_exceeds_a_unit) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));  // learns 10 ms a unit: windows of three, the change falls in the window of units 18 to 20

  sim.forget();
  sim.unit_s.assign(20, 0.010);
  sim.unit_s.push_back(0.040);  // from unit 20 on, 40 ms a unit
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK(sim.worst_gap_ms() > 55.0);        // the window that held the change ran over, as it must: nothing could have told the host
  ZT_CHECK(sim.worst_gap_ms() <= 61.0);
  ZT_CHECK(sim.worst_gap_ms(22) <= 41.0);     // and the windows after it are a unit
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 40.0, 1.0);
}

// A first window that ran long (a cold start, a host that was descheduled) must not leave the pass at one unit a window: a cost falls by half the
// difference with each window that came in under it.
ZT_TEST(run_ahead, a_first_window_that_ran_long_is_forgotten_within_a_few_windows) {
  Sim sim;
  sim.unit_s = {0.500, 0.010};  // the first unit takes 500 ms, the rest 10
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK(sim.worst_gap_ms(30) <= 31.0);  // by the last third of the pass the windows are the target's again
  ZT_CHECK(pacer.learned_unit_ms(1) < 10.5);
  // by halves the cost is back inside a unit of the true one after about a dozen windows, so the pass drains about twenty times; a cost that fell by a quarter
  // of the difference would hold the windows at one unit for more than twice as long, and the pass would drain thirty times
  ZT_CHECK(sim.drains <= 24U);

  sim.forget();
  sim.unit_s = {0.010};
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 15U);  // the next pass starts at three units a window
}

// A stretch of cheap units (a cost that falls) is believed by halves, not all at once: a window that came in far under the held cost does not stretch the next one
// to the target at that cost, which a return to the old cost would turn into a window of many times the target.
ZT_TEST(run_ahead, a_stretch_of_cheap_units_does_not_stretch_the_next_window_to_the_target_at_their_cost) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));  // learns 10 ms a unit

  sim.forget();
  sim.unit_s.assign(9, 0.010);
  sim.unit_s.insert(sim.unit_s.end(), 6, 0.001);  // units 10 to 15 cost a tenth of that
  sim.unit_s.push_back(0.010);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  // taken at once, the window of 1 ms units would make the next window 29 units, 260 ms of the old cost; by halves it is six, 60 ms, and then the cost is back
  ZT_CHECK(sim.worst_gap_ms() <= 75.0);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(1), 10.0, 0.5);
}

// A later pass may ask for another bound: the learned cost is the same, the windows are what the new target allows.
ZT_TEST(run_ahead, the_target_may_change_between_passes) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 95.0, 1));
  ZT_CHECK_EQ(sim.drains, 5U);  // nine units a window: after units 9, 18, 27, 36, 45
  ZT_CHECK(sim.worst_gap_ms() <= 96.0);
  ZT_CHECK(sim.worst_gap_ms() > 85.0);
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 0.0, 1));  // and none at all
  ZT_CHECK_EQ(sim.drains, 0U);
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));  // the cost was kept through the pass that was not bounded
  ZT_CHECK_EQ(sim.drains, 15U);
}

// The last unit is waited for by the pass (its streams come back), so it is never drained, and a pass of one unit is not drained at all.
ZT_TEST(run_ahead, the_last_unit_is_never_drained) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 1, 30.0, 7));
  ZT_CHECK_EQ(sim.drains, 0U);
  ZT_CHECK_EQ(pacer.stats().units, 1U);
  ZT_CHECK_NEAR(pacer.learned_unit_ms(7), 10.1, 0.2);  // the end of the pass taught the cost all the same

  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 2, 30.0, 7));  // a stride of three: nothing to drain in two units
  ZT_CHECK_EQ(sim.drains, 0U);

  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 3, 30.0, 8));  // a new shape: one unit, then the rest
  ZT_CHECK_EQ(sim.drains, 1U);
}

// A drain that fails is the pass's failure, counted, and the pacer begins the next pass clean.
ZT_TEST(run_ahead, a_drain_that_fails_is_returned_and_the_next_pass_begins_clean) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  sim.fail_drain = true;
  const Status failed = run_pass(sim, pacer, 48, 30.0, 1);
  ZT_CHECK_ERR(failed, Errc::Internal);
  ZT_CHECK_EQ(sim.drains, 1U);
  ZT_CHECK_EQ(pacer.stats().drains, 1U);
  ZT_CHECK_EQ(pacer.stats().units, 1U);
  ZT_CHECK_EQ(pacer.learned_unit_ms(1), 0.0);  // a window that failed taught nothing

  sim.fail_drain = false;
  sim.forget();
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  ZT_CHECK_EQ(sim.drains, 16U);
  ZT_CHECK_EQ(pacer.stats().units, 48U);
}

// A pacer that was not given a pass asks for nothing, whatever it is told; and the stride is a pure function of the cost.
ZT_TEST(run_ahead, without_a_pass_the_pacer_is_inert_and_the_stride_is_the_units_that_fit) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  for (int i = 0; i < 100; ++i) ZT_REQUIRE_OK(pacer.unit_queued(false));
  pacer.end_pass();
  ZT_CHECK_EQ(sim.drains, 0U);
  ZT_CHECK_EQ(pacer.stats().units, 0U);

  pacer.begin_pass(30.0, 0);
  ZT_CHECK_EQ(pacer.stride_for(0.0), RunAheadPacer::kMaxStride);   // a cost of nothing: as many as a window may hold
  ZT_CHECK_EQ(pacer.stride_for(0.001), RunAheadPacer::kMaxStride);
  ZT_CHECK_EQ(pacer.stride_for(1000.0), 1U);                       // a unit longer than the target: one
  ZT_CHECK_EQ(pacer.stride_for(30.0), 1U);
  ZT_CHECK_EQ(pacer.stride_for(15.0), 2U);
  ZT_CHECK_EQ(pacer.stride_for(11.0), 2U);
  ZT_CHECK_EQ(pacer.stride_for(10.3), 3U);                         // a tenth of a unit over is within the target
  ZT_CHECK_EQ(pacer.stride_for(10.4), 2U);
  ZT_CHECK_EQ(pacer.stride_for(10.0), 3U);
  ZT_CHECK_EQ(pacer.stride_for(0.5), 60U);
  ZT_CHECK_EQ(pacer.stride_for(0.4), RunAheadPacer::kMaxStride);   // more than a window may hold: the most it may
  ZT_CHECK_EQ(RunAheadPacer::kMaxStride, 64U);
  pacer.end_pass();
}

// A pass that has ended is over: the units queued after it are not counted and nothing is drained for them, until the next pass begins.
ZT_TEST(run_ahead, a_pass_that_has_ended_is_inert_until_the_next_one_begins) {
  Sim sim;
  RunAheadPacer pacer = make_pacer(sim);
  ZT_REQUIRE_OK(run_pass(sim, pacer, 48, 30.0, 1));
  const std::uint32_t drained = sim.drains;
  const std::uint32_t counted = pacer.stats().units;
  for (int i = 0; i < 100; ++i) ZT_REQUIRE_OK(pacer.unit_queued(false));
  pacer.end_pass();
  ZT_CHECK_EQ(sim.drains, drained);
  ZT_CHECK_EQ(pacer.stats().units, counted);
}

// A pacer given no clock reads the steady clock, which is what the engine gives it: a drain that takes real time is counted as real time.
ZT_TEST(run_ahead, a_pacer_given_no_clock_reads_the_steady_clock) {
  std::uint32_t drains = 0;
  RunAheadPacer pacer(
      [&drains]() -> Status {
        ++drains;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return {};
      },
      RunAheadPacer::Clock{});
  pacer.begin_pass(1.0, 1);  // no unit fits the target: every unit but the last is drained
  for (int i = 0; i < 4; ++i) ZT_REQUIRE_OK(pacer.unit_queued(i == 3));
  pacer.end_pass();
  ZT_CHECK_EQ(drains, 3U);
  ZT_CHECK(pacer.stats().wait_seconds >= 0.012);
  ZT_CHECK(pacer.stats().wait_seconds < 5.0);
  ZT_CHECK(pacer.stats().longest_window_ms >= 4.0);
}
