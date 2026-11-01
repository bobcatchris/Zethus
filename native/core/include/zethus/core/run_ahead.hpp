// How far the host may run ahead of the device it queues work on, so that a cancel flag is read within about a target's worth of the device's work.
//
// The joint model queues a pass's blocks one after another and waits for the last one only (Ltx25JointModel::Impl::stream_blocks). With the transformer
// resident that is a few milliseconds of host time for a pass the device needs a second to run, so the host has queued the whole pass long before the
// device has run it, and a cancel that arrives meanwhile is not read until the host next asks, after the device has drained: up to the length of the pass
// (172 ms on the first LTX 2.5 cancel leg that measured it, Z-267, against a 250 ms law that also has to hold the unwind).
//
// The pacer bounds that. After a unit of work (a block) is queued the host calls unit_queued(); every few units it drains the device (Context::synchronize
// returns when the device has run everything queued) and the poll that follows reads the flag with nothing ahead of it but the device's last window of work.
// How few units make a window is learned, not set: the drain's own wall time says what the window cost, a unit costs that over the units in it, and the next
// window holds as many units as fit the target. The cost is learned for each shape of pass (a pass of another size has units of another cost), so the first
// window of a pass of a known shape is already the right length; the first of a new shape is one unit long and teaches it.
//
// What it costs: one device bubble per drain, the time between the drain returning and the next launch arriving (a few hundred microseconds on the HIP
// plugin; ZETHUS_STEP_TRACE shows it), so about one percent at a 30 ms window. A backend whose ABI could wait for a mark instead of draining would keep the
// device fed while bounding the lead (ABI 1.17 `wait_mark`, proposed); the pacer is the version that needs nothing the ABI does not have.
//
// A pass whose host waits for the device anyway (the last unit's finish brings the streams back) is never drained at its last unit. A pass with no cancel
// to read is not paced at all (target 0): nothing needs the bound. The pacer holds no reference to the device: the drain is a callable and the clock is
// another, so the arithmetic is tested against a simulated device and clock (native/tests/core/run_ahead_test.cpp). Not thread safe.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <utility>

#include "zethus/runtime/result.hpp"

namespace zethus::host {

class RunAheadPacer {
 public:
  using Drain = std::function<Status()>;
  using Clock = std::function<double()>;  // monotonic seconds

  // The most units one window may hold: a unit that costs next to nothing does not make the pass wait once for the whole of it.
  static constexpr std::uint32_t kMaxStride = 64;

  // What one pass did (reset by begin_pass).
  struct Stats {
    std::uint32_t units{0};         // units queued
    std::uint32_t drains{0};        // times the device was drained
    double wait_seconds{0.0};       // the host's time inside the drains
    double longest_window_ms{0.0};  // the longest stretch the device was left to run between two instants it was known idle (the pass's start, a drain, the pass's end)
  };

  explicit RunAheadPacer(Drain drain, Clock clock = steady_seconds) : drain_(std::move(drain)), clock_(clock ? std::move(clock) : Clock(steady_seconds)) {}

  // The steady clock, in seconds.
  static double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // A pass begins, the device idle: `target_ms` is the longest the device may be left to run between two drains (0 or less: the pass is not paced), and
  // `shape` names the size of the pass's units (units of one shape cost the same). The first window is as long as the cost learned for the shape allows.
  void begin_pass(double target_ms, std::uint64_t shape) {
    stats_ = {};
    target_ms_ = target_ms;
    active_ = target_ms > 0.0;
    shape_ = shape;
    queued_ = 0;
    if (!active_) return;
    const auto learned = unit_ms_.find(shape);
    stride_ = learned == unit_ms_.end() ? 1U : stride_for(learned->second);
    window_began_ = clock_();
  }

  // One unit of the pass is queued. Drains the device when the window holds as many units as the learned cost lets fit the target, unless this was the last
  // unit (the host waits for the device there anyway). The drain's own error is returned.
  Status unit_queued(bool last) {
    if (!active_) return {};
    ++stats_.units;
    ++queued_;
    if (last || queued_ < stride_) return {};
    const double before = clock_();
    Status drained = drain_();
    const double after = clock_();
    ++stats_.drains;
    stats_.wait_seconds += after - before;
    if (!drained.ok()) return drained;
    close_window(after);
    return {};
  }

  // The pass is done and the device idle (the host has waited for the last unit): the last window is counted, and what it says of the unit's cost is learned.
  void end_pass() {
    if (!active_) return;
    if (queued_ > 0) close_window(clock_());
    active_ = false;
  }

  const Stats& stats() const noexcept { return stats_; }

  // The cost learned for a shape (milliseconds per unit), 0 when it has not been seen.
  double learned_unit_ms(std::uint64_t shape) const {
    const auto found = unit_ms_.find(shape);
    return found == unit_ms_.end() ? 0.0 : found->second;
  }

  // The units a window holds at a cost: as many as fit the target, never fewer than one and never more than kMaxStride. A cost is a measurement and
  // includes the launch bubble of the drain that measured it, so a window within a tenth of a unit of the target counts as fitting it: at 10 ms a unit and
  // a target of 30, a unit measured at 10.07 still makes windows of three, not two.
  std::uint32_t stride_for(double unit_ms) const {
    if (!(unit_ms > 0.0)) return kMaxStride;
    const double fit = std::floor(target_ms_ / unit_ms + 0.1);
    return static_cast<std::uint32_t>(std::clamp(fit, 1.0, static_cast<double>(kMaxStride)));
  }

 private:
  // The window ended at `at`, the device idle: its length is counted, the cost of a unit it implies is learned (a cost above the one held replaces it at once, a
  // cost below it pulls it down by half the difference: a window that ran longer than the estimate said is the signal that matters), and the next window begins.
  void close_window(double at) {
    const double window_ms = std::max(0.0, at - window_began_) * 1000.0;
    stats_.longest_window_ms = std::max(stats_.longest_window_ms, window_ms);
    if (queued_ > 0) {
      const double sample = window_ms / static_cast<double>(queued_);
      double& held = unit_ms_[shape_];
      held = held <= 0.0 || sample >= held ? sample : 0.5 * held + 0.5 * sample;
      stride_ = stride_for(held);
    }
    window_began_ = at;
    queued_ = 0;
  }

  Drain drain_;
  Clock clock_;
  std::map<std::uint64_t, double> unit_ms_;  // milliseconds a unit has cost, by the shape of the pass
  Stats stats_;
  double target_ms_{0.0};
  bool active_{false};
  std::uint64_t shape_{0};
  std::uint32_t stride_{1};
  std::uint32_t queued_{0};
  double window_began_{0.0};
};

}  // namespace zethus::host
