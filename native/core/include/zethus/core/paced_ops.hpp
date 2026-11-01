// The gate that holds the operations of a convolutional component (a VAE decode, the vocoder, the upscaler) to the cancel law: it asks whether the job was
// cancelled before every operation it queues, and it bounds how much of the device's work is queued ahead (run_ahead.hpp), so that a cancel is read within
// about a window of work and nothing the host queued afterwards is left running behind it.
//
// Those components run seconds of operations (the video decode of the cell's 17-frame job is 5.4 s of them) with no place that asks. The operations all go
// through Context::op, so this is one object installed on the context for the duration of a call (RAII, the previous gate put back), not a question
// carried by every layer. Before an operation it asks the job's cancel predicate: a yes is Errc::Cancelled from Context::op, nothing queued, and the
// component unwinds through its own error path (every step already returns a Status). After an operation it tells the pacer, which weighs the operation
// (op_weight below) and drains the device when the window would pass the target (30 ms by default, ZETHUS_LTX_RUN_AHEAD_MS, BlockOptions::run_ahead_ms
// for the forward's own bound; the option here is the same number).
//
// An operation longer than a window is cut into slices by the caller that can (VaeKit::conv cuts a convolution along its leading axis, bit for bit what the
// whole would have made): slices_wanted() says into how many, from what the pacer has learned the operation costs. The first operation of a pass has
// nothing learned and is not cut.
//
// A call with no cancel to ask installs nothing: the gate would only read a flag that cannot be raised, and nothing is read, so nothing is bounded.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/core/run_ahead.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::host {

// What an operation of the ABI costs, in multiply-adds (or what an element's worth of memory traffic costs, in the same unit): a convolution is its output
// positions times its taps times the channels it reads and writes (per group); an operation that moves or maps each element once is its element count times
// kElementWeight. The pacer learns the milliseconds a unit costs, so only the proportions have to hold: a convolution is compute bound, an element-wise
// operation memory bound, and a unit of the second is a few dozen units of the first on the cards this runs on. The model is for the convolutional
// components; for an operation it does not know (an attention, a selection) it is deliberately rough.
inline constexpr double kElementWeight = 16.0;

inline double op_weight(const zethus_op_desc& d) noexcept {
  const auto count = [](std::int64_t v) { return v > 0 ? static_cast<double>(v) : 0.0; };
  const auto at_least_one = [](std::int64_t v) { return v > 1 ? static_cast<double>(v) : 1.0; };
  double weight = 0.0;
  switch (d.kind) {
    case ZETHUS_OP_CONV: {
      double positions = 1.0;
      double taps = 1.0;
      for (int a = 0; a < 3; ++a) {
        const double reach = at_least_one(d.dilation[a]) * (at_least_one(d.kernel[a]) - 1.0);
        const double span = count(d.pad_before[a]) + count(d.extent[a]) + count(d.pad_after[a]) - reach - 1.0;
        positions *= span >= 0.0 ? std::floor(span / at_least_one(d.stride[a])) + 1.0 : 0.0;
        taps *= at_least_one(d.kernel[a]);
      }
      weight = positions * taps * count(d.channels_in) * count(d.channels_out) / at_least_one(d.groups);
      break;
    }
    case ZETHUS_OP_CONV_TRANSPOSE: {
      // every input position and tap multiplies the input channels of its group into the output channels of it (the scatter form of the same work)
      double positions = 1.0;
      double taps = 1.0;
      for (int a = 0; a < 3; ++a) {
        positions *= count(d.extent[a]);
        taps *= at_least_one(d.kernel[a]);
      }
      weight = positions * taps * count(d.channels_in) * count(d.channels_out) / at_least_one(d.groups);
      break;
    }
    case ZETHUS_OP_DEPTH_TO_SPACE:
      weight = count(d.extent[0]) * count(d.extent[1]) * count(d.extent[2]) * count(d.channels_in) * kElementWeight;
      break;
    default:
      weight = count(d.rows) * std::max(count(d.cols), 1.0) * kElementWeight;
      break;
  }
  return std::max(weight, 1.0);
}

// The shape a pass is learned under, from the name of the place it asks at: one component's passes cost alike, another component's do not.
inline std::uint64_t shape_of(std::string_view name) noexcept {
  std::uint64_t hash = 14695981039346656037ULL;  // FNV-1a, 64 bits: the offset basis, then the prime 1099511628211
  for (const char c : name) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

class PacedOps final : public OpGate {
 public:
  // `cancel`: the job's predicate (null or empty: nothing to ask). `run_ahead_ms`: as BlockOptions::run_ahead_ms (negative: ZETHUS_LTX_RUN_AHEAD_MS, else
  // 30; 0: no bound; a number: that many milliseconds; with no cancel to ask there is no bound, whatever this says). `site`: a string literal that names the place the asks are made at, for the
  // poll gauge, and the shape the pass is learned under. `clock`: the pacer's clock in seconds (empty: the steady clock), which a test replaces.
  PacedOps(Context& context, const std::function<bool()>* cancel, double run_ahead_ms, const char* site, RunAheadPacer::Clock clock = {})
      : ctx_(&context),
        cancel_(cancel != nullptr && *cancel ? cancel : nullptr),
        site_(site != nullptr ? site : ""),
        pacer_([this]() -> Status { return ctx_->synchronize(); }, std::move(clock)) {
    pacer_.begin_pass(resolve_run_ahead_ms(run_ahead_ms, cancel_ != nullptr), shape_of(site_));
    if (cancel_ != nullptr || pacer_.active()) {
      previous_ = ctx_->set_op_gate(this);
      installed_ = true;
    }
  }
  PacedOps(const PacedOps&) = delete;
  PacedOps& operator=(const PacedOps&) = delete;
  ~PacedOps() override { finish(); }

  // The pass is over and the host has waited for the device (the last step of every caller does): the last window is counted and learned, and the gate is
  // taken off the context (the one it replaced is put back). The destructor does the same. Returns the pass's stats, which hold the last window: a caller
  // that reports them takes them from here, so that it cannot read them before the last window is in them. Calling it again does nothing more and returns
  // the same stats.
  const RunAheadPacer::Stats& finish() {
    pacer_.end_pass();
    if (installed_) {
      ctx_->set_op_gate(previous_);
      installed_ = false;
    }
    return pacer_.stats();
  }

  Status before_op(const zethus_op_desc&) override {
    if (cancel_ == nullptr || !ask_cancel(cancel_, site_)) return {};
    return make_error(Errc::Cancelled, std::string("the job was cancelled ") + site_);
  }

  Status after_op(const zethus_op_desc& desc) override {
    if (!pacer_.active()) return {};
    const double weight = op_weight(desc);
    return pacer_.unit_queued(weight, weight);
  }

  // An operation that the pacer expects to run longer than half a window is cut into pieces of about that length (the other half is the window's own
  // slack: a window is drained when the next unit would pass the target, so a piece of half a window never holds a drain up by more than itself).
  std::uint32_t slices_wanted(const zethus_op_desc& desc) const override {
    const double piece_ms = 0.5 * pacer_.target_ms();
    if (!pacer_.active() || !(piece_ms > 0.0)) return 1;
    const double expected_ms = pacer_.predicted_ms(op_weight(desc));
    if (!(expected_ms > piece_ms)) return 1;
    return static_cast<std::uint32_t>(std::min(std::ceil(expected_ms / piece_ms), static_cast<double>(kMaxSlices)));
  }

  // The most pieces an operation is cut into, whatever the pacer expects of it (a window of a hundred pieces has stopped being a unit).
  static constexpr std::uint32_t kMaxSlices = 64;

  bool installed() const noexcept { return installed_; }
  bool pacing() const noexcept { return pacer_.active(); }
  double target_ms() const noexcept { return pacer_.target_ms(); }
  const RunAheadPacer::Stats& stats() const noexcept { return pacer_.stats(); }
  const RunAheadPacer& pacer() const noexcept { return pacer_; }

 private:
  Context* ctx_;
  const std::function<bool()>* cancel_;
  const char* site_;
  RunAheadPacer pacer_;
  OpGate* previous_{nullptr};
  bool installed_{false};
};

}  // namespace zethus::host
