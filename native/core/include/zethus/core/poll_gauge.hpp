// The poll gauge: how long a job goes without asking whether it was cancelled, and between which two places that ask.
//
// A diagnostic (ZETHUS_POLL_GAUGE=<file or directory>, read when a job begins, inert without it). A cancel waits for the rest of the stretch of work it lands in, then for what
// that work left queued on the device, then for the job's teardown, so the longest stretch between two asks is what the cancel law (250 ms, CONFORMANCE.md
// section 7) is held against; one job that runs to the end shows every stretch of every step, where a cancelled run shows only the one its cancel landed in. The
// places are the names the code gives its asks (poll_site.hpp), the phase is the one the job last announced, and the steps are the ones it has completed. Written
// when the job ends, however it ends. Both pipelines (the H3 runner and the LTX one) put it between the job and its callbacks the same way: `watch` takes either
// one's PipelineCallbacks, whose `cancelled`, `phase` and `step` have the same shapes.
//
// A file is written over, by every job that follows, and holds the last job's. A variable that names a directory that exists gives each job a file of its own
// in it (poll_gauge_0001.json, poll_gauge_0002.json, ... numbered in the order this process began its jobs), so that a session that runs several jobs through
// one core (a cell's four legs) keeps the gauge of each.
//
// What it cannot see: a host that queues work for a device and asks again before the device has run it (the stretch is host time and the device's backlog is not in
// it; for a cancelled run the backlog is in teardown_ms, from the ask that said yes to the end of the run). A job that bounds its lead on the device
// (run_ahead.hpp) has stretches that include the waits for the device, and then the gauge's numbers are the cancel's.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::host {

class PollGauge {
 public:
  PollGauge() {
    if (const char* path = std::getenv("ZETHUS_POLL_GAUGE"); path != nullptr && *path != '\0') path_ = file_for(path);
    begun_ = last_ = step_begun_ = Clock::now();
  }
  PollGauge(const PollGauge&) = delete;
  PollGauge& operator=(const PollGauge&) = delete;
  ~PollGauge() { write(); }

  bool active() const noexcept { return !path_.empty(); }

  // Puts the gauge between the job and its callbacks: every ask of `cancelled` is a poll, and the phase and step callbacks say where.
  template <class Callbacks>
  void watch(Callbacks& callbacks) {
    callbacks.cancelled = [this, inner = std::move(callbacks.cancelled)] {
      poll();
      const bool yes = inner && inner();
      if (yes && !seen_) {  // the first ask that said yes: what the job does from here to its end is the teardown
        seen_ = true;
        seen_at_ = Clock::now();
        seen_site_ = last_site_;
      }
      return yes;
    };
    callbacks.phase = [this, inner = std::move(callbacks.phase)](const char* name) {
      phase_ = name;
      if (inner) inner(name);
    };
    callbacks.step = [this, inner = std::move(callbacks.step)](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double seconds) {
      steps_done_ = step;
      step_begun_ = Clock::now();
      if (inner) inner(step, total, pass_no, seconds);
    };
  }

 private:
  using Clock = std::chrono::steady_clock;

  // The file a job writes: `named` as it is, or, when that is a directory that exists, the next of the numbered files in it (the number counts the jobs this
  // process began with a directory named, in the order they began).
  static std::string file_for(const char* named) {
    std::error_code ignored;
    if (!std::filesystem::is_directory(std::filesystem::path(named), ignored)) return named;
    static std::atomic<std::uint32_t> next{1};
    return (std::filesystem::path(named) / strf("poll_gauge_%04u.json", next.fetch_add(1))).string();
  }

  static double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
  }

  static constexpr double kRecordedMs = 10.0;  // shorter stretches are counted, not listed
  static constexpr std::size_t kListed = 24;

  struct Gap {
    double at_ms{0.0};  // since the job began: where the stretch started
    double gap_ms{0.0};
    std::string phase;
    std::uint32_t steps_done{0};
    double in_step_ms{0.0};  // since the step's start: where in the step the stretch started
    std::string_view from, to;
  };
  struct PhaseGauge {
    std::uint64_t polls{0};
    double max_gap_ms{0.0};
  };
  // The stretches between one place's ask and the next place's, over the whole job
  struct PairGauge {
    std::uint64_t count{0};
    double total_ms{0.0};
    double max_ms{0.0};
  };

  void poll() {
    const Clock::time_point now = Clock::now();
    const double gap = ms_between(last_, now);
    const std::string_view site = current_poll_site != nullptr ? current_poll_site : "";
    ++polls_;
    PhaseGauge& phase = phases_[phase_];
    ++phase.polls;
    phase.max_gap_ms = std::max(phase.max_gap_ms, gap);
    max_gap_ms_ = std::max(max_gap_ms_, gap);
    PairGauge& pair = pairs_[{last_site_, site}];
    ++pair.count;
    pair.total_ms += gap;
    pair.max_ms = std::max(pair.max_ms, gap);
    if (gap >= kRecordedMs) {
      gaps_.push_back({ms_between(begun_, last_), gap, phase_, steps_done_, ms_between(step_begun_, last_), last_site_, site});
    }
    last_ = now;
    last_site_ = site;
  }

  void write() noexcept {
    if (path_.empty()) return;
    try {
      std::sort(gaps_.begin(), gaps_.end(), [](const Gap& a, const Gap& b) { return a.gap_ms > b.gap_ms; });
      const auto number = [](double v) { return strf("%.2f", v); };
      json::Writer w(true);
      w.begin_object();
      w.key("polls").value(polls_);
      w.key("job_ms").raw(number(ms_between(begun_, Clock::now())));
      w.key("max_gap_ms").raw(number(max_gap_ms_));
      if (seen_) {
        // From the ask that said yes to the end of the job's run: the wait for what was queued, the unwinding, the buffers given back
        w.key("cancel").begin_object();
        w.key("seen_at_ms").raw(number(ms_between(begun_, seen_at_)));
        w.key("site").value(std::string(seen_site_));
        w.key("teardown_ms").raw(number(ms_between(seen_at_, Clock::now())));
        w.end_object();
      }
      w.key("by_phase").begin_object();
      for (const auto& [name, phase] : phases_) {
        w.key(name).begin_object();
        w.key("polls").value(phase.polls);
        w.key("max_gap_ms").raw(number(phase.max_gap_ms));
        w.end_object();
      }
      w.end_object();
      std::vector<std::pair<std::pair<std::string_view, std::string_view>, PairGauge>> pairs(pairs_.begin(), pairs_.end());
      std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.second.max_ms > b.second.max_ms; });
      w.key("between_places").begin_array();
      for (std::size_t i = 0; i < pairs.size() && i < kListed; ++i) {
        const auto& [places, pair] = pairs[i];
        w.begin_object();
        w.key("from").value(std::string(places.first));
        w.key("to").value(std::string(places.second));
        w.key("count").value(pair.count);
        w.key("max_ms").raw(number(pair.max_ms));
        w.key("mean_ms").raw(number(pair.total_ms / static_cast<double>(pair.count)));
        w.end_object();
      }
      w.end_array();
      w.key("longest").begin_array();
      for (std::size_t i = 0; i < gaps_.size() && i < kListed; ++i) {
        const Gap& g = gaps_[i];
        w.begin_object();
        w.key("gap_ms").raw(number(g.gap_ms));
        w.key("from").value(std::string(g.from));
        w.key("to").value(std::string(g.to));
        w.key("phase").value(g.phase);
        w.key("steps_done").value(g.steps_done);
        w.key("in_step_ms").raw(number(g.in_step_ms));
        w.key("at_ms").raw(number(g.at_ms));
        w.end_object();
      }
      w.end_array();
      w.end_object();
      std::ofstream out(path_, std::ios::binary | std::ios::trunc);
      out << w.str();
    } catch (...) {  // a diagnostic never fails the job
    }
  }

  std::string path_;
  Clock::time_point begun_, last_, step_begun_;
  std::string phase_{"start"};
  std::string_view last_site_{"start"};
  bool seen_{false};  // the cancel was seen: when, and at which place
  Clock::time_point seen_at_;
  std::string_view seen_site_;
  std::uint32_t steps_done_{0};
  std::uint64_t polls_{0};
  double max_gap_ms_{0.0};
  std::map<std::string, PhaseGauge> phases_;
  std::map<std::pair<std::string_view, std::string_view>, PairGauge> pairs_;
  std::vector<Gap> gaps_;
};

}  // namespace zethus::host
