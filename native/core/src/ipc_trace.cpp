#include "zethus/core/ipc/trace.hpp"

#include <algorithm>
#include <cmath>

#include "zethus/core/ipc/engine.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

namespace {

double rounded(double value, double scale) { return std::round(value * scale) / scale; }

double ms_between(JobTrace::Clock::time_point from, JobTrace::Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

std::int64_t ticks_of(JobTrace::Clock::time_point at) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
}

JobTrace::Clock::time_point at_ticks(std::int64_t ns) {
  return JobTrace::Clock::time_point(std::chrono::duration_cast<JobTrace::Clock::duration>(std::chrono::nanoseconds(ns)));
}

// One key=value pair of the exit line: a time in milliseconds, one decimal, never negative (two clocks read a few nanoseconds apart can cross).
void put_ms(std::string& line, const char* key, double ms) {
  line += strf(" %s=%.1f", key, std::max(ms, 0.0));
}

}  // namespace

void JobTrace::phase(std::string_view name, Clock::time_point at) {
  if (name == "end_to_end") end_marker_ = at;
}

void JobTrace::device_sample(const ltx25::DeviceMemorySample& sample, std::optional<OsGpuMemory> os) {
  Sample s;
  s.t_s = sample.t_s;
  s.phase = sample.phase != nullptr ? sample.phase : "";
  s.step = sample.step;
  s.live_mb = sample.live_mb;
  s.peak_mb = sample.peak_mb;
  s.os = os;
  timeline_.push_back(std::move(s));
}

void JobTrace::exited(const ltx25::PipelineExit& exit, std::optional<OsGpuMemory> os) {
  exit_ = exit;
  os_after_free_ = os;
}

void JobTrace::cancel_seen(Clock::time_point at) noexcept {
  std::int64_t expected = kUnset;
  seen_ns_.compare_exchange_strong(expected, ticks_of(at));
}

std::string JobTrace::exit_line(std::string_view kind, Clock::time_point returned, std::optional<Clock::time_point> flagged) const {
  std::string line = "job " + job_id_ + " exit kind=" + std::string(kind);
  const std::int64_t seen_ns = seen_ns_.load();
  if (flagged && seen_ns != kUnset) {
    const Clock::time_point seen = at_ticks(seen_ns);
    put_ms(line, "flag_to_seen_ms", ms_between(*flagged, seen));
    put_ms(line, "seen_to_returned_ms", ms_between(seen, returned));
  }
  if (flagged) put_ms(line, "flag_to_returned_ms", ms_between(*flagged, returned));
  if (end_marker_) put_ms(line, "marker_to_returned_ms", ms_between(*end_marker_, returned));
  if (exit_) {
    put_ms(line, "model_free_ms", exit_->model_free_ms);
    line += strf(" model_frees=%llu", static_cast<unsigned long long>(exit_->model_frees));
    line += strf(" model_freed_mb=%.1f", std::max(exit_->model_freed_mb, 0.0));
  }
  if (os_after_free_) {
    line += strf(" os_local_after_free_mb=%.1f", std::max(os_after_free_->local_mb, 0.0));
    line += strf(" os_shared_after_free_mb=%.1f", std::max(os_after_free_->shared_mb, 0.0));
  }
  return line;
}

std::string JobTrace::device_line() const {
  json::Writer w(false);
  w.begin_object();
  if (timeline_.empty()) {
    w.key("counted").value(false);
  } else {
    double peak = 0.0;
    bool any_os = false;
    for (const Sample& s : timeline_) {
      peak = std::max(peak, s.peak_mb);
      any_os = any_os || s.os.has_value();
    }
    w.key("counted").value(true);
    w.key("samples").value(static_cast<std::uint64_t>(timeline_.size()));
    w.key("peak_mb").raw(json_number(rounded(peak, 10.0)));
    w.key("os").value(any_os);
    if (!adapter_.empty()) w.key("adapter").value(adapter_);
    w.key("timeline").begin_array();
    for (const Sample& s : timeline_) {
      w.begin_array();
      w.raw(json_number(rounded(s.t_s, 1000.0)));
      w.value(s.phase);
      w.value(static_cast<std::uint64_t>(s.step));
      w.raw(json_number(rounded(s.live_mb, 10.0)));
      if (s.os) {
        w.raw(json_number(rounded(std::max(s.os->local_mb, 0.0), 10.0)));
        w.raw(json_number(rounded(std::max(s.os->local_budget_mb, 0.0), 10.0)));
        w.raw(json_number(rounded(std::max(s.os->shared_mb, 0.0), 10.0)));
      }
      w.end_array();
    }
    w.end_array();
  }
  w.end_object();
  return "job " + job_id_ + " device_memory " + w.str();
}

}  // namespace zethus::ipc
