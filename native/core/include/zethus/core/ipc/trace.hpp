// What one family job says about its own end and about the device's memory, as the two lines the core writes to its log (Z-267, Z-268).
//
// The lines are for a reader who has the log and nothing else (a session's core_stderr.log): the first says how the job's exit was spent, the second what
// the plugin held on the device at each phase boundary and after each denoise step. Neither changes what a job does or the order of its events. The facts
// come from the pipeline's read-only callbacks (ltx25::PipelineCallbacks::exit, ::device_memory) and from the engine's own clock; the formatting lives
// here so that a test can hold it, with times it chose, to the grammar a reader parses.
//
//   job <id> exit kind=<completed|cancelled|failed> [key=value ...]
//       flag_to_seen_ms        the cancel was raised -> the first poll of the flag that said yes
//       seen_to_returned_ms    that poll -> Ltx25PipelineRunner::run() returned (the unwind, the transformer's free included)
//       flag_to_returned_ms    the two together; the job's own cancel latency is this plus the time to publish the event
//       marker_to_returned_ms  the end_to_end phase marker -> run() returned (a completion's tail)
//       model_free_ms          the destructor of the job's transformer: every device buffer it held given back
//       model_frees            the releases it made
//       model_freed_mb         the bytes those releases returned
//       os_local_after_free_mb, os_shared_after_free_mb
//                              what the operating system says the process holds on the card and in shared GPU memory once the transformer is freed
//                              (os_gpu_memory.hpp): memory that is still there after every device buffer was returned is not the plugin's
//   A key whose fact the job did not produce is left out, never zero.
//
//   job <id> device_memory {"counted":true,"samples":N,"peak_mb":P,"os":<bool>,["adapter":"<name>",]"timeline":[[t_s,"phase",step,live_mb[,os_local_mb,os_budget_mb,os_shared_mb]],...]}
//   job <id> device_memory {"counted":false}
//       a plugin that does not count the device memory it holds says so, and the timeline is not faked. The three trailing numbers of a row are the
//       operating system's reading taken at the same moment as the plugin's (the card's share the process holds, the budget the system grants it there,
//       and the shared GPU memory it holds); a row without them had no reading, and "os" says whether any row has.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/ipc/os_gpu_memory.hpp"
#include "zethus/core/ltx25_pipeline.hpp"

namespace zethus::ipc {

class JobTrace {
 public:
  using Clock = std::chrono::steady_clock;

  explicit JobTrace(std::string job_id) : job_id_(std::move(job_id)) {}
  JobTrace(const JobTrace&) = delete;
  JobTrace& operator=(const JobTrace&) = delete;

  // As the pipeline reports them. phase(), device_sample() and exited() are called from the job's thread; cancel_seen() from whichever thread polls the
  // flag, and only its first call counts. `os` is the operating system's reading taken at the same moment (nullopt where there is none): for exited(),
  // the one taken after the transformer was freed.
  void phase(std::string_view name, Clock::time_point at);
  void device_sample(const ltx25::DeviceMemorySample& sample, std::optional<OsGpuMemory> os = std::nullopt);
  void exited(const ltx25::PipelineExit& exit, std::optional<OsGpuMemory> os = std::nullopt);
  void cancel_seen(Clock::time_point at) noexcept;
  // The adapter the operating system's readings are for.
  void adapter(std::string name) { adapter_ = std::move(name); }

  // The exit line. `returned` is when run() returned; `flagged` is when the cancel was raised, for a cancelled job.
  std::string exit_line(std::string_view kind, Clock::time_point returned, std::optional<Clock::time_point> flagged) const;
  // The device-memory line.
  std::string device_line() const;

  std::size_t samples() const noexcept { return timeline_.size(); }

 private:
  struct Sample {
    double t_s{0.0};
    std::string phase;
    std::uint32_t step{0};
    double live_mb{0.0};
    double peak_mb{0.0};
    std::optional<OsGpuMemory> os;
  };

  static constexpr std::int64_t kUnset = INT64_MIN;

  std::string job_id_;
  std::optional<Clock::time_point> end_marker_;
  std::optional<ltx25::PipelineExit> exit_;
  std::optional<OsGpuMemory> os_after_free_;
  std::string adapter_;
  std::vector<Sample> timeline_;
  std::atomic<std::int64_t> seen_ns_{kUnset};  // Clock ticks, nanoseconds since the clock's epoch
};

}  // namespace zethus::ipc
