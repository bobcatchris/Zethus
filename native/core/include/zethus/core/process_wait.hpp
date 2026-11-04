// Z-350: a wait on a child process that ends in slices, so a cancel reaches it and a wedge cannot hold a job.
//
// The pipeline's mux (`run_program`) waited on ffmpeg with an unbounded wait: a cancel during the mux of a 721-frame job's raw frames
// waited for the program to end, and a wedged ffmpeg wedged the job. This is the wait alone, with no process in it, so a test seeds it:
// `poll` says whether the child has ended, `cancel` is asked between slices, and the caller keeps its own handle.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

namespace zethus::detail {

// How a sliced wait is run.
struct ProcessWaitPolicy {
  std::chrono::milliseconds slice{50};  // the longest one blocking check may take before the cancel is asked
  std::chrono::milliseconds limit{0};   // 0: no over-all limit; otherwise the wait gives up after it
};

// How it ended, and what it came to.
enum class ProcessWaitEnd : std::uint8_t {
  Exited,     // `poll` reported the exit code
  Cancelled,  // the cancel predicate said yes between two slices
  TimedOut,   // `limit` passed with the child still running
};

struct ProcessWaitResult {
  ProcessWaitEnd end{ProcessWaitEnd::Exited};
  int exit_code{0};        // meaningful only for Exited
  std::uint32_t slices{0}; // blocks the wait slept through (0 when the first check found the exit)
  double waited_ms{0.0};   // wall time the wait itself took
};

// Waits for `poll` to report the child's exit code (`std::nullopt` while it runs), asking `cancel` between slices (null: nothing to ask,
// which is what a job with no cancel predicate does) and giving up after `policy.limit` when that is not zero. A cancel or a limit ends
// the wait; it does not kill the child - the caller owns that, which is why this function never starts or ends a process.
ProcessWaitResult wait_in_slices(const std::function<std::optional<int>()>& poll, const std::function<bool()>* cancel,
                                 const ProcessWaitPolicy& policy = {});

}  // namespace zethus::detail
