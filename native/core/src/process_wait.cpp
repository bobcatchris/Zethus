// Z-350: see the header. A sliced wait: poll, ask the cancel, sleep one slice, repeat - so the longest a job can be blind to a cancel is
// one slice plus whatever one poll costs.
#include "zethus/core/process_wait.hpp"

#include <algorithm>
#include <thread>

namespace zethus::detail {

ProcessWaitResult wait_in_slices(const std::function<std::optional<int>()>& poll, const std::function<bool()>* cancel,
                                 const ProcessWaitPolicy& policy) {
  const auto begun = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&begun] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
  };
  ProcessWaitResult result;
  for (;;) {
    if (const std::optional<int> code = poll()) {
      result.end = ProcessWaitEnd::Exited;
      result.exit_code = *code;
      result.waited_ms = elapsed_ms();
      return result;
    }
    if (cancel != nullptr && (*cancel)()) {
      result.end = ProcessWaitEnd::Cancelled;
      result.waited_ms = elapsed_ms();
      return result;
    }
    if (policy.limit.count() > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begun) >= policy.limit) {
      result.end = ProcessWaitEnd::TimedOut;
      result.waited_ms = elapsed_ms();
      return result;
    }
    // The slice is the wait's own bound on blindness: never longer than the policy, never zero (a busy poll would starve the child).
    const auto slice = std::max<std::chrono::milliseconds>(policy.slice, std::chrono::milliseconds{1});
    std::this_thread::sleep_for(std::min(slice, std::chrono::milliseconds{policy.limit.count() > 0
                                                                             ? std::max<std::int64_t>(1, policy.limit.count())
                                                                             : slice.count()}));
    ++result.slices;
  }
}

}  // namespace zethus::detail
