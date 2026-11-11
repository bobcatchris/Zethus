// Z-350, the wait alone, with a seeded child: no process is started. Each case is one of the shapes the mux can meet - an exit on the first
// check, an exit after a few, a child that never ends while a cancel arrives, and a child that never ends with a limit. The mutant (the
// cancel never asked, which is the unbounded wait this row is about) turns the third case's Cancelled into a TimedOut or a hang.
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

#include "zethus/core/process_wait.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::detail;

namespace {

ProcessWaitPolicy fast_policy(std::int64_t slice_ms = 1, std::int64_t limit_ms = 0) {
  ProcessWaitPolicy policy;
  policy.slice = std::chrono::milliseconds{slice_ms};
  policy.limit = std::chrono::milliseconds{limit_ms};
  return policy;
}

}  // namespace

ZT_TEST(process_wait, an_exit_on_the_first_check_costs_no_slice) {
  int asked = 0;
  const ProcessWaitResult result = wait_in_slices(
      [&asked]() -> std::optional<int> {
        ++asked;
        return 3;
      },
      nullptr, fast_policy());
  ZT_CHECK(result.end == ProcessWaitEnd::Exited);
  ZT_CHECK_EQ(result.exit_code, 3);
  ZT_CHECK_EQ(result.slices, std::uint32_t{0});
  ZT_CHECK_EQ(asked, 1);
}

ZT_TEST(process_wait, an_exit_after_a_few_slices_is_still_an_exit_with_its_code) {
  int checks = 0;
  const ProcessWaitResult result = wait_in_slices(
      [&checks]() -> std::optional<int> {
        ++checks;
        return checks >= 3 ? std::optional<int>{7} : std::nullopt;
      },
      nullptr, fast_policy());
  ZT_CHECK(result.end == ProcessWaitEnd::Exited);
  ZT_CHECK_EQ(result.exit_code, 7);
  ZT_CHECK(result.slices >= 2);
  ZT_CHECK(result.slices <= 4);
}

ZT_TEST(process_wait, a_wedged_child_stops_on_the_cancel_between_slices) {
  // The child never ends; the cancel says yes on its second ask, inside a wait bounded at 300 ms. A wait that does not ask the cancel
  // cannot return Cancelled, which is the mutant this case exists for (the unbounded wait of Z-350). The bound is what makes that mutant a
  // red case instead of a hang, and the latency below is what makes one sleep of the whole bound red too: a cancel read only after the
  // bound has been slept through takes the bound, not a slice.
  int asks = 0;
  bool cancelled = false;
  int polls = 0;
  const std::function<bool()> cancel = [&asks, &cancelled]() {
    cancelled = ++asks >= 2;
    return cancelled;
  };
  const ProcessWaitResult result = wait_in_slices(
      [&polls]() -> std::optional<int> {
        ++polls;
        return std::nullopt;  // wedged
      },
      &cancel, fast_policy(1, 300));
  ZT_CHECK(result.end == ProcessWaitEnd::Cancelled);
  ZT_CHECK(result.slices >= 1);   // it slept at least one slice before the cancel was seen
  ZT_CHECK(polls >= 2);
  ZT_CHECK(result.waited_ms >= 0.0);
  ZT_CHECK(result.waited_ms < 150.0);  // two 1 ms slices: a cancel read between slices costs a slice, not the whole 300 ms bound
}

ZT_TEST(process_wait, a_wedged_child_without_a_cancel_ends_at_the_limit) {
  const ProcessWaitPolicy policy = fast_policy(1, 20);
  const auto begun = std::chrono::steady_clock::now();
  const ProcessWaitResult result = wait_in_slices([]() -> std::optional<int> { return std::nullopt; }, nullptr, policy);
  const double took_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
  ZT_CHECK(result.end == ProcessWaitEnd::TimedOut);
  ZT_CHECK(took_ms >= 19.0);   // it waited the limit, not less
  ZT_CHECK(took_ms < 500.0);   // and not longer than the limit plus a slice's overshoot
}

ZT_TEST(process_wait, no_cancel_and_no_limit_is_the_old_unbounded_wait_and_still_returns_on_exit) {
  int checks = 0;
  const ProcessWaitResult result = wait_in_slices(
      [&checks]() -> std::optional<int> {
        return ++checks >= 4 ? std::optional<int>{0} : std::nullopt;
      },
      nullptr, fast_policy(1, 0));
  ZT_CHECK(result.end == ProcessWaitEnd::Exited);   // the old shape still works when the child does end
  ZT_CHECK_EQ(result.exit_code, 0);
}
