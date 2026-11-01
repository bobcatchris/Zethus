// The operating system's account of this process's GPU memory (ipc/os_gpu_memory.hpp, Z-268): the unit conversion on any platform, and on a machine with an
// adapter the reader's own answer for a process that has put nothing on the card. Host code only: no device is created.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "zethus/core/ipc/os_gpu_memory.hpp"
#include "zt_test.hpp"

using namespace zethus::ipc;

ZT_TEST(os_gpu_memory, bytes_become_mebibytes_exactly) {
  const OsGpuMemory m = os_gpu_memory_from_bytes(std::uint64_t{17} << 30, std::uint64_t{22} << 30, std::uint64_t{1252} << 20);
  ZT_CHECK_NEAR(m.local_mb, 17.0 * 1024.0, 1e-9);
  ZT_CHECK_NEAR(m.local_budget_mb, 22.0 * 1024.0, 1e-9);
  ZT_CHECK_NEAR(m.shared_mb, 1252.0, 1e-9);
}

ZT_TEST(os_gpu_memory, each_figure_keeps_its_own_place) {
  // Three different values, so a reader that swapped two of them would show: usage, budget and shared are not interchangeable.
  const OsGpuMemory m = os_gpu_memory_from_bytes(std::uint64_t{3} << 20, std::uint64_t{5} << 20, std::uint64_t{7} << 20);
  ZT_CHECK_NEAR(m.local_mb, 3.0, 1e-9);
  ZT_CHECK_NEAR(m.local_budget_mb, 5.0, 1e-9);
  ZT_CHECK_NEAR(m.shared_mb, 7.0, 1e-9);
}

ZT_TEST(os_gpu_memory, a_process_that_has_put_nothing_on_the_card_holds_nothing_there) {
  std::unique_ptr<OsGpuMemoryReader> reader = OsGpuMemoryReader::open();
  if (!reader) ZT_SKIP("this machine has no adapter the system accounts memory for");
  ZT_CHECK(!reader->adapter().empty());
  const std::optional<OsGpuMemory> first = reader->read();
  ZT_REQUIRE(first.has_value());
  // This test never allocates on the device: whatever the system lets a process hold on the card is a budget, not usage.
  ZT_CHECK(first->local_budget_mb > 0.0);
  ZT_CHECK(first->local_mb >= 0.0);
  ZT_CHECK(first->shared_mb >= 0.0);
  ZT_CHECK(first->local_mb < first->local_budget_mb);
  ZT_CHECK(first->local_mb < 1024.0);
  ZT_CHECK(first->shared_mb < 1024.0);
  // Reading changes nothing: a second reading of an idle process is the first (to the megabyte).
  const std::optional<OsGpuMemory> second = reader->read();
  ZT_REQUIRE(second.has_value());
  ZT_CHECK_NEAR(second->local_mb, first->local_mb, 1.0);
  ZT_CHECK_NEAR(second->shared_mb, first->shared_mb, 1.0);
}
