// What the operating system's video memory manager says this process holds on the GPU (Z-268): the figures behind Task Manager's "Dedicated GPU memory"
// and "Shared GPU memory" columns for this one process, and the budget the system grants it on the card.
//
// The plugin counts the device buffers it was asked for (ABI 1.16). This is the other side of the same ledger, read at the same moment, so that two
// questions about the core's shared GPU memory have an answer in one run instead of an inference:
//
//   - the plugin's count rises and the card's share (local_mb) does not: the allocations were placed in system memory, the card could not hold them
//     (watch local_mb against local_budget_mb: the manager moves allocations out when the process is over its budget);
//   - shared_mb rises while the plugin's count stays flat: memory the plugin never asked for (the driver's or the runtime's own workspace).
//
// A reader never touches the device and never allocates on it: it asks the system about this process. Reading costs microseconds.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace zethus::ipc {

struct OsGpuMemory {
  double local_mb{0.0};         // this process's memory on the card
  double local_budget_mb{0.0};  // what the system lets it hold there at this moment
  double shared_mb{0.0};        // this process's memory in system memory that the GPU reaches (the guard's "shared" figure)
};

// Bytes (as the system counts) to the megabytes (MiB) the core's logs and receipts use everywhere.
OsGpuMemory os_gpu_memory_from_bytes(std::uint64_t local_bytes, std::uint64_t local_budget_bytes, std::uint64_t shared_bytes) noexcept;

class OsGpuMemoryReader {
 public:
  virtual ~OsGpuMemoryReader() = default;

  // The adapter the figures are for, by its own name.
  virtual std::string adapter() const = 0;
  // One reading; nullopt when the system does not answer.
  virtual std::optional<OsGpuMemory> read() = 0;

  // The reader for the machine's own adapter (of the hardware ones, the one with the most dedicated memory). nullptr where the platform has none: not
  // Windows, no adapter, a driver that does not answer. Never throws.
  static std::unique_ptr<OsGpuMemoryReader> open();
};

}  // namespace zethus::ipc
