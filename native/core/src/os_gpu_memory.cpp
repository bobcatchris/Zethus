#include "zethus/core/ipc/os_gpu_memory.hpp"

namespace zethus::ipc {

namespace {
constexpr double kMiB = 1024.0 * 1024.0;
}

OsGpuMemory os_gpu_memory_from_bytes(std::uint64_t local_bytes, std::uint64_t local_budget_bytes, std::uint64_t shared_bytes) noexcept {
  OsGpuMemory memory;
  memory.local_mb = static_cast<double>(local_bytes) / kMiB;
  memory.local_budget_mb = static_cast<double>(local_budget_bytes) / kMiB;
  memory.shared_mb = static_cast<double>(shared_bytes) / kMiB;
  return memory;
}

}  // namespace zethus::ipc
