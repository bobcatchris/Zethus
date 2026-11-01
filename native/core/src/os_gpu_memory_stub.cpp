// Platforms without the Windows video memory manager's per-process accounting: no reader, and the core says so in its log.
#include "zethus/core/ipc/os_gpu_memory.hpp"

namespace zethus::ipc {

std::unique_ptr<OsGpuMemoryReader> OsGpuMemoryReader::open() { return nullptr; }

}  // namespace zethus::ipc
