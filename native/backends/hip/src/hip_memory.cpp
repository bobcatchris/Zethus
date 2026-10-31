// Z-242, the HIP half of ABI 1.16's device-memory counter: the plugin's own count of what it holds on the device for one context.
//
// Where it counts, and why that is the whole of it: every device byte this plugin asks the runtime for passes through
// `HipContext::allocate` (hipMalloc) and every byte it gives back through `HipContext::release` (hipFree) - there is no other
// `hipMalloc` in the backend (`vendor.cpp` only resolves the symbol). The op runners and the planners take their scratch through
// this context, so a plan's device scratch is counted here too. What is *not* counted, and the header says so: vendor library
// workspaces inside a GEMM call, and the pinned host staging ring, which is host memory.
#include "zethus/hip/hip_context.hpp"

#include <algorithm>

namespace zethus::hip {

void HipContext::count_allocated(std::uint64_t bytes) {
  live_bytes_ += bytes;
  peak_bytes_ = std::max(peak_bytes_, live_bytes_);
  ++allocations_;
}

void HipContext::count_released(std::uint64_t bytes) {
  // A release the runtime accepted but whose bytes we never counted would drive the total below zero; clamping is the honest
  // answer to a bookkeeping slip (and the kit refuses a live total below its own count anyway, so it cannot hide a leak).
  live_bytes_ = live_bytes_ >= bytes ? live_bytes_ - bytes : 0;
  ++frees_;
}

Result<backend::DeviceMemoryStats> HipContext::memory_stats() {
  backend::DeviceMemoryStats stats;
  stats.live_bytes = live_bytes_;
  stats.peak_bytes = peak_bytes_;
  stats.allocations = allocations_;
  stats.frees = frees_;
  return stats;
}

}  // namespace zethus::hip
