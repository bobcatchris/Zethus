// The launch contract of the Veda tile-order code object (zethus_veda_kernels.hip): the grids and block sizes the host
// runner uses. The kernels take no dynamic shared memory. Nothing here includes a vendor header, so it is safe in a
// device compile.
//
// The operations are ABI 1.5's GATHER_TILES, SCATTER_TILES and TRIP_POOL; their definitions are in
// native/abi/include/zethus/abi/backend.h and their buffers are the ones zethus/veda/layout.hpp produces.
#pragma once

#include <cstdint>

namespace zethus::veda {

inline constexpr std::uint32_t kCopyThreads = 256;  // gather / scatter: one block per slot

struct LaunchPlan {
  std::uint32_t blocks_x{0};
  std::uint32_t blocks_y{1};
  std::uint32_t threads{kCopyThreads};
};

// One block per slot, the covered row (heads * 128 bf16) copied by the block.
constexpr LaunchPlan gather_plan(std::int64_t slots) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(slots), 1u, kCopyThreads};
}

constexpr LaunchPlan scatter_plan(std::int64_t slots) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(slots), 1u, kCopyThreads};
}

// One block per (tile, head), one thread per channel.
constexpr LaunchPlan trip_pool_plan(std::int64_t video_tiles, std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(video_tiles), static_cast<std::uint32_t>(heads), 128u};
}

}  // namespace zethus::veda
