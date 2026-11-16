// The launch contract of the NVFP4 decode code object (zethus_nvfp4_kernels.hip): the grids and block sizes
// the host runner uses, and the layout native/formats/src/nvfp4.cpp and the kernel agree on.
#pragma once

#include <cstdint>

namespace zethus::nvfp4 {

inline constexpr std::uint32_t kGroup = 16;        // values that share one block scale
inline constexpr std::uint32_t kTileRows = 128;    // rows of one scale tile
inline constexpr std::uint32_t kTileGroups = 4;    // groups of one scale tile (64 values)
inline constexpr std::uint32_t kDecodeThreads = 256;

// The grid of one decode, matching the three-dimensional launch in zethus/hip/hip_context.hpp.
struct LaunchPlan {
  std::uint32_t blocks_x{0};  // one per output row
  std::uint32_t blocks_y{1};
  std::uint32_t blocks_z{1};
  std::uint32_t threads{kDecodeThreads};
  std::uint32_t shared_bytes{0};
};

constexpr LaunchPlan decode_plan(std::uint32_t out_features) noexcept {
  return LaunchPlan{out_features, 1u, 1u, kDecodeThreads, 0u};
}

inline constexpr const char* kDecodeKernel = "zethus_nvfp4_decode_rows";

}  // namespace zethus::nvfp4
