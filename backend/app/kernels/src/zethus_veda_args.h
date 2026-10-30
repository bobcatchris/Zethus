// The launch contract of the Veda tile-order code object (zethus_veda_kernels.hip): the grids and block sizes the host
// runner uses. The kernels take no dynamic shared memory; the tile-score kernels declare their LDS tiles statically,
// so a launch of them still passes zero shared bytes. Nothing here includes a vendor header, so it is safe in a
// device compile.
//
// The operations are ABI 1.5's GATHER_TILES, SCATTER_TILES and TRIP_POOL and ABI 1.7's TILE_SCORES; their definitions
// are in native/abi/include/zethus/abi/backend.h and their buffers are the ones zethus/veda/layout.hpp produces.
#pragma once

#include <cstdint>

namespace zethus::veda {

inline constexpr std::uint32_t kCopyThreads = 256;  // gather / scatter: one block per slot
inline constexpr std::uint32_t kTileScoreThreads = 256;  // TILE_SCORES: the rotate and hat kernels' block size

struct LaunchPlan {
  std::uint32_t blocks_x{0};
  std::uint32_t blocks_y{1};
  std::uint32_t threads{kCopyThreads};
  // Three grid dimensions for the kernels that need them; every plan here is two-dimensional or shorter.
  std::uint32_t blocks_z{1};
};

// One block per slot, the covered row (heads * 128 bf16) copied by the block.
constexpr LaunchPlan gather_plan(std::int64_t slots) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(slots), 1u, kCopyThreads};
}

constexpr LaunchPlan scatter_plan(std::int64_t slots) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(slots), 1u, kCopyThreads};
}

// SCATTER_GATED (ABI 1.8) is the same shape of launch as SCATTER_TILES: one block per slot, a thread per element.
constexpr LaunchPlan scatter_gated_plan(std::int64_t slots) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(slots), 1u, kCopyThreads};
}

// One block per (tile, head), one thread per channel.
constexpr LaunchPlan trip_pool_plan(std::int64_t video_tiles, std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(video_tiles), static_cast<std::uint32_t>(heads), 128u};
}

// ---------------------------------------------------------------------------
// TILE_SCORES (ABI 1.7): three launches over the caller's buffers and one scratch the runner owns.

inline constexpr std::uint32_t kHeadDimWidth = 128;   // the predictor's head_dim
inline constexpr std::uint32_t kFeatureWidth = 384;   // the width TRIP_POOL writes, and TILE_SCORES' cols
inline constexpr std::uint32_t kOutputChunks = 4;     // 128 outputs in four chunks of 32, one per blockIdx.y

// The bytes of scratch a call needs, per side and summed over both sides: the rotated operands as bf16 (the exact part,
// computed once instead of once per output chunk) and the two hats as float32. 2560 bytes per row, so heads * tiles *
// 2560 in all (16.4 MiB at the production 56 x 120 tile count).
constexpr std::uint64_t tile_scores_scratch(std::int64_t heads, std::int64_t tiles) noexcept {
  const std::uint64_t rows = static_cast<std::uint64_t>(heads) * static_cast<std::uint64_t>(tiles);
  return rows * (2ull * kFeatureWidth * 2ull + 2ull * kHeadDimWidth * 4ull);
}

// One block per feature row (heads * tiles of one side).
constexpr LaunchPlan tile_rotate_plan(std::int64_t rows) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(rows), 1u, kTileScoreThreads};
}

// One block per (head, output chunk), launched once per side: the chunk's 32 weight rows stay in LDS while the block
// walks the head's tiles, so a head's whole projection is read once per block. The three grids of the call therefore
// stay two-dimensional; the query and key features are two separate ABI buffers, so a second grid dimension could not
// address them.
constexpr LaunchPlan tile_hat_plan(std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(heads), kOutputChunks, kTileScoreThreads};
}

// One block per (query tile, head), one thread per channel of the 128-term dot.
constexpr LaunchPlan tile_scores_plan(std::int64_t tiles, std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(tiles), static_cast<std::uint32_t>(heads), kHeadDimWidth};
}

}  // namespace zethus::veda
