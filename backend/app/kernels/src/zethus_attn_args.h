// The launch contract of the two attention code objects: the arguments, the grids and the shared memory the host
// runner uses, written down once beside the kernels and checked against them at compile time.
//
// zethus_attn_entry.hip includes this header and static-asserts its own constants against it; zethus_attn_hip.cpp
// includes it to build the launches. Nothing here includes a vendor header, so it is safe in a device-only compile.
//
// Layout (also in native/backends/common/include/zethus/backend/attn.hpp, which is the host-side contract):
//
//   Q, K, V, O : (rows, heads, 128) bf16, slot_stride elements between two consecutive rows (the dense flash forward of the gfx12 image also takes
//                heads of 64: (rows, heads, 64), ABI 1.17)
//   Index      : int32, the first Count entries of a row ascending (Veda only)
//   Count      : int32 (heads, query tiles) (Veda only)
//   Valid      : int32 (query tiles): real rows of each tile (Veda only)
//   Vt scratch : bf16, heads * 128 * rows for Veda, batch * heads * head_dim * round_up(key rows, 64) for flash
//
// The kernels' own file comments are the authority on the arithmetic; this file only says how much of it runs.
#pragma once

#include <cstdint>

namespace zethus::attn {

// ---- the Veda block-sparse kernel (veda_sparse_rdna3.hip) ----------------------------------------
inline constexpr int kVedaTile = 128;      // tokens of one tile
inline constexpr int kVedaMaxList = 512;   // kept key tiles per (head, query tile) the LDS list holds
inline constexpr int kVedaBlockN = 32;     // keys of one softmax step
inline constexpr int kVedaMaxDesc = 2048;  // 32-key LDS tiles one CTA can walk, four per kept tile
inline constexpr int kVedaKStride = 272;   // K row stride in LDS, bytes
inline constexpr int kVedaVStride = 80;    // V^T row stride in LDS, bytes
inline constexpr int kVedaKBuf = kVedaBlockN * kVedaKStride;
inline constexpr int kVedaVBuf = 128 * kVedaVStride;
inline constexpr int kVedaHeadDim = 128;

// ---- the dense flash kernel (flash_rdna3.hip) ----------------------------------------------------
inline constexpr int kFlashTile = 128;
inline constexpr int kFlashBlockN = 32;
inline constexpr int kFlashHeadDim = 128;
inline constexpr int kFlashKStride = 272;
inline constexpr int kFlashVStride = kFlashBlockN * 2 + 16;  // 80
inline constexpr int kFlashKBuf = kFlashBlockN * kFlashKStride;
inline constexpr int kFlashVBuf = 128 * kFlashVStride;

// The dense forward for heads of 64 (flash_rdna4.hip only: the gfx12 image; the gfx11 pair has no such kernel). The same kernel at half the head
// width: the K row in LDS is one row of 64 bf16 and the 16-byte pad, the V^T tile has 64 rows.
inline constexpr int kFlashNarrowHeadDim = 64;
inline constexpr int kFlashNarrowKStride = kFlashNarrowHeadDim * 2 + 16;  // 144
inline constexpr int kFlashNarrowKBuf = kFlashBlockN * kFlashNarrowKStride;
inline constexpr int kFlashNarrowVBuf = kFlashNarrowHeadDim * kFlashVStride;

inline constexpr std::uint32_t kThreads = 256;

// Dynamic shared memory of each forward kernel, in bytes (the layouts above; the descriptor table and its count
// word follow the two V^T buffers in the Veda kernel).
inline constexpr std::uint32_t veda_shared_bytes() noexcept {
  return static_cast<std::uint32_t>(2 * kVedaKBuf + 2 * kVedaVBuf + (kVedaMaxDesc + 1) * 4);
}
inline constexpr std::uint32_t flash_shared_bytes() noexcept {
  return static_cast<std::uint32_t>(2 * kFlashKBuf + 2 * kFlashVBuf);
}
inline constexpr std::uint32_t flash_narrow_shared_bytes() noexcept {
  return static_cast<std::uint32_t>(2 * kFlashNarrowKBuf + 2 * kFlashNarrowVBuf);
}

// One launch of one kernel.
struct LaunchPlan {
  std::uint32_t blocks_x{0};
  std::uint32_t blocks_y{1};
  std::uint32_t threads{kThreads};
  std::uint32_t shared_bytes{0};
};

// V^T prepass of the self attention: one 64-row tile of one head per block (rows is a multiple of 128).
constexpr LaunchPlan veda_transpose_plan(std::int64_t rows, std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(rows / 64), static_cast<std::uint32_t>(heads), kThreads, 0};
}
// The forward: one CTA per (query tile, head), in the head-group order the kernel documents.
constexpr LaunchPlan veda_forward_plan(std::int64_t query_tiles, std::int64_t heads) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(query_tiles * heads), 1u, kThreads, veda_shared_bytes()};
}
// The dense flash V^T prepass: key_rows / 64 tiles of every (batch, head).
constexpr LaunchPlan flash_transpose_plan(std::int64_t key_rows, std::int64_t heads, std::int64_t batch) noexcept {
  const std::int64_t pad = (key_rows + 63) / 64 * 64;
  return LaunchPlan{static_cast<std::uint32_t>(pad / 64), static_cast<std::uint32_t>(batch * heads), kThreads, 0};
}
// The dense forward: one CTA per (query tile, head) of every sequence. head_dim picks the kernel (128, or 64 on the gfx12 image): the grid is the same,
// the shared memory is the width's.
constexpr LaunchPlan flash_forward_plan(std::int64_t query_tiles, std::int64_t heads, std::int64_t batch,
                                        std::int64_t head_dim = kFlashHeadDim) noexcept {
  return LaunchPlan{static_cast<std::uint32_t>(query_tiles * heads), static_cast<std::uint32_t>(batch), kThreads,
                    head_dim == kFlashNarrowHeadDim ? flash_narrow_shared_bytes() : flash_shared_bytes()};
}

}  // namespace zethus::attn
