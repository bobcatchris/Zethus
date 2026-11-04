// The attention operations as this repository's own kernels describe them: the Veda block-sparse selection
// (veda_sparse_rdna3.hip, and veda_sparse_rdna4.hip for the gfx12 matrix core) and the dense flash forward
// (flash_rdna3.hip, flash_rdna4.hip). ABI 1.4 defines both operations in zethus/abi/backend.h; this is the host-side
// and device-side model every implementation is written against. Both source pairs implement this model with the same
// launch contract (zethus_attn_args.h); they differ in the matrix core's lane layout only.
//
// Layout (the one the reference engine's preprocess produces, and the only one the kernels read):
//
//   Q, K, V, O : (rows, heads, 128) stored as bf16 (the dense forward also takes heads of 64: head_dim), `slot_stride` elements
//                between two consecutive rows. A row holds the heads one after the other, head_dim elements each: element (row r,
//                head h, channel d) is at r * slot_stride + h * head_dim + d. The real rows of a Veda tile are a prefix; the rest are zero padding.
//   Index      : int32, Veda only. Row (h, t) starts at h * index_head_stride + t * index_query_stride and holds the
//                key tiles query tile t of head h keeps, in ascending order.
//   Count      : int32 (heads, query_tiles), Veda only: how many entries of a row are used.
//   Valid      : int32 (query_tiles), Veda only: the real rows of every tile. A tile that is entirely padding never
//                appears in a list; a partially padded one is masked at its last real row.
//
// The dense flash forward is the same arithmetic over whole sequences: `batch` sequences, each with `query_rows`
// query rows and `key_rows` key and value rows, sequence b starting at row b * query_rows of q and out and at row
// b * key_rows of k and v. The Veda operation is self attention over one sequence, so it requires batch 1 and
// key_rows == query_rows.
//
// The scale is quoted in log2 units (the kernels work with exp2): qk_scale = LOG2E / sqrt(head_dim), computed by the
// caller in double and rounded to float32 once. The Veda Triton kernel this was proven against uses exactly that
// number, and the ABI passes it in the descriptor's scalar field.
#pragma once

#include <cstdint>

#include "zethus/runtime/result.hpp"

namespace zethus::backend {

// The geometry every implementation of the two operations is written for.
inline constexpr std::int64_t kAttnHeadDim = 128;
// ABI 1.17: the dense forward (FLASH_ATTN) is also written for heads of 64 channels, the video VAE's; the Veda operation is 128 only.
inline constexpr std::int64_t kAttnFlashNarrowHeadDim = 64;
inline constexpr std::int64_t kAttnTile = 128;          // rows per Veda tile
inline constexpr std::int64_t kAttnBlockN = 32;         // keys of one softmax/probability step
// 512, not 256, for the top of the FastH3 envelope: its clip runs to 10 s, which at 832x480 is about 266 query tiles
// (246 at 226 frames, 186 at 175), and a prefix query tile attends every tile, so its list is as long as the tile count.
// At 256 a 243-frame job was declined by name and fell back to the legacy route; the LDS the list costs is four bytes a
// kept tile (the descriptors), so the kernel's budget moved by about 4 KB of its 64.
inline constexpr std::int64_t kAttnMaxKeptTiles = 512;  // kept tiles per (head, query tile) the device list holds
inline constexpr std::int64_t kAttnMaxTiles = 512;      // query tiles of the Veda operation (ABI 1.4)

// The shape, the strides and the scale of one call. Everything is in elements, never bytes.
struct AttnGeometry {
  std::int64_t heads{0};
  std::int64_t query_rows{0};         // rows of q and out per sequence
  std::int64_t query_tiles{0};        // 128-row tiles: query_rows / 128 (Veda) or ceil(query_rows / 128) (flash)
  std::int64_t key_rows{0};           // rows of k and v per sequence; 0 means query_rows (self attention)
  std::int64_t batch{1};              // sequences; 1 for the Veda operation
  std::int64_t slot_stride{0};        // elements between row i and row i + 1 (>= heads * 128)
  std::int64_t index_head_stride{0};  // Veda: elements between two heads' selection rows
  std::int64_t index_query_stride{0}; // Veda: elements between two query tiles' selection rows
  float scale_log2e{0.0f};            // LOG2E / sqrt(head_dim)
  std::int32_t head_group{1};         // heads swept together per CTA group (the kernels' TLB ordering; 1 is always valid)
  std::int64_t head_dim{kAttnHeadDim};  // channels of one head: 128, or 64 for the dense forward (kAttnFlashNarrowHeadDim)
};

// The buffers of one call; all device (or host, for the reference) addresses. Q/K/V/O are bf16, Index/Count/Valid int32.
struct AttnTensors {
  const void* q{nullptr};
  const void* k{nullptr};
  const void* v{nullptr};
  void* out{nullptr};
  const void* index{nullptr};
  const void* count{nullptr};
  const void* valid{nullptr};
};

// Rows a side holds, and the elements its buffer spans (row 0 to the last row's last channel).
inline constexpr std::int64_t attn_key_rows(const AttnGeometry& g) noexcept { return g.key_rows > 0 ? g.key_rows : g.query_rows; }
inline constexpr std::int64_t attn_tensor_rows(const AttnGeometry& g) noexcept { return g.batch * g.query_rows; }
inline constexpr std::int64_t attn_key_tensor_rows(const AttnGeometry& g) noexcept { return g.batch * attn_key_rows(g); }
inline constexpr std::int64_t attn_row_elements(const AttnGeometry& g) noexcept { return g.heads * g.head_dim; }
inline constexpr std::int64_t attn_span(std::int64_t rows, std::int64_t stride, std::int64_t row_elements) noexcept {
  return (rows - 1) * stride + row_elements;
}

// Elements of the q/out and k/v tensors.
inline constexpr std::int64_t attention_query_elements(const AttnGeometry& g) noexcept {
  return attn_span(attn_tensor_rows(g), g.slot_stride, attn_row_elements(g));
}
inline constexpr std::int64_t attention_key_elements(const AttnGeometry& g) noexcept {
  return attn_span(attn_key_tensor_rows(g), g.slot_stride, attn_row_elements(g));
}

// Elements of the V^T transpose scratch the kernels read.
inline constexpr std::int64_t veda_v_transpose_elements(const AttnGeometry& g) noexcept {
  return g.heads * g.head_dim * g.query_rows;
}
inline constexpr std::int64_t flash_v_transpose_elements(const AttnGeometry& g) noexcept {
  const std::int64_t pad = (attn_key_rows(g) + 63) / 64 * 64;
  return g.batch * g.heads * g.head_dim * pad;
}

// Everything the kernels cannot index is refused rather than truncated: non-positive shapes, a row stride shorter
// than a head row, tiles that are not whole, a batch the operation does not have.
// Heads of 64 pass only where the caller says the operation takes them (the dense forward, ABI 1.17: `narrow_heads_ok`); the default is the
// geometry every implementation was written for, so a runner that never asked for the new width keeps refusing it by name.
Status attn_geometry_check(const AttnGeometry& g, bool narrow_heads_ok = false);

// The default scale in log2 units (LOG2E / sqrt(128)), as a float32: the value the ABI passes in scalar for an
// ordinary softmax attention, and the one the Triton kernel uses.
float attn_default_scale_log2e() noexcept;

// The same for another head width: LOG2E / sqrt(head_dim), as a float32 (the dense forward's 64-wide heads pass this).
float attn_scale_log2e(std::int64_t head_dim) noexcept;

}  // namespace zethus::backend
