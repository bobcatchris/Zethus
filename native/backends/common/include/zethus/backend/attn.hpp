// The attention operations as this repository's own kernels describe them: the Veda block-sparse selection
// (veda_sparse_rdna3.hip) and the dense flash forward (flash_rdna3.hip).
//
// Layout (the one the reference engine's preprocess produces, and the only one the kernels read):
//
//   Q, K, V, O : (slots, heads, 128) stored as bf16, slots = query_tiles * 128. The real rows of a tile are a
//                prefix; the remaining rows are zero and never read as output. `slot_stride` is the distance in
//                elements between two consecutive slots (heads * 128 for a contiguous tensor; the kernels only
//                ever step by one row, so a padded leading dimension is allowed).
//   Index      : int32 (heads, query_tiles, query_tiles). The first Count[h][q] entries of row (h, q) are the key
//                tiles query tile q keeps, in ascending order.
//   Count      : int32 (heads, query_tiles).
//   Valid      : int32 (query_tiles). Real rows of every tile. A tile that is entirely padding never appears in a
//                list; a partially padded tile is masked at its last real row.
//
// Both kernels are self attention: queries and keys come from the same (slots, heads, 128) tensor. The dense
// flash kernel is the same arithmetic with the key range given by the whole sequence rather than by a list.
//
// The scale is quoted in log2 units (the kernels work with exp2): qk_scale = LOG2E / sqrt(head_dim). The Veda
// Triton kernel this was proven against uses exactly that number.
#pragma once

#include <cstdint>

#include "zethus/runtime/result.hpp"

namespace zethus::backend {

// The geometry every implementation of the two operations is written for.
inline constexpr std::int64_t kAttnHeadDim = 128;
inline constexpr std::int64_t kAttnTile = 128;      // tokens per Veda tile
inline constexpr std::int64_t kAttnBlockN = 32;     // keys of one softmax/probability step
inline constexpr std::int64_t kAttnMaxKeptTiles = 256;  // kept tiles per (head, query tile) the device list holds

// The shape, the strides and the scale of one call. Everything is in elements, never bytes.
struct AttnGeometry {
  std::int64_t heads{0};
  std::int64_t query_tiles{0};        // slots = query_tiles * 128
  std::int64_t slot_stride{0};        // elements between slot i and slot i + 1 (>= heads * 128)
  std::int64_t index_head_stride{0};  // elements between two heads' selection rows
  std::int64_t index_query_stride{0}; // elements between two query tiles' selection rows
  float scale_log2e{0.0f};            // LOG2E / sqrt(128)
  std::int32_t head_group{1};         // heads swept together per CTA group (the kernels' TLB ordering; 1 is always valid)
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

// slots of the geometry.
inline constexpr std::int64_t attn_slots(const AttnGeometry& g) noexcept { return g.query_tiles * kAttnTile; }

// Elements of the V^T transpose scratch: the whole (heads, 128, slots) transposed copy the Veda kernel reads.
inline constexpr std::int64_t veda_v_transpose_elements(const AttnGeometry& g) noexcept {
  return g.heads * kAttnHeadDim * attn_slots(g);
}

// Elements of the dense flash kernel's V^T scratch: (heads, 128, slots rounded up to 64).
inline constexpr std::int64_t flash_v_transpose_elements(const AttnGeometry& g) noexcept {
  const std::int64_t slots = attn_slots(g);
  const std::int64_t pad = (slots + 63) / 64 * 64;
  return g.heads * kAttnHeadDim * pad;
}

// Everything the kernels cannot index is refused rather than truncated: non-positive shapes, a row stride shorter
// than a head row, or a geometry whose selection table cannot be addressed with the strides it declares.
Status attn_geometry_check(const AttnGeometry& g);

// The default scale in log2 units (LOG2E / sqrt(128)), as a float32.
float attn_default_scale_log2e() noexcept;

}  // namespace zethus::backend
