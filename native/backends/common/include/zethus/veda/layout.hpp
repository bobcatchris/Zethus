// The Veda tile layout, the permutation every Veda kernel walks: 128 permuted rows form one 3D tile of a span.
//
// This is the contract the released predictors and tile plans were trained against (ported from Miowtion's
// `miowtion/veda/tiling.py` through backend/engine/models/minimax_h3/veda/tiling.py), so it must not drift:
//
//   * A tile shape (t, h, w) with t * h * w = 128 cuts a span's (T, H, W) token grid into boxes. Box order is
//     (h-block, w-block, t-block), outer to inner; rows inside a box are t, h, w row-major, then the real rows are
//     stably compacted to the front. A tile's real rows are therefore always a prefix of length valid_count[tile],
//     which the kernels and the pooling rely on.
//   * Every other row (text, audio, untiled conditions) is "global": global rows are chunked into 128-row tiles in
//     sequence order, after the tiles of all spans.
//
// The host-side half of the native Veda module. It lives beside the backend kit until native/veda/ exists; the
// namespace and the include path are the ones it will keep.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::veda {

inline constexpr std::int64_t kTile = 128;

struct TileShape {
  std::int64_t t{0};
  std::int64_t h{0};
  std::int64_t w{0};
  bool valid() const noexcept { return t > 0 && h > 0 && w > 0 && t * h * w == kTile; }
};

// A span of packed rows [start, start + t*h*w), T/H/W row-major, tiled by shape. The last span of a layout is the
// target; the spans before it are references (keyframes, guide frames, reference images).
struct Span {
  std::int64_t start{0};
  std::int64_t t{0};
  std::int64_t h{0};
  std::int64_t w{0};
  TileShape shape;
  std::int64_t rows() const noexcept { return t * h * w; }
};

// One permutation of the packed sequence and its derived constants.
struct Layout {
  std::vector<std::int64_t> perm;         // n_tiles * 128 packed rows, -1 on padding
  std::vector<std::int64_t> gather;       // perm with padding redirected to row 0
  std::vector<std::int64_t> scatter;      // perm with padding redirected to row seq_len (the spare row out[S])
  std::vector<std::int32_t> valid_count;  // n_tiles real rows per tile (a prefix)
  std::int64_t n_video_tiles{0};          // tiles of all tiled spans (references first, then the target)
  std::int64_t n_ref_tiles{0};            // leading tiles of the reference spans
  std::int64_t n_global_tiles{0};         // trailing tiles of the rows no span covers
  std::int64_t ref_tokens{0};
  std::int64_t target_tokens{0};
  std::int64_t seq_len{0};

  std::int64_t n_tiles() const noexcept { return n_video_tiles + n_global_tiles; }
  std::int64_t num_slots() const noexcept { return n_tiles() * kTile; }
};

// Builds the permutation. Every row outside the spans is global; the spans must be in packed order, must not overlap
// and must fit in seq_len (InvalidArgument otherwise, naming the span).
Result<Layout> build_layout(const std::vector<Span>& spans, std::int64_t seq_len);

// The rows of a tile that are real, for a shape and a span (the prefix length).
std::int64_t span_rows(const Span& span) noexcept;

}  // namespace zethus::veda
