// The tile layout of FastH3's VSA attention: which packed rows share a tile, which tiles a video query tile may keep, and how many.
//
// This is backend/engine/models/minimax_h3/vsa/tiling.py (build_tile_layout, keep_count) ported, and the few lines of VsaPolicy.begin_forward
// that turn a packed sequence into its arguments. The layout is the permutation the attention gathers its rows through:
//
//   [prefix tiles][region tiles]...   `tile` slots per tile, slot -> packed row (or -1 on a padding slot)
//
// The prefix holds the dense segments (the text, the keyframe rows, the conditioning and target audio), each chunked into tiles on its own
// in sequence order, so no tile mixes two segments. Every video region (a reference video, then the generated video last) has its
// (frames, height, width) token grid cut into boxes of the tile's shape, 4 x 4 x 4 for a 64-row tile and 4 x 4 x 8 for a 128-row tile,
// enumerated frame, height, width from the outer to the inner loop; the rows inside a box are in that same order, and a box at the grid's
// edge holds fewer rows. Real rows are compacted to the front of every tile (the engine's stable sort on the padding flag), so a tile's
// real rows are the prefix of length valid_count. The kernels work on blocks of kBlock rows (two per 128-row tile): block_valid counts the
// real rows of every block, and a tile's blocks are consecutive.
//
// Only the membership of a tile matters to the attention (what is pooled and selected together), not its number; the numbering here is
// the engine's, so that the test can compare the permutation itself and not only its effect.
//
// A region keeps `keep` tiles per video query tile: ceil((1 - sparsity) * tiles) for the generated video (FastH3: 0.9 -> a tenth), and the
// same formula at a sparsity of 1 - ref_keep_rate for a reference video, which is ceil(ref_keep_rate * tiles) up to the float64 rounding of
// 1 - (1 - ref_keep_rate), taken here in the engine's order so the two agree on every size.
//
// Pure host code, no state.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "zethus/core/h3_layout.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::vsa {

// Rows per kernel block: the query / key scale block and the key block of the sparse kernels.
inline constexpr std::uint32_t kBlock = 64;
// The tile sizes the engine has a box shape for.
inline constexpr std::uint32_t kTile64 = 64;
inline constexpr std::uint32_t kTile128 = 128;

// Rows [start, stop) of the packed sequence, a dense segment.
struct RowSpan {
  std::uint32_t start{0};
  std::uint32_t stop{0};
};

// A video region: the rows from `start` on are a frames x height x width grid of tokens (after the patches), frame outermost and width
// innermost. Regions come in sequence order, the generated video last.
struct VideoRegion {
  std::uint32_t start{0};
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};

  std::uint64_t rows() const noexcept { return static_cast<std::uint64_t>(frames) * height * width; }
};

// The tiles [start, stop) of one video region (numbered over the whole layout) and how many of them each video query tile keeps.
struct Region {
  std::uint32_t start{0};
  std::uint32_t stop{0};
  std::uint32_t keep{0};
};

struct TileLayout {
  std::vector<std::int32_t> perm;         // [n_tiles * tile]: the packed row of every slot, -1 on padding
  std::vector<std::int32_t> valid_count;  // [n_tiles]: real rows of every tile (a prefix of the tile)
  std::vector<std::int32_t> block_valid;  // [n_blocks]: real rows of every block of kBlock slots
  std::uint32_t tile{0};
  std::uint32_t n_prefix_tiles{0};
  std::uint32_t seq_len{0};
  std::vector<Region> regions;  // one per video region, the generated video last; their tiles follow the prefix tiles contiguously

  std::uint32_t n_video_tiles() const noexcept;
  std::uint32_t n_tiles() const noexcept { return n_prefix_tiles + n_video_tiles(); }
  std::uint32_t blocks_per_tile() const noexcept { return tile / kBlock; }
  std::uint32_t n_blocks() const noexcept { return n_tiles() * blocks_per_tile(); }
  std::uint64_t num_slots() const noexcept { return static_cast<std::uint64_t>(n_tiles()) * tile; }
  // Tiles one video query tile keeps over all the regions: the width of the selection that the kernels take.
  std::uint32_t keep_total() const noexcept;
};

// The tiles every query keeps at a sparsity out of `tiles`: max(1, min(ceil((1 - sparsity) * tiles), tiles)), FastVideo's compute_topk. The
// product is a float64, as in Python.
std::uint32_t keep_count(double sparsity, std::uint32_t tiles) noexcept;

// The layout of a packed sequence of `seq_len` rows. `dense_spans` are chunked into tiles one at a time, `video_regions` follow, and the
// two together must cover every row (Errc::InvalidArgument otherwise, as the engine's ValueError). `sparsity` is the generated video's
// (the last region's), `1 - ref_keep_rate` every other region's. `tile` is 64 or 128.
Result<TileLayout> build_tile_layout(std::uint32_t seq_len, std::span<const RowSpan> dense_spans, std::span<const VideoRegion> video_regions,
                                     std::uint32_t tile, double sparsity, double ref_keep_rate);

// What the engine's VsaPolicy.begin_forward hands build_tile_layout for a job: the dense spans of the packed layout (the text, the keyframe
// rows, the audio; a part with no rows is left out, as the engine's tuple filters it) and, as the one region, the target video grid at the
// end of the sequence. A job with reference videos has more regions and is not this port's (it stays on the legacy route).
struct JobSpans {
  std::vector<RowSpan> dense;
  std::vector<VideoRegion> regions;
};
JobSpans job_spans(const h3::PackedLayout& layout, const h3::VedaLayout& veda);

}  // namespace zethus::vsa
