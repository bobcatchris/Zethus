#include "zethus/core/vsa_layout.hpp"

#include <algorithm>
#include <cmath>

#include "zethus/runtime/strutil.hpp"

namespace zethus::vsa {
namespace {

// The box of one tile: frames x height x width of tokens, and the tile's rows are those of one box.
struct BoxShape {
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};
};

bool box_shape(std::uint32_t tile, BoxShape& out) noexcept {
  if (tile == kTile64) {
    out = {4, 4, 4};
    return true;
  }
  if (tile == kTile128) {
    out = {4, 4, 8};
    return true;
  }
  return false;
}

std::uint32_t ceil_div(std::uint32_t value, std::uint32_t by) noexcept { return (value + by - 1) / by; }

// The engine's _grid_tiles: the rows of a (frames, height, width) grid that starts at packed row `start`, boxed by the tile's shape, boxes
// in frame, height, width order and rows in a box in the same order, the real rows first. Appended to `perm`; returns the box count.
std::uint32_t append_grid_tiles(std::vector<std::int32_t>& perm, const VideoRegion& region, std::uint32_t tile, const BoxShape& box) {
  const std::uint32_t boxes_t = ceil_div(region.frames, box.frames);
  const std::uint32_t boxes_h = ceil_div(region.height, box.height);
  const std::uint32_t boxes_w = ceil_div(region.width, box.width);
  const std::uint64_t plane = static_cast<std::uint64_t>(region.height) * region.width;
  for (std::uint32_t bt = 0; bt < boxes_t; ++bt) {
    for (std::uint32_t bh = 0; bh < boxes_h; ++bh) {
      for (std::uint32_t bw = 0; bw < boxes_w; ++bw) {
        std::uint32_t placed = 0;
        for (std::uint32_t dt = 0; dt < box.frames; ++dt) {
          const std::uint32_t t = bt * box.frames + dt;
          if (t >= region.frames) continue;
          for (std::uint32_t dh = 0; dh < box.height; ++dh) {
            const std::uint32_t h = bh * box.height + dh;
            if (h >= region.height) continue;
            for (std::uint32_t dw = 0; dw < box.width; ++dw) {
              const std::uint32_t w = bw * box.width + dw;
              if (w >= region.width) continue;
              perm.push_back(static_cast<std::int32_t>(region.start + t * plane + static_cast<std::uint64_t>(h) * region.width + w));
              ++placed;
            }
          }
        }
        for (; placed < tile; ++placed) perm.push_back(-1);
      }
    }
  }
  return boxes_t * boxes_h * boxes_w;
}

}  // namespace

std::uint32_t TileLayout::n_video_tiles() const noexcept {
  std::uint32_t total = 0;
  for (const Region& region : regions) total += region.stop - region.start;
  return total;
}

std::uint32_t TileLayout::keep_total() const noexcept {
  std::uint32_t total = 0;
  for (const Region& region : regions) total += region.keep;
  return total;
}

std::uint32_t keep_count(double sparsity, std::uint32_t tiles) noexcept {
  // max(1, min(ceil((1.0 - sparsity) * tiles), tiles)), the product taken in float64 as Python does
  const double wanted = std::ceil((1.0 - sparsity) * static_cast<double>(tiles));
  const double capped = std::min(wanted, static_cast<double>(tiles));
  return static_cast<std::uint32_t>(std::max(1.0, capped));
}

Result<TileLayout> build_tile_layout(std::uint32_t seq_len, std::span<const RowSpan> dense_spans, std::span<const VideoRegion> video_regions,
                                     std::uint32_t tile, double sparsity, double ref_keep_rate) {
  BoxShape box;
  if (!box_shape(tile, box)) {
    return make_error(Errc::InvalidArgument, strf("VSA layout: tiles of %u rows are not supported, the engine has box shapes for %u and %u", tile,
                                                  kTile64, kTile128));
  }
  if (!std::isfinite(sparsity) || !std::isfinite(ref_keep_rate)) {
    return make_error(Errc::InvalidArgument, "VSA layout: the sparsity and the reference keep rate must be finite");
  }

  TileLayout layout;
  layout.tile = tile;
  layout.seq_len = seq_len;
  std::vector<std::int32_t>& perm = layout.perm;

  for (const RowSpan& span : dense_spans) {
    if (span.stop < span.start || span.stop > seq_len) {
      return make_error(Errc::InvalidArgument, strf("VSA layout: the dense span [%u, %u) is not inside the %u-row sequence", span.start,
                                                    span.stop, seq_len));
    }
    const std::uint32_t rows = span.stop - span.start;
    const std::uint32_t tiles = ceil_div(rows, tile);
    for (std::uint32_t r = 0; r < tiles * tile; ++r) {
      perm.push_back(r < rows ? static_cast<std::int32_t>(span.start + r) : -1);
    }
  }
  layout.n_prefix_tiles = static_cast<std::uint32_t>(perm.size() / tile);

  std::uint32_t cursor = layout.n_prefix_tiles;
  for (std::size_t index = 0; index < video_regions.size(); ++index) {
    const VideoRegion& region = video_regions[index];
    if (region.frames == 0 || region.height == 0 || region.width == 0) {
      return make_error(Errc::InvalidArgument, strf("VSA layout: the video region at row %u has an empty grid %u x %u x %u", region.start,
                                                    region.frames, region.height, region.width));
    }
    if (static_cast<std::uint64_t>(region.start) + region.rows() > seq_len) {
      return make_error(Errc::InvalidArgument, strf("VSA video region at row %u with grid (%u, %u, %u) exceeds the %u-row sequence", region.start,
                                                    region.frames, region.height, region.width, seq_len));
    }
    const std::uint32_t boxes = append_grid_tiles(perm, region, tile, box);
    const bool last = index + 1 == video_regions.size();
    layout.regions.push_back({cursor, cursor + boxes, keep_count(last ? sparsity : 1.0 - ref_keep_rate, boxes)});
    cursor += boxes;
  }

  const std::size_t tiles = perm.size() / tile;
  layout.valid_count.assign(tiles, 0);
  layout.block_valid.assign(perm.size() / kBlock, 0);
  std::uint64_t real = 0;
  for (std::size_t slot = 0; slot < perm.size(); ++slot) {
    if (perm[slot] < 0) continue;
    ++real;
    ++layout.valid_count[slot / tile];
    ++layout.block_valid[slot / kBlock];
  }
  if (real != seq_len) {
    return make_error(Errc::InvalidArgument, strf("VSA layout: the dense spans and video regions must cover every packed row exactly once "
                                                  "(they hold %llu rows, the sequence has %u)",
                                                  static_cast<unsigned long long>(real), seq_len));
  }
  return layout;
}

JobSpans job_spans(const h3::PackedLayout& layout, const h3::VedaLayout& veda) {
  JobSpans out;
  const auto dense = [&out](std::uint32_t first, std::uint32_t rows) {
    if (rows > 0) out.dense.push_back({first, first + rows});
  };
  dense(0, layout.text_rows);
  dense(layout.condition_video_start, layout.condition_video_rows);
  dense(layout.audio_start, layout.audio_rows);
  out.regions.push_back({veda.target.first, veda.target.frames, veda.target.height, veda.target.width});
  return out;
}

}  // namespace zethus::vsa
