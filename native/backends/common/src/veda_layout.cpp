// The Veda tile layout. See zethus/veda/layout.hpp for the rules and where they come from.
#include "zethus/veda/layout.hpp"

#include <algorithm>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::veda {
namespace {

std::int64_t round_up(std::int64_t value, std::int64_t by) noexcept { return (value + by - 1) / by * by; }

// The 128 packed rows of every tile of one span, box order (h-block, w-block, t-block), rows inside a box (t, h, w)
// row-major with the real rows stably compacted to the front (-1 padding at the tail).
void append_span_tiles(const Span& span, std::vector<std::int64_t>& out) {
  const TileShape& shape = span.shape;
  const std::int64_t tp = round_up(span.t, shape.t);
  const std::int64_t hp = round_up(span.h, shape.h);
  const std::int64_t wp = round_up(span.w, shape.w);
  std::vector<std::int64_t> tile;
  tile.reserve(kTile);
  for (std::int64_t hb = 0; hb < hp / shape.h; ++hb) {
    for (std::int64_t wb = 0; wb < wp / shape.w; ++wb) {
      for (std::int64_t tb = 0; tb < tp / shape.t; ++tb) {
        tile.clear();
        for (std::int64_t i = 0; i < shape.t; ++i) {
          for (std::int64_t j = 0; j < shape.h; ++j) {
            for (std::int64_t k = 0; k < shape.w; ++k) {
              const std::int64_t t = tb * shape.t + i;
              const std::int64_t h = hb * shape.h + j;
              const std::int64_t w = wb * shape.w + k;
              const bool real = t < span.t && h < span.h && w < span.w;
              tile.push_back(real ? span.start + (t * span.h + h) * span.w + w : -1);
            }
          }
        }
        std::stable_partition(tile.begin(), tile.end(), [](std::int64_t row) { return row >= 0; });
        out.insert(out.end(), tile.begin(), tile.end());
      }
    }
  }
}

}  // namespace

std::int64_t span_rows(const Span& span) noexcept { return span.rows(); }

Result<Layout> build_layout(const std::vector<Span>& spans, std::int64_t seq_len) {
  if (spans.empty()) return make_error(Errc::InvalidArgument, "veda layout: at least the target span must be tiled");
  if (seq_len < 0) return make_error(Errc::InvalidArgument, strf("veda layout: seq_len is %lld", static_cast<long long>(seq_len)));
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const Span& span = spans[i];
    if (!span.shape.valid()) {
      return make_error(Errc::InvalidArgument,
                        strf("veda layout: span %zu has tile shape %lldx%lldx%lld, which does not hold %lld rows", i,
                             static_cast<long long>(span.shape.t), static_cast<long long>(span.shape.h),
                             static_cast<long long>(span.shape.w), static_cast<long long>(kTile)));
    }
    if (span.t < 1 || span.h < 1 || span.w < 1) {
      return make_error(Errc::InvalidArgument,
                        strf("veda layout: span %zu has grid %lldx%lldx%lld", i, static_cast<long long>(span.t),
                             static_cast<long long>(span.h), static_cast<long long>(span.w)));
    }
  }

  std::vector<std::uint8_t> covered(static_cast<std::size_t>(seq_len), 0);
  std::int64_t prev_stop = 0;
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const Span& span = spans[i];
    if (span.start < prev_stop || span.start + span.rows() > seq_len) {
      return make_error(Errc::InvalidArgument, strf("veda layout: span %zu at row %lld over %lld rows overlaps the previous span (ends at %lld) "
                                                    "or exceeds %lld rows",
                                                    i, static_cast<long long>(span.start), static_cast<long long>(span.rows()),
                                                    static_cast<long long>(prev_stop), static_cast<long long>(seq_len)));
    }
    prev_stop = span.start + span.rows();
    for (std::int64_t row = span.start; row < prev_stop; ++row) covered[static_cast<std::size_t>(row)] = 1;
  }

  Layout layout;
  layout.seq_len = seq_len;
  layout.n_ref_tiles = 0;
  std::vector<std::int64_t> video;
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const std::int64_t before = static_cast<std::int64_t>(video.size()) / kTile;
    append_span_tiles(spans[i], video);
    if (i + 1 < spans.size()) {
      layout.ref_tokens += spans[i].rows();
      layout.n_ref_tiles += static_cast<std::int64_t>(video.size()) / kTile - before;
    } else {
      layout.target_tokens += spans[i].rows();
    }
  }
  layout.n_video_tiles = static_cast<std::int64_t>(video.size()) / kTile;

  std::vector<std::int64_t> global_rows;
  global_rows.reserve(static_cast<std::size_t>(seq_len));
  for (std::int64_t row = 0; row < seq_len; ++row) {
    if (covered[static_cast<std::size_t>(row)] == 0) global_rows.push_back(row);
  }
  layout.n_global_tiles = (static_cast<std::int64_t>(global_rows.size()) + kTile - 1) / kTile;
  std::vector<std::int64_t> global(static_cast<std::size_t>(layout.n_global_tiles * kTile), -1);
  for (std::size_t i = 0; i < global_rows.size(); ++i) global[i] = global_rows[i];

  layout.perm = std::move(video);
  layout.perm.insert(layout.perm.end(), global.begin(), global.end());
  if (static_cast<std::int64_t>(layout.perm.size()) != layout.n_tiles() * kTile) {
    return make_error(Errc::Internal, "veda layout: the permutation is not a whole number of tiles");
  }
  layout.valid_count.resize(static_cast<std::size_t>(layout.n_tiles()));
  layout.gather.resize(layout.perm.size());
  layout.scatter.resize(layout.perm.size());
  for (std::size_t i = 0; i < layout.perm.size(); ++i) {
    const std::int64_t row = layout.perm[i];
    layout.gather[i] = std::max<std::int64_t>(row, 0);
    layout.scatter[i] = row < 0 ? seq_len : row;
    if (row >= 0) ++layout.valid_count[static_cast<std::size_t>(i / kTile)];
  }
  return layout;
}

}  // namespace zethus::veda
