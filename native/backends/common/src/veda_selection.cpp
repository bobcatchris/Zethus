// The Veda selection rules. See zethus/veda/selection.hpp and backend/engine/models/minimax_h3/veda/selection.py.
#include "zethus/veda/selection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::veda {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kPosInf = std::numeric_limits<float>::infinity();

// (k_lo, k_hi, frac): the deterministic part of the budget, the ceiling for the Bresenham step and the fraction.
struct Split {
  std::int64_t lo{0};
  std::int64_t hi{0};
  double frac{0.0};
};

Split split_budget(double budget, std::int64_t n_cols) {
  if (budget >= static_cast<double>(n_cols)) return Split{n_cols, n_cols, 0.0};
  const std::int64_t lo = std::min<std::int64_t>(std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(budget))), n_cols);
  const double clamped = std::min(std::max(budget - static_cast<double>(lo), 0.0), 1.0);
  // Rounded to 12 decimals, as the engine does: 2.3 - 2 must be 0.3 and not 0.2999999999999998, which would drop one
  // extra tile every 1 / frac rows.
  const double frac = std::round(clamped * 1e12) / 1e12;
  return Split{lo, std::min<std::int64_t>(lo + 1, n_cols), frac};
}

// floor((row + 1) * frac) > floor(row * frac): the engine's Bresenham spread of the fractional tile.
bool bresenham_extra(std::int64_t row, double frac) {
  const double here = std::floor(static_cast<double>(row) * frac);
  const double next = std::floor(static_cast<double>(row + 1) * frac);
  return next > here;
}

// One row of one block: the kept columns, ascending.
std::vector<std::int32_t> decide_row(const float* row_scores, std::int64_t n_cols, std::int64_t query_row, std::int64_t block_start,
                                     const Budget& budget, std::int64_t real_tokens, const std::uint8_t* kv) {
  std::vector<std::int32_t> kept;
  if (budget.keeps_all()) {
    for (std::int64_t col = 0; col < n_cols; ++col) {
      const std::int64_t tile = block_start + col;
      if (kv[tile] != 0) kept.push_back(static_cast<std::int32_t>(tile));
    }
    return kept;
  }
  const double per_row = budget.per_row(real_tokens, n_cols);
  const Split split = split_budget(per_row, n_cols);
  // Rule 5: a query tile always keeps its own key tile, and it consumes budget.
  const bool own = query_row >= block_start && query_row < block_start + n_cols;
  std::vector<std::pair<float, std::int32_t>> scored;
  scored.reserve(static_cast<std::size_t>(n_cols));
  for (std::int64_t col = 0; col < n_cols; ++col) {
    const std::int64_t tile = block_start + col;
    float value = row_scores[tile];  // row_scores indexes the whole video row; the block is a column range of it
    if (kv[tile] == 0) value = kNegInf;  // rule 6: an empty key tile is never selected
    if (own && tile == query_row) value = kPosInf;
    scored.emplace_back(value, static_cast<std::int32_t>(tile));
  }
  // Descending score; equal scores keep the lower column first (the generation order is ascending already).
  std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  const std::int64_t allowed = split.lo + (bresenham_extra(query_row, split.frac) ? 1 : 0);
  for (std::int64_t rank = 0; rank < split.hi && rank < allowed; ++rank) {
    const auto& entry = scored[static_cast<std::size_t>(rank)];
    if (entry.first == kNegInf) break;
    kept.push_back(entry.second);
  }
  return kept;
}

}  // namespace

Budget Budget::of_ratio(double ratio) {
  Budget budget;
  budget.ratio = ratio;
  return budget;
}

Budget Budget::of_tiles(double tiles) {
  Budget budget;
  budget.tiles = tiles;
  budget.by_tiles = true;
  return budget;
}

double Budget::per_row(std::int64_t real_tokens, std::int64_t n_cols) const noexcept {
  if (by_tiles) return tiles;
  const std::int64_t n_ideal = (real_tokens + kTile - 1) / kTile;
  return ratio * static_cast<double>(n_ideal * n_ideal) / static_cast<double>(n_cols);
}

std::vector<ColumnBlock> column_blocks(const Layout& layout, const Budget& generated, const Budget& reference) {
  std::vector<ColumnBlock> blocks;
  if (layout.n_ref_tiles > 0) {
    ColumnBlock refs;
    refs.start = 0;
    refs.stop = layout.n_ref_tiles;
    refs.budget = reference;
    refs.real_tokens = layout.ref_tokens;
    blocks.push_back(refs);
  }
  ColumnBlock target;
  target.start = layout.n_ref_tiles;
  target.stop = layout.n_video_tiles;
  target.budget = generated;
  target.real_tokens = layout.target_tokens;
  blocks.push_back(target);
  return blocks;
}

std::vector<std::int32_t> Selection::at(std::int64_t head, std::int64_t row) const {
  std::vector<std::int32_t> out;
  const std::int64_t n = count[static_cast<std::size_t>(head * tiles + row)];
  const std::int64_t base = (head * tiles + row) * tiles;
  for (std::int64_t i = 0; i < n; ++i) out.push_back(index[static_cast<std::size_t>(base + i)]);
  return out;
}

Result<Selection> select(const float* scores, std::int64_t heads, const Layout& layout, const std::vector<ColumnBlock>& blocks) {
  if (scores == nullptr) return make_error(Errc::InvalidArgument, "veda selection: the scores are null");
  if (heads <= 0) return make_error(Errc::InvalidArgument, strf("veda selection: heads is %lld", static_cast<long long>(heads)));
  if (layout.n_tiles() <= 0) return make_error(Errc::InvalidArgument, "veda selection: the layout has no tiles");
  if (static_cast<std::size_t>(layout.valid_count.size()) != static_cast<std::size_t>(layout.n_tiles())) {
    return make_error(Errc::InvalidArgument, "veda selection: the layout's valid counts do not cover its tiles");
  }
  std::vector<std::uint8_t> kv(static_cast<std::size_t>(layout.n_tiles()));
  for (std::int64_t tile = 0; tile < layout.n_tiles(); ++tile) {
    kv[static_cast<std::size_t>(tile)] = layout.valid_count[static_cast<std::size_t>(tile)] > 0 ? 1 : 0;
  }

  Selection selection;
  selection.heads = heads;
  selection.tiles = layout.n_tiles();
  selection.index.assign(static_cast<std::size_t>(heads * layout.n_tiles() * layout.n_tiles()), 0);
  selection.count.assign(static_cast<std::size_t>(heads * layout.n_tiles()), 0);
  const std::int64_t n_video = layout.n_video_tiles;

  for (std::int64_t head = 0; head < heads; ++head) {
    const float* head_scores = scores + head * n_video * n_video;
    for (std::int64_t row = 0; row < layout.n_tiles(); ++row) {
      std::vector<std::int32_t> kept;
      if (row >= n_video) {
        // Rule 1: a global query tile sees every tile with a real row.
        for (std::int64_t tile = 0; tile < layout.n_tiles(); ++tile) {
          if (kv[static_cast<std::size_t>(tile)] != 0) kept.push_back(static_cast<std::int32_t>(tile));
        }
      } else {
        const float* row_scores = head_scores + row * n_video;
        for (const ColumnBlock& block : blocks) {
          std::vector<std::int32_t> decided = decide_row(row_scores, block.stop - block.start, row, block.start, block.budget,
                                                        block.real_tokens, kv.data());
          kept.insert(kept.end(), decided.begin(), decided.end());
        }
        // Rule 1: every video query tile also sees the global tiles.
        for (std::int64_t tile = n_video; tile < layout.n_tiles(); ++tile) {
          if (kv[static_cast<std::size_t>(tile)] != 0) kept.push_back(static_cast<std::int32_t>(tile));
        }
        std::sort(kept.begin(), kept.end());
        kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
      }
      const std::int64_t base = (head * layout.n_tiles() + row) * layout.n_tiles();
      for (std::size_t i = 0; i < kept.size() && i < static_cast<std::size_t>(layout.n_tiles()); ++i) {
        selection.index[static_cast<std::size_t>(base) + i] = kept[i];
      }
      selection.count[static_cast<std::size_t>(head * layout.n_tiles() + row)] = static_cast<std::int32_t>(kept.size());
    }
  }
  return selection;
}

}  // namespace zethus::veda
