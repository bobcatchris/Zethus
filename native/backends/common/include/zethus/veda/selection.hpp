// The Veda selection: which key tiles a query tile keeps, from the predictor's tile scores.
//
// The seven rules are backend/engine/models/minimax_h3/veda/selection.py's, ported one for one, because the released
// predictors were trained against them:
//
//   1. Global tiles are dense in both directions: every query tile sees every global key tile, and a global query tile
//      sees every tile.
//   2. Only the video -> video quadrant is sparse (top-k per query tile).
//   3. Ratio budgets are equal-kernel-cost: with n_ideal = ceil(real tokens / 128), a query tile keeps
//      ratio * n_ideal^2 / n_cols key tiles, so a padded tiling never gets a larger budget than an unpadded one.
//   4. The fractional part of a budget is spread by a Bresenham pattern over the query tile id, so the mean kept count
//      equals the budget exactly.
//   5. A query tile's own tile is forced in and consumes budget.
//   6. Empty key tiles are never selected.
//   7. The video columns split into a reference block [0, n_ref_tiles) and a generated block
//      [n_ref_tiles, n_video_tiles), each running its own top-k with its own budget.
//
// The result is the table op 18 takes: for every (head, query tile) the ascending key tile ids, and the count.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/runtime/result.hpp"
#include "zethus/veda/layout.hpp"

namespace zethus::veda {

// A keep budget of one column block: a keep ratio of the equal-cost budget (>= 1 keeps everything) or an absolute
// number of key tiles.
struct Budget {
  double ratio{0.0};
  double tiles{0.0};
  bool by_tiles{false};
  static Budget of_ratio(double ratio);
  static Budget of_tiles(double tiles);
  bool keeps_all() const noexcept { return !by_tiles && ratio >= 1.0; }
  // Tiles kept per query tile, before the fractional part is spread.
  double per_row(std::int64_t real_tokens, std::int64_t n_cols) const noexcept;
};

struct ColumnBlock {
  std::int64_t start{0};
  std::int64_t stop{0};
  Budget budget;
  std::int64_t real_tokens{0};
};

// The generated block, preceded by the reference block when the reference spans are tiled.
std::vector<ColumnBlock> column_blocks(const Layout& layout, const Budget& generated, const Budget& reference);

// The selection of one head group: [heads, n_tiles, n_tiles] ascending kept tile ids (entries past the count are 0)
// and [heads, n_tiles] counts.
struct Selection {
  std::vector<std::int32_t> index;
  std::vector<std::int32_t> count;
  std::int64_t heads{0};
  std::int64_t tiles{0};
  std::vector<std::int32_t> at(std::int64_t head, std::int64_t row) const;
};

// `scores` is [heads, n_video, n_video] float32 row-major: the score of every video query tile against every video key
// tile. Monotone in the predictor's own ordering; ties are broken by the lower column index, which the kernels never
// see because the table is ascending anyway.
Result<Selection> select(const float* scores, std::int64_t heads, const Layout& layout, const std::vector<ColumnBlock>& blocks);

}  // namespace zethus::veda
