// The Veda tile plan table: which tile shape every (layer, head) uses on one target token grid, and which plan a grid
// gets. The plans ship inside the predictor bundle as JSON metadata, and `select` reproduces
// backend/engine/models/minimax_h3/veda/plans.py::PlanTable.select exactly: nearest aspect ratio, then nearest latent
// duration, then the least padding; a plan of another size still tiles any grid, it is just outside what the
// predictor was trained on, which `exact` reports.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"
#include "zethus/veda/layout.hpp"

namespace zethus::veda {

// Every power-of-two (t, h, w) triple with product 128, sorted.
const std::vector<TileShape>& all_shapes();

// The shape with the least padding on `grid` (the rule for tiled references in plans.py::least_padding_shape): among
// the shapes that fit, the fewest tiles, then the most cubic, then the lexicographic first; if none fits, all shapes.
TileShape least_padding_shape(const std::int64_t grid[3]);

// Tiles a shape needs for a grid (padded extents multiplied out and divided by 128).
std::int64_t tiles_of(const TileShape& shape, const std::int64_t grid[3]);

struct TilePlan {
  std::string name;                                  // e.g. "16x9_t37"
  std::int64_t grid[3]{0, 0, 0};                     // the target token grid it was searched on (T, H, W)
  std::vector<TileShape> shapes;                     // the distinct shapes its head_shape refers to
  std::vector<std::vector<std::int32_t>> head_shape;  // [layer][head] -> index into shapes
};

// One choice, owning its plan (a transposed candidate is a copy).
struct PlanChoice {
  TilePlan plan;
  bool exact{false};
  std::string how;
};

class PlanTable {
 public:
  // Parses the bundle's `plans` metadata: a JSON object of plan name -> {geometry, grid, shapes, head_shape}. The
  // engine parses the same text with json.loads and plans.TilePlan.from_json.
  static Result<PlanTable> parse(std::string_view plans_json);

  // Nearest aspect ratio, then nearest latent duration, then least padding. Never fails: the nearest plan is used.
  Result<PlanChoice> select(const std::int64_t grid[3]) const;

  const std::vector<TilePlan>& plans() const noexcept { return plans_; }

 private:
  std::vector<TilePlan> plans_;
};

// The heads of one layer that share a shape, in ascending head order of first appearance (plans.py::head_groups).
struct HeadGroup {
  TileShape shape;
  std::vector<std::int32_t> heads;
};
Result<std::vector<HeadGroup>> head_groups(const TilePlan& plan, std::int64_t layer);

}  // namespace zethus::veda
