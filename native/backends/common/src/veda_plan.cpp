// The Veda tile plan table. See zethus/veda/plan.hpp for the rules and backend/engine/models/minimax_h3/veda/plans.py
// for the implementation they were ported from.
#include "zethus/veda/plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::veda {
namespace {

constexpr std::int64_t kPadded(std::int64_t extent, std::int64_t by) noexcept { return (extent + by - 1) / by * by; }

double aspect_of(const std::int64_t grid[3]) noexcept { return static_cast<double>(grid[2]) / static_cast<double>(grid[1]); }

double aspect_spread(const TileShape& s) noexcept {
  const std::int64_t low = std::min({s.t, s.h, s.w});
  const std::int64_t high = std::max({s.t, s.h, s.w});
  return static_cast<double>(high) / static_cast<double>(low);
}

TileShape parse_shape(std::string_view text) {
  std::int64_t values[3] = {0, 0, 0};
  std::size_t field = 0;
  for (std::size_t i = 0; i < text.size() && field < 3; ++i) {
    const char c = text[i];
    if (c == 'x' || c == 'X') {
      ++field;
    } else if (c >= '0' && c <= '9') {
      values[field] = values[field] * 10 + (c - '0');
    } else {
      break;
    }
  }
  return TileShape{values[0], values[1], values[2]};
}

}  // namespace

const std::vector<TileShape>& all_shapes() {
  static const std::vector<TileShape> shapes = [] {
    std::vector<TileShape> out;
    for (std::int64_t i = 0; i <= 7; ++i) {
      for (std::int64_t j = 0; j <= 7; ++j) {
        if (i + j > 7) continue;
        const std::int64_t t = std::int64_t{1} << i;
        const std::int64_t h = std::int64_t{1} << j;
        const std::int64_t w = std::int64_t{1} << (7 - i - j);
        out.push_back(TileShape{t, h, w});
      }
    }
    std::sort(out.begin(), out.end(), [](const TileShape& a, const TileShape& b) {
      if (a.t != b.t) return a.t < b.t;
      if (a.h != b.h) return a.h < b.h;
      return a.w < b.w;
    });
    return out;
  }();
  return shapes;
}

std::int64_t tiles_of(const TileShape& shape, const std::int64_t grid[3]) {
  return kPadded(grid[0], shape.t) * kPadded(grid[1], shape.h) * kPadded(grid[2], shape.w) / kTile;
}

TileShape least_padding_shape(const std::int64_t grid[3]) {
  const TileShape* best = nullptr;
  double best_spread = 0.0;
  std::int64_t best_tiles = 0;
  auto better = [&](const TileShape& shape, std::int64_t tiles) {
    if (best == nullptr) return true;
    if (tiles != best_tiles) return tiles < best_tiles;
    const double spread = aspect_spread(shape);
    if (spread != best_spread) return spread < best_spread;
    if (shape.t != best->t) return shape.t < best->t;
    if (shape.h != best->h) return shape.h < best->h;
    return shape.w < best->w;
  };
  for (const TileShape& shape : all_shapes()) {
    if (shape.t > grid[0] || shape.h > grid[1] || shape.w > grid[2]) continue;  // fits
    const std::int64_t tiles = tiles_of(shape, grid);
    if (better(shape, tiles)) {
      best = &shape;
      best_tiles = tiles;
      best_spread = aspect_spread(shape);
    }
  }
  if (best != nullptr) return *best;
  // Nothing fits (a grid smaller than 128 on an axis): the fewest tiles over all shapes, the engine's fallback.
  for (const TileShape& shape : all_shapes()) {
    const std::int64_t tiles = tiles_of(shape, grid);
    if (better(shape, tiles)) {
      best = &shape;
      best_tiles = tiles;
      best_spread = aspect_spread(shape);
    }
  }
  return *best;
}

Result<PlanTable> PlanTable::parse(std::string_view plans_json) {
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(plans_json);
  if (!parsed) return std::move(parsed).take_error();
  const zethus::json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "veda plans: the metadata is not a JSON object");
  PlanTable table;
  for (const zethus::json::Member& member : root.as_object()) {
    const zethus::json::Value& data = member.value;
    if (!data.is_object()) return make_error(Errc::Corrupt, strf("veda plans: '%s' is not an object", member.key.c_str()));
    const zethus::json::Value* geometry = data.find("geometry");
    const zethus::json::Value* grid = data.find("grid");
    const zethus::json::Value* shapes = data.find("shapes");
    const zethus::json::Value* head_shape = data.find("head_shape");
    if (geometry == nullptr || !geometry->is_string() || grid == nullptr || !grid->is_array() || grid->as_array().size() != 3 ||
        shapes == nullptr || !shapes->is_array() || head_shape == nullptr || !head_shape->is_array()) {
      return make_error(Errc::Corrupt, strf("veda plans: '%s' is missing geometry, grid, shapes or head_shape", member.key.c_str()));
    }
    TilePlan plan;
    plan.name = geometry->as_string();
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const zethus::json::Value& item = grid->as_array()[axis];
      if (!item.is_number() || !item.as_number().fits_u64) {
        return make_error(Errc::Corrupt, strf("veda plans: '%s' has a grid entry that is not a whole number", member.key.c_str()));
      }
      plan.grid[axis] = static_cast<std::int64_t>(item.as_number().u64);
    }
    for (const zethus::json::Value& shape : shapes->as_array()) {
      if (!shape.is_string()) return make_error(Errc::Corrupt, strf("veda plans: '%s' has a shape that is not a string", plan.name.c_str()));
      const TileShape parsed_shape = parse_shape(shape.as_string());
      if (!parsed_shape.valid()) {
        return make_error(Errc::Corrupt, strf("veda plans: '%s' has tile shape %lldx%lldx%lld, which does not hold 128 rows",
                                              plan.name.c_str(), static_cast<long long>(parsed_shape.t),
                                              static_cast<long long>(parsed_shape.h), static_cast<long long>(parsed_shape.w)));
      }
      plan.shapes.push_back(parsed_shape);
    }
    for (const zethus::json::Value& row : head_shape->as_array()) {
      if (!row.is_array()) return make_error(Errc::Corrupt, strf("veda plans: '%s' has a head_shape row that is not an array", plan.name.c_str()));
      std::vector<std::int32_t> heads;
      heads.reserve(row.as_array().size());
      for (const zethus::json::Value& value : row.as_array()) {
        if (!value.is_number() || !value.as_number().fits_u64 || value.as_number().u64 >= plan.shapes.size()) {
          return make_error(Errc::Corrupt, strf("veda plans: '%s' has a head_shape entry outside its shapes", plan.name.c_str()));
        }
        heads.push_back(static_cast<std::int32_t>(value.as_number().u64));
      }
      plan.head_shape.push_back(std::move(heads));
    }
    table.plans_.push_back(std::move(plan));
  }
  if (table.plans_.empty()) return make_error(Errc::Corrupt, "veda plans: the bundle has no plan");
  return table;
}

Result<PlanChoice> PlanTable::select(const std::int64_t grid[3]) const {
  const double target = std::log(aspect_of(grid));
  struct Candidate {
    TilePlan plan;
    double aspect_cost{0.0};
    std::int64_t duration_cost{0};
    std::int64_t padding{0};
  };
  std::vector<Candidate> candidates;
  candidates.reserve(plans_.size() * 2);
  const auto consider = [&](const TilePlan& plan) {
    Candidate candidate;
    candidate.plan = plan;
    candidate.aspect_cost = std::round(std::fabs(std::log(aspect_of(plan.grid)) - target) * 1000.0) / 1000.0;
    candidate.duration_cost = std::llabs(plan.grid[0] - grid[0]);
    candidate.padding = 0;
    for (const TileShape& shape : plan.shapes) candidate.padding += tiles_of(shape, grid);
    candidates.push_back(std::move(candidate));
  };
  for (const TilePlan& plan : plans_) consider(plan);
  for (const TilePlan& plan : plans_) {  // the H<->W mirrored plans are candidates too (plans.py::transposed)
    TilePlan transposed = plan;
    transposed.name = plan.name + "_T";
    transposed.grid[0] = plan.grid[0];
    transposed.grid[1] = plan.grid[2];
    transposed.grid[2] = plan.grid[1];
    for (TileShape& shape : transposed.shapes) std::swap(shape.h, shape.w);
    consider(transposed);
  }
  const auto key = [](const Candidate& c) {
    return std::make_tuple(c.aspect_cost, c.duration_cost, c.padding);
  };
  const Candidate* best = nullptr;
  for (const Candidate& candidate : candidates) {
    if (best == nullptr || key(candidate) < key(*best)) best = &candidate;
  }
  if (best == nullptr) return make_error(Errc::Internal, "veda plans: no candidate");
  PlanChoice choice;
  choice.plan = best->plan;
  choice.exact = best->plan.grid[0] == grid[0] && best->plan.grid[1] == grid[1] && best->plan.grid[2] == grid[2];
  choice.how = choice.exact ? "trained for this size" : "nearest trained size";
  return choice;
}

Result<std::vector<HeadGroup>> head_groups(const TilePlan& plan, std::int64_t layer) {
  if (layer < 0 || static_cast<std::size_t>(layer) >= plan.head_shape.size()) {
    return make_error(Errc::InvalidArgument, strf("veda plans: layer %lld is outside this plan's %zu layers",
                                                  static_cast<long long>(layer), plan.head_shape.size()));
  }
  std::vector<HeadGroup> groups;
  const std::vector<std::int32_t>& row = plan.head_shape[static_cast<std::size_t>(layer)];
  for (std::size_t head = 0; head < row.size(); ++head) {
    const TileShape& shape = plan.shapes[static_cast<std::size_t>(row[head])];
    auto found = std::find_if(groups.begin(), groups.end(), [&](const HeadGroup& group) {
      return group.shape.t == shape.t && group.shape.h == shape.h && group.shape.w == shape.w;
    });
    if (found == groups.end()) {
      HeadGroup group;
      group.shape = shape;
      group.heads.push_back(static_cast<std::int32_t>(head));
      groups.push_back(std::move(group));
    } else {
      found->heads.push_back(static_cast<std::int32_t>(head));
    }
  }
  return groups;
}

}  // namespace zethus::veda
