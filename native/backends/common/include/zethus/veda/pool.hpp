// The Veda TripPool features: what the predictor reads for every video tile, from the tile-ordered Q and K.
//
// The rule is backend/engine/models/minimax_h3/veda/attention.py::pool_tiles: for every 128-row tile, over its real
// rows (the first valid_count[tile] rows; the rest are zero padding the caller has already zeroed), the float32 mean,
// maximum and minimum of each channel; a tile with no real row writes zeros. The three are concatenated per tile and
// the result is head-major, [heads, video tiles, 3 * 128], which is exactly the [tiles, 384] a PredictorHead reads.
//
// The sum is float32 in row order here; the engine's own torch reduction uses its own order and its GPU path a third,
// so a mean may differ in the last bits between implementations, while max and min are exact. The predictor consumes
// these features before its top-k, which is what the selection golden judges.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/runtime/result.hpp"
#include "zethus/veda/layout.hpp"

namespace zethus::veda {

struct Features {
  std::vector<float> data;  // [heads, tiles, 3 * 128], mean | max | min
  std::int64_t heads{0};
  std::int64_t tiles{0};
  float at(std::int64_t head, std::int64_t tile, std::int64_t part, std::int64_t channel) const {
    return data[static_cast<std::size_t>(((head * tiles + tile) * 3 + part) * 128 + channel)];
  }
};

// `tiles` is [tile_slots * 128, heads * 128] bf16 in tile order (padding rows zeroed), `valid_count` is [tile_slots],
// and only the first `video_tiles` tiles are pooled (the global tiles follow them).
Result<Features> pool_features(const std::uint16_t* tiles, std::int64_t heads, std::int64_t tile_slots,
                               const std::int32_t* valid_count, std::int64_t video_tiles);

}  // namespace zethus::veda
