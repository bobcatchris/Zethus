// The Veda TripPool features. See zethus/veda/pool.hpp.
#include "zethus/veda/pool.hpp"

#include <algorithm>
#include <limits>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::veda {

Result<Features> pool_features(const std::uint16_t* tiles, std::int64_t heads, std::int64_t tile_slots,
                               const std::int32_t* valid_count, std::int64_t video_tiles) {
  if (tiles == nullptr || valid_count == nullptr) return make_error(Errc::InvalidArgument, "veda pool: a pointer is null");
  if (heads <= 0) return make_error(Errc::InvalidArgument, strf("veda pool: heads is %lld", static_cast<long long>(heads)));
  if (video_tiles < 0 || video_tiles > tile_slots) {
    return make_error(Errc::InvalidArgument, strf("veda pool: %lld video tiles of %lld slots", static_cast<long long>(video_tiles),
                                                  static_cast<long long>(tile_slots)));
  }
  Features features;
  features.heads = heads;
  features.tiles = video_tiles;
  features.data.assign(static_cast<std::size_t>(heads * video_tiles * 3 * kTile), 0.0f);
  const std::int64_t channels = 128;
  const std::int64_t row_elements = heads * channels;
  for (std::int64_t tile = 0; tile < video_tiles; ++tile) {
    const std::int64_t real = std::min<std::int64_t>(std::max<std::int64_t>(valid_count[tile], 0), kTile);
    if (real == 0) continue;  // the engine zeroes an empty tile's features
    const std::uint16_t* first = tiles + tile * kTile * row_elements;
    for (std::int64_t head = 0; head < heads; ++head) {
      for (std::int64_t channel = 0; channel < channels; ++channel) {
        const std::int64_t offset = head * channels + channel;
        float sum = 0.0f;
        float high = -std::numeric_limits<float>::infinity();
        float low = std::numeric_limits<float>::infinity();
        for (std::int64_t row = 0; row < real; ++row) {
          const float value = bf16_to_f32(first[row * row_elements + offset]);
          sum += value;
          high = std::max(high, value);
          low = std::min(low, value);
        }
        const std::int64_t base = (head * video_tiles + tile) * 3 * kTile;
        features.data[static_cast<std::size_t>(base + channel)] = sum / static_cast<float>(real);
        features.data[static_cast<std::size_t>(base + kTile + channel)] = high;
        features.data[static_cast<std::size_t>(base + 2 * kTile + channel)] = low;
      }
    }
  }
  return features;
}

}  // namespace zethus::veda
