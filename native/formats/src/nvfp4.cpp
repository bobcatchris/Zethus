#include "zethus/formats/nvfp4.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::nvfp4 {

namespace {

constexpr std::array<float, 16> kCodeValues = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                               0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

std::array<float, 256> make_e4m3_table() {
  std::array<float, 256> table{};
  for (unsigned byte = 0; byte < 256; ++byte) {
    const unsigned exponent = (byte >> 3) & 0xF;
    const unsigned mantissa = byte & 0x7;
    float value;
    if (exponent == 0xF && mantissa == 0x7) {
      value = std::numeric_limits<float>::quiet_NaN();
    } else if (exponent == 0) {
      value = static_cast<float>(mantissa) * 0.001953125F;  // m * 2^-9
    } else {
      value = (1.0F + static_cast<float>(mantissa) * 0.125F) * std::ldexp(1.0F, static_cast<int>(exponent) - 7);
    }
    table[byte] = (byte & 0x80) != 0 ? -value : value;
  }
  return table;
}

const std::array<float, 256>& e4m3_table() {
  static const std::array<float, 256> table = make_e4m3_table();
  return table;
}

std::uint64_t round_up(std::uint64_t value, std::uint64_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// One row to `Store` (a functor writing one float32 as the output type).
template <typename Store>
void decode_row(const Layer& layer, std::uint32_t row, std::uint32_t k_tiles, const std::array<float, 256>& scale_table, Store store) {
  const std::uint32_t groups = layer.in_features / kGroup;
  const std::uint8_t* packed = layer.packed.data() + static_cast<std::size_t>(row) * (layer.in_features / 2);
  const std::uint8_t* scales = layer.scales.data();
  const std::uint64_t tile_row = row / kTileRows;
  const std::uint32_t in_tile = row % kTileRows;
  const std::uint64_t row_part = static_cast<std::uint64_t>(in_tile % 32) * 16 + static_cast<std::uint64_t>(in_tile / 32) * 4;
  const float alpha = layer.tensor_scale;
  for (std::uint32_t group = 0; group < groups; ++group) {
    const std::uint64_t offset = (tile_row * k_tiles + group / kTileGroups) * 32 * 16 + row_part + group % kTileGroups;
    const float scale = scale_table[scales[offset]];
    const std::uint8_t* bytes = packed + static_cast<std::size_t>(group) * (kGroup / 2);
    for (std::uint32_t i = 0; i < kGroup / 2; ++i) {
      const unsigned byte = bytes[i];
      // The first value of a byte is in its high nibble.
      const float first = kCodeValues[byte >> 4] * scale;   // exact in float32
      const float second = kCodeValues[byte & 0xF] * scale;
      store(first * alpha);
      store(second * alpha);
    }
  }
}

}  // namespace

float code_value(unsigned code) noexcept { return kCodeValues[code & 0xF]; }

float e4m3_value(std::uint8_t byte) noexcept { return e4m3_table()[byte]; }

std::uint32_t scale_k_tiles(std::uint32_t in_features) noexcept {
  return static_cast<std::uint32_t>((static_cast<std::uint64_t>(in_features) + 63) / 64);
}

std::uint64_t scale_storage_bytes(std::uint32_t out_features, std::uint32_t in_features) noexcept {
  return round_up(out_features, kTileRows) / kTileRows * scale_k_tiles(in_features) * kTileBytes;
}

std::uint64_t scale_offset(std::uint32_t row, std::uint32_t group, std::uint32_t k_tiles) noexcept {
  const std::uint32_t in_tile = row % kTileRows;
  return ((static_cast<std::uint64_t>(row / kTileRows) * k_tiles + group / kTileGroups) * 32 + in_tile % 32) * 16 +
         static_cast<std::uint64_t>(in_tile / 32) * 4 + group % kTileGroups;
}

Status check(const Layer& layer) {
  if (layer.out_features == 0 || layer.in_features == 0) {
    return make_error(Errc::InvalidArgument, "an NVFP4 layer needs at least one row and one column");
  }
  if (layer.in_features % kGroup != 0) {
    return make_error(Errc::InvalidArgument, strf("an NVFP4 layer's inputs (%u) must be a multiple of %u", layer.in_features, kGroup));
  }
  const std::uint64_t packed_bytes = static_cast<std::uint64_t>(layer.out_features) * (layer.in_features / 2);
  if (layer.packed.size() != packed_bytes) {
    return make_error(Errc::InvalidArgument, strf("an NVFP4 layer of %u x %u holds %llu packed bytes, not %zu", layer.out_features,
                                                  layer.in_features, static_cast<unsigned long long>(packed_bytes), layer.packed.size()));
  }
  const std::uint64_t scale_bytes = scale_storage_bytes(layer.out_features, layer.in_features);
  if (layer.scales.size() < scale_bytes) {
    return make_error(Errc::InvalidArgument, strf("an NVFP4 layer of %u x %u needs %llu bytes of swizzled block scales, has %zu", layer.out_features,
                                                  layer.in_features, static_cast<unsigned long long>(scale_bytes), layer.scales.size()));
  }
  return {};
}

Status decode_rows(const Layer& layer, std::uint32_t row_begin, std::uint32_t row_end, Output output, std::byte* dst) {
  if (row_begin > row_end || row_end > layer.out_features) {
    return make_error(Errc::InvalidArgument, strf("NVFP4 decode: rows %u..%u are outside a layer of %u rows", row_begin, row_end, layer.out_features));
  }
  const std::uint32_t k_tiles = scale_k_tiles(layer.in_features);
  const std::array<float, 256>& scale_table = e4m3_table();
  const std::size_t row_values = layer.in_features;
  for (std::uint32_t row = row_begin; row < row_end; ++row) {
    const std::size_t index = static_cast<std::size_t>(row - row_begin) * row_values;
    switch (output) {
      case Output::F32: {
        float* out = reinterpret_cast<float*>(dst) + index;
        decode_row(layer, row, k_tiles, scale_table, [&out](float v) { *out++ = v; });
        break;
      }
      case Output::BF16: {
        std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + index;
        decode_row(layer, row, k_tiles, scale_table, [&out](float v) { *out++ = f32_to_bf16(v); });
        break;
      }
      case Output::F16: {
        std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + index;
        decode_row(layer, row, k_tiles, scale_table, [&out](float v) { *out++ = f32_to_f16(v); });
        break;
      }
    }
  }
  return {};
}

}  // namespace zethus::nvfp4
