#include "zethus/formats/w4a8.hpp"

#include <cmath>

#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::w4a8 {

std::int8_t quantize_value(float codebook_value, float scale) noexcept {
  // One float32 multiplication, then one rounding to nearest even; the bounds are +-127 (-128 is never produced), and a NaN is 0.
  const float product = codebook_value * scale;
  if (std::isnan(product)) return 0;
  const float rounded = std::rint(product);
  if (rounded >= 127.0F) return 127;
  if (rounded <= -127.0F) return -127;
  return static_cast<std::int8_t>(rounded);
}

Status check(const Layer& layer) {
  if (layer.out_features == 0 || layer.in_features == 0) {
    return make_error(Errc::InvalidArgument, "a W4A8 layer needs at least one row and one column");
  }
  if (layer.in_features % kGroup != 0) {
    return make_error(Errc::InvalidArgument, strf("a W4A8 layer's inputs (%u) must be a multiple of %u", layer.in_features, kGroup));
  }
  const std::uint64_t packed_bytes = static_cast<std::uint64_t>(layer.out_features) * (layer.in_features / 2);
  if (layer.packed.size() != packed_bytes) {
    return make_error(Errc::InvalidArgument, strf("a W4A8 layer of %u x %u holds %llu packed bytes, not %zu", layer.out_features, layer.in_features,
                                                  static_cast<unsigned long long>(packed_bytes), layer.packed.size()));
  }
  const std::uint64_t scale_bytes = static_cast<std::uint64_t>(layer.out_features) * (layer.in_features / kGroup);
  if (layer.scales.size() != scale_bytes) {
    return make_error(Errc::InvalidArgument, strf("a W4A8 layer of %u x %u needs %llu bytes of group scales, has %zu", layer.out_features,
                                                  layer.in_features, static_cast<unsigned long long>(scale_bytes), layer.scales.size()));
  }
  if (layer.codebook.size() != kCodebookSize) {
    return make_error(Errc::InvalidArgument, strf("a W4A8 layer's codebook has %zu entries, not %u", layer.codebook.size(), kCodebookSize));
  }
  return {};
}

Status decode_rows(const Layer& layer, std::uint32_t row_begin, std::uint32_t row_end, std::int8_t* dst) {
  if (row_begin > row_end || row_end > layer.out_features) {
    return make_error(Errc::InvalidArgument, strf("W4A8 decode: rows %u..%u are outside a layer of %u rows", row_begin, row_end, layer.out_features));
  }
  const std::uint32_t groups = layer.in_features / kGroup;
  const std::size_t row_bytes = layer.in_features / 2;
  for (std::uint32_t row = row_begin; row < row_end; ++row) {
    const std::uint8_t* packed = layer.packed.data() + static_cast<std::size_t>(row) * row_bytes;
    const std::uint8_t* scales = layer.scales.data() + static_cast<std::size_t>(row) * groups;
    std::int8_t* out = dst + static_cast<std::size_t>(row - row_begin) * layer.in_features;
    for (std::uint32_t group = 0; group < groups; ++group) {
      const std::uint8_t scale_byte = scales[group];
      if (scale_byte == 0x7F || scale_byte == 0xFF) {
        // Z-809: A NaN E4M3 scale byte zeroes its group of 16 values
        std::memset(out, 0, kGroup);
        out += kGroup;
        continue;
      }
      const float scale = nvfp4::e4m3_value(scale_byte);
      const std::uint8_t* bytes = packed + static_cast<std::size_t>(group) * (kGroup / 2);
      for (std::uint32_t i = 0; i < kGroup / 2; ++i) {
        const unsigned byte = bytes[i];
        // The first value of a byte (the even column) is in its low nibble.
        out[2 * i] = quantize_value(layer.codebook[byte & 0xF], scale);
        out[2 * i + 1] = quantize_value(layer.codebook[byte >> 4], scale);
      }
      out += kGroup;
    }
  }
  return {};
}

}  // namespace zethus::w4a8
