// The CPU reference of the W4A8 device decode (Z-823): the same rule as the kernel, run on the host.
//
// It exists for two reasons. First, the device case of hip_w4a8_test needs a card and a lease; this reference runs
// everywhere and holds the kernel's ADDRESSED CONTRACT to the bytes native/formats/src/w4a8.cpp produces. Second, the
// kernel's three bit-exactness traps - the low-nibble-first order, ties-to-even, and the NaN scale byte - are each a
// place where a plausible device implementation diverges from the host by a few values, and a test that only compares a
// shape or a sum would miss every one. So this file re-implements the decode independently (not by calling
// formats::w4a8::decode_rows) and native/tests/backends/hip_w4a8_test.cpp checks THREE things against the same golden
// bytes: the host decoder, this reference, and (on a card) the kernel.
//
// It sits in formats, not in the HIP backend, because it is host code: a test that links it must not need the HIP
// SDK. The kernel of backend/app/kernels/src/zethus_w4a8_kernels.hip is held to it.
//
// Written in the kernel's own idiom - one value at a time, group index re-derived from the column -
// so a mistake shared between them cannot hide in a vectorised host loop the kernel does not have.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace zethus::w4a8::device_reference {

inline constexpr std::uint32_t kGroup = 16;
inline constexpr std::uint32_t kCodebookSize = 16;

// E4M3 value of one scale byte. 0x7F and 0xFF are NaN and the caller never asks for them (it zeroes the group first).
inline float e4m3_value(std::uint8_t byte) noexcept {
  const int sign = (byte >> 7) & 1;
  const int exponent = (byte >> 3) & 0xF;
  const int mantissa = byte & 0x7;
  float magnitude;
  if (exponent == 15 && mantissa == 7) {
    // E4M3s NaN: only 0x7F and 0xFF. The caller has already zeroed a NaN scale's group, so this is unreachable here,
    // but it is written so this function is the table's rule and not a narrower one.
    magnitude = std::numeric_limits<float>::quiet_NaN();
  } else if (exponent == 0) {
    magnitude = static_cast<float>(mantissa) * 0.001953125F;  // m * 2^-9, the host table's own constant
  } else {
    magnitude = (1.0f + static_cast<float>(mantissa) * 0.125f) * std::ldexp(1.0f, exponent - 7);
  }
  return sign ? -magnitude : magnitude;
}

// The host rule for one weight: one float32 multiply, NaN to 0, rint (ties to even), clamp to +-127.
inline std::int8_t quantize_value(float codebook_value, float scale) noexcept {
  const float product = codebook_value * scale;
  if (std::isnan(product)) return 0;
  const float rounded = std::rint(product);
  if (rounded >= 127.0f) return 127;
  if (rounded <= -127.0f) return -127;
  return static_cast<std::int8_t>(rounded);
}

// Rows [row_begin, row_end) of a layer decoded to int8, row-major, in_features values per row. The caller owns `dst`.
// The same inputs and the same contract as formats::w4a8::decode_rows, which it does not call.
inline void decode_rows(std::uint32_t in_features, std::span<const std::uint8_t> packed,
                        std::span<const std::uint8_t> scales, std::span<const float> codebook, std::uint32_t row_begin,
                        std::uint32_t row_end, std::int8_t* dst) {
  const std::uint32_t groups = in_features / kGroup;
  const std::size_t row_bytes = in_features / 2;
  for (std::uint32_t row = row_begin; row < row_end; ++row) {
    const std::uint8_t* row_packed = packed.data() + static_cast<std::size_t>(row) * row_bytes;
    const std::uint8_t* row_scales = scales.data() + static_cast<std::size_t>(row) * groups;
    std::int8_t* row_out = dst + static_cast<std::size_t>(row - row_begin) * in_features;
    for (std::uint32_t col = 0; col < in_features; ++col) {
      const std::uint8_t scale_byte = row_scales[col / kGroup];
      if (scale_byte == 0x7F || scale_byte == 0xFF) {
        row_out[col] = 0;
        continue;
      }
      const float scale = e4m3_value(scale_byte);
      const std::uint8_t byte = row_packed[col / 2];
      const int index = (col & 1) ? (byte >> 4) : (byte & 0xF);
      row_out[col] = quantize_value(codebook[index], scale);
    }
  }
}

}  // namespace zethus::w4a8::device_reference