// Conversions between IEEE binary32 and the 16-bit float formats the engine stores weights and
// activations in. All rounding is round-to-nearest-even, which is what the GPU libraries do, so the
// host reference backend produces the same values the device would.
//
//   bf16: 1 sign, 8 exponent, 7 mantissa bits (the top half of a binary32)
//   f16 : 1 sign, 5 exponent, 10 mantissa bits (IEEE binary16)
//
// NaN stays NaN (quiet, sign kept) and infinities stay infinities in both directions.
#pragma once

#include <bit>
#include <cstdint>

namespace zethus {

constexpr float bf16_to_f32(std::uint16_t h) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

constexpr std::uint16_t f32_to_bf16(float value) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(value);
  if ((x & 0x7fffffffu) > 0x7f800000u) {  // NaN: keep the sign, force a quiet payload bit
    return static_cast<std::uint16_t>((x >> 16) | 0x0040u);
  }
  const std::uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);  // ties to even
  return static_cast<std::uint16_t>((x + rounding) >> 16);
}

constexpr float f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1fu;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;  // signed zero
    } else {      // subnormal half: normalise into a binary32
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);  // infinity or NaN, payload kept
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

constexpr std::uint16_t f32_to_f16(float value) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  const std::uint32_t mag = x & 0x7fffffffu;

  if (mag >= 0x7f800000u) {
    if (mag > 0x7f800000u) {  // NaN: keep the top payload bits, force quiet
      return static_cast<std::uint16_t>(sign | 0x7e00u | ((mag >> 13) & 0x03ffu));
    }
    return static_cast<std::uint16_t>(sign | 0x7c00u);  // infinity
  }
  if (mag >= 0x477ff000u) {  // 65520 and above round to infinity
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  if (mag >= 0x38800000u) {  // normal half range
    const std::uint32_t odd = (mag >> 13) & 1u;
    const std::uint32_t h = (mag - 0x38000000u + 0x0fffu + odd) >> 13;
    return static_cast<std::uint16_t>(sign | h);
  }
  if (mag < 0x33000000u) {  // below 2^-25 rounds to zero
    return static_cast<std::uint16_t>(sign);
  }
  // Subnormal half: value = significand * 2^(e-23), result unit is 2^-24.
  const std::uint32_t significand = (mag & 0x007fffffu) | 0x00800000u;
  const std::uint32_t shift = 126u - (mag >> 23);  // 14 .. 24
  std::uint32_t h = significand >> shift;
  const std::uint32_t rem = significand & ((1u << shift) - 1u);
  const std::uint32_t half = 1u << (shift - 1u);
  if (rem > half || (rem == half && (h & 1u) != 0u)) ++h;  // a carry into the exponent is correct
  return static_cast<std::uint16_t>(sign | h);
}

// float8_e4m3fn (OCP FP8): 1 sign, 4 exponent bits (bias 7), 3 mantissa bits. There is no infinity;
// the two largest-magnitude patterns (0x7f, 0xff) are NaN and 0x7e/0xfe are +/-448. Subnormals at
// exponent 0 are m * 2^-9. Decoding is exact: it forms the same binary32 the engine's Triton W8A16
// kernel decodes in registers (backend/engine/shared/kernels/fp8_w8a16_triton.py, _decode_e4m3).
constexpr float e4m3_to_f32(std::uint8_t v) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(v & 0x80u) << 24;
  const std::uint32_t exponent = (v >> 3) & 0x0fu;
  const std::uint32_t mantissa = v & 0x07u;
  if (exponent == 0x0fu && mantissa == 0x07u) return std::bit_cast<float>(sign | 0x7fc00000u);  // NaN, sign kept
  if (exponent == 0) {
    if (mantissa == 0) return std::bit_cast<float>(sign);  // signed zero
    std::uint32_t e = 127u - 6u;  // the leading 1 sits at bit 3, so m * 2^-9 = 1.f * 2^(e-127)
    std::uint32_t m = mantissa;
    while ((m & 0x08u) == 0) {
      m <<= 1;
      --e;
    }
    return std::bit_cast<float>(sign | (e << 23) | ((m & 0x07u) << 20));
  }
  return std::bit_cast<float>(sign | ((exponent + 120u) << 23) | (mantissa << 20));
}

// float8_e5m2: 1 sign, 5 exponent bits, 2 mantissa bits - the upper byte of a binary16, so the half
// conversion decodes it exactly (infinity and NaN included), as the engine's _decode_e5m2 does.
constexpr float e5m2_to_f32(std::uint8_t v) noexcept { return f16_to_f32(static_cast<std::uint16_t>(v) << 8); }

}  // namespace zethus
