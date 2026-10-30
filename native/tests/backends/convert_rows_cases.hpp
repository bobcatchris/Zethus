// The inputs and the definition CONVERT_ROWS (ABI 1.14) tests share: convert_rows_test holds the host reference to them, hip_convert_rows_test the
// card's kernels.
//
// The operation takes a matrix from one storage type (F32 or BF16) to another, and with AFFINE applies x * factor[c] + shift[c] on the way, in two
// float32 operations. The definition here is written again from the header's formulas as a different algorithm from the reference's and the kernel's:
//   * the rounding of a float32 to bf16 is done by value (the nearest multiple of the bf16 spacing at the value's exponent, ties to the even multiple,
//     with the spacing of the denormals and the overflow to infinity worked out from the type's layout) where the reference and the kernel round by
//     adding to the bits and shifting;
//   * the affine step is done in double: the product of two float32 is exact in a double, and the sum of two float32 rounds in a double and then in a
//     float32 to the same value as the float32 sum (a double has more than twice the precision plus two of a float32: the double rounding is innocuous).
//
// What is not defined is the payload of a NaN that the affine step itself yields (a NaN in is a NaN out, whatever the processor makes of its payload):
// the comparison treats two NaNs as the same word there. Everything else is held to the bit, the signs of zeros included.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"

namespace convert_rows_cases {

using zethus::DType;

// xorshift64*: the same numbers on every platform and compiler.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  // A standard normal (Box-Muller).
  float normal() {
    const double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
  // Uniform in [0, 1).
  double unit() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }

 private:
  std::uint64_t state_;
};

inline float float_from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

inline std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

struct Shape {
  std::int64_t rows{4}, cols{16};
  DType from{DType::F32}, to{DType::BF16};
  bool affine{false};
};

inline const char* storage_text(DType type) { return type == DType::BF16 ? "bf16" : "f32"; }

inline std::string label(const Shape& s) {
  return std::string(storage_text(s.from)) + " -> " + storage_text(s.to) + (s.affine ? " affine" : "") + " rows=" + std::to_string(s.rows) +
         " cols=" + std::to_string(s.cols);
}

inline std::size_t word_size(DType type) { return type == DType::BF16 ? 2u : 4u; }

// The source in its storage type's bytes, and the two column vectors (float32) when the case is affine.
struct Inputs {
  std::vector<std::byte> src;
  std::vector<float> factor, shift;
};

inline std::vector<std::byte> encode_f32(const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * 4);
  if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

inline float widen_word(DType type, const std::byte* at) {
  if (type == DType::BF16) {
    std::uint16_t bits;
    std::memcpy(&bits, at, 2);
    return float_from_bits(static_cast<std::uint32_t>(bits) << 16);
  }
  float value;
  std::memcpy(&value, at, 4);
  return value;
}

// ------------------------------------------------------------------------------------------------ the inputs

// The float32 bit patterns that give a conversion trouble: zeros and infinities of both signs, NaNs of both signs and of payloads that live in the
// high bits, the low bits and the quiet bit (signalling ones among them), denormals, the ties of the bf16 rounding (below, at and above the half, on an
// even and an odd result) and the values around the overflow to infinity.
inline std::vector<std::uint32_t> special_f32_patterns() {
  return {0x00000000u, 0x80000000u,                          // zeros
          0x7f800000u, 0xff800000u,                          // infinities
          0x7fc00000u, 0xffc00000u, 0x7fc12345u,             // quiet NaNs
          0x7f800001u, 0xff800001u, 0x7fa00000u, 0xff80ffffu,  // signalling NaNs: payload in the low bits only, in the high bits
          0x00000001u, 0x80000001u, 0x007fffffu, 0x00400000u, 0x807fffffu,  // denormals
          0x00800000u, 0x80800000u,                                     // the smallest normals
          0x00008000u, 0x00018000u, 0x00007fffu, 0x00008001u,           // denormal values at the half of the bf16 spacing: even, odd, below, above
          0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u,           // exact ties: to the even bf16 (down, up)
          0x3f807fffu, 0x3f808001u, 0x3f817fffu, 0x3f818001u,           // either side of the ties
          0x3f7fffffu, 0x3f7f8000u, 0x3f800001u,                        // around 1
          0x7f7fffffu, 0x7f7f8000u, 0x7f7f7fffu, 0xff7fffffu, 0xff7f8000u,  // the largest finite values: rounding up goes to infinity
          0x7f7f0000u, 0x7e800000u, 0x4b800000u, 0x4b7fffffu};          // and other large ones
}

// The bf16 bit patterns that give a conversion trouble.
inline std::vector<std::uint16_t> special_bf16_patterns() {
  return {0x0000u, 0x8000u, 0x7f80u, 0xff80u,              // zeros, infinities
          0x7fc0u, 0xffc0u, 0x7fc1u, 0x7f81u, 0xff81u, 0x7fa0u,  // NaNs: quiet, signalling
          0x0001u, 0x8001u, 0x007fu, 0x0040u,              // denormals
          0x0080u, 0x8080u, 0x7f7fu, 0xff7fu, 0x3f80u, 0xbf80u};
}

// An F32 or BF16 tensor of rows x cols: ordinary values (a few units, with outliers), and with `specials` the patterns above scattered through it.
// The factor and the shift (when the case is affine) are the head's AdaLN modulation: factors around one, shifts of a fraction; with `specials`
// zeros of both signs, infinities and NaNs among them.
inline Inputs make_inputs(const Shape& s, std::uint64_t seed, bool specials) {
  Rng rng(seed);
  Inputs in;
  const std::size_t rows = static_cast<std::size_t>(s.rows), cols = static_cast<std::size_t>(s.cols), n = rows * cols;
  std::vector<std::uint32_t> words(n);
  for (std::size_t i = 0; i < n; ++i) {
    double v = static_cast<double>(rng.normal()) * 1.5;
    if (i % 23 == 5) v *= 300.0;     // outliers
    if (i % 41 == 7) v *= 1.0e-12;   // small
    if (i % 53 == 11) v *= 1.0e20;   // large
    words[i] = bits_of(static_cast<float>(v));
  }
  if (specials) {
    const std::vector<std::uint32_t> patterns = special_f32_patterns();
    std::size_t at = 1;
    for (const std::uint32_t pattern : patterns) {
      if (at >= n) break;
      words[at] = pattern;
      at += 3;  // the next one a few words on, so that a wide load sees one or two of them and the rest of its lane is ordinary
    }
    if (n > 8) {  // and the same values again from the other end, so that short rows have them too
      std::size_t back = n - 1;
      for (const std::uint32_t pattern : patterns) {
        if (back < 2) break;
        words[back] = pattern;
        back -= 2;
      }
    }
  }
  if (s.from == DType::F32) {
    in.src.resize(n * 4);
    if (n != 0) std::memcpy(in.src.data(), words.data(), n * 4);
  } else {
    std::vector<std::uint16_t> half(n);
    for (std::size_t i = 0; i < n; ++i) {
      // the bf16 of the float32 pattern: its high half, rounded to nearest even (a NaN keeps its top bits and is quieted), as a model's weights are
      const std::uint32_t x = words[i];
      if ((x & 0x7fffffffu) > 0x7f800000u) {
        half[i] = static_cast<std::uint16_t>((x >> 16) | 0x0040u);
      } else {
        half[i] = static_cast<std::uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
      }
    }
    if (specials) {
      const std::vector<std::uint16_t> patterns = special_bf16_patterns();
      std::size_t at = 2;
      for (const std::uint16_t pattern : patterns) {
        if (at >= n) break;
        half[at] = pattern;
        at += 3;
      }
    }
    in.src.resize(n * 2);
    if (n != 0) std::memcpy(in.src.data(), half.data(), n * 2);
  }
  if (s.affine) {
    in.factor.resize(cols);
    in.shift.resize(cols);
    for (std::size_t c = 0; c < cols; ++c) {
      in.factor[c] = static_cast<float>(1.0 + 0.4 * static_cast<double>(rng.normal()));
      in.shift[c] = static_cast<float>(0.5 * static_cast<double>(rng.normal()));
    }
    if (specials) {
      const float inf = std::numeric_limits<float>::infinity();
      const float nan = std::numeric_limits<float>::quiet_NaN();
      // zeros of both signs, one and its negative, tiny and huge factors, an infinity and a NaN; shifts of zero of both signs, infinities of both signs,
      // a NaN, a shift that cancels a product exactly
      const float factors[] = {0.0f, -0.0f, 1.0f, -1.0f, inf, -inf, nan, 1.0e-30f, 3.0e38f, -1.0e-38f, 2.0f, 0.5f};
      const float shifts[] = {0.0f, -0.0f, inf, -inf, nan, 1.0e-38f, -3.0e38f, 3.0e38f, 1.0f, -1.0f, 1.0e-45f};
      for (std::size_t c = 0, k = 0; c < cols; c += 5, ++k) in.factor[c] = factors[k % std::size(factors)];
      for (std::size_t c = 2, k = 0; c < cols; c += 7, ++k) in.shift[c] = shifts[k % std::size(shifts)];
    }
  }
  return in;
}

// ------------------------------------------------------------------------------------------------ the definition

// A float32 rounded to the bf16 nearest to it by value, ties to the even multiple of the spacing, as the float32 the bf16 stands for. The spacing of
// the numbers in [2^(e-1), 2^e) is 2^(e-8) (eight significant bits), and it stays at 2^-133 below the smallest normal (the denormals of bf16 have the
// layout of float32's); a result at 2^128 or more is an infinity.
inline float bf16_by_value(float x) {
  if (std::isnan(x) || std::isinf(x) || x == 0.0f) return x;
  int e = 0;
  std::frexp(x, &e);
  const int exponent = std::max(e, -125);
  const double spacing = std::ldexp(1.0, exponent - 8);
  const double rounded = std::nearbyint(static_cast<double>(x) / spacing) * spacing;  // the default rounding mode is to nearest even
  if (std::fabs(rounded) >= std::ldexp(1.0, 128)) return std::copysign(std::numeric_limits<float>::infinity(), x);
  return static_cast<float>(rounded);
}

// The words the operation must write, as the bits of the result's type (16 or 32 bits in a 32-bit integer), and whether each is a NaN whose payload is
// the processor's own (the word of an affine step that produced one: any NaN is that word).
struct Expected {
  std::vector<std::uint32_t> bits;
  std::vector<std::uint8_t> any_nan;
};

inline Expected definition(const Shape& s, const Inputs& in) {
  Expected out;
  const std::size_t rows = static_cast<std::size_t>(s.rows), cols = static_cast<std::size_t>(s.cols), n = rows * cols;
  out.bits.resize(n);
  out.any_nan.assign(n, 0);
  const std::size_t from_size = word_size(s.from);
  for (std::size_t i = 0; i < n; ++i) {
    const float x = widen_word(s.from, in.src.data() + i * from_size);  // the widening of a bf16 is exact; a NaN's payload goes with it
    float y = x;
    bool computed = false;  // the value is the result of arithmetic (not a pass-through of the source's bits)
    if (s.affine) {
      const std::size_t c = i % cols;
      const double product = static_cast<double>(x) * static_cast<double>(in.factor[c]);  // exact for finite operands
      const float scaled = static_cast<float>(product);
      y = static_cast<float>(static_cast<double>(scaled) + static_cast<double>(in.shift[c]));
      computed = true;
    }
    if (s.to == DType::F32) {
      out.bits[i] = bits_of(y);
      out.any_nan[i] = (computed && std::isnan(y)) ? 1 : 0;
    } else if (std::isnan(y)) {
      // a NaN keeps its sign and its high payload bits and is made quiet (backend.h)
      out.bits[i] = (bits_of(y) >> 16) | 0x0040u;
      out.any_nan[i] = computed ? 1 : 0;
    } else {
      out.bits[i] = bits_of(bf16_by_value(y)) >> 16;
    }
  }
  return out;
}

// How many words of `got` (the bytes the operation wrote, in the result's type) are not what the definition says; `first` is the first such word.
inline std::size_t differing_words(const Shape& s, const std::vector<std::byte>& got, const Expected& want, std::size_t* first = nullptr) {
  const std::size_t size = word_size(s.to);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < want.bits.size() && (i + 1) * size <= got.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, got.data() + i * size, size);
    bool same = bits == want.bits[i];
    if (!same && want.any_nan[i] != 0) {
      // a NaN is a NaN: the exponent all ones and a payload that is not zero
      const bool is_nan = size == 4 ? (bits & 0x7fffffffu) > 0x7f800000u : (bits & 0x7fffu) > 0x7f80u;
      same = is_nan;
    }
    if (!same) {
      if (wrong == 0 && first != nullptr) *first = i;
      ++wrong;
    }
  }
  return wrong;
}

inline std::uint32_t word_bits(const Shape& s, const std::vector<std::byte>& bytes, std::size_t index) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, bytes.data() + index * word_size(s.to), word_size(s.to));
  return bits;
}

// The shapes both tests run: widths a card takes four at a time and ones it does not, one row and one column, a width of a model, and every pair of
// types with and without the affine step.
inline std::vector<Shape> shapes() {
  std::vector<Shape> out;
  const std::pair<std::int64_t, std::int64_t> extents[] = {
      {3, 16},      // a multiple of four, the wide path
      {5, 7},       // not a multiple of four: one column a thread
      {4, 1},       // one column
      {1, 64},      // one row
      {33, 48},     // a few quads a row, a ragged last block
      {257, 64},    // more quads than one block of threads
      {6, 130},     // two past a multiple of four
      {129, 1001},  // odd, and enough elements for a second wave
      {2, 5376},    // the hidden width of FastH3
  };
  for (const auto& extent : extents) {
    for (const DType from : {DType::F32, DType::BF16}) {
      for (const DType to : {DType::F32, DType::BF16}) {
        for (const bool affine : {false, true}) {
          Shape s;
          s.rows = extent.first;
          s.cols = extent.second;
          s.from = from;
          s.to = to;
          s.affine = affine;
          out.push_back(s);
        }
      }
    }
  }
  return out;
}

// Inputs for the case that tells a fused multiply-add from the two operations: x = 1 + 2^-12 and factor = 1 + 2^-12 give a product of 1 + 2^-11 +
// 2^-24, which float32 rounds (a tie, to the even) to 1 + 2^-11; the shift -(1 + 2^-11) then gives exactly 0. Fused, the product is not rounded and
// the sum is 2^-24.
inline Inputs fused_trap_inputs(const Shape& s) {
  Inputs in;
  const std::size_t n = static_cast<std::size_t>(s.rows * s.cols);
  const float x = 1.0f + std::ldexp(1.0f, -12);
  std::vector<float> values(n, x);
  if (s.from == DType::F32) {
    in.src = encode_f32(values);
  } else {
    // 1 + 2^-12 is not a bf16 value (it has 12 significant bits): use the bf16 of 1 + 2^-7 and a factor that gives the same trap at that precision
    in.src.resize(n * 2);
    const std::uint16_t half = 0x3f81u;  // 1 + 2^-7
    for (std::size_t i = 0; i < n; ++i) std::memcpy(in.src.data() + i * 2, &half, 2);
  }
  const std::size_t cols = static_cast<std::size_t>(s.cols);
  if (s.from == DType::F32) {
    in.factor.assign(cols, 1.0f + std::ldexp(1.0f, -12));
    in.shift.assign(cols, -(1.0f + std::ldexp(1.0f, -11)));
  } else {
    // The source is 1 + 2^-7 and the factor 1 + 2^-17 + 2^-23: their exact product, 1 + 2^-7 + 2^-17 + 2^-23 + 2^-24 + 2^-30, needs more bits than
    // a float32 holds (the spacing at 1 is 2^-23) and is rounded up, to 1 + 2^-7 + 2^-17 + 2^-22. The shift is the negation of that rounded product, so
    // the two operations give exactly 0 and a fused multiply-add gives the rounding error, -(2^-24 - 2^-30).
    const float factor = 1.0f + std::ldexp(1.0f, -17) + std::ldexp(1.0f, -23);
    in.factor.assign(cols, factor);
    const double exact = (1.0 + std::ldexp(1.0, -7)) * static_cast<double>(factor);  // exact in a double (31 significant bits)
    const float rounded = static_cast<float>(exact);                                  // one rounding, to nearest even
    in.shift.assign(cols, -rounded);
  }
  return in;
}

}  // namespace convert_rows_cases
