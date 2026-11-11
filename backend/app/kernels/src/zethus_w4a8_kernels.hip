// The W4A8 decode on the card: a quantized weight layer's int8 rows, the operand the integer matrix units read.
//
// It is the device twin of native/formats/src/w4a8.cpp (zethus::w4a8::decode_rows) and must produce its bytes exactly,
// not approximately: the two are held to the same golden file (native/tests/data/w4a8_golden.json) and the device case
// of native/tests/backends/hip_w4a8_test.cpp compares the kernel's output to the host decoder's on layers cut from a
// real checkpoint. The rule, from zethus/formats/w4a8.hpp:
//
//   q[r, c] = clamp(rint(float32(codebook[index(r, c)] * e4m3(s_rel[r, c / 16]))), -127, 127),  NaN -> 0
//
// Three details are the whole of the difficulty and every one of them is a bit-exactness trap:
//
//   1. The FIRST value of a packed byte (the even column) is in its LOW nibble and the second in its HIGH nibble.
//      Swapping them still decodes "a" weight layer, so a test that only checks a shape would pass.
//   2. rint rounds to nearest with TIES TO EVEN. The default float-to-int conversion in C truncates, and
//      __float2int_rn is round-half-away, so neither is used. The rounding is done in integer arithmetic below so the
//      result does not depend on a compiler flag, an optimisation level or -ffp-contract: the product is float32
//      (one multiply, nothing fused), the rounding is on that float's own bits.
//   3. A NaN product is 0, a NaN E4M3 scale (0x7F or 0xFF) zeroes its whole group of 16, and the clamp is to
//      [-127, 127] (-128 is never produced, though an int8 register could hold it).
//
// One thread per output value: blockIdx.x is a row, threadIdx.x strides the columns. Rows are independent, so any
// split of the rows across blocks or launches gives the same bytes - the property the host decoder states and the
// pipeline's row-slicing decode relies on.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

// E4M3 (the scale's format), value for value the table in native/formats/src/nvfp4.cpp. Only finite values are used -
// 0x7F and 0xFF are the NaN encodings and are handled before this is called - so the NaN cases here are unreachable
// and present only to keep the switch total.
__device__ __forceinline__ float e4m3_value(uint8_t byte) {
  const int sign = (byte >> 7) & 1;
  const int exponent = (byte >> 3) & 0xF;
  const int mantissa = byte & 0x7;
  float magnitude;
  if (exponent == 0) {
    // subnormal: mantissa * 2^-9 (the host table's constant, exact in float32)
    magnitude = static_cast<float>(mantissa) * 0.001953125f;
  } else {
    // normal: (1 + mantissa/8) * 2^(exponent-7)
    const float scale = __int_as_float((exponent - 7 + 127) << 23);
    magnitude = (1.0f + static_cast<float>(mantissa) * 0.125f) * scale;
  }
  return sign ? -magnitude : magnitude;
}

// round-to-nearest-even of a float32 to int, without a conversion instruction, so the mode cannot be changed by a flag.
// Returns the rounded value as a signed 32-bit int; the caller clamps to [-127, 127].
__device__ __forceinline__ int rint_even(float x) {
  // |x| is well under 2^31 for a decoded weight, but the general form costs nothing and keeps a surprise value honest.
  const uint32_t bits = __float_as_uint(x);
  const int sign = (bits >> 31) ? -1 : 1;
  uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (magnitude >= 0x4B000000u) {  // |x| >= 2^23: every float is already an integer
    return __float2int_rn(x);
  }
  const uint32_t exponent = (magnitude >> 23) & 0xFF;
  const uint32_t mantissa = magnitude & 0x7FFFFFu;
  if (exponent == 0) {
    // |x| < 1: rounds to 0 except exactly 0.5, which ties to even (0).
    return 0;
  }
  const int shift = 150 - static_cast<int>(exponent);  // bits of the mantissa that fall below the point
  uint32_t value = mantissa | 0x800000u;               // the implicit leading one
  if (shift <= 0) {
    return sign * static_cast<int>(value << (-shift));
  }
  if (shift >= 24) {
    return 0;
  }
  const uint32_t kept = value >> shift;
  const uint32_t remainder = value & ((1u << shift) - 1u);
  const uint32_t halfway = 1u << (shift - 1);
  uint32_t rounded = kept;
  if (remainder > halfway || (remainder == halfway && (kept & 1u))) ++rounded;
  return sign * static_cast<int>(rounded);
}

// The host's quantize_value, value for value: one float32 multiply, NaN to 0, round to nearest even, clamp to +-127.
__device__ __forceinline__ int8_t quantize_value(float codebook_value, float scale) {
  const float product = codebook_value * scale;
  if (product != product) return 0;  // NaN
  const int rounded = rint_even(product);
  if (rounded >= 127) return 127;
  if (rounded <= -127) return -127;
  return static_cast<int8_t>(rounded);
}

}  // namespace

// One block per output row. threads.x threads stride the columns of the row; every thread owns whole groups of 16 in
// the common case (the block size is a multiple of 16 and in_features is too), but the loop does not assume it: it
// decodes the value at its own column and re-derives its group from the column index, so any block size is correct.
extern "C" __global__ __launch_bounds__(256) void zethus_w4a8_decode_rows(
    const uint8_t* __restrict__ packed,   // [out_features, in_features / 2]
    const uint8_t* __restrict__ scales,   // [out_features, in_features / 16]  E4M3 bytes
    const float* __restrict__ codebook,   // [16]
    int8_t* __restrict__ out,             // [out_features - row_begin, in_features]
    int row_begin, int row_end, int in_features) {
  const int row = row_begin + static_cast<int>(blockIdx.x);
  if (row >= row_end) return;
  const int groups = in_features / 16;
  const int row_bytes = in_features / 2;
  const uint8_t* row_packed = packed + static_cast<int64_t>(row) * row_bytes;
  const uint8_t* row_scales = scales + static_cast<int64_t>(row) * groups;
  int8_t* row_out = out + static_cast<int64_t>(blockIdx.x) * in_features;
  for (int col = threadIdx.x; col < in_features; col += blockDim.x) {
    const uint8_t scale_byte = row_scales[col / 16];
    if (scale_byte == 0x7F || scale_byte == 0xFF) {
      // Z-809: a NaN E4M3 scale byte zeroes its group of 16; at this column the value is zero.
      row_out[col] = 0;
      continue;
    }
    const float scale = e4m3_value(scale_byte);
    const uint8_t byte = row_packed[col / 2];
    // the even column is the low nibble (host rule; swapping these two is undetectable by shape)
    const int index = (col & 1) ? (byte >> 4) : (byte & 0xF);
    row_out[col] = quantize_value(codebook[index], scale);
  }
}