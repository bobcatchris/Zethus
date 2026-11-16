// The NVFP4 decode on the card: a quantized weight layer's rows decoded to BF16 or F32.
//
// Device twin of native/formats/src/nvfp4.cpp (zethus::nvfp4::decode_rows) matching its arithmetic value for value:
//   weight = value(code) * e4m3(block_scale) * tensor_scale
//
// E2M1 codebook: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit in bit 3.
// First code in a byte is in high nibble.
// Scale tiles swizzled in 128x4 row-tile-major order.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float e2m1_value(unsigned code) {
  const float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float mag = kMags[code & 7u];
  return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float e4m3_value(uint8_t byte) {
  const int sign = (byte >> 7) & 1;
  const int exponent = (byte >> 3) & 0xF;
  const int mantissa = byte & 0x7;
  float magnitude;
  if (exponent == 0) {
    // subnormal: m * 2^-9
    magnitude = static_cast<float>(mantissa) * 0.001953125f;
  } else if (exponent == 15 && mantissa == 7) {
    return 0.0f;  // NaN -> 0
  } else {
    const float scale = __int_as_float((exponent - 7 + 127) << 23);
    magnitude = (1.0f + static_cast<float>(mantissa) * 0.125f) * scale;
  }
  return sign ? -magnitude : magnitude;
}

__device__ __forceinline__ uint16_t round_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

__device__ __forceinline__ uint16_t round_f16(float value) {
  const uint32_t x = __float_as_uint(value);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t mag = x & 0x7fffffffu;
  if (mag >= 0x7f800000u) {
    if (mag > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (mag >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7c00u);
  if (mag < 0x33000000u) return static_cast<uint16_t>(sign);
  if (mag < 0x38800000u) {
    const uint32_t shift = 125u - (mag >> 23);
    const uint32_t mant = (mag & 0x7fffffu) | 0x800000u;
    const uint32_t rounding = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
    return static_cast<uint16_t>(sign | ((mant + rounding) >> shift));
  }
  const uint32_t exp = ((mag >> 23) - 127u + 15u) << 10;
  const uint32_t mant = mag & 0x7fffffu;
  const uint32_t rounding = 0xfffu + ((mant >> 13) & 1u);
  return static_cast<uint16_t>(sign | exp | ((mant + rounding) >> 13));
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void zethus_nvfp4_decode_rows(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    float tensor_scale,
    void* __restrict__ out,
    int row_begin, int row_end, int in_features, int out_dtype) {
  int r = row_begin + static_cast<int>(blockIdx.x);
  if (r >= row_end) return;

  const uint32_t k_tiles = (static_cast<uint32_t>(in_features) + 63u) / 64u;
  const uint8_t* row_packed = packed + static_cast<uint64_t>(r) * (static_cast<uint64_t>(in_features) / 2u);

  const uint32_t in_tile = static_cast<uint32_t>(r) % 128u;
  const uint64_t tile_row = static_cast<uint64_t>(r) / 128u;
  const uint64_t row_part = static_cast<uint64_t>(in_tile % 32u) * 16u + static_cast<uint64_t>(in_tile / 32u) * 4u;

  for (int col = static_cast<int>(threadIdx.x); col < in_features; col += static_cast<int>(blockDim.x)) {
    const uint32_t group = static_cast<uint32_t>(col) / 16u;
    const uint64_t scale_offset = (tile_row * static_cast<uint64_t>(k_tiles) + group / 4u) * 512u + row_part + (group % 4u);
    const uint8_t scale_byte = scales[scale_offset];
    const float block_scale = e4m3_value(scale_byte);

    const uint8_t byte = row_packed[col / 2];
    const unsigned code = (col % 2 == 0) ? (byte >> 4) : (byte & 0xFu);
    const float val = e2m1_value(code) * block_scale * tensor_scale;

    const uint64_t out_idx = static_cast<uint64_t>(r - row_begin) * static_cast<uint64_t>(in_features) + static_cast<uint64_t>(col);
    if (out_dtype == 1) {  // BF16
      static_cast<uint16_t*>(out)[out_idx] = round_bf16(val);
    } else if (out_dtype == 0) {  // F32
      static_cast<float*>(out)[out_idx] = val;
    } else {  // F16
      static_cast<uint16_t*>(out)[out_idx] = round_f16(val);
    }
  }
}
