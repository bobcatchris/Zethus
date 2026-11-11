// Z-820 / Ruling 922: Fast HIP kernels for:
// (1) O5: Fused float32/bf16 -> uint8 RGB clamp + atomic non-finite count before D2H PCIe copy
// (2) O3 + Z-278: On-device W4 block dequantization (4-bit signed, group_size=32/64)
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float bfloat16_to_float(uint16_t val) {
  return __uint_as_float(static_cast<uint32_t>(val) << 16);
}

__device__ __forceinline__ uint16_t float_to_bfloat16(float val) {
  uint32_t u = __float_as_uint(val);
  uint32_t lsb = (u >> 16) & 1;
  u += 0x7fff + lsb;
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace

// O5: Fused float32 -> uint8 RGB clamp + atomic non-finite count
extern "C" __global__ __launch_bounds__(256) void zethus_export_u8_rgb_f32(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,
    unsigned long long* __restrict__ non_finite_count,
    uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  unsigned long long local_bad = 0;

  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = in[i];
    if (isnan(v) || isinf(v)) {
      ++local_bad;
      out[i] = 0;
    } else {
      const float scaled = (v + 1.0f) * 127.5f;
      const float clamped = fminf(fmaxf(scaled, 0.0f), 255.0f);
      out[i] = static_cast<uint8_t>(clamped);
    }
  }

  if (local_bad > 0) {
    atomicAdd(non_finite_count, local_bad);
  }
}

// O5: Fused bf16 -> uint8 RGB clamp + atomic non-finite count
extern "C" __global__ __launch_bounds__(256) void zethus_export_u8_rgb_bf16(
    const uint16_t* __restrict__ in,
    uint8_t* __restrict__ out,
    unsigned long long* __restrict__ non_finite_count,
    uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  unsigned long long local_bad = 0;

  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = bfloat16_to_float(in[i]);
    if (isnan(v) || isinf(v)) {
      ++local_bad;
      out[i] = 0;
    } else {
      const float scaled = (v + 1.0f) * 127.5f;
      const float clamped = fminf(fmaxf(scaled, 0.0f), 255.0f);
      out[i] = static_cast<uint8_t>(clamped);
    }
  }

  if (local_bad > 0) {
    atomicAdd(non_finite_count, local_bad);
  }
}

// O3 + Z-278: W4 block dequantization to float32
// q4: 4-bit signed weights packed 2-per-byte (low nibble first)
// scales: per-group float scales (group_size typically 32)
extern "C" __global__ __launch_bounds__(256) void zethus_dequant_w4_f32(
    const uint8_t* __restrict__ q4,
    const float* __restrict__ scales,
    float* __restrict__ out,
    uint32_t total_elements,
    uint32_t group_size) {
  const uint32_t packed_bytes = total_elements >> 1;
  const uint32_t stride = gridDim.x * kThreads;
  const uint32_t g_size = group_size > 0 ? group_size : 32u;

  for (uint32_t byte_idx = blockIdx.x * kThreads + threadIdx.x; byte_idx < packed_bytes; byte_idx += stride) {
    const uint8_t b = q4[byte_idx];
    const uint32_t elem_idx = byte_idx << 1;

    int8_t v0 = static_cast<int8_t>(b & 0x0Fu);
    if (v0 >= 8) v0 -= 16;

    int8_t v1 = static_cast<int8_t>((b >> 4) & 0x0Fu);
    if (v1 >= 8) v1 -= 16;

    const float s0 = scales[elem_idx / g_size];
    const float s1 = scales[(elem_idx + 1) / g_size];

    out[elem_idx] = static_cast<float>(v0) * s0;
    out[elem_idx + 1] = static_cast<float>(v1) * s1;
  }
}

// O3 + Z-278: W4 block dequantization to bfloat16
extern "C" __global__ __launch_bounds__(256) void zethus_dequant_w4_bf16(
    const uint8_t* __restrict__ q4,
    const float* __restrict__ scales,
    uint16_t* __restrict__ out,
    uint32_t total_elements,
    uint32_t group_size) {
  const uint32_t packed_bytes = total_elements >> 1;
  const uint32_t stride = gridDim.x * kThreads;
  const uint32_t g_size = group_size > 0 ? group_size : 32u;

  for (uint32_t byte_idx = blockIdx.x * kThreads + threadIdx.x; byte_idx < packed_bytes; byte_idx += stride) {
    const uint8_t b = q4[byte_idx];
    const uint32_t elem_idx = byte_idx << 1;

    int8_t v0 = static_cast<int8_t>(b & 0x0Fu);
    if (v0 >= 8) v0 -= 16;

    int8_t v1 = static_cast<int8_t>((b >> 4) & 0x0Fu);
    if (v1 >= 8) v1 -= 16;

    const float s0 = scales[elem_idx / g_size];
    const float s1 = scales[(elem_idx + 1) / g_size];

    out[elem_idx] = float_to_bfloat16(static_cast<float>(v0) * s0);
    out[elem_idx + 1] = float_to_bfloat16(static_cast<float>(v1) * s1);
  }
}
