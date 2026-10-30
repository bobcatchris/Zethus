// What the card sustains on its WMMA instructions with nothing else going on (Z-153, the FastH3 step-time ladder): v_wmma on registers, eight
// independent accumulators a wave, no memory traffic. A GEMM cannot beat this; if it is close, the card is the limit and not the kernel.
//
// Measured on the RX 7900 XTX (HIP SDK 6.4, ~0.1 s per run, 2 to 8 blocks per WGP, operands fixed or changing):
//   int8 (v_wmma_i32_16x16x16_iu8)   101-109 TOPS   (hipBLAS at the FastH3 shapes on random int8 data: 106; on zeros: 123-130, so the card
//                                                    clocks down with the toggling of real operands; the 96 CUs at 2.526 GHz are 124 on paper)
//   int4 (v_wmma_i32_16x16x16_iu4)   194-203 TOPS   (twice the int8 rate: a 4-bit checkpoint is the only way past the int8 floor)
//
// Device code only: build_wmma_peak.ps1 compiles it with the SDK's clang for gfx1100 and wmma_peak_host.cpp loads and times it.
#include <hip/hip_runtime.h>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// `mutate` changes the operand bits every iteration (a few VALU ops against eight WMMAs), as a GEMM's loads do; without it the operands are constant.
extern "C" __global__ __launch_bounds__(256) void wmma_peak_int8(int* out, int iterations, unsigned seed, int mutate) {
  unsigned s = seed ^ (blockIdx.x * 2654435761u) ^ (threadIdx.x * 40503u) ^ 0x9E3779B9u;
  auto next = [&s]() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  };
  v4i a = {static_cast<int>(next()), static_cast<int>(next()), static_cast<int>(next()), static_cast<int>(next())};
  v4i b = {static_cast<int>(next()), static_cast<int>(next()), static_cast<int>(next()), static_cast<int>(next())};
  v8i c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iterations; ++i) {
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c3, false);
    c4 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c4, false);
    c5 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c5, false);
    c6 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c6, false);
    c7 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c7, false);
    if (mutate) {
      a.x ^= a.y << 1; a.y ^= a.z >> 3; a.z ^= a.w << 5; a.w ^= a.x >> 7;
      b.x ^= b.y << 2; b.y ^= b.z >> 4; b.z ^= b.w << 6; b.w ^= b.x >> 8;
    }
  }
  v8i t = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  int sum = t[0] ^ t[1] ^ t[2] ^ t[3] ^ t[4] ^ t[5] ^ t[6] ^ t[7];
  if (sum == 0x7fffffff) out[0] = sum;  // keeps the loop alive without a store per thread
}

extern "C" __global__ __launch_bounds__(256) void wmma_peak_int4(int* out, int iterations, unsigned seed, int mutate) {
  unsigned s = seed ^ (blockIdx.x * 2654435761u) ^ (threadIdx.x * 40503u) ^ 0x9E3779B9u;
  auto next = [&s]() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  };
  v2i a = {static_cast<int>(next()), static_cast<int>(next())};
  v2i b = {static_cast<int>(next()), static_cast<int>(next())};
  v8i c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iterations; ++i) {
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c3, false);
    c4 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c4, false);
    c5 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c5, false);
    c6 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c6, false);
    c7 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c7, false);
    if (mutate) {
      a.x ^= a.y << 1; a.y ^= a.x >> 3;
      b.x ^= b.y << 2; b.y ^= b.x >> 4;
    }
  }
  v8i t = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  int sum = t[0] ^ t[1] ^ t[2] ^ t[3] ^ t[4] ^ t[5] ^ t[6] ^ t[7];
  if (sum == 0x7fffffff) out[0] = sum;
}
