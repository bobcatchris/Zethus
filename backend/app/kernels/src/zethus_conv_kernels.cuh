// ADD, DEPTH_TO_SPACE and CONV of backend ABI 1.2 as GPU kernels, with CONV_TRANSPOSE of ABI 1.3. This file is part of zethus_ops_kernels.cu (it is included
// at the end of it, after the storage types F32 and BF16, kThreads and the entry point macros it uses) and is not compiled on its
// own. The definitions of the operations are in zethus/abi/backend.h; the launch arguments are in zethus_conv_args.h.
//
// This is the CUDA port of zethus_conv_kernels.hpp (the HIP plugin's, as of commit 88316a44): the same tiling, entry points and arithmetic,
// as separate code. Unlike the row kernels it takes nvcc's default contraction (-fmad=true): the tile's multiply-adds are fused on both vendors.
//
//   ADD             y = x + a, one thread per element in a grid-stride loop, y may be x.
//   DEPTH_TO_SPACE  a gather: one thread per element of y reads its source element and copies the bits (2 or 4 bytes), so the
//                   result is exact whatever the values (NaN payloads included).
//   CONV            an implicit GEMM. Output positions are the rows of the product, output channels its columns and the taps of
//                   the filter times the input channels its depth; the input is gathered through the tap offsets, not
//                   materialised. A block computes a 64 x 64 tile of one group, in 16-deep steps through shared memory, with a
//                   4 x 4 micro tile per thread; the products and the sums are float32 and the output element is rounded once.
//                   The depth runs tap by tap and, inside a tap, channel chunk by channel chunk, so the offsets of the gather are
//                   worked out once per tap and not once per element. Any geometry the ABI allows runs here: strides, dilations,
//                   groups, asymmetric padding, replicated or zero padding per axis, any channel count (a chunk or a tile that
//                   runs past the channels is zero filled).
#include "zethus_conv_args.h"

namespace {

// ------------------------------------------------------------------------------------------------------------------ ADD

template <class A>
__device__ __forceinline__ void add(const void* x, const void* a, void* y, uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) A::store(y, i, A::load(x, i) + A::load(a, i));
}

// ------------------------------------------------------------------------------------------------------ DEPTH_TO_SPACE

// T is the unsigned integer type of the element's size: the elements are moved, never converted.
template <class T>
__device__ __forceinline__ void depth_to_space(const ZethusShuffleArgs& a) {
  const T* x = static_cast<const T*>(a.x);
  T* y = static_cast<T*>(a.y);
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t e = blockIdx.x * kThreads + threadIdx.x; e < a.count; e += stride) {
    // e is the element [frame, row, column, channel] of y.
    const uint32_t c = e % a.cout;
    uint32_t rest = e / a.cout;
    const uint32_t column = rest % a.out2;
    rest /= a.out2;
    const uint32_t row = rest % a.out1;
    const uint32_t frame = rest / a.out1 + a.drop;  // the frame before the first one was dropped
    const uint32_t i0 = frame / a.block0, o0 = frame % a.block0;
    const uint32_t i1 = row / a.block1, o1 = row % a.block1;
    const uint32_t i2 = column / a.block2, o2 = column % a.block2;
    // The channel digit order: (c, o0, o1, o2) with the row digit before the column digit, or the column digit first.
    const uint32_t channel = a.width_first != 0u ? ((c * a.block0 + o0) * a.block2 + o2) * a.block1 + o1
                                                 : ((c * a.block0 + o0) * a.block1 + o1) * a.block2 + o2;
    y[e] = x[((i0 * a.extent1 + i1) * a.extent2 + i2) * a.cin + channel];
  }
}

// ------------------------------------------------------------------------------------------------------------------ CONV

constexpr uint32_t kConvTileM = 64;  // output positions per block
constexpr uint32_t kConvTileN = 64;  // output channels per block
constexpr uint32_t kConvTileK = 16;  // input channels per step
constexpr uint32_t kConvLdsPad = 4;  // keeps the rows of a tile 16-byte aligned and staggers them over the banks

// The element offset (position * cin) of the input row that output position (o0, o1, o2) reads at tap (k0, k1, k2), or -1 when
// the tap lands in zero padding. Outside the input an axis either repeats its edge element (replicate) or contributes zeros.
__device__ __forceinline__ int32_t conv_input_row(const ZethusConvArgs& a, int32_t o0, int32_t o1, int32_t o2, int32_t k0, int32_t k1,
                                                  int32_t k2) {
  const int32_t o[3] = {o0, o1, o2};
  const int32_t k[3] = {k0, k1, k2};
  int32_t at[3];
  for (int axis = 0; axis < 3; ++axis) {
    int32_t p = o[axis] * static_cast<int32_t>(a.stride[axis]) - static_cast<int32_t>(a.pad_before[axis]) +
                k[axis] * static_cast<int32_t>(a.dilation[axis]);
    const int32_t extent = static_cast<int32_t>(a.extent[axis]);
    if (p < 0 || p >= extent) {
      if (((a.replicate >> axis) & 1u) == 0u) return -1;
      p = p < 0 ? 0 : extent - 1;
    }
    at[axis] = p;
  }
  return ((at[0] * static_cast<int32_t>(a.extent[1]) + at[1]) * static_cast<int32_t>(a.extent[2]) + at[2]) * static_cast<int32_t>(a.cin);
}

template <class A, class W>
__device__ __forceinline__ void conv_tiled(const ZethusConvArgs& a) {
  __shared__ __attribute__((aligned(16))) float tile_a[kConvTileK][kConvTileM + kConvLdsPad];  // [k][row]
  __shared__ __attribute__((aligned(16))) float tile_b[kConvTileK][kConvTileN + kConvLdsPad];  // [k][column]

  // The blocks are numbered with the column tile fastest, so the blocks that share an input tile run together, then the row
  // tile, then the group.
  const uint32_t block = blockIdx.x;
  const uint32_t tile_n = block % a.tiles_n;
  const uint32_t rest = block / a.tiles_n;
  const uint32_t tile_m = rest % a.tiles_m;
  const uint32_t group = rest / a.tiles_m;

  // Loading: a thread owns channel `lane_k` of the chunk for the four rows lane_r, lane_r + 16, lane_r + 32, lane_r + 48 of
  // each tile. Computing: it owns the 4 x 4 micro tile at rows 4 * ty.. and columns 4 * tx.. (the same numbers, read the other way).
  const uint32_t lane_k = threadIdx.x % kConvTileK;
  const uint32_t lane_r = threadIdx.x / kConvTileK;
  const uint32_t ty = lane_r;
  const uint32_t tx = lane_k;

  int32_t row_o0[4], row_o1[4], row_o2[4];
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t m = tile_m * kConvTileM + lane_r + 16u * i;
    if (m < a.positions) {
      row_o2[i] = static_cast<int32_t>(m % a.out_extent[2]);
      const uint32_t r = m / a.out_extent[2];
      row_o1[i] = static_cast<int32_t>(r % a.out_extent[1]);
      row_o0[i] = static_cast<int32_t>(r / a.out_extent[1]);
    } else {
      row_o0[i] = row_o1[i] = row_o2[i] = -1;  // marks a row past the last position
    }
  }

  const uint32_t taps = a.kernel[0] * a.kernel[1] * a.kernel[2];
  const uint32_t column_base = tile_n * kConvTileN;  // within the group's output channels
  const uint32_t group_in = group * a.cin_group;
  const uint32_t group_out = group * a.cout_group;

  float acc[4][4];
  for (uint32_t i = 0; i < 4; ++i) {
    for (uint32_t j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }

  for (uint32_t tap = 0; tap < taps; ++tap) {
    const int32_t k2 = static_cast<int32_t>(tap % a.kernel[2]);
    const int32_t k1 = static_cast<int32_t>((tap / a.kernel[2]) % a.kernel[1]);
    const int32_t k0 = static_cast<int32_t>(tap / (a.kernel[2] * a.kernel[1]));
    int32_t source[4];  // the input row of each gathered row at this tap
    for (uint32_t i = 0; i < 4; ++i) {
      source[i] = row_o0[i] < 0 ? -1 : conv_input_row(a, row_o0[i], row_o1[i], row_o2[i], k0, k1, k2);
    }

    for (uint32_t chunk = 0; chunk < a.cin_group; chunk += kConvTileK) {
      const uint32_t ci = chunk + lane_k;
      float va[4], vb[4];
      for (uint32_t i = 0; i < 4; ++i) {
        va[i] = (source[i] >= 0 && ci < a.cin_group) ? A::load(a.x, static_cast<uint32_t>(source[i]) + group_in + ci) : 0.0f;
        const uint32_t column = column_base + lane_r + 16u * i;
        vb[i] = (column < a.cout_group && ci < a.cin_group) ? W::load(a.weight, ((group_out + column) * taps + tap) * a.cin_group + ci) : 0.0f;
      }
      __syncthreads();  // the previous chunk has been read
      for (uint32_t i = 0; i < 4; ++i) {
        tile_a[lane_k][lane_r + 16u * i] = va[i];
        tile_b[lane_k][lane_r + 16u * i] = vb[i];
      }
      __syncthreads();
      for (uint32_t kk = 0; kk < kConvTileK; ++kk) {
        const float4 av = *reinterpret_cast<const float4*>(&tile_a[kk][4u * ty]);
        const float4 bv = *reinterpret_cast<const float4*>(&tile_b[kk][4u * tx]);
        acc[0][0] += av.x * bv.x;
        acc[0][1] += av.x * bv.y;
        acc[0][2] += av.x * bv.z;
        acc[0][3] += av.x * bv.w;
        acc[1][0] += av.y * bv.x;
        acc[1][1] += av.y * bv.y;
        acc[1][2] += av.y * bv.z;
        acc[1][3] += av.y * bv.w;
        acc[2][0] += av.z * bv.x;
        acc[2][1] += av.z * bv.y;
        acc[2][2] += av.z * bv.z;
        acc[2][3] += av.z * bv.w;
        acc[3][0] += av.w * bv.x;
        acc[3][1] += av.w * bv.y;
        acc[3][2] += av.w * bv.z;
        acc[3][3] += av.w * bv.w;
      }
    }
  }

  // One rounding to the output type per element, bias included.
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t m = tile_m * kConvTileM + 4u * ty + i;
    if (m >= a.positions) continue;
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t column = column_base + 4u * tx + j;
      if (column >= a.cout_group) continue;
      float value = acc[i][j];
      if (a.bias != nullptr) value += W::load(a.bias, group_out + column);
      A::store(a.y, m * a.cout + group_out + column, value);
    }
  }
}

}  // namespace

// ----------------------------------------------------------------------------------------------------- entry points

// ADD and DEPTH_TO_SPACE take no vector: they exist for the activation type only, and the name ends in f32 like the other
// operations of that kind.
#define ZETHUS_ADD(A, an)                                                                                  \
  ZETHUS_KERNEL void zethus_add_##an##_f32(const void* x, const void* a, void* y, uint32_t count) { add<A>(x, a, y, count); }

ZETHUS_ADD(F32, f32)
ZETHUS_ADD(BF16, bf16)

ZETHUS_KERNEL void zethus_depth_to_space_f32_f32(ZethusShuffleArgs args) { depth_to_space<uint32_t>(args); }
ZETHUS_KERNEL void zethus_depth_to_space_bf16_f32(ZethusShuffleArgs args) { depth_to_space<uint16_t>(args); }

// CONV: zethus_conv_<activation type>_<filter and bias type>.
#define ZETHUS_CONV(A, an, W, wn) \
  ZETHUS_KERNEL void zethus_conv_##an##_##wn(ZethusConvArgs args) { conv_tiled<A, W>(args); }

ZETHUS_FOR_EVERY_PAIR(ZETHUS_CONV)

// ------------------------------------------------------------------------------------------------ CONV_TRANSPOSE (ABI 1.3)

// The element offset (position * cin) of the input row that output position (o0, o1, o2) reads at tap (k0, k1, k2), or -1
// when the tap meets no input position. A tap meets an input position when (o + pad_before - k * dilation) is an exact
// multiple of stride; the quotient is the position, clamped to the edge on either side with replicate, as the ABI says.
__device__ __forceinline__ int32_t transpose_input_row(const ZethusConvArgs& a, int32_t o0, int32_t o1, int32_t o2, int32_t k0, int32_t k1,
                                                       int32_t k2) {
  const int32_t o[3] = {o0, o1, o2};
  const int32_t k[3] = {k0, k1, k2};
  int32_t at[3];
  for (int axis = 0; axis < 3; ++axis) {
    const int32_t numerator = o[axis] + static_cast<int32_t>(a.pad_before[axis]) - k[axis] * static_cast<int32_t>(a.dilation[axis]);
    const int32_t stride = static_cast<int32_t>(a.stride[axis]);
    if (numerator % stride != 0) return -1;
    int32_t p = numerator / stride;
    const int32_t extent = static_cast<int32_t>(a.extent[axis]);
    if (p < 0 || p >= extent) {
      if (((a.replicate >> axis) & 1u) == 0u) return -1;
      p = p < 0 ? 0 : extent - 1;
    }
    at[axis] = p;
  }
  return ((at[0] * static_cast<int32_t>(a.extent[1]) + at[1]) * static_cast<int32_t>(a.extent[2]) + at[2]) * static_cast<int32_t>(a.cin);
}

// The same implicit GEMM as conv_tiled with the gather of CONV_TRANSPOSE: rows are output positions, columns are the output
// channels of one group, and the depth of one tap is the group's input channels. The filter is [cin, tap, cout of the
// group], so the B tile of a tap reads it the other way round from CONV's.
template <class A, class W>
__device__ __forceinline__ void conv_transpose_tiled(const ZethusConvArgs& a) {
  __shared__ __attribute__((aligned(16))) float tile_a[kConvTileK][kConvTileM + kConvLdsPad];
  __shared__ __attribute__((aligned(16))) float tile_b[kConvTileK][kConvTileN + kConvLdsPad];

  const uint32_t block = blockIdx.x;
  const uint32_t tile_n = block % a.tiles_n;
  const uint32_t rest = block / a.tiles_n;
  const uint32_t tile_m = rest % a.tiles_m;
  const uint32_t group = rest / a.tiles_m;

  const uint32_t lane_k = threadIdx.x % kConvTileK;
  const uint32_t lane_r = threadIdx.x / kConvTileK;
  const uint32_t ty = lane_r;
  const uint32_t tx = lane_k;

  int32_t row_o0[4], row_o1[4], row_o2[4];
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t m = tile_m * kConvTileM + lane_r + 16u * i;
    if (m < a.positions) {
      row_o2[i] = static_cast<int32_t>(m % a.out_extent[2]);
      const uint32_t r = m / a.out_extent[2];
      row_o1[i] = static_cast<int32_t>(r % a.out_extent[1]);
      row_o0[i] = static_cast<int32_t>(r / a.out_extent[1]);
    } else {
      row_o0[i] = row_o1[i] = row_o2[i] = -1;
    }
  }

  const uint32_t taps = a.kernel[0] * a.kernel[1] * a.kernel[2];
  const uint32_t column_base = tile_n * kConvTileN;
  const uint32_t group_in = group * a.cin_group;
  const uint32_t group_out = group * a.cout_group;

  float acc[4][4];
  for (uint32_t i = 0; i < 4; ++i) {
    for (uint32_t j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }

  for (uint32_t tap = 0; tap < taps; ++tap) {
    const int32_t k2 = static_cast<int32_t>(tap % a.kernel[2]);
    const int32_t k1 = static_cast<int32_t>((tap / a.kernel[2]) % a.kernel[1]);
    const int32_t k0 = static_cast<int32_t>(tap / (a.kernel[2] * a.kernel[1]));
    int32_t source[4];
    for (uint32_t i = 0; i < 4; ++i) {
      source[i] = row_o0[i] < 0 ? -1 : transpose_input_row(a, row_o0[i], row_o1[i], row_o2[i], k0, k1, k2);
    }

    for (uint32_t chunk = 0; chunk < a.cin_group; chunk += kConvTileK) {
      const uint32_t ci = chunk + lane_k;
      float va[4], vb[4];
      for (uint32_t i = 0; i < 4; ++i) {
        va[i] = (source[i] >= 0 && ci < a.cin_group) ? A::load(a.x, static_cast<uint32_t>(source[i]) + group_in + ci) : 0.0f;
        const uint32_t column = column_base + lane_r + 16u * i;
        vb[i] = (column < a.cout_group && ci < a.cin_group)
                    ? W::load(a.weight, ((group_in + ci) * taps + tap) * a.cout_group + column)
                    : 0.0f;
      }
      __syncthreads();
      for (uint32_t i = 0; i < 4; ++i) {
        tile_a[lane_k][lane_r + 16u * i] = va[i];
        tile_b[lane_k][lane_r + 16u * i] = vb[i];
      }
      __syncthreads();
      for (uint32_t kk = 0; kk < kConvTileK; ++kk) {
        const float4 av = *reinterpret_cast<const float4*>(&tile_a[kk][4u * ty]);
        const float4 bv = *reinterpret_cast<const float4*>(&tile_b[kk][4u * tx]);
        acc[0][0] += av.x * bv.x;
        acc[0][1] += av.x * bv.y;
        acc[0][2] += av.x * bv.z;
        acc[0][3] += av.x * bv.w;
        acc[1][0] += av.y * bv.x;
        acc[1][1] += av.y * bv.y;
        acc[1][2] += av.y * bv.z;
        acc[1][3] += av.y * bv.w;
        acc[2][0] += av.z * bv.x;
        acc[2][1] += av.z * bv.y;
        acc[2][2] += av.z * bv.z;
        acc[2][3] += av.z * bv.w;
        acc[3][0] += av.w * bv.x;
        acc[3][1] += av.w * bv.y;
        acc[3][2] += av.w * bv.z;
        acc[3][3] += av.w * bv.w;
      }
    }
  }

  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t m = tile_m * kConvTileM + 4u * ty + i;
    if (m >= a.positions) continue;
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t column = column_base + 4u * tx + j;
      if (column >= a.cout_group) continue;
      float value = acc[i][j];
      if (a.bias != nullptr) value += W::load(a.bias, group_out + column);
      A::store(a.y, m * a.cout + group_out + column, value);
    }
  }
}

// CONV_TRANSPOSE: zethus_conv_transpose_<activation type>_<filter and bias type>.
#define ZETHUS_CONV_TRANSPOSE(A, an, W, wn) \
  ZETHUS_KERNEL void zethus_conv_transpose_##an##_##wn(ZethusConvArgs args) { conv_transpose_tiled<A, W>(args); }

ZETHUS_FOR_EVERY_PAIR(ZETHUS_CONV_TRANSPOSE)
