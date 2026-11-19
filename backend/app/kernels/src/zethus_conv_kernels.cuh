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
//
// CONV and CONV_TRANSPOSE with bf16 activations, filter and bias also have a second implementation at the end of this file, on the matrix cores
// (mma.sync m16n8k16, float32 accumulate): a 128 x 128 x 32 block tile, three-stage cp.async pipeline, ldmatrix fragments. The runner picks it
// when the per-group channel counts are multiples of 8 and the buffers are aligned (zethus_ops_cuda.cpp, conv_uses_matrix_cores) and keeps the
// float32 kernels above for everything else; ZETHUS_CONV_KERNEL=float32 forces them. The ABI leaves the order of accumulation to the backend
// (backend.h, CONV: "the order of accumulation is the backend's"), so the two differ in the last bit of some elements and each is within the
// shared conformance tolerance of the exact result (cuda_conv_mma_test sweeps the geometries against a double-precision oracle).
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

// ------------------------------------------------------------------------------ depthwise CONV and CONV_TRANSPOSE (groups = channels)
//
// A depthwise request (groups == channels in == channels out: one input channel and one output channel per group) is what a vocoder's anti-aliased
// activations send, 200 or so times a clip: a 12-tap filter on every channel on its own. The implicit GEMMs above give every group a 64 x 64 tile of
// which one column is real and a 16-deep step of which one channel is real, so a depthwise layer ran at about a hundredth of the card's rate (12.8 ms
// a call, 2.6 s of a 5 s LTX clip, measured with Nsight). Here one thread owns one output element and walks its taps.
//
// The result is the tiled kernels' result to the bit, not merely within the tolerance. The tiled kernels add the taps in ascending tap order, one fused
// multiply-add per tap on a float32 accumulator that starts at +0.0, add the bias to the sum and round once; a tap that meets no input contributes a
// product of two zeros, which leaves the sum as it was. This kernel does exactly that sum with the taps that meet an input (ascending, fused) and the
// same bias and rounding, and cuda_conv_depthwise_test holds the two kernels to the same bytes on every geometry it sweeps (ZETHUS_CONV_DEPTHWISE=off
// runs the tiled kernels for a depthwise request, as the diagnostic and the reference).
namespace {

// The input position along `axis` that output coordinate `o` reads at tap `k`, or -1 when the tap lands in zero padding; outside the input the axis
// either repeats its edge element (replicate) or contributes nothing. The same arithmetic as conv_input_row, one axis at a time.
__device__ __forceinline__ int32_t conv_axis_source(const ZethusConvArgs& a, int axis, int32_t o, int32_t k) {
  int32_t p = o * static_cast<int32_t>(a.stride[axis]) - static_cast<int32_t>(a.pad_before[axis]) + k * static_cast<int32_t>(a.dilation[axis]);
  const int32_t extent = static_cast<int32_t>(a.extent[axis]);
  if (p < 0 || p >= extent) {
    if (((a.replicate >> axis) & 1u) == 0u) return -1;
    p = p < 0 ? 0 : extent - 1;
  }
  return p;
}

// The same for CONV_TRANSPOSE (transpose_input_row, one axis at a time): the tap meets an input position when o + pad_before - k * dilation is an exact
// multiple of the stride.
__device__ __forceinline__ int32_t transpose_axis_source(const ZethusConvArgs& a, int axis, int32_t o, int32_t k) {
  const int32_t numerator = o + static_cast<int32_t>(a.pad_before[axis]) - k * static_cast<int32_t>(a.dilation[axis]);
  const int32_t stride = static_cast<int32_t>(a.stride[axis]);
  if (numerator % stride != 0) return -1;
  int32_t p = numerator / stride;
  const int32_t extent = static_cast<int32_t>(a.extent[axis]);
  if (p < 0 || p >= extent) {
    if (((a.replicate >> axis) & 1u) == 0u) return -1;
    p = p < 0 ? 0 : extent - 1;
  }
  return p;
}

template <class A, class W, bool kTransposed>
__device__ __forceinline__ void conv_depthwise(const ZethusConvArgs& a) {
  const uint32_t total = a.positions * a.cout;
  const uint32_t step = gridDim.x * kThreads;
  const uint32_t taps = a.kernel[0] * a.kernel[1] * a.kernel[2];
  for (uint32_t e = blockIdx.x * kThreads + threadIdx.x; e < total; e += step) {
    // e is the element [position, channel] of y: the channel runs fastest, so a warp reads and writes whole rows.
    const uint32_t c = e % a.cout;
    const uint32_t m = e / a.cout;
    const int32_t o2 = static_cast<int32_t>(m % a.out_extent[2]);
    const uint32_t r = m / a.out_extent[2];
    const int32_t o1 = static_cast<int32_t>(r % a.out_extent[1]);
    const int32_t o0 = static_cast<int32_t>(r / a.out_extent[1]);

    float acc = 0.0f;
    for (uint32_t k0 = 0; k0 < a.kernel[0]; ++k0) {
      const int32_t p0 = kTransposed ? transpose_axis_source(a, 0, o0, static_cast<int32_t>(k0)) : conv_axis_source(a, 0, o0, static_cast<int32_t>(k0));
      if (p0 < 0) continue;
      for (uint32_t k1 = 0; k1 < a.kernel[1]; ++k1) {
        const int32_t p1 = kTransposed ? transpose_axis_source(a, 1, o1, static_cast<int32_t>(k1)) : conv_axis_source(a, 1, o1, static_cast<int32_t>(k1));
        if (p1 < 0) continue;
        const int32_t plane = (p0 * static_cast<int32_t>(a.extent[1]) + p1) * static_cast<int32_t>(a.extent[2]);
        for (uint32_t k2 = 0; k2 < a.kernel[2]; ++k2) {
          const int32_t p2 = kTransposed ? transpose_axis_source(a, 2, o2, static_cast<int32_t>(k2)) : conv_axis_source(a, 2, o2, static_cast<int32_t>(k2));
          if (p2 < 0) continue;
          const uint32_t tap = (k0 * a.kernel[1] + k1) * a.kernel[2] + k2;  // ascending, as the tiled kernels' depth runs
          acc = fmaf(A::load(a.x, static_cast<uint32_t>((plane + p2) * static_cast<int32_t>(a.cin)) + c), W::load(a.weight, c * taps + tap), acc);
        }
      }
    }
    if (a.bias != nullptr) acc += W::load(a.bias, c);
    A::store(a.y, e, acc);
  }
}

}  // namespace

#define ZETHUS_CONV_DEPTHWISE(A, an, W, wn)                                                                              \
  ZETHUS_KERNEL void zethus_conv_depthwise_##an##_##wn(ZethusConvArgs args) { conv_depthwise<A, W, false>(args); }       \
  ZETHUS_KERNEL void zethus_conv_transpose_depthwise_##an##_##wn(ZethusConvArgs args) { conv_depthwise<A, W, true>(args); }

ZETHUS_FOR_EVERY_PAIR(ZETHUS_CONV_DEPTHWISE)

// ------------------------------------------------------------------------------ CONV and CONV_TRANSPOSE on the matrix cores (bf16)
//
// The same implicit GEMM as conv_tiled and conv_transpose_tiled, run on the tensor cores: mma.sync m16n8k16 with bf16 operands and a
// float32 accumulator, which is what the ABI asks of CONV ("products are float32 and so is the sum, or wider; the order of accumulation is
// the backend's"). The bias joins the float32 sum and the element is rounded once to bf16 at the store, exactly as the float32 kernels do;
// what differs is the order in which the products are added, so a result can differ from the float32 kernel's in the last bit of a float32
// sum and, rarely, in the last bit of the bf16 it rounds to. The conformance suite judges it with the same tolerance as the other kernel.
//
//   Block tile   128 positions x 128 output channels of one group, 32 input channels deep per step (inside one tap), 8 warps of 64 x 32.
//   Pipeline     three stages of cp.async (16 bytes at a time, L2 only): while a stage is multiplied the next two are on their way. The
//                gather zero fills a piece that is padding, a piece past the channels and a row past the last position (src-size 0).
//   Shared       both tiles are stored with an XOR swizzle so that ldmatrix reads 8 rows without a bank conflict. 48 KB, two blocks an SM.
//   Operands     bf16 activations, filter and bias; every group has a multiple of 8 input and of 8 output channels (a 16-byte piece of a
//                row is then whole), and the runner has checked that x and the filter are 16-byte aligned and y 4-byte aligned. Any other
//                request runs the float32 kernels above, which take every geometry; the strides, dilations, groups, padding and
//                replication of the ABI are all here, since the gather is the float32 kernels' own (conv_input_row, transpose_input_row).
//   CONV         the filter is [cout, tap, cin of the group]: a column's depth is contiguous, so the B tile is stored [column][k] and
//                ldmatrix reads it as it is.
//   CONV_TRANSPOSE  the filter is [cin, tap, cout of the group]: a row of the filter is the columns, contiguous, so the B tile is stored
//                [k][column] and ldmatrix.trans turns it into the fragment the matrix core wants.
namespace {

constexpr uint32_t kMmaTileM = 128;                              // output positions per block
constexpr uint32_t kMmaTileN = 128;                              // output channels per block
constexpr uint32_t kMmaTileK = 32;                               // input channels per step
constexpr uint32_t kMmaStages = 3;                               // cp.async stages in flight
constexpr uint32_t kMmaTileBytes = kMmaTileM * kMmaTileK * 2u;  // one operand tile of one stage: 8,192 bytes
static_assert(kThreads == 256, "the loaders and the warp layout below are written for 8 warps");
static_assert(kMmaTileM == kMmaTileN, "the A and the B tile are the same size");

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

// 16 bytes from global to shared; a piece that is not valid is filled with zeros (src-size 0 reads nothing).
__device__ __forceinline__ void copy_piece_async(uint32_t destination, const void* source, bool valid) {
  const uint32_t bytes = valid ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(destination), "l"(source), "r"(bytes) : "memory");
}

__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int kPending>
__device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Four 8x8 matrices of 16-bit values from shared memory: each lane gives the address of one row of one matrix (lanes 0-7 the rows of the
// first, 8-15 of the second, ...) and takes the fragment element of its own.
__device__ __forceinline__ void load_matrices(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

__device__ __forceinline__ void load_matrices_transposed(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

// c += a * b for one 16 x 8 x 16 product: bf16 operands, float32 accumulator.
__device__ __forceinline__ void multiply_accumulate(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool kTranspose>
__device__ __forceinline__ void conv_mma_bf16(const ZethusConvArgs& a) {
  __shared__ __attribute__((aligned(128))) uint8_t stage_memory[kMmaStages * 2u * kMmaTileBytes];  // [stage][A tile, B tile]

  const uint32_t block = blockIdx.x;
  const uint32_t tile_n = block % a.tiles_n;
  const uint32_t rest = block / a.tiles_n;
  const uint32_t tile_m = rest % a.tiles_m;
  const uint32_t group = rest / a.tiles_m;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_m = warp & 1u;  // this warp's rows: 64 * warp_m ...
  const uint32_t warp_n = warp >> 1;  // and columns: 32 * warp_n ...

  const uint32_t taps = a.kernel[0] * a.kernel[1] * a.kernel[2];
  const uint32_t cin_group = a.cin_group;
  const uint32_t chunks = (cin_group + kMmaTileK - 1u) / kMmaTileK;  // steps in one tap
  const uint32_t steps = taps * chunks;
  const uint32_t row_base = tile_m * kMmaTileM;
  const uint32_t column_base = tile_n * kMmaTileN;  // within the group's output channels
  const uint32_t group_in = group * cin_group;
  const uint32_t group_out = group * a.cout_group;
  const uint16_t* x = static_cast<const uint16_t*>(a.x);
  const uint16_t* weight = static_cast<const uint16_t*>(a.weight);

  // Loading. A thread gathers two 16-byte pieces of the A tile (rows load_row and load_row + 64, piece load_piece of the 4 that make a
  // 32-channel row) and two of the B tile: for CONV the same layout, for CONV_TRANSPOSE channel k = filter_row (and + 16), piece
  // filter_piece of the 16 that make 128 columns.
  const uint32_t load_piece = tid & 3u;
  const uint32_t load_row = tid >> 2;
  const uint32_t filter_piece = tid & 15u;
  const uint32_t filter_row = tid >> 4;

  int32_t row_o0[2], row_o1[2], row_o2[2];
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t m = row_base + load_row + 64u * i;
    if (m < a.positions) {
      row_o2[i] = static_cast<int32_t>(m % a.out_extent[2]);
      const uint32_t r = m / a.out_extent[2];
      row_o1[i] = static_cast<int32_t>(r % a.out_extent[1]);
      row_o0[i] = static_cast<int32_t>(r / a.out_extent[1]);
    } else {
      row_o0[i] = row_o1[i] = row_o2[i] = -1;  // a row past the last position
    }
  }

  const uint32_t tiles_base = shared_address(stage_memory);

  auto load_step = [&](uint32_t stage, uint32_t step) {
    const uint32_t tap = step / chunks;
    const uint32_t ci0 = (step - tap * chunks) * kMmaTileK;  // the first input channel of this step
    const int32_t k2 = static_cast<int32_t>(tap % a.kernel[2]);
    const int32_t k1 = static_cast<int32_t>((tap / a.kernel[2]) % a.kernel[1]);
    const int32_t k0 = static_cast<int32_t>(tap / (a.kernel[2] * a.kernel[1]));
    const uint32_t a_tile = tiles_base + stage * 2u * kMmaTileBytes;
    const uint32_t b_tile = a_tile + kMmaTileBytes;

    const uint32_t ci = ci0 + load_piece * 8u;
    for (uint32_t i = 0; i < 2; ++i) {
      int32_t source = -1;
      if (row_o0[i] >= 0) {
        source = kTranspose ? transpose_input_row(a, row_o0[i], row_o1[i], row_o2[i], k0, k1, k2)
                            : conv_input_row(a, row_o0[i], row_o1[i], row_o2[i], k0, k1, k2);
      }
      const bool valid = source >= 0 && ci < cin_group;
      const uint16_t* from = valid ? x + (static_cast<size_t>(static_cast<uint32_t>(source)) + group_in + ci) : x;
      const uint32_t row = load_row + 64u * i;
      copy_piece_async(a_tile + row * 64u + ((load_piece ^ ((row >> 1) & 3u)) << 4), from, valid);
    }

    if (!kTranspose) {
      for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t row = load_row + 64u * i;  // the output channel within the tile
        const uint32_t column = column_base + row;
        const bool valid = column < a.cout_group && ci < cin_group;
        const uint16_t* from =
            valid ? weight + ((static_cast<size_t>(group_out + column) * taps + tap) * cin_group + ci) : weight;
        copy_piece_async(b_tile + row * 64u + ((load_piece ^ ((row >> 1) & 3u)) << 4), from, valid);
      }
    } else {
      const uint32_t column = column_base + filter_piece * 8u;
      for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t k = filter_row + 16u * i;  // the input channel within the step
        const uint32_t channel = ci0 + k;
        const bool valid = channel < cin_group && column < a.cout_group;
        const uint16_t* from =
            valid ? weight + ((static_cast<size_t>(group_in + channel) * taps + tap) * a.cout_group + column) : weight;
        copy_piece_async(b_tile + k * 256u + ((filter_piece ^ (k & 7u)) << 4), from, valid);
      }
    }
  };

  // Computing: the warp's 64 x 32 tile is 4 x 4 products of 16 x 8, two 16-deep halves a step.
  float acc[4][4][4];
  for (uint32_t i = 0; i < 4; ++i) {
    for (uint32_t j = 0; j < 4; ++j) {
      for (uint32_t e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    }
  }
  const uint32_t matrix = lane >> 3;    // which of the four matrices of an ldmatrix this lane addresses a row of
  const uint32_t matrix_row = lane & 7;  // and which row of it

  auto multiply_step = [&](uint32_t stage) {
    const uint32_t a_tile = tiles_base + stage * 2u * kMmaTileBytes;
    const uint32_t b_tile = a_tile + kMmaTileBytes;
    for (uint32_t half = 0; half < 2; ++half) {
      uint32_t fa[4][4];
      uint32_t fb[4][2];
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t row = 64u * warp_m + 16u * i + (matrix & 1u) * 8u + matrix_row;
        const uint32_t piece = 2u * half + (matrix >> 1);
        load_matrices(fa[i], a_tile + row * 64u + ((piece ^ ((row >> 1) & 3u)) << 4));
      }
      for (uint32_t pair = 0; pair < 2; ++pair) {  // two 8-column tiles at a time
        uint32_t r[4];
        if (!kTranspose) {
          const uint32_t column = 32u * warp_n + 16u * pair + (matrix >> 1) * 8u + matrix_row;
          const uint32_t piece = 2u * half + (matrix & 1u);
          load_matrices(r, b_tile + column * 64u + ((piece ^ ((column >> 1) & 3u)) << 4));
        } else {
          const uint32_t k = 16u * half + (matrix & 1u) * 8u + matrix_row;
          const uint32_t piece = 4u * warp_n + 2u * pair + (matrix >> 1);
          load_matrices_transposed(r, b_tile + k * 256u + ((piece ^ (k & 7u)) << 4));
        }
        fb[2 * pair][0] = r[0];
        fb[2 * pair][1] = r[1];
        fb[2 * pair + 1][0] = r[2];
        fb[2 * pair + 1][1] = r[3];
      }
      for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) multiply_accumulate(acc[i][j], fa[i], fb[j][0], fb[j][1]);
      }
    }
  };

  for (uint32_t s = 0; s + 1 < kMmaStages; ++s) {
    if (s < steps) load_step(s, s);
    copy_commit();
  }
  for (uint32_t step = 0; step < steps; ++step) {
    copy_wait<kMmaStages - 2>();  // this step's stage has arrived
    __syncthreads();              // and every warp has finished the step before it, whose stage the next load takes over
    const uint32_t next = step + kMmaStages - 1;
    if (next < steps) load_step(next % kMmaStages, next);
    copy_commit();
    multiply_step(step % kMmaStages);
  }

  // One rounding to bf16 per element, bias included. A thread holds pairs of adjacent columns, so the store is one 32-bit word.
  uint16_t* y = static_cast<uint16_t*>(a.y);
  for (uint32_t i = 0; i < 4; ++i) {
    for (uint32_t half = 0; half < 2; ++half) {
      const uint32_t m = row_base + 64u * warp_m + 16u * i + (lane >> 2) + 8u * half;
      if (m >= a.positions) continue;
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t column = column_base + 32u * warp_n + 8u * j + 2u * (lane & 3u);
        if (column >= a.cout_group) continue;  // cout_group is a multiple of 8, so the pair is whole
        float v0 = acc[i][j][2 * half];
        float v1 = acc[i][j][2 * half + 1];
        if (a.bias != nullptr) {
          v0 += BF16::load(a.bias, group_out + column);
          v1 += BF16::load(a.bias, group_out + column + 1u);
        }
        const uint32_t packed = static_cast<uint32_t>(round_bf16(v0)) | (static_cast<uint32_t>(round_bf16(v1)) << 16);
        *reinterpret_cast<uint32_t*>(y + (static_cast<size_t>(m) * a.cout + group_out + column)) = packed;
      }
    }
  }
}

}  // namespace

// CONV and CONV_TRANSPOSE on the matrix cores: zethus_conv_mma_bf16_bf16 and zethus_conv_transpose_mma_bf16_bf16. The grid is
// tiles_m x tiles_n x groups blocks of 128 x 128 (the runner works the tile counts out for this tile, not the float32 kernels').
#define ZETHUS_KERNEL_MMA extern "C" __global__ __launch_bounds__(256, 2)

ZETHUS_KERNEL_MMA void zethus_conv_mma_bf16_bf16(ZethusConvArgs args) { conv_mma_bf16<false>(args); }
ZETHUS_KERNEL_MMA void zethus_conv_transpose_mma_bf16_bf16(ZethusConvArgs args) { conv_mma_bf16<true>(args); }
