// The Veda tile-order kernels: the packed sequence moved into the tile order the sparse attention walks, back out, and
// the TripPool features the predictor reads. Their contract is ABI 1.5's GATHER_TILES, SCATTER_TILES and TRIP_POOL
// (native/abi/include/zethus/abi/backend.h); the permutation itself is the caller's (zethus/veda/layout.hpp), so
// nothing here builds one and the kernels are the same for every permutation.
//
// Only TRIP_POOL does arithmetic: the float32 mean, maximum and minimum over the real rows of a tile. Gather and scatter
// are pure movement, so a round trip is bit-exact by construction.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int kHeadDim = 128;

// 16-byte copies are safe when every row offset is a multiple of eight bf16 elements; otherwise the kernels fall back
// to two-element copies. Both paths are element-exact.
__device__ __forceinline__ bool vectorized(int64_t row_stride, int64_t out_stride) {
  return (row_stride % 8) == 0 && (out_stride % 8) == 0;
}

}  // namespace

// One block per slot. A padding slot (perm[slot] < 0) writes zeros.
extern "C" __global__ __launch_bounds__(256) void zethus_gather_tiles_bf16(
    const int32_t* __restrict__ perm, const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int slots, int heads, int head_first,
    int64_t row_stride, int64_t out_stride) {
  const int slot = blockIdx.x;
  if (slot >= slots) return;
  const int elements = heads * kHeadDim;
  uint16_t* dst = out + static_cast<int64_t>(slot) * out_stride;
  const int32_t row = perm[slot];
  if (row < 0) {
    for (int i = threadIdx.x * 2; i < elements; i += blockDim.x * 2) *reinterpret_cast<uint32_t*>(dst + i) = 0u;
    return;
  }
  const uint16_t* src = x + static_cast<int64_t>(row) * row_stride + static_cast<int64_t>(head_first) * kHeadDim;
  if (vectorized(row_stride, out_stride) && (head_first % 8) == 0) {
    for (int i = threadIdx.x * 8; i < elements; i += blockDim.x * 8) {
      *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    }
  } else {
    for (int i = threadIdx.x * 2; i < elements; i += blockDim.x * 2) {
      *reinterpret_cast<uint32_t*>(dst + i) = *reinterpret_cast<const uint32_t*>(src + i);
    }
  }
}

// The inverse: one block per slot, a padding slot written to the spare row so the caller needs no mask.
extern "C" __global__ __launch_bounds__(256) void zethus_scatter_tiles_bf16(
    const int32_t* __restrict__ perm, const uint16_t* __restrict__ tiled, uint16_t* __restrict__ out, int rows, int slots, int heads,
    int head_first, int64_t row_stride, int64_t out_stride) {
  const int slot = blockIdx.x;
  if (slot >= slots) return;
  const int elements = heads * kHeadDim;
  const int32_t row = perm[slot];
  const int64_t dest = row < 0 ? rows : row;
  const uint16_t* src = tiled + static_cast<int64_t>(slot) * out_stride;
  uint16_t* dst = out + dest * row_stride + static_cast<int64_t>(head_first) * kHeadDim;
  if (vectorized(row_stride, out_stride) && (head_first % 8) == 0) {
    for (int i = threadIdx.x * 8; i < elements; i += blockDim.x * 8) {
      *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    }
  } else {
    for (int i = threadIdx.x * 2; i < elements; i += blockDim.x * 2) {
      *reinterpret_cast<uint32_t*>(dst + i) = *reinterpret_cast<const uint32_t*>(src + i);
    }
  }
}

// One block per (tile, head); one thread per channel loops the tile's real rows. The maximum and minimum are over the
// real rows only, the mean is their float32 sum divided by valid[tile], and an empty tile writes zeros.
extern "C" __global__ __launch_bounds__(kHeadDim) void zethus_trip_pool_bf16(
    const uint16_t* __restrict__ tiles, const int32_t* __restrict__ valid, float* __restrict__ out, int heads, int video_tiles,
    int64_t out_stride) {
  const int tile = blockIdx.x;
  const int head = blockIdx.y;
  if (tile >= video_tiles || head >= heads) return;
  const int channel = threadIdx.x;
  const int32_t real = min(max(valid[tile], 0), 128);
  float sum = 0.0f;
  float high = -__builtin_huge_valf();
  float low = __builtin_huge_valf();
  const uint16_t* base = tiles + (static_cast<int64_t>(tile) * 128) * out_stride + static_cast<int64_t>(head) * kHeadDim + channel;
  for (int row = 0; row < real; ++row) {
    const uint16_t bits = base[static_cast<int64_t>(row) * out_stride];
    const float value = __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
    sum += value;
    high = value > high ? value : high;
    low = value < low ? value : low;
  }
  float* dst = out + (static_cast<int64_t>(head) * video_tiles + tile) * 3 * kHeadDim;
  if (real == 0) {
    dst[channel] = 0.0f;
    dst[kHeadDim + channel] = 0.0f;
    dst[2 * kHeadDim + channel] = 0.0f;
    return;
  }
  dst[channel] = sum / static_cast<float>(real);
  dst[kHeadDim + channel] = high;
  dst[2 * kHeadDim + channel] = low;
}
