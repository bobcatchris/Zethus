// The Veda tile-order kernels: the packed sequence moved into the tile order the sparse attention walks, back out, and
// the TripPool features the predictor reads. Their contract is ABI 1.5's GATHER_TILES, SCATTER_TILES and TRIP_POOL
// (native/abi/include/zethus/abi/backend.h); the permutation itself is the caller's (zethus/veda/layout.hpp), so
// nothing here builds one and the kernels are the same for every permutation.
//
// Only TRIP_POOL does arithmetic: the float32 mean, maximum and minimum over the real rows of a tile. Gather and scatter
// are pure movement, so a round trip is bit-exact by construction.
//
// TILE_SCORES (ABI 1.7), at the end of the file, is the predictor's scores from the pooled features and the bf16
// projections, in three launches over a scratch the runner owns. Its kernels are in this code object because they
// consume exactly what TRIP_POOL writes.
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

// ---------------------------------------------------------------------------
// TILE_SCORES (ABI 1.7): the Veda predictor's scores computed on the card.
//
// Three launches over the caller's buffers plus one scratch the runner owns, because the scores are a product of two
// things the card must first build: for every tile of a head, q_hat and k_hat (a bf16 matmul of the rotated pooled
// features by the head's projection, plus the pooled mean added back), and then the 128-term dot of the two. The
// buffers the ABI names are features_q / features_k F32 [heads, tiles, 384], wq / wk BF16 [heads, 128, 384] (what
// DEQUANT_INT8 writes), and scores F32 [heads, tiles, tiles]. The scratch holds the rotated operands as bf16 and the
// two hats as float32; nothing of it crosses the operation's boundary.
//
// What is exact here, and it is what the ABI comment promises: the rotation. Every entry of the group-64 ConvRot
// matrix is +-1/8 and every operand a bf16 value, so each product and the whole 64-term sum are exactly representable
// in float32 and the order of the sum does not matter; every backend lands on the same bf16 operands. From the
// projection on the sums are float32 in this kernel's own order, so the scores are held to a tolerance, not to the bit.
// The divisor is passed in as float32(sqrt(128)) by the runner, so the scale is the same number the host reference
// divides by.

namespace {

constexpr int kFeatures = 3 * kHeadDim;  // the width TRIP_POOL writes: mean | maximum | minimum
constexpr int kRotGroup = 64;           // convrot_group_size(384), the group the checkpoints rotate within
constexpr int kScoreThreads = 256;      // the block size all three tile-score kernels are launched with

// float32 to bf16, round to nearest even, the same rounding zethus::f32_to_bf16 applies.
__device__ __forceinline__ uint16_t bf16_of(float value) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  const uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

// bf16 to float32, exact.
__device__ __forceinline__ float f32_of(uint16_t bits) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(bits) << 16);
}

// The checkpoint's base 4x4 Hadamard, h4[r][c] = -1 when r + c == 3 and +1 otherwise (the checkpoint's form, not Sylvester).
__device__ __forceinline__ int h4_sign(int row, int col) { return (row + col) == 3 ? -1 : 1; }

// kron(kron(h4, h4), h4) / 8, the group-64 rotation the engine applies. Read as H[i][j] so an operand is
// sum over i < 64 of x[i] * H[i][j], which is what _rotate_activation's matmul does.
__device__ __forceinline__ float rot_entry(int row, int col) {
  const int sign = h4_sign(row / 16, col / 16) * h4_sign((row / 4) % 4, (col / 4) % 4) * h4_sign(row % 4, col % 4);
  return static_cast<float>(sign) * 0.125f;
}

}  // namespace

// One block per feature row: the 384 pooled features of one tile of one head, rounded to bf16 and rotated within the
// six groups of 64 (rotate != 0) or rounded only (rotate == 0, a bundle whose predictor is not rotated). The block
// writes the bf16 operand the projection consumes; it is where the exactness of the rotation lives.
extern "C" __global__ __launch_bounds__(kScoreThreads) void zethus_veda_tile_rotate_f32(
    const float* __restrict__ features, uint16_t* __restrict__ operand, int rows, int rotate) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  __shared__ float part[kFeatures];
  const float* src = features + static_cast<int64_t>(row) * kFeatures;
  for (int c = threadIdx.x; c < kFeatures; c += blockDim.x) part[c] = f32_of(bf16_of(src[c]));
  __syncthreads();
  uint16_t* dst = operand + static_cast<int64_t>(row) * kFeatures;
  for (int c = threadIdx.x; c < kFeatures; c += blockDim.x) {
    if (rotate == 0) {
      dst[c] = bf16_of(part[c]);
      continue;
    }
    const int group = c / kRotGroup;
    const int col = c % kRotGroup;
    float acc = 0.0f;
    for (int i = 0; i < kRotGroup; ++i) {
      acc += part[group * kRotGroup + i] * rot_entry(i, col);
    }
    dst[c] = bf16_of(acc);
  }
}

// One block per (head, output chunk): the 32 projection rows of the chunk are held in LDS once and every tile of the
// head is projected through them, so a head's whole weight tensor is read once per block and not once per tile.
// hat = float32(bf16(sum of operand * w)) + features[:128]: a bf16 matmul rounded once, then the pooled mean back in
// float32 as the predictor's residual. The caller launches it once per side with that side's four pointers, because
// the query and key features are two ABI buffers and not one contiguous pair.
extern "C" __global__ __launch_bounds__(kScoreThreads) void zethus_veda_tile_hat_f32(
    const uint16_t* __restrict__ operand, const uint16_t* __restrict__ weight, const float* __restrict__ features,
    float* __restrict__ hat, int heads, int tiles) {
  const int head = blockIdx.x;
  const int chunk = static_cast<int>(blockIdx.y);  // 0 .. 3, the output rows chunk*32 .. chunk*32+31
  if (head >= heads || chunk >= 4) return;
  __shared__ uint16_t w[32 * kFeatures];
  __shared__ uint16_t in[kFeatures];
  const uint16_t* wsrc = weight + (static_cast<int64_t>(head) * kHeadDim + chunk * 32) * kFeatures;
  for (int c = threadIdx.x; c < 32 * kFeatures; c += blockDim.x) w[c] = wsrc[c];
  __syncthreads();
  const float* fsrc = features;
  float* hdst = hat;
  const int lane = threadIdx.x % 8;  // eight threads split one output row's 384 terms
  const int out = threadIdx.x / 8;   // and there are 32 of them per block of 256
  for (int tile = 0; tile < tiles; ++tile) {
    const int64_t row = static_cast<int64_t>(head * tiles + tile);
    for (int c = threadIdx.x; c < kFeatures; c += blockDim.x) in[c] = operand[row * kFeatures + c];
    __syncthreads();
    float acc = 0.0f;
    for (int c = lane; c < kFeatures; c += 8) {
      acc += f32_of(in[c]) * f32_of(w[out * kFeatures + c]);
    }
    // This runtime spells the wave cross-lane move without CUDA's _sync suffix (ROCm 6.4, gfx1100); the width
    // defaults to the wave size. These three steps fold the eight lanes that share one output row.
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 4);
    if (lane == 0) {
      hdst[row * kHeadDim + chunk * 32 + out] =
          f32_of(bf16_of(acc)) + fsrc[row * kFeatures + chunk * 32 + out];
    }
    __syncthreads();
  }
}

// One block per (query tile, head): the row of scores that query tile owns. Eight warps of 128 threads hold the 128
// channels of q_hat in registers and walk the key tiles; each key tile's 128-term float32 dot is reduced across the
// warps, divided by the divisor the runner passes, and written.
extern "C" __global__ __launch_bounds__(kHeadDim) void zethus_veda_tile_scores_f32(
    const float* __restrict__ q_hat, const float* __restrict__ k_hat, float* __restrict__ scores, int heads, int tiles,
    float divisor) {
  const int tile = blockIdx.x;
  const int head = blockIdx.y;
  if (tile >= tiles || head >= heads) return;
  const int channel = threadIdx.x;
  const int warp = channel / 32;
  __shared__ float warp_sum[4];
  const float* q = q_hat + (static_cast<int64_t>(head) * tiles + tile) * kHeadDim + channel;
  const float* kbase = k_hat + static_cast<int64_t>(head) * tiles * kHeadDim;
  float* row = scores + (static_cast<int64_t>(head) * tiles + tile) * tiles;
  for (int key = 0; key < tiles; ++key) {
    float acc = *q * kbase[static_cast<int64_t>(key) * kHeadDim + channel];
    acc += __shfl_xor(acc, 16);
    acc += __shfl_xor(acc, 8);
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 1);
    if ((channel % 32) == 0) warp_sum[warp] = acc;
    __syncthreads();
    if (channel == 0) {
      float total = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
      row[key] = total / divisor;
    }
    __syncthreads();
  }
}

// SCATTER_GATED (ABI 1.8): SCATTER_TILES with VSA's coarse branch folded in on the way out. One block per slot, one
// thread per element of the slot's heads: the element written is bf16(fma(coarse, gate, fine)) - the fused multiply-add,
// so the product is not rounded before the sum, and then one round-to-nearest-even to bf16. That is what holds this
// operation to the bit; a multiply followed by an add differs on cancelling data. A padding slot goes to the spare row
// with its fine values, exactly as SCATTER_TILES writes it.
extern "C" __global__ __launch_bounds__(256) void zethus_scatter_gated_bf16(
    const int32_t* __restrict__ perm, const uint16_t* __restrict__ tiled, const float* __restrict__ coarse,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int rows, int slots, int heads, int head_first,
    int64_t row_stride, int64_t out_stride) {
  const int slot = blockIdx.x;
  if (slot >= slots) return;
  const int elements = heads * kHeadDim;
  const int32_t row = perm[slot];
  const bool padding = row < 0 || row >= rows;
  const int64_t dest = padding ? rows : row;
  const int tile = slot / kHeadDim;          // 128 slots to a tile, so the coarse branch is indexed by tile
  const int tiles = slots / kHeadDim;
  const uint16_t* fine = tiled + static_cast<int64_t>(slot) * out_stride;
  uint16_t* dst = out + dest * row_stride + static_cast<int64_t>(head_first) * kHeadDim;
  for (int i = threadIdx.x; i < elements; i += blockDim.x) {
    if (padding) {
      dst[i] = fine[i];
      continue;
    }
    const int h = i / kHeadDim;
    const int d = i - h * kHeadDim;
    const float c = coarse[(static_cast<int64_t>(h) * tiles + tile) * kHeadDim + d];
    const float g = f32_of(gate[static_cast<int64_t>(row) * row_stride +
                                 (static_cast<int64_t>(head_first) + h) * kHeadDim + d]);
    dst[i] = bf16_of(__fmaf_rn(c, g, f32_of(fine[i])));
  }
}
