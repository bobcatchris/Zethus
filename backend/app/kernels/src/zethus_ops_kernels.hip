// The operations of backend ABI 1.1 and 1.2 as GPU kernels. The 1.2 operations ADD, DEPTH_TO_SPACE and CONV are in
// zethus_conv_kernels.hpp, which is included at the end of this file; ROW_NORM's SILU flag (also 1.2) is handled here.
//
// The HIP plugin's CMake compiles this file with the HIP SDK's clang into one device code object for one GPU
// architecture (clang -x hip --offload-device-only), embeds the bytes in the plugin and loads them with
// hipModuleLoadData. Nothing here is linked into a host program and nothing here runs unless a context asks for an
// operation.
//
// The definitions of the operations, their buffers and their aliasing rules are in zethus/abi/backend.h and nowhere
// else; this file implements them and does not restate them. What is particular to this implementation:
//
//   - Storage is F32 or BF16, for activations and for vectors independently. Arithmetic is float32. Every output
//     element is rounded once, to nearest even, to the type of the output (BF16 as the host reference does it, NaN
//     payloads quieted). F16 is not implemented here; the host-side runner answers UNSUPPORTED for it.
//   - A row reduction (the mean of squares, the softmax maximum and denominator) is a tree over 256 threads in
//     float32: the order is fixed, so a run is repeatable, and it does not depend on the wave size.
//   - Indexing is 32 bit. The runner refuses a tensor of more than 2^31 - 1 elements before it launches anything.
//   - Pointers arrive as plain addresses with the buffer offsets applied; they are aligned to their element type
//     (the plugin checks that) and may alias exactly where the ABI lets them (y is x), so no pointer is restrict.
//   - Every entry point is extern "C" and named  zethus_<operation>_<activation>_<vector type>  with the types spelled
//     f32 or bf16; an operation that takes no vector is built with f32 only. SOFTMAX_ROWS with OUTPUT_AUX names its two
//     types instead, zethus_softmax_rows_<activation>_to_<output type>, and so does CONVERT_ROWS (ABI 1.14),
//     zethus_convert_rows_<source type>_to_<result type>. The host looks the names up; it never computes a
//     mangled one.
//
// One thread block is 256 threads. A row-wise operation (row norm, softmax) is one block per row; the others are one
// thread per output element in a grid-stride loop. The exception is the row norm of at most 256 columns (zethus_row_norm_wave_<activation>_
// <vector type>): one group of 32 lanes a row and eight rows a block, which forms the same sum in the same tree and so returns the same bits.
// HEAD_ROPE (ABI 1.11, zethus_head_rope_<activation>_<vector type>) is built the same way: a group of 32 lanes a (token, head) row of at most 256
// channels.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kLanes = 32;                       // the lanes that hold one row in the wave-a-row norm (row_norm_wave)
constexpr uint32_t kRowsPerBlock = kThreads / kLanes;  // and the rows a block of it covers

// Flag bits: the values of ZETHUS_ROWNORM_* in zethus/abi/backend.h.
constexpr uint32_t kRms = 1u << 0;
constexpr uint32_t kWeight = 1u << 1;
constexpr uint32_t kScale = 1u << 2;
constexpr uint32_t kShift = 1u << 3;
constexpr uint32_t kScalePlusOne = 1u << 4;
constexpr uint32_t kSilu = 1u << 5;  // ABI 1.2: after the shift, v = v * sigmoid(v)
constexpr uint32_t kL2Clamp = 1u << 6;  // ABI 1.17: divide by max(L2 norm, eps), then multiply by sqrt(cols)
constexpr uint32_t kLayerNorm = 1u << 7;  // mean-subtracted LayerNorm: (x - mean) / sqrt(var + eps)
constexpr uint32_t kHeadRopeNorm = 1u << 0;  // ABI 1.11: HEAD_ROPE's flag, the head's RMS norm with a weight before the rotation
constexpr uint32_t kConvertAffine = 1u << 0;  // ABI 1.14: CONVERT_ROWS' flag, x * factor[c] + shift[c] before the rounding to the result's type
constexpr uint32_t kQwenAttnMrope = 1u << 0;  // ABI 1.29: QWEN_ATTN_PREP's flag, per-row (t, h, w) rope positions after the first KV row

// ------------------------------------------------------------------------------------------------ storage types

__device__ __forceinline__ uint16_t round_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // NaN: keep the sign, quiet it
  const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);                                          // ties to even
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

// `round` is what a store followed by a load gives: the value as the type holds it (HEAD_ROPE keeps its intermediate results in registers but
// rounds them where the chain of operations it replaces stored them).
// `store_rounded` stores a value that `round` has already returned (the type holds it exactly), without rounding it a second time; `store_quad`
// stores four of them, the first at `index` (a multiple of 4, in a tensor whose base is 16-byte aligned); `load_quad` loads four consecutive values
// the same way (ABI 1.14, CONVERT_ROWS).
struct F32 {
  __device__ __forceinline__ static float load(const void* base, uint32_t index) { return static_cast<const float*>(base)[index]; }
  __device__ __forceinline__ static float4 load_quad(const void* base, uint32_t index) {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(base) + index);
  }
  __device__ __forceinline__ static void store(void* base, uint32_t index, float value) { static_cast<float*>(base)[index] = value; }
  __device__ __forceinline__ static void store_rounded(void* base, uint32_t index, float value) { static_cast<float*>(base)[index] = value; }
  __device__ __forceinline__ static void store_quad(void* base, uint32_t index, float a, float b, float c, float d) {
    *reinterpret_cast<float4*>(static_cast<float*>(base) + index) = make_float4(a, b, c, d);
  }
  __device__ __forceinline__ static float round(float value) { return value; }
};

struct BF16 {
  __device__ __forceinline__ static float load(const void* base, uint32_t index) {
    return __uint_as_float(static_cast<uint32_t>(static_cast<const uint16_t*>(base)[index]) << 16);
  }
  __device__ __forceinline__ static float4 load_quad(const void* base, uint32_t index) {
    const uint2 packed = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + index);
    return make_float4(__uint_as_float(packed.x << 16), __uint_as_float(packed.x & 0xffff0000u), __uint_as_float(packed.y << 16),
                       __uint_as_float(packed.y & 0xffff0000u));
  }
  __device__ __forceinline__ static void store(void* base, uint32_t index, float value) {
    static_cast<uint16_t*>(base)[index] = round_bf16(value);
  }
  __device__ __forceinline__ static void store_rounded(void* base, uint32_t index, float value) {
    static_cast<uint16_t*>(base)[index] = static_cast<uint16_t>(__float_as_uint(value) >> 16);
  }
  __device__ __forceinline__ static void store_quad(void* base, uint32_t index, float a, float b, float c, float d) {
    uint2 packed;
    packed.x = (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
    packed.y = (__float_as_uint(c) >> 16) | (__float_as_uint(d) & 0xffff0000u);
    *reinterpret_cast<uint2*>(static_cast<uint16_t*>(base) + index) = packed;
  }
  __device__ __forceinline__ static float round(float value) { return __uint_as_float(static_cast<uint32_t>(round_bf16(value)) << 16); }
};

// ------------------------------------------------------------------------------------------------- reductions

__device__ __forceinline__ float block_sum(float value, float* lds) {
  lds[threadIdx.x] = value;
  __syncthreads();
  for (uint32_t half = kThreads / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half) lds[threadIdx.x] += lds[threadIdx.x + half];
    __syncthreads();
  }
  const float total = lds[0];
  __syncthreads();  // the next reduction may reuse the scratch
  return total;
}

__device__ __forceinline__ float block_max(float value, float* lds) {
  lds[threadIdx.x] = value;
  __syncthreads();
  for (uint32_t half = kThreads / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half) lds[threadIdx.x] = fmaxf(lds[threadIdx.x], lds[threadIdx.x + half]);
    __syncthreads();
  }
  const float peak = lds[0];
  __syncthreads();
  return peak;
}

__device__ __forceinline__ bool block_any(bool value, float* lds) {
  uint32_t* flags = reinterpret_cast<uint32_t*>(lds);
  flags[threadIdx.x] = value ? 1u : 0u;
  __syncthreads();
  for (uint32_t half = kThreads / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half) flags[threadIdx.x] |= flags[threadIdx.x + half];
    __syncthreads();
  }
  const bool any = flags[0] != 0u;
  __syncthreads();
  return any;
}

// -------------------------------------------------------------------------------------------------- operations

// ABI 1.18: a correctly rounded division at every element, even under the ops image's default
// contraction setting. __fdiv_rn prevents lowering x / d to x * rounded_reciprocal(d).
__device__ __forceinline__ void div_rows(const void* x, void* y, const void* divisor, uint32_t count, uint32_t cols) {
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += gridDim.x * kThreads) {
    F32::store(y, i, __fdiv_rn(F32::load(x, i), F32::load(divisor, i % cols)));
  }
}

// A fixed-size per-row tree, with strided column reads at any width. No output initialization or atomics;
// only thread zero writes a row, once. The final barrier in block_any also makes LDS reuse safe.
__device__ __forceinline__ void finite_rows(const void* x, void* flags, uint32_t rows, uint32_t cols, float* lds) {
  for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
    bool bad = false;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const uint32_t bits = __float_as_uint(F32::load(x, r * cols + c));
      bad |= (bits & 0x7f800000u) == 0x7f800000u;
    }
    const bool any = block_any(bad, lds);
    if (threadIdx.x == 0) static_cast<int32_t*>(flags)[r] = any ? 0 : 1;
  }
}

// Normalize with RMS or L2_CLAMP, then weight, scale, shift and SILU, per row of `cols`.
template <class A, class X>
__device__ __forceinline__ void row_norm(const void* x, void* y, const void* weight, const void* scale, const void* shift, uint32_t cols,
                                         float eps, uint32_t flags, float* lds) {
  const uint32_t base = blockIdx.x * cols;
  float inverse = 1.0f, denominator = 1.0f, mean_val = 0.0f;
  const float sqrt_cols = (flags & kL2Clamp) != 0u ? sqrtf(static_cast<float>(cols)) : 1.0f;
  if ((flags & kLayerNorm) != 0u) {
    float partial_sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      partial_sum += A::load(x, base + c);
    }
    mean_val = block_sum(partial_sum, lds) / static_cast<float>(cols);
    float partial_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const float d = A::load(x, base + c) - mean_val;
      partial_sq += d * d;
    }
    const float total_sq = block_sum(partial_sq, lds);
    inverse = 1.0f / sqrtf(total_sq / static_cast<float>(cols) + eps);
  } else if ((flags & (kRms | kL2Clamp)) != 0u) {
    float partial = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const float v = A::load(x, base + c);
      partial += v * v;
    }
    const float total = block_sum(partial, lds);
    if ((flags & kRms) != 0u) inverse = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    else denominator = fmaxf(sqrtf(total), eps);
  }
  for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
    float v = A::load(x, base + c);
    if ((flags & kLayerNorm) != 0u) v = (v - mean_val) * inverse;
    if ((flags & kRms) != 0u) v *= inverse;
    if ((flags & kL2Clamp) != 0u) {
      v /= denominator;  // Keep quotient, sqrt(C) and weight as separate float32 operations.
      v *= sqrt_cols;
    }
    if ((flags & kWeight) != 0u) v *= X::load(weight, c);
    if ((flags & kScale) != 0u) {
      const float s = X::load(scale, c);
      v *= (flags & kScalePlusOne) != 0u ? 1.0f + s : s;
    }
    if ((flags & kShift) != 0u) v += X::load(shift, c);
    if ((flags & kSilu) != 0u) v *= 1.0f / (1.0f + expf(-v));
    A::store(y, base + c, v);
  }
}

// ROW_NORM for a row of at most 4 * kLanes (kSlots = 4) or 8 * kLanes (kSlots = 8) columns: one group of 32 lanes a row, eight rows a block, the
// row held in registers (lane l holds columns l, l + 32, ... so the row is read once and written once) and no barrier anywhere. For the q/k norm
// (128 columns, 1.17 million rows a call) the block-a-row kernel above is five times the time of the data: a 256-thread block and eight barriers
// for 256 bytes.
//
// It is the same operation to the bit. The block kernel's reduction is a tree over 256 thread values, one square a thread (zero past the row),
// folded 128, 64, ..., 1; thread t of that tree is slot t / 32 of lane t % 32 here, so the folds at 128, 64 and 32 are additions of slots of the
// same lane (slot j with slot j + 4, then j + 2, then j + 1) and the folds at 16, 8, 4, 2, 1 are additions across lanes (lane l with lane l + 16,
// ...), the very pairs the block kernel adds, in the same float32 order. For a row of at most 128 columns the fold at 128 adds zeros, which
// changes nothing, so kSlots = 4 starts one fold later. Past 256 columns the block kernel's strided partial sums come first and this kernel is
// not used.
//
// No contraction in this function: the block kernel's thread has the one square rounded (a fused multiply-add into zero) and the tree adds
// rounded squares, and a fused multiply-add of a square into the first fold would round the float32 rows of this kernel differently. The shuffles
// carry a width of 32, so on a wave64 target the two halves of a wave are two independent rows.
template <class A, class X, uint32_t kSlots>
__device__ __forceinline__ void row_norm_wave(const void* x, void* y, const void* weight, const void* scale, const void* shift, uint32_t cols,
                                              uint32_t rows, float eps, uint32_t flags) {
#pragma clang fp contract(off)
  const uint32_t row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) return;
  const uint32_t lane = threadIdx.x % kLanes;
  const uint32_t base = row * cols;
  float v[kSlots];
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    v[j] = c < cols ? A::load(x, base + c) : 0.0f;
  }
  float inverse = 1.0f, denominator = 1.0f;
  const float sqrt_cols = (flags & kL2Clamp) != 0u ? sqrtf(static_cast<float>(cols)) : 1.0f;
  if ((flags & (kRms | kL2Clamp)) != 0u) {
    float p[kSlots];
#pragma unroll
    for (uint32_t j = 0; j < kSlots; ++j) p[j] = v[j] * v[j];
#pragma unroll
    for (uint32_t distance = kSlots / 2u; distance > 0u; distance >>= 1) {
#pragma unroll
      for (uint32_t j = 0; j < distance; ++j) p[j] = p[j] + p[j + distance];
    }
    float total = p[0];
#pragma unroll
    for (uint32_t half = kLanes / 2u; half > 0u; half >>= 1) total = total + __shfl_down(total, half, static_cast<int>(kLanes));
    total = __shfl(total, 0, static_cast<int>(kLanes));
    if ((flags & kRms) != 0u) inverse = 1.0f / sqrtf(total / static_cast<float>(cols) + eps);
    else denominator = fmaxf(sqrtf(total), eps);
  }
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    if (c >= cols) continue;
    float t = v[j];
    if ((flags & kRms) != 0u) t *= inverse;
    if ((flags & kL2Clamp) != 0u) {
      t /= denominator;
      t *= sqrt_cols;
    }
    if ((flags & kWeight) != 0u) t *= X::load(weight, c);
    if ((flags & kScale) != 0u) {
      const float s = X::load(scale, c);
      t *= (flags & kScalePlusOne) != 0u ? 1.0f + s : s;
    }
    if ((flags & kShift) != 0u) t += X::load(shift, c);
    if ((flags & kSilu) != 0u) t *= 1.0f / (1.0f + expf(-t));
    A::store(y, base + c, t);
  }
}

// HEAD_ROPE (ABI 1.11) for a head of at most 4 * kLanes (kSlots = 4) or 8 * kLanes (kSlots = 8) channels: the norm of row_norm_wave (the same tree,
// so the same bits as ROW_NORM with RMS and WEIGHT) and the partial rotation of the chain it replaces, one pass over the tensor. One group of 32 lanes
// a (token, head) row, eight rows a block; lane l holds channels l, l + 32, ... in registers, and the rotation's partner of a channel (the one
// `pairs` away) is read from a copy of the normalised row in LDS, so the block has one barrier and every thread reaches it.
//
// The roundings are the chain's. ROW_NORM stored the normalised row in the activation type (one rounding of (x * inverse) * weight, as row_norm_wave
// does it), the exchange GEMM wrote -b (or a) into the type exactly, MUL rounded each product and ADD rounded the sum; `A::round` after each of those
// is that, and no contraction is allowed anywhere in this function (a fused multiply-add of a product into the sum would be one rounding less
// for F32). The exchange product is an exact (+0) zero on the channels it does not fill and the multiplications by 1 and by 0 are exact, so a channel
// that is not rotated is the normalised value plus +0, and the exchange product of a zero is a positive zero: `+ 0.0f` is how that comes out here,
// which is what turns a negative zero into a positive one, as it does in the chain.
template <class A, class X, uint32_t kSlots>
__device__ __forceinline__ void head_rope(const void* x, void* y, const void* weight, const void* cos_table, const void* sin_table, uint32_t head_dim,
                                          uint32_t pairs, uint32_t heads, uint32_t head_rows, float eps, uint32_t flags, float* staged) {
#pragma clang fp contract(off)
  constexpr uint32_t kStageStride = 8u * kLanes;  // the entry point's LDS holds a row of the widest head a row of this kernel can be
  const uint32_t group = threadIdx.x / kLanes;
  const uint32_t lane = threadIdx.x % kLanes;
  const uint32_t row = blockIdx.x * kRowsPerBlock + group;
  const bool live = row < head_rows;
  const uint32_t base = row * head_dim;
  const uint32_t angles = live ? (row / heads) * pairs : 0u;
  // Every global load is issued before the first use of any of them: the head, the norm's weight and the angles of the channels this lane rotates
  // (the table row of a token is shared by all of its heads, so after the first wave of a token these are cache hits).
  float n[kSlots], w[kSlots], cosine[kSlots], sine[kSlots];
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    n[j] = (live && c < head_dim) ? A::load(x, base + c) : 0.0f;
    w[j] = ((flags & kHeadRopeNorm) != 0u && c < head_dim) ? X::load(weight, c) : 0.0f;
    const bool rotated = live && c < 2u * pairs;
    const uint32_t i = c < pairs ? c : c - pairs;
    cosine[j] = rotated ? A::load(cos_table, angles + i) : 0.0f;
    sine[j] = rotated ? A::load(sin_table, angles + i) : 0.0f;
  }
  if ((flags & kHeadRopeNorm) != 0u) {
    float p[kSlots];
#pragma unroll
    for (uint32_t j = 0; j < kSlots; ++j) p[j] = n[j] * n[j];
#pragma unroll
    for (uint32_t distance = kSlots / 2u; distance > 0u; distance >>= 1) {
#pragma unroll
      for (uint32_t j = 0; j < distance; ++j) p[j] = p[j] + p[j + distance];
    }
    float total = p[0];
#pragma unroll
    for (uint32_t half = kLanes / 2u; half > 0u; half >>= 1) total = total + __shfl_down(total, half, static_cast<int>(kLanes));
    total = __shfl(total, 0, static_cast<int>(kLanes));
    const float inverse = 1.0f / sqrtf(total / static_cast<float>(head_dim) + eps);
#pragma unroll
    for (uint32_t j = 0; j < kSlots; ++j) {
      const uint32_t c = lane + kLanes * j;
      if (c >= head_dim) continue;
      const float scaled = n[j] * inverse;
      n[j] = A::round(scaled * w[j]);
    }
  }
  float* mine = staged + group * kStageStride;
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) mine[lane + kLanes * j] = n[j];
  __syncthreads();
  if (!live) return;
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    if (c >= head_dim) continue;
    float result = n[j] + 0.0f;
    if (c < 2u * pairs) {
      const bool low = c < pairs;
      const float partner = mine[low ? c + pairs : c - pairs];
      // low: a = n[c], b = partner: rnd(rnd(a * cos) + rnd(-b * sin)); high: b = n[c], a = partner: rnd(rnd(b * cos) + rnd(a * sin))
      const float exchanged = low ? ((-partner) + 0.0f) : (partner + 0.0f);
      result = A::round(A::round(n[j] * cosine[j]) + A::round(exchanged * sine[j]));
    }
    A::store_rounded(y, base + c, result);  // n[j] and the rounded sum are values of the type already
  }
}

template <class A, class X>
__device__ __forceinline__ void bias_add(const void* x, void* y, const void* bias, uint32_t count, uint32_t cols) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    A::store(y, i, A::load(x, i) + X::load(bias, i % cols));
  }
}

__device__ __forceinline__ float gelu_tanh_value(float v) {
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + tanhf(inner));
}

template <class A>
__device__ __forceinline__ void gelu_tanh(const void* x, void* y, uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) A::store(y, i, gelu_tanh_value(A::load(x, i)));
}

// y[r, c] = exp(x[r, c] - max) / sum, per row of `cols`; x has type A and y has type O (the same type, or the OUTPUT_AUX
// flag's aux type). The exponentials are recomputed in the last pass (not stored) so that y may be x when O is A.
template <class A, class O>
__device__ __forceinline__ void softmax_rows(const void* x, void* y, uint32_t cols, float* lds) {
  const uint32_t base = blockIdx.x * cols;
  float peak = -INFINITY;
  for (uint32_t c = threadIdx.x; c < cols; c += kThreads) peak = fmaxf(peak, A::load(x, base + c));
  peak = block_max(peak, lds);
  float partial = 0.0f;
  for (uint32_t c = threadIdx.x; c < cols; c += kThreads) partial += expf(A::load(x, base + c) - peak);
  const float denominator = block_sum(partial, lds);
  for (uint32_t c = threadIdx.x; c < cols; c += kThreads) O::store(y, base + c, expf(A::load(x, base + c) - peak) / denominator);
}

// x [T, H*D] -> y [H, T, D], with split RoPE (the first and second half of each head are rotated against each other)
// when `rope` is set; cos and sin are [H, T, D/2].
template <class A, class X>
__device__ __forceinline__ void heads_split(const void* x, void* y, const void* cos_table, const void* sin_table, uint32_t tokens,
                                            uint32_t heads, uint32_t head_dim, uint32_t rope) {
  const uint32_t count = heads * tokens * head_dim;
  const uint32_t half = head_dim / 2u;
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t e = blockIdx.x * kThreads + threadIdx.x; e < count; e += stride) {
    const uint32_t i = e % head_dim;
    const uint32_t t = (e / head_dim) % tokens;
    const uint32_t h = e / (head_dim * tokens);
    const uint32_t source = t * (heads * head_dim) + h * head_dim;
    float value;
    if (rope == 0u) {
      value = A::load(x, source + i);
    } else if (i < half) {
      const uint32_t table = (h * tokens + t) * half + i;
      value = A::load(x, source + i) * X::load(cos_table, table) - A::load(x, source + half + i) * X::load(sin_table, table);
    } else {
      const uint32_t j = i - half;
      const uint32_t table = (h * tokens + t) * half + j;
      value = A::load(x, source + i) * X::load(cos_table, table) + A::load(x, source + j) * X::load(sin_table, table);
    }
    A::store(y, e, value);
  }
}

// x [H, T, D] -> y [T, H*D]; with `gated`, each (token, head) is scaled by scalar * sigmoid(gate[t, h]).
template <class A, class X>
__device__ __forceinline__ void heads_merge(const void* x, void* y, const void* gate, uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                            uint32_t gated, float scalar) {
  const uint32_t count = tokens * heads * head_dim;
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t e = blockIdx.x * kThreads + threadIdx.x; e < count; e += stride) {
    const uint32_t i = e % head_dim;
    const uint32_t h = (e / head_dim) % heads;
    const uint32_t t = e / (head_dim * heads);
    float value = A::load(x, (h * tokens + t) * head_dim + i);
    if (gated != 0u) {
      const float g = (gated & 2u) != 0u ? X::load(gate, e) : X::load(gate, t * heads + h);
      value *= scalar * (1.0f / (1.0f + expf(-g)));
    }
    A::store(y, e, value);
  }
}

// y = x + a * gate[c]; y may be x.
template <class A, class X>
__device__ __forceinline__ void gated_residual(const void* x, const void* a, const void* gate, void* y, uint32_t count, uint32_t cols) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    A::store(y, i, A::load(x, i) + A::load(a, i) * X::load(gate, i % cols));
  }
}

// ABI 1.3. y = x + sin(alpha[c] * x)^2 * beta[c]; y may be x.
template <class A, class X>
__device__ __forceinline__ void snake(const void* x, void* y, const void* alpha, const void* beta, uint32_t count, uint32_t cols) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = A::load(x, i);
    const float s = sinf(X::load(alpha, i % cols) * v);
    A::store(y, i, v + s * s * X::load(beta, i % cols));
  }
}

// y = min(max(x, lo), hi); a NaN stays NaN (the comparisons are written so that it does, not left to fminf/fmaxf).
template <class A>
__device__ __forceinline__ void clamp_op(const void* x, void* y, uint32_t count, float lo, float hi) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = A::load(x, i);
    A::store(y, i, isnan(v) ? v : fminf(fmaxf(v, lo), hi));
  }
}

// y = x * a; y may be x.
template <class A>
__device__ __forceinline__ void mul(const void* x, const void* a, void* y, uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) A::store(y, i, A::load(x, i) * A::load(a, i));
}

template <class A>
__device__ __forceinline__ void sqrt_op(const void* x, void* y, uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) A::store(y, i, sqrtf(A::load(x, i)));
}

template <class A>
__device__ __forceinline__ void log_op(const void* x, void* y, uint32_t count) {
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) A::store(y, i, logf(A::load(x, i)));
}

// ABI 1.6, DEQUANT_INT8: out[r, c] = float(q[r, c]) * scale[r]. A block takes one row at a time (its scale is one load) and its
// threads walk the columns, so a row's bytes are read in order; the product is one float32 multiplication with nothing to be fused
// into, and the store rounds it to the output type as every other operation does. The result is the bit pattern the host's decode
// of the same bytes gives (the conformance suite holds it to that).
template <class A>
__device__ __forceinline__ void dequant_int8(const void* q, const void* scale, void* out, uint32_t rows, uint32_t cols) {
  const int8_t* source = static_cast<const int8_t*>(q);
  const float* scales = static_cast<const float*>(scale);
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float s = scales[row];
    const uint32_t base = row * cols;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) A::store(out, base + c, static_cast<float>(source[base + c]) * s);
  }
}

// The fp16 of a Q6_K block's scale, widened to float32 (the host reference's f16_to_f32, subnormals included).
__device__ __forceinline__ float q6k_f16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return __uint_as_float(bits);
}

// ABI 1.15, DEQUANT_Q6_K: out[r, c] = (d * sc) * (q - 32) over the 210-byte blocks of 256 weights a GGUF file stores. For an
// output position in a block (after the ggml layout): the half (0..1), the 32-wide section (0..3) and the lane l (0..31) pick
// the ql byte ((low, low, high, high) nibbles of the (first, second, first, second) 32-byte ql runs), the qh bit pair (shifts
// 0, 2, 4, 6) and the scale (base + 0, 2, 4, 6, stepping every 16 lanes). Two float32 multiplications in the order the header
// gives, nothing to be fused into, and the store rounds to the output type: the bit pattern the host's decode of the same
// bytes gives (the tests hold it to that).
//
// Where the result's address allows it a thread takes four consecutive outputs of one block (they share a scale, read four
// ql and four qh bytes, and go out as one quad store, the CONVERT_ROWS path); otherwise one output at a time. Either way the
// indexing is shifts, and the 210-byte blocks are read as bytes (a block's address is a multiple of 210, aligned to nothing).
template <class A>
__device__ __forceinline__ float dequant_q6_k_value(const uint8_t* block, uint32_t half, uint32_t section, uint32_t l, float d) {
  const uint8_t ql_byte = block[half * 64 + l + ((section & 1u) != 0u ? 32u : 0u)];
  const uint32_t nibble = section >= 2u ? (ql_byte >> 4) : (ql_byte & 0x0fu);
  const uint32_t high = (block[128 + half * 32 + l] >> (section * 2u)) & 0x03u;
  const int32_t q = static_cast<int32_t>(nibble | (high << 4));
  const float sc = static_cast<float>(static_cast<int8_t>(block[192 + half * 8 + (l >> 4) + section * 2]));
  return (d * sc) * static_cast<float>(q - 32);
}

template <class A>
__device__ __forceinline__ float dequant_q6_k_scale(const uint8_t* block) {
  const uint16_t d_bits = static_cast<uint16_t>(block[208]) | (static_cast<uint16_t>(block[209]) << 8);
  return q6k_f16_to_f32(d_bits);
}

template <class A>
__device__ __forceinline__ void dequant_q6_k(const void* blocks, void* out, uint32_t rows, uint32_t cols) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const uint32_t total_blocks = rows * (cols / 256);  // fits: the runner refused a tensor of more than 2^31 - 1 elements
  const uint32_t stride = gridDim.x * kThreads;
  if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
    // A thread takes outputs [4t, 4t + 4) of a block: 64 threads a block, quad index by shifts alone.
    const uint32_t quads = total_blocks * 64u;
    for (uint32_t quad = blockIdx.x * kThreads + threadIdx.x; quad < quads; quad += stride) {
      const uint8_t* block = source + static_cast<uint64_t>(quad >> 6) * 210u;
      const uint32_t t = quad & 63u;
      const uint32_t position = t * 4u;
      const uint32_t half = position >> 7;
      const uint32_t section = (position & 127u) >> 5;
      const uint32_t l = position & 31u;
      const float d = dequant_q6_k_scale<A>(block);
      const uint32_t at = (quad >> 6) * 256u + position;
      A::store_quad(out, at, A::round(dequant_q6_k_value<A>(block, half, section, l, d)),
                    A::round(dequant_q6_k_value<A>(block, half, section, l + 1, d)),
                    A::round(dequant_q6_k_value<A>(block, half, section, l + 2, d)),
                    A::round(dequant_q6_k_value<A>(block, half, section, l + 3, d)));
    }
    return;
  }
  const uint32_t count = total_blocks * 256u;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const uint8_t* block = source + static_cast<uint64_t>(i >> 8) * 210u;
    const uint32_t position = i & 255u;
    const float d = dequant_q6_k_scale<A>(block);
    A::store(out, i, dequant_q6_k_value<A>(block, position >> 7, (position & 127u) >> 5, position & 31u, d));
  }
}

// ABI 1.18, DEQUANT_NVFP4: out[r, c] = rnd((value(code) * e4m3(scale)) * tensor_scale), the product in the header (formats/nvfp4 on the host). The codes are
// two to a byte, the first value in the high nibble; the scale of a group of 16 values is a byte in cuBLAS's 128 x 4 swizzled tiles. Every step is one float32
// operation in the header's order (the first product is exact, the second is one rounding, and there is no addition for a multiplication to be fused into),
// the E4M3 byte is formed from its bits (a normal number is an exponent field and a mantissa, a subnormal is mantissa * 2^-9), and the store rounds once
// to the result's type: the bytes are the host's. A thread takes four outputs (one group is a multiple of 4 columns, so the four share a scale) when the
// result's address allows a quad store, one otherwise.
__device__ __forceinline__ float nvfp4_magnitude(uint32_t m) {  // {0, 0.5, 1, 1.5, 2, 3, 4, 6}
  if (m < 4u) return static_cast<float>(m) * 0.5f;
  if (m < 6u) return static_cast<float>(m - 2u);
  return m == 6u ? 4.0f : 6.0f;
}

__device__ __forceinline__ float nvfp4_e4m3(uint32_t byte) {
  const uint32_t exponent = (byte >> 3) & 15u;
  const uint32_t mantissa = byte & 7u;
  float magnitude;
  if (exponent == 15u && mantissa == 7u) {
    magnitude = __uint_as_float(0x7fc00000u);  // the one NaN of the format
  } else if (exponent == 0u) {
    magnitude = static_cast<float>(mantissa) * 0.001953125f;  // m * 2^-9, exact
  } else {
    magnitude = __uint_as_float(((exponent + 120u) << 23) | (mantissa << 20));  // 2^(e - 7) * (1 + m / 8), exact
  }
  return (byte & 0x80u) != 0u ? -magnitude : magnitude;
}

template <class A>
__device__ __forceinline__ float nvfp4_value(uint32_t code, float scale, float tensor_scale) {
  const uint32_t m = code & 7u;
  float v = nvfp4_magnitude(m);
  if ((code & 8u) != 0u && m != 0u) v = -v;  // the code 8 is +0, as the checkpoint's reference reads it
  return A::round((v * scale) * tensor_scale);
}

__device__ __forceinline__ uint32_t nvfp4_scale_offset(uint32_t row, uint32_t group, uint32_t k_tiles) {
  const uint32_t in_tile = row & 127u;
  return ((((row >> 7) * k_tiles + (group >> 2)) * 32u + (in_tile & 31u)) * 16u) + (in_tile >> 5) * 4u + (group & 3u);
}

template <class A>
__device__ __forceinline__ void dequant_nvfp4(const void* packed, const void* scales, void* out, uint32_t rows, uint32_t cols, float tensor_scale) {
  const uint8_t* codes = static_cast<const uint8_t*>(packed);
  const uint8_t* block_scales = static_cast<const uint8_t*>(scales);
  const uint32_t k_tiles = (cols + 63u) / 64u;
  const uint32_t row_bytes = cols / 2u;
  const uint32_t stride = gridDim.x * kThreads;
  if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
    const uint32_t quads_per_row = cols / 4u;
    const uint32_t quads = rows * quads_per_row;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
    for (uint32_t quad = blockIdx.x * kThreads + threadIdx.x; quad < quads; quad += stride) {
      const uint32_t row = quad / quads_per_row;
      const uint32_t col = (quad - row * quads_per_row) * 4u;
      const uint32_t first = codes[row * row_bytes + (col >> 1)];
      const uint32_t second = codes[row * row_bytes + (col >> 1) + 1u];
      const float s = nvfp4_e4m3(block_scales[nvfp4_scale_offset(row, col >> 4, k_tiles)]);
      A::store_quad(out, row * cols + col, nvfp4_value<A>(first >> 4, s, tensor_scale), nvfp4_value<A>(first & 15u, s, tensor_scale),
                    nvfp4_value<A>(second >> 4, s, tensor_scale), nvfp4_value<A>(second & 15u, s, tensor_scale));
    }
    return;
  }
  const uint32_t count = rows * cols;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const uint32_t row = i / cols;
    const uint32_t col = i - row * cols;
    const uint32_t byte = codes[row * row_bytes + (col >> 1)];
    const uint32_t code = (col & 1u) == 0u ? (byte >> 4) : (byte & 15u);
    const float s = nvfp4_e4m3(block_scales[nvfp4_scale_offset(row, col >> 4, k_tiles)]);
    A::store(out, i, nvfp4_value<A>(code, s, tensor_scale));
  }
}

// ABI 1.20, DEQUANT_W4A8: out[r, c] = clamp(rint(codebook[index] * e4m3(scale)), -127, 127) in int8, the definition in the header (formats/w4a8 on the host).
// The indices are two to a byte, the first value (the even column) in the LOW nibble; the scale of a group of 16 values is one byte of a plain row-major
// [rows, cols / 16] array, so group g (counted over the whole tensor) owns bytes [8 g, 8 g + 8) of the indices, the scale byte g and the 16 outputs
// [16 g, 16 g + 16). A thread takes a group. The product is one float32 multiplication (__fmul_rn: nothing is fused, and nothing follows it to fuse into),
// rintf rounds to nearest even, a NaN is 0 and the bounds are +-127: the bytes are the host's. The sixteen codebook entries go to shared memory once.
__device__ __forceinline__ uint32_t w4a8_quantize(float codebook_value, float scale) {
  const float product = __fmul_rn(codebook_value, scale);
  if (product != product) return 0u;  // a NaN
  float rounded = rintf(product);
  rounded = fminf(fmaxf(rounded, -127.0f), 127.0f);
  return static_cast<uint32_t>(static_cast<int32_t>(rounded)) & 0xffu;
}

__device__ __forceinline__ void dequant_w4a8(const void* packed, const void* scales, const void* codebook, void* out, uint32_t rows, uint32_t cols) {
  __shared__ float book[16];
  if (threadIdx.x < 16u) book[threadIdx.x] = static_cast<const float*>(codebook)[threadIdx.x];
  __syncthreads();
  const uint8_t* indices = static_cast<const uint8_t*>(packed);
  const uint8_t* group_scales = static_cast<const uint8_t*>(scales);
  uint8_t* result = static_cast<uint8_t*>(out);
  const uint32_t groups = rows * (cols / 16u);  // fits: the runner refused a tensor of more than 2^31 - 1 elements
  const uint32_t stride = gridDim.x * kThreads;
  const bool wide = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
  for (uint32_t g = blockIdx.x * kThreads + threadIdx.x; g < groups; g += stride) {
    const float s = nvfp4_e4m3(group_scales[g]);
    const uint8_t* bytes = indices + static_cast<uint64_t>(g) * 8u;
    uint32_t words[4];
#pragma unroll
    for (uint32_t w = 0; w < 4u; ++w) {
      const uint32_t b0 = bytes[2u * w];
      const uint32_t b1 = bytes[2u * w + 1u];
      words[w] = w4a8_quantize(book[b0 & 15u], s) | (w4a8_quantize(book[b0 >> 4], s) << 8) | (w4a8_quantize(book[b1 & 15u], s) << 16) |
                 (w4a8_quantize(book[b1 >> 4], s) << 24);
    }
    uint8_t* at = result + static_cast<uint64_t>(g) * 16u;
    if (wide) {
      *reinterpret_cast<uint4*>(at) = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
#pragma unroll
      for (uint32_t i = 0; i < 16u; ++i) at[i] = static_cast<uint8_t>(words[i >> 2] >> (8u * (i & 3u)));
    }
  }
}

// ABI 1.9, DEQUANT_ACC: out[r, c] = (float(acc[r, c]) * row_scale[r]) * col_scale[c]. One block per row, as DEQUANT_INT8 (the row's scale
// is one load, the column scales are read by every row and stay in the cache). Two float32 multiplications in the order the header gives and
// nothing to be fused into; the store rounds to the output type. The integer-to-float conversion is to nearest even, as the host's.
template <class A>
__device__ __forceinline__ void dequant_acc(const void* acc, const void* row_scale, const void* col_scale, void* out, uint32_t rows,
                                            uint32_t cols) {
  const int32_t* sums = static_cast<const int32_t*>(acc);
  const float* row_scales = static_cast<const float*>(row_scale);
  const float* col_scales = static_cast<const float*>(col_scale);
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float s = row_scales[row];
    const uint32_t base = row * cols;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const float product = static_cast<float>(sums[base + c]) * s;
      A::store(out, base + c, product * col_scales[c]);
    }
  }
}

// ABI 1.17 / Z-278: DEQUANT_W4
// 4-bit signed weights packed 2-per-byte (low nibble first), per-group scales (group_size typically 32 or 64).
// Result is F32 or BF16.
template <class A>
__device__ __forceinline__ void dequant_w4(const void* q4, const void* scales, void* out,
                                           uint32_t rows, uint32_t cols, uint32_t group_size) {
  const uint8_t* packed = static_cast<const uint8_t*>(q4);
  const float* s_ptr = static_cast<const float*>(scales);
  const uint32_t total_elements = rows * cols;
  const uint32_t packed_bytes = total_elements >> 1;
  const uint32_t stride = gridDim.x * kThreads;
  const uint32_t g_size = group_size > 0 ? group_size : 32u;

  for (uint32_t byte_idx = blockIdx.x * kThreads + threadIdx.x; byte_idx < packed_bytes; byte_idx += stride) {
    const uint8_t b = packed[byte_idx];
    const uint32_t elem_idx = byte_idx << 1;

    // Low nibble: first element (signed 4-bit)
    int8_t v0 = static_cast<int8_t>(b & 0x0Fu);
    if (v0 >= 8) v0 -= 16;

    // High nibble: second element (signed 4-bit)
    int8_t v1 = static_cast<int8_t>((b >> 4) & 0x0Fu);
    if (v1 >= 8) v1 -= 16;

    const float s0 = s_ptr[elem_idx / g_size];
    const float s1 = s_ptr[(elem_idx + 1) / g_size];

    A::store(out, elem_idx, static_cast<float>(v0) * s0);
    A::store(out, elem_idx + 1, static_cast<float>(v1) * s1);
  }
}

// O5 / Z-820: Fused GPU clamp + uint8 RGB export kernel with atomic non-finite count.
// Converts float32 or bf16 decoded video pixels on the device directly into packed uint8_t RGB frames,
// eliminating single-threaded CPU conversion loop and reducing D2H PCIe copy volume by 4x.
template <class A>
__device__ __forceinline__ void export_u8_rgb(const void* in, void* out, unsigned long long* non_finite_count, uint32_t count) {
  uint8_t* out_rgb = static_cast<uint8_t*>(out);
  const uint32_t stride = gridDim.x * kThreads;
  unsigned long long local_bad = 0;

  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = A::load(in, i);
    if (isnan(v) || isinf(v)) {
      ++local_bad;
      out_rgb[i] = 0;
    } else {
      const float scaled = (v + 1.0f) * 127.5f;
      const float clamped = fminf(fmaxf(scaled, 0.0f), 255.0f);
      out_rgb[i] = static_cast<uint8_t>(clamped);
    }
  }

  if (local_bad > 0) {
    atomicAdd(non_finite_count, local_bad);
  }
}

// ABI 1.12, SWIGLU_ACC: the chain DEQUANT_ACC (the gate), DEQUANT_ACC (the value), SILU of the gate (ROW_NORM's SILU), MUL, in one pass over the two
// int32 products. It rounds to the type of the activations where each of those stored its result (`A::round`), and each step is the one float32
// operation it is in the chain: the scales multiply the converted sum one after the other, the sigmoid is the expression ROW_NORM's SILU evaluates,
// and no multiplication is fused into an addition (there is no addition but the one inside the sigmoid, and the exponential's own). Where the
// tensors allow it a thread takes four columns with 16-byte loads and one 8- or 16-byte store; otherwise one column.
template <class A>
__device__ __forceinline__ float swiglu_value(int32_t gate_sum, int32_t value_sum, float row_scale, float gate_scale, float value_scale) {
  const float gate = A::round((static_cast<float>(gate_sum) * row_scale) * gate_scale);
  const float value = A::round((static_cast<float>(value_sum) * row_scale) * value_scale);
  float activated = gate;
  activated *= 1.0f / (1.0f + expf(-activated));
  return A::round(A::round(activated) * value);
}

template <class A>
__device__ __forceinline__ void swiglu_acc(const void* gate_acc, const void* value_acc, const void* row_scale, const void* gate_scale,
                                           const void* value_scale, void* out, uint32_t rows, uint32_t cols) {
  const int32_t* gate_sums = static_cast<const int32_t*>(gate_acc);
  const int32_t* value_sums = static_cast<const int32_t*>(value_acc);
  const float* row_scales = static_cast<const float*>(row_scale);
  const float* gate_scales = static_cast<const float*>(gate_scale);
  const float* value_scales = static_cast<const float*>(value_scale);
  const uintptr_t addresses = reinterpret_cast<uintptr_t>(gate_acc) | reinterpret_cast<uintptr_t>(value_acc) |
                              reinterpret_cast<uintptr_t>(gate_scale) | reinterpret_cast<uintptr_t>(value_scale) | reinterpret_cast<uintptr_t>(out);
  const uint32_t stride = gridDim.x * kThreads;
  if ((addresses & 15u) == 0u && (cols & 3u) == 0u) {
    const uint32_t quads_per_row = cols >> 2;
    const uint32_t quads = rows * quads_per_row;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
    for (uint32_t quad = blockIdx.x * kThreads + threadIdx.x; quad < quads; quad += stride) {
      const uint32_t row = quad / quads_per_row;
      const uint32_t c = (quad - row * quads_per_row) << 2;
      const uint32_t at = row * cols + c;
      const int4 gs = *reinterpret_cast<const int4*>(gate_sums + at);
      const int4 vs = *reinterpret_cast<const int4*>(value_sums + at);
      const float4 gc = *reinterpret_cast<const float4*>(gate_scales + c);
      const float4 vc = *reinterpret_cast<const float4*>(value_scales + c);
      const float s = row_scales[row];
      const float r0 = swiglu_value<A>(gs.x, vs.x, s, gc.x, vc.x);
      const float r1 = swiglu_value<A>(gs.y, vs.y, s, gc.y, vc.y);
      const float r2 = swiglu_value<A>(gs.z, vs.z, s, gc.z, vc.z);
      const float r3 = swiglu_value<A>(gs.w, vs.w, s, gc.w, vc.w);
      A::store_quad(out, at, r0, r1, r2, r3);  // each is a value of the type already
    }
    return;
  }
  const uint32_t count = rows * cols;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    const uint32_t row = i / cols;
    const uint32_t c = i - row * cols;
    A::store_rounded(out, i, swiglu_value<A>(gate_sums[i], value_sums[i], row_scales[row], gate_scales[c], value_scales[c]));
  }
}

// ABI 1.14, CONVERT_ROWS: dst[r, c] = rnd(affine ? (float(src[r, c]) * factor[c]) + shift[c] : float(src[r, c])), `S` the source's type and `D` the result's.
// The affine step is two float32 operations, each rounded: no contraction in this function (the default contraction would turn the expression
// into one fused multiply-add, whose result differs from the host's two operations in the last bit, and HIP's __fmul_rn and __fadd_rn are plain
// operators that it fuses as well); the rounding to the result's type is `D::round`, once. Where the tensors allow it a thread takes four columns
// (a 16-byte load of float32 or an 8-byte one of bf16, one 16- or 8-byte store); otherwise one column.
template <class S, class D>
__device__ __forceinline__ void convert_rows(const void* src, void* dst, const void* factor, const void* shift, uint32_t rows, uint32_t cols,
                                             uint32_t flags) {
#pragma clang fp contract(off)
  const bool affine = (flags & kConvertAffine) != 0u;
  const float* factors = static_cast<const float*>(factor);
  const float* shifts = static_cast<const float*>(shift);
  const uintptr_t addresses = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) |
                              (affine ? (reinterpret_cast<uintptr_t>(factor) | reinterpret_cast<uintptr_t>(shift)) : uintptr_t{0});
  const uint32_t stride = gridDim.x * kThreads;
  if ((addresses & 15u) == 0u && (cols & 3u) == 0u) {
    const uint32_t quads_per_row = cols >> 2;
    const uint32_t quads = rows * quads_per_row;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
    for (uint32_t quad = blockIdx.x * kThreads + threadIdx.x; quad < quads; quad += stride) {
      const uint32_t row = quad / quads_per_row;
      const uint32_t c = (quad - row * quads_per_row) << 2;
      const uint32_t at = row * cols + c;
      float4 v = S::load_quad(src, at);
      if (affine) {
        const float4 f = *reinterpret_cast<const float4*>(factors + c);
        const float4 s = *reinterpret_cast<const float4*>(shifts + c);
        const float4 scaled = make_float4(v.x * f.x, v.y * f.y, v.z * f.z, v.w * f.w);  // each product rounded to float32 before the sum
        v.x = scaled.x + s.x;
        v.y = scaled.y + s.y;
        v.z = scaled.z + s.z;
        v.w = scaled.w + s.w;
      }
      D::store_quad(dst, at, D::round(v.x), D::round(v.y), D::round(v.z), D::round(v.w));  // each is a value of the type already
    }
    return;
  }
  const uint32_t count = rows * cols;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) {
    float v = S::load(src, i);
    if (affine) {
      const uint32_t row = i / cols;
      const uint32_t c = i - row * cols;
      const float scaled = v * factors[c];  // rounded to float32 before the sum
      v = scaled + shifts[c];
    }
    D::store(dst, i, v);  // rounds to the type
  }
}

// ABI 1.9, ROTATE_QUANT_INT8: the ConvRot rotation of a row of bf16 activations in groups of 256, the row's scale and the int8 rows. The
// definition (the butterfly, the association, the rounding to bf16, the scale, the reciprocal) is in zethus/abi/backend.h; the host reference
// in host_ops.cpp is the same arithmetic written one group at a time.
//
// A block takes one row at a time. The row is rotated sixteen groups together: 16 threads work on a group, and a thread holds 16 values of
// it through the four radix-4 stages (digits 0 and 1 over its 16 consecutive values, then, after one exchange through LDS, digits 2 and 3
// over the 16 values a stride of 16 apart), so a group costs two barriers however many there are. The rotated bf16 values stay in LDS
// (2 bytes a column), the block's maximum gives the scale, and a second pass quantizes four columns to a thread.
// LDS is one row (MaxCols * 2 bytes) and the exchange (16 groups of 16 threads x 17 floats: the pad keeps both the writes and the reads
// free of bank conflicts), so a narrow instantiation lets more blocks share a compute unit.
__device__ __forceinline__ void butterfly4(float& a, float& b, float& c, float& d) {
  const float p = a + b, m = a - b, u = c + d, w = c - d;
  a = p + w;
  b = p - w;
  c = m + u;
  d = u - m;
}

constexpr uint32_t kExchangeStride = 17u;                    // floats a thread's 16 values take in the exchange: one pad against bank conflicts
constexpr uint32_t kExchangeGroup = 16u * kExchangeStride;  // floats one group takes

__device__ __forceinline__ int quantize_value(float rotated, float inverse) {
  const float t = rintf(rotated * inverse);  // to nearest, ties to even
  return static_cast<int>(fminf(fmaxf(t, -128.0f), 127.0f));
}

__device__ __forceinline__ void rotate_quant_int8(const void* x, void* q, void* scale_out, uint32_t rows, uint32_t cols, uint16_t* row_lds,
                                                  float* exchange, float* lds) {
  const uint16_t* source = static_cast<const uint16_t*>(x);
  int8_t* target = static_cast<int8_t*>(q);
  float* scales = static_cast<float*>(scale_out);
  const uint32_t slot = threadIdx.x >> 4;  // which of the 16 groups in flight this thread works on
  const uint32_t t = threadIdx.x & 15u;    // its place in the group
  float* mine = exchange + slot * kExchangeGroup;
  const uint32_t groups = cols >> 8;
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const uint16_t* in = source + static_cast<uint64_t>(row) * cols;
    const bool vector_loads = (reinterpret_cast<uintptr_t>(in) & 15u) == 0u;
    float peak = 0.0f;
    uint32_t non_finite = 0u;
    for (uint32_t g0 = 0; g0 < groups; g0 += 16) {
      const uint32_t g = g0 + slot;
      const bool active = g < groups;  // the barriers below are reached by every thread; only the work is skipped
      float v[16];
      if (active) {
        // phase 1: digits 0 and 1, over the 16 consecutive values 16 * t .. 16 * t + 15 of the group
        const uint16_t* p = in + g * 256u + t * 16u;
        if (vector_loads) {
          const uint4 lo = reinterpret_cast<const uint4*>(p)[0];
          const uint4 hi = reinterpret_cast<const uint4*>(p)[1];
          const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float(words[i] << 16);
            v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) butterfly4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);  // digit 0
#pragma unroll
        for (int k = 0; k < 4; ++k) butterfly4(v[k], v[k + 4], v[k + 8], v[k + 12]);  // digit 1
#pragma unroll
        for (int i = 0; i < 16; ++i) mine[kExchangeStride * t + i] = v[i];
      }
      __syncthreads();
      if (active) {
        // phase 2: digits 2 and 3, over the 16 values t, t + 16, ... of the group (the ones that share digits 0 and 1)
#pragma unroll
        for (int k = 0; k < 16; ++k) v[k] = mine[kExchangeStride * k + t];
#pragma unroll
        for (int h = 0; h < 4; ++h) butterfly4(v[4 * h], v[4 * h + 1], v[4 * h + 2], v[4 * h + 3]);  // digit 2
#pragma unroll
        for (int l = 0; l < 4; ++l) butterfly4(v[l], v[l + 4], v[l + 8], v[l + 12]);  // digit 3
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const uint16_t bits = round_bf16(v[k] * 0.0625f);  // the exact 1/16, then the one rounding to bf16
          row_lds[g * 256u + 16u * static_cast<uint32_t>(k) + t] = bits;
          if ((bits & 0x7f80u) == 0x7f80u) {
            non_finite = 1u;
          } else {
            peak = fmaxf(peak, fabsf(__uint_as_float(static_cast<uint32_t>(bits) << 16)));
          }
        }
      }
      __syncthreads();  // the exchange is written again by the next sixteen groups
    }
    const bool row_non_finite = block_any(non_finite != 0u, lds);
    int8_t* out = target + static_cast<uint64_t>(row) * cols;
    const bool word_stores = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;
    if (row_non_finite) {
      if (threadIdx.x == 0) scales[row] = __uint_as_float(0x7fc00000u);
      for (uint32_t c = threadIdx.x * 4u; c < cols; c += kThreads * 4u) {
        if (word_stores) {
          *reinterpret_cast<uint32_t*>(out + c) = 0u;
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) out[c + static_cast<uint32_t>(i)] = 0;
        }
      }
    } else {
      const float amax = fmaxf(block_max(peak, lds), 1e-10f);  // the barrier inside makes every rotated value visible
      if (threadIdx.x == 0) scales[row] = amax * (1.0f / 127.0f);
      // 127 * (1 / amax), the correctly rounded division the host reference uses (zethus/abi/backend.h): the device multiplies by this, it does
      // not divide each value.
      const float inverse = 127.0f * (1.0f / amax);
      for (uint32_t c = threadIdx.x * 4u; c < cols; c += kThreads * 4u) {
        int values[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) values[i] = quantize_value(__uint_as_float(static_cast<uint32_t>(row_lds[c + static_cast<uint32_t>(i)]) << 16), inverse);
        if (word_stores) {
          const uint32_t word = static_cast<uint32_t>(values[0] & 0xff) | (static_cast<uint32_t>(values[1] & 0xff) << 8) |
                                (static_cast<uint32_t>(values[2] & 0xff) << 16) | (static_cast<uint32_t>(values[3] & 0xff) << 24);
          *reinterpret_cast<uint32_t*>(out + c) = word;
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) out[c + static_cast<uint32_t>(i)] = static_cast<int8_t>(values[i]);
        }
      }
    }
    __syncthreads();  // the next row rewrites the row in LDS
  }
}

// ABI 1.13, VSA_SELECT: for every (head, video query tile) row of float32 tile scores, the `keep` best key tiles of every region, ascending by tile, into the
// selection table. The definition (the order that picks the tiles, a NaN counting as -infinity, where the tiles go) is in zethus/abi/backend.h; the host
// reference in host_ops.cpp is the same selection written as a partial sort.
//
// A block takes one row at a time. The scores of the row's video tiles go to LDS (a NaN becomes -infinity) and a region is taken in two passes over its tiles.
// First every tile counts the tiles of the region that rank before it: the ones with a higher score and the ones with an equal score and a lower number. That
// order is strict and total, so the ranks 0 .. n - 1 are all different and a tile is among the best `keep` exactly when its rank is below `keep`. Then every
// chosen tile counts the chosen tiles before it, which is its place among the region's selection in ascending order. Every LDS read in the two loops is of one
// address across the lanes of a wave (a broadcast), and nothing here is arithmetic: the result is the same on every backend and in every run. A region is taken
// on its own, so the outcome does not depend on the regions being disjoint.
constexpr uint32_t kSelectMaxRegions = 8u;   // ZETHUS_VSA_SELECT_MAX_REGIONS (zethus_ops_hip.cpp holds the two to it)
constexpr uint32_t kSelectMaxTiles = 1024u;  // ZETHUS_VSA_SELECT_MAX_TILES

__device__ __forceinline__ void vsa_select(const void* scores_in, const void* regions_in, void* index_out, uint32_t heads, uint32_t tiles,
                                           uint32_t prefix, float* keys, uint8_t* chosen) {
  const float* scores = static_cast<const float*>(scores_in);
  const int32_t* regions = static_cast<const int32_t*>(regions_in);
  int32_t* index = static_cast<int32_t*>(index_out);
  const uint32_t video = tiles - prefix;
  const uint32_t rows = heads * video;  // fits: the runner refused a tensor of more than 2^31 - 1 elements
  const float lowest = -__builtin_inff();
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const uint32_t head = row / video;
    const uint32_t first = (head * tiles + prefix + (row - head * video)) * tiles;  // the row's first entry, in the scores and in the table
    for (uint32_t t = threadIdx.x; t < video; t += kThreads) {
      const float score = scores[first + prefix + t];
      keys[t] = score != score ? lowest : score;
    }
    __syncthreads();
    uint32_t placed = 0;  // the tiles the regions before this one selected
    for (uint32_t r = 0; r < kSelectMaxRegions; ++r) {
      const int32_t start = regions[3u * r], stop = regions[3u * r + 1u], keep = regions[3u * r + 2u];
      if (stop <= start || start < static_cast<int32_t>(prefix) || stop > static_cast<int32_t>(tiles) || keep < 1) continue;  // not a region (uniform)
      const uint32_t n = static_cast<uint32_t>(stop - start);
      const uint32_t base = static_cast<uint32_t>(start) - prefix;  // the region's first tile in `keys`
      const uint32_t limit = static_cast<uint32_t>(keep);
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float mine = keys[base + i];
        uint32_t ahead = 0;
        for (uint32_t u = 0; u < n; ++u) {
          const float other = keys[base + u];
          ahead += (other > mine || (other == mine && u < i)) ? 1u : 0u;
        }
        chosen[i] = static_cast<uint8_t>(ahead < limit ? 1 : 0);
      }
      __syncthreads();
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        if (chosen[i] == 0) continue;
        uint32_t before = 0;
        for (uint32_t u = 0; u < i; ++u) before += chosen[u];
        const uint32_t slot = prefix + placed + before;  // the table's entry of this tile
        if (slot < tiles) index[first + slot] = start + static_cast<int32_t>(i);
      }
      placed += n < limit ? n : limit;
      __syncthreads();  // the next region, or the next row, rewrites `chosen` and `keys`
    }
    __syncthreads();  // a row with no region reaches the next row's loads from here
  }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ entry points

#define ZETHUS_KERNEL extern "C" __global__ __launch_bounds__(256)

ZETHUS_KERNEL void zethus_div_rows_f32_f32(const void* x, void* y, const void* divisor, uint32_t count, uint32_t cols) {
  div_rows(x, y, divisor, count, cols);
}

ZETHUS_KERNEL void zethus_finite_rows_f32_i32(const void* x, void* flags, uint32_t rows, uint32_t cols) {
  __shared__ float lds[kThreads];
  finite_rows(x, flags, rows, cols, lds);
}

#define ZETHUS_ROW_NORM(A, an, X, xn)                                                                                      \
  ZETHUS_KERNEL void zethus_row_norm_##an##_##xn(const void* x, void* y, const void* weight, const void* scale, const void* shift, \
                                                 uint32_t cols, float eps, uint32_t flags) {                                \
    __shared__ float lds[kThreads];                                                                                         \
    row_norm<A, X>(x, y, weight, scale, shift, cols, eps, flags, lds);                                                       \
  }

// ROW_NORM of at most 256 columns, one 32-lane group a row (the host launches ceil(rows / 8) blocks): the runner names it for those rows.
#define ZETHUS_ROW_NORM_WAVE(A, an, X, xn)                                                                                           \
  ZETHUS_KERNEL void zethus_row_norm_wave_##an##_##xn(const void* x, void* y, const void* weight, const void* scale,                  \
                                                      const void* shift, uint32_t cols, uint32_t rows, float eps,                    \
                                                      uint32_t flags) {                                                              \
    if (cols <= 4u * kLanes) {                                                                                                       \
      row_norm_wave<A, X, 4>(x, y, weight, scale, shift, cols, rows, eps, flags);                                                    \
    } else {                                                                                                                         \
      row_norm_wave<A, X, 8>(x, y, weight, scale, shift, cols, rows, eps, flags);                                                    \
    }                                                                                                                                \
  }

// HEAD_ROPE (ABI 1.11), one 32-lane group a (token, head) row (the host launches ceil(tokens * heads / 8) blocks): the runner names it. The
// staging area holds eight rows of the widest head the kernel takes (256 channels).
#define ZETHUS_HEAD_ROPE(A, an, X, xn)                                                                                                    \
  ZETHUS_KERNEL void zethus_head_rope_##an##_##xn(const void* x, void* y, const void* weight, const void* cos_table,                      \
                                                  const void* sin_table, uint32_t head_dim, uint32_t pairs, uint32_t heads,             \
                                                  uint32_t head_rows, float eps, uint32_t flags) {                                       \
    __shared__ float staged[kRowsPerBlock * 8u * kLanes];                                                                                 \
    if (head_dim <= 4u * kLanes) {                                                                                                        \
      head_rope<A, X, 4>(x, y, weight, cos_table, sin_table, head_dim, pairs, heads, head_rows, eps, flags, staged);                     \
    } else {                                                                                                                              \
      head_rope<A, X, 8>(x, y, weight, cos_table, sin_table, head_dim, pairs, heads, head_rows, eps, flags, staged);                     \
    }                                                                                                                                     \
  }

#define ZETHUS_BIAS_ADD(A, an, X, xn)                                                                                      \
  ZETHUS_KERNEL void zethus_bias_add_##an##_##xn(const void* x, void* y, const void* bias, uint32_t count, uint32_t cols) { \
    bias_add<A, X>(x, y, bias, count, cols);                                                                               \
  }

#define ZETHUS_HEADS_SPLIT(A, an, X, xn)                                                                                   \
  ZETHUS_KERNEL void zethus_heads_split_##an##_##xn(const void* x, void* y, const void* cos_table, const void* sin_table,  \
                                                    uint32_t tokens, uint32_t heads, uint32_t head_dim, uint32_t rope) {   \
    heads_split<A, X>(x, y, cos_table, sin_table, tokens, heads, head_dim, rope);                                          \
  }

#define ZETHUS_HEADS_MERGE(A, an, X, xn)                                                                                   \
  ZETHUS_KERNEL void zethus_heads_merge_##an##_##xn(const void* x, void* y, const void* gate, uint32_t tokens,             \
                                                    uint32_t heads, uint32_t head_dim, uint32_t gated, float scalar) {     \
    heads_merge<A, X>(x, y, gate, tokens, heads, head_dim, gated, scalar);                                                 \
  }

#define ZETHUS_GATED_RESIDUAL(A, an, X, xn)                                                                                \
  ZETHUS_KERNEL void zethus_gated_residual_##an##_##xn(const void* x, const void* a, const void* gate, void* y,            \
                                                       uint32_t count, uint32_t cols) {                                    \
    gated_residual<A, X>(x, a, gate, y, count, cols);                                                                      \
  }

#define ZETHUS_FOR_EVERY_PAIR(OPERATION) \
  OPERATION(F32, f32, F32, f32)          \
  OPERATION(F32, f32, BF16, bf16)        \
  OPERATION(BF16, bf16, F32, f32)        \
  OPERATION(BF16, bf16, BF16, bf16)

ZETHUS_FOR_EVERY_PAIR(ZETHUS_ROW_NORM)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_ROW_NORM_WAVE)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_HEAD_ROPE)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_BIAS_ADD)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_HEADS_SPLIT)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_HEADS_MERGE)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_GATED_RESIDUAL)

// The operations that take no vector exist for the activation type only.
#define ZETHUS_GELU_TANH(A, an)                                                          \
  ZETHUS_KERNEL void zethus_gelu_tanh_##an##_f32(const void* x, void* y, uint32_t count) { gelu_tanh<A>(x, y, count); }

#define ZETHUS_SOFTMAX_ROWS(A, an)                                                          \
  ZETHUS_KERNEL void zethus_softmax_rows_##an##_f32(const void* x, void* y, uint32_t cols) { \
    __shared__ float lds[kThreads];                                                           \
    softmax_rows<A, A>(x, y, cols, lds);                                                      \
  }

// SOFTMAX_ROWS with OUTPUT_AUX: the output type is a second type, so these are named for both, zethus_softmax_rows_<in>_to_<out>.
#define ZETHUS_SOFTMAX_ROWS_TO(A, an, O, on)                                                          \
  ZETHUS_KERNEL void zethus_softmax_rows_##an##_to_##on(const void* x, void* y, uint32_t cols) { \
    __shared__ float lds[kThreads];                                                               \
    softmax_rows<A, O>(x, y, cols, lds);                                                          \
  }

ZETHUS_GELU_TANH(F32, f32)
ZETHUS_GELU_TANH(BF16, bf16)
ZETHUS_SOFTMAX_ROWS(F32, f32)
ZETHUS_SOFTMAX_ROWS(BF16, bf16)
ZETHUS_FOR_EVERY_PAIR(ZETHUS_SOFTMAX_ROWS_TO)

// ABI 1.3: SNAKE takes the two per-channel vectors; CLAMP, MUL, SQRT and LOG take none.
#define ZETHUS_SNAKE(A, an, X, xn)                                                                                   \
  ZETHUS_KERNEL void zethus_snake_##an##_##xn(const void* x, void* y, const void* alpha, const void* beta,             \
                                              uint32_t count, uint32_t cols) {                                       \
    snake<A, X>(x, y, alpha, beta, count, cols);                                                                     \
  }

#define ZETHUS_CLAMP(A, an)                                                                                  \
  ZETHUS_KERNEL void zethus_clamp_##an##_f32(const void* x, void* y, uint32_t count, float lo, float hi) {    \
    clamp_op<A>(x, y, count, lo, hi);                                                                        \
  }

#define ZETHUS_MUL(A, an)                                                                                  \
  ZETHUS_KERNEL void zethus_mul_##an##_f32(const void* x, const void* a, void* y, uint32_t count) {          \
    mul<A>(x, a, y, count);                                                                                \
  }

#define ZETHUS_SQRT(A, an)                                                                                  \
  ZETHUS_KERNEL void zethus_sqrt_##an##_f32(const void* x, void* y, uint32_t count) { sqrt_op<A>(x, y, count); }

#define ZETHUS_LOG(A, an)                                                                                  \
  ZETHUS_KERNEL void zethus_log_##an##_f32(const void* x, void* y, uint32_t count) { log_op<A>(x, y, count); }

ZETHUS_FOR_EVERY_PAIR(ZETHUS_SNAKE)
ZETHUS_CLAMP(F32, f32)
ZETHUS_CLAMP(BF16, bf16)
ZETHUS_MUL(F32, f32)
ZETHUS_MUL(BF16, bf16)
ZETHUS_SQRT(F32, f32)
ZETHUS_SQRT(BF16, bf16)
ZETHUS_LOG(F32, f32)
ZETHUS_LOG(BF16, bf16)

// ABI 1.6: DEQUANT_INT8. The scales are float32 (the last name position, as for the operations that take no vector); the result is F32 or BF16.
#define ZETHUS_DEQUANT_INT8(A, an)                                                                                         \
  ZETHUS_KERNEL void zethus_dequant_int8_##an##_f32(const void* q, const void* scale, void* out, uint32_t rows, uint32_t cols) { \
    dequant_int8<A>(q, scale, out, rows, cols);                                                                            \
  }

ZETHUS_DEQUANT_INT8(F32, f32)
ZETHUS_DEQUANT_INT8(BF16, bf16)

// ABI 1.15: DEQUANT_Q6_K. The blocks are bytes (the last name position, as for the operations that take no vector); the result is
// F32 or BF16.
#define ZETHUS_DEQUANT_Q6_K(A, an)                                                                                         \
  ZETHUS_KERNEL void zethus_dequant_q6_k_##an##_f32(const void* blocks, void* out, uint32_t rows, uint32_t cols) {         \
    dequant_q6_k<A>(blocks, out, rows, cols);                                                                              \
  }

ZETHUS_DEQUANT_Q6_K(F32, f32)
ZETHUS_DEQUANT_Q6_K(BF16, bf16)

// ABI 1.24, Q4_K_GEMV: a 144-byte block holds fp16 d/dmin, 12 packed (scale, min) bytes and 128
// nibbles. Four 64-weight super-blocks use two scale/min pairs each; w = d*sc*nibble - dmin*mn in
// float32, with no intermediate rounding. One thread owns one output row and accumulates in float32.
__device__ __forceinline__ void q4k_get_scale_min(int j, const uint8_t* s, uint32_t& d, uint32_t& m) {
  if (j < 4) {
    d = s[j] & 63u;
    m = s[j + 4] & 63u;
  } else {
    d = (s[j + 4] & 0x0fu) | ((s[j - 4] >> 6) << 4);
    m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  }
}

ZETHUS_KERNEL void zethus_q4_k_gemv_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t blocks_per_row = cols / 256u;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 144u;
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    const uint8_t* row = source + static_cast<uint64_t>(r) * row_bytes;
    const float* xv = vec;
    float sum = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      const uint8_t* block = row + static_cast<uint64_t>(b) * 144u;
      const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[0]) | (static_cast<uint16_t>(block[1]) << 8));
      const float mn = q6k_f16_to_f32(static_cast<uint16_t>(block[2]) | (static_cast<uint16_t>(block[3]) << 8));
      const uint8_t* scales = block + 4;
      for (uint32_t j = 0; j < 4; ++j) {
        // Super-block j of this block: 64 weights, 32 nibble bytes at offset 16 + 32*j.
        const uint8_t* q = block + 16 + j * 32u;
        uint32_t sc, m;
        q4k_get_scale_min(static_cast<int>(2 * j), scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = mn * static_cast<float>(m);
        q4k_get_scale_min(static_cast<int>(2 * j + 1), scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = mn * static_cast<float>(m);
        const uint32_t base = b * 256u + j * 64u;
        for (uint32_t l = 0; l < 32; ++l) {
          sum += (d1 * static_cast<float>(q[l] & 0x0fu) - m1) * xv[base + l];
          sum += (d2 * static_cast<float>(q[l] >> 4) - m2) * xv[base + 32u + l];
        }
      }
    }
    result[r] = sum;
  }
}

// ABI 1.25, Q6_K_GEMV: a 210-byte block holds 128 ql bytes (two nibbles each), 64 qh bytes (four 2-bit
// high halves), 16 int8 scales and one fp16 d at 208. One thread owns one output row and accumulates in
// float32, exactly as Q4_K_GEMV does; the decode is the same indexing the DEQUANT_Q6_K kernel uses.
ZETHUS_KERNEL void zethus_q6_k_gemv_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t blocks_per_row = cols / 256u;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 210u;
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    const uint8_t* row = source + static_cast<uint64_t>(r) * row_bytes;
    const float* xv = vec;
    float sum = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      const uint8_t* block = row + static_cast<uint64_t>(b) * 210u;
      const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[208]) | (static_cast<uint16_t>(block[209]) << 8));
      for (uint32_t half = 0; half < 2u; ++half) {
        for (uint32_t section = 0; section < 4u; ++section) {
          const uint32_t base = b * 256u + half * 128u + section * 32u;
          const uint32_t scale_at = 192u + half * 8u + section * 2u;
          for (uint32_t l = 0; l < 32u; ++l) {
            const uint8_t ql_byte = block[half * 64u + l + ((section & 1u) != 0u ? 32u : 0u)];
            const uint32_t nibble = section >= 2u ? (ql_byte >> 4) : (ql_byte & 0x0fu);
            const uint32_t high = (block[128u + half * 32u + l] >> (section * 2u)) & 0x03u;
            const int32_t q = static_cast<int32_t>(nibble | (high << 4));
            const float sc = static_cast<float>(static_cast<int8_t>(block[scale_at + (l >> 4u)]));
            sum += (d * sc) * static_cast<float>(q - 32) * xv[base + l];
          }
        }
      }
    }
    result[r] = sum;
  }
}

// ABI 1.26, Q4_K_GEMM / Q6_K_GEMM: the 1.24/1.25 matvec bodies over a batch of `batch` activation
// rows (x row-major [batch, cols], out row-major [batch, rows]). One thread owns one output row and
// walks its packed block row once per batch position, so the row's 144- or 210-byte blocks stay in the
// thread's cache across the batch; the accumulation is float32 and its order is this kernel's.
ZETHUS_KERNEL void zethus_q4_k_gemm_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols, uint32_t batch) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t blocks_per_row = cols / 256u;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 144u;
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    const uint8_t* row = source + static_cast<uint64_t>(r) * row_bytes;
    for (uint32_t t = 0; t < batch; ++t) {
      const float* xv = vec + static_cast<uint64_t>(t) * cols;
      float sum = 0.0f;
      for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t* block = row + static_cast<uint64_t>(b) * 144u;
        const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[0]) | (static_cast<uint16_t>(block[1]) << 8));
        const float mn = q6k_f16_to_f32(static_cast<uint16_t>(block[2]) | (static_cast<uint16_t>(block[3]) << 8));
        const uint8_t* scales = block + 4;
        for (uint32_t j = 0; j < 4; ++j) {
          // Super-block j of this block: 64 weights, 32 nibble bytes at offset 16 + 32*j.
          const uint8_t* q = block + 16 + j * 32u;
          uint32_t sc, m;
          q4k_get_scale_min(static_cast<int>(2 * j), scales, sc, m);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = mn * static_cast<float>(m);
          q4k_get_scale_min(static_cast<int>(2 * j + 1), scales, sc, m);
          const float d2 = d * static_cast<float>(sc);
          const float m2 = mn * static_cast<float>(m);
          const uint32_t base = b * 256u + j * 64u;
          for (uint32_t l = 0; l < 32; ++l) {
            sum += (d1 * static_cast<float>(q[l] & 0x0fu) - m1) * xv[base + l];
            sum += (d2 * static_cast<float>(q[l] >> 4) - m2) * xv[base + 32u + l];
          }
        }
      }
      result[static_cast<uint64_t>(t) * rows + r] = sum;
    }
  }
}

ZETHUS_KERNEL void zethus_q6_k_gemm_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols,
                                       uint32_t batch) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t blocks_per_row = cols / 256u;
  const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 210u;
  const uint32_t total = rows * batch;  // one thread per (output row, batch position), as for Q4_K_GEMM
  for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < total; g += gridDim.x * blockDim.x) {
    const uint32_t r = g / batch, t = g % batch;
    const uint8_t* row = source + static_cast<uint64_t>(r) * row_bytes;
    const float* xv = vec + static_cast<uint64_t>(t) * cols;
    float sum = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      const uint8_t* block = row + static_cast<uint64_t>(b) * 210u;
      const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[208]) | (static_cast<uint16_t>(block[209]) << 8));
      for (uint32_t half = 0; half < 2u; ++half) {
        for (uint32_t section = 0; section < 4u; ++section) {
          const uint32_t base = b * 256u + half * 128u + section * 32u;
          const uint32_t scale_at = 192u + half * 8u + section * 2u;
          for (uint32_t l = 0; l < 32u; ++l) {
            const uint8_t ql_byte = block[half * 64u + l + ((section & 1u) != 0u ? 32u : 0u)];
            const uint32_t nibble = section >= 2u ? (ql_byte >> 4) : (ql_byte & 0x0fu);
            const uint32_t high = (block[128u + half * 32u + l] >> (section * 2u)) & 0x03u;
            const int32_t q = static_cast<int32_t>(nibble | (high << 4));
            const float sc = static_cast<float>(static_cast<int8_t>(block[scale_at + (l >> 4u)]));
            sum += (d * sc) * static_cast<float>(q - 32) * xv[base + l];
          }
        }
      }
    }
    result[static_cast<uint64_t>(t) * rows + r] = sum;
  }
}
// ABI 1.26, Q4_K_GEMV_SPLIT / Q6_K_GEMV_SPLIT: the matvec formed block-first. One warp owns one
// weight row. Q4 loads straight from global into registers: lane l takes the qs dword at byte
// 16+4l (one 128-byte warp instruction covers the block's quants) and two float4 spans of x, so
// there is no LDS staging and no wave barrier between the load and the dot - block b+1's loads
// issue while block b's FMAs retire. The byte path (unaligned source or x) keeps the plain
// per-byte loads. Q6 still stages 16-block waves through LDS: its ql/qh byte gather needs it.
// One shuffle tree folds the lanes' partial dots; lane 0 stores the row. No atomics, so out
// needs no pre-zeroing. The byte arithmetic is the matvec kernels' own, unchanged.
__device__ __forceinline__ uint32_t q4k_scale_byte(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t k) {
  const uint32_t w = k < 4u ? s0 : (k < 8u ? s1 : s2);
  return (w >> ((k & 3u) * 8u)) & 0xFFu;
}
__device__ __forceinline__ void q4k_scale_min_regs(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t idx,
                                                   uint32_t& sc, uint32_t& m) {
  if (idx < 4u) {
    sc = q4k_scale_byte(s0, s1, s2, idx) & 63u;
    m = q4k_scale_byte(s0, s1, s2, idx + 4u) & 63u;
  } else {
    sc = (q4k_scale_byte(s0, s1, s2, idx + 4u) & 0x0fu) | ((q4k_scale_byte(s0, s1, s2, idx - 4u) >> 6) << 4);
    m = (q4k_scale_byte(s0, s1, s2, idx + 4u) >> 4) | ((q4k_scale_byte(s0, s1, s2, idx) >> 6) << 4);
  }
}
ZETHUS_KERNEL void zethus_q4_k_gemv_split_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t bpr = cols / 256u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warps = (gridDim.x * blockDim.x) / 32u;
  // the 144-byte stride keeps every row dword-aligned when the source is; float4 x spans need 16
  const bool fast = (reinterpret_cast<uintptr_t>(source) & 3u) == 0u && (reinterpret_cast<uintptr_t>(vec) & 15u) == 0u;
  for (uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) / 32u; r < rows; r += warps) {
    const uint8_t* row = source + static_cast<uint64_t>(r) * bpr * 144u;
    float sum = 0.0f;
    if (fast) {
      const uint32_t* src32 = reinterpret_cast<const uint32_t*>(row);
      const uint32_t j = lane >> 3, sub = (lane & 7u) * 4u;
      uint32_t sc0, m0, sc1, m1;
      for (uint32_t b = 0; b < bpr; ++b) {
        const uint32_t* blk = src32 + static_cast<uint64_t>(b) * 36u;
        const uint32_t dm = blk[0];
        const float d = q6k_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        const float mn = q6k_f16_to_f32(static_cast<uint16_t>(dm >> 16));
        const uint32_t s0 = blk[1], s1 = blk[2], s2 = blk[3];
        q4k_scale_min_regs(s0, s1, s2, 2u * j, sc0, m0);
        q4k_scale_min_regs(s0, s1, s2, 2u * j + 1u, sc1, m1);
        const float d1 = d * static_cast<float>(sc0), mm1 = mn * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1), mm2 = mn * static_cast<float>(m1);
        const uint32_t q32 = blk[4u + lane];
        const float4 xa = *reinterpret_cast<const float4*>(vec + static_cast<uint64_t>(b) * 256u + j * 64u + sub);
        const float4 xb = *reinterpret_cast<const float4*>(vec + static_cast<uint64_t>(b) * 256u + j * 64u + 32u + sub);
        sum += (d1 * static_cast<float>(q32 & 0x0fu) - mm1) * xa.x;
        sum += (d2 * static_cast<float>((q32 >> 4) & 0x0fu) - mm2) * xb.x;
        sum += (d1 * static_cast<float>((q32 >> 8) & 0x0fu) - mm1) * xa.y;
        sum += (d2 * static_cast<float>((q32 >> 12) & 0x0fu) - mm2) * xb.y;
        sum += (d1 * static_cast<float>((q32 >> 16) & 0x0fu) - mm1) * xa.z;
        sum += (d2 * static_cast<float>((q32 >> 20) & 0x0fu) - mm2) * xb.z;
        sum += (d1 * static_cast<float>((q32 >> 24) & 0x0fu) - mm1) * xa.w;
        sum += (d2 * static_cast<float>(q32 >> 28) - mm2) * xb.w;
      }
    } else {
      for (uint32_t b = 0; b < bpr; ++b) {
        const uint8_t* block = row + static_cast<uint64_t>(b) * 144u;
        const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[0]) | (static_cast<uint16_t>(block[1]) << 8));
        const float mn = q6k_f16_to_f32(static_cast<uint16_t>(block[2]) | (static_cast<uint16_t>(block[3]) << 8));
        const uint8_t* scales = block + 4;
        const float* xv = vec + static_cast<uint64_t>(b) * 256u;
        for (uint32_t j = 0; j < 4u; ++j) {
          const uint8_t* q = block + 16 + j * 32u;
          uint32_t sc0, m0, sc1, m1;
          q4k_get_scale_min(static_cast<int>(2 * j), scales, sc0, m0);
          q4k_get_scale_min(static_cast<int>(2 * j + 1), scales, sc1, m1);
          const float d1 = d * static_cast<float>(sc0), mm1 = mn * static_cast<float>(m0);
          const float d2 = d * static_cast<float>(sc1), mm2 = mn * static_cast<float>(m1);
          sum += (d1 * static_cast<float>(q[lane] & 0x0fu) - mm1) * xv[j * 64u + lane];
          sum += (d2 * static_cast<float>(q[lane] >> 4) - mm2) * xv[j * 64u + 32u + lane];
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
    if (lane == 0u) result[r] = sum;
  }
}

// Q6 loads straight from global too: lane l takes the ql dword at byte 4l and the qh dword its
// four weights share, two float4 spans of x, and its two int8 scales as byte loads. The 210-byte
// block stride leaves odd blocks only 2-byte aligned, so the dword gather falls back to ushort
// pairs there (q6k_load4). The byte path (odd source or x alignment) keeps plain per-byte loads.
__device__ __forceinline__ uint32_t q6k_load4(const uint8_t* p) {  // p is 2-byte aligned
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return *reinterpret_cast<const uint32_t*>(p);
  const uint32_t a = *reinterpret_cast<const uint16_t*>(p);
  const uint32_t b = *reinterpret_cast<const uint16_t*>(p + 2);
  return a | (b << 16);
}
ZETHUS_KERNEL void zethus_q6_k_gemv_split_f32(const void* blocks, const void* x, void* out, uint32_t rows, uint32_t cols) {
  const uint8_t* source = static_cast<const uint8_t*>(blocks);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  const uint32_t bpr = cols / 256u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warps = (gridDim.x * blockDim.x) / 32u;
  const bool fast = (reinterpret_cast<uintptr_t>(source) & 1u) == 0u && (reinterpret_cast<uintptr_t>(vec) & 15u) == 0u;
  for (uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) / 32u; r < rows; r += warps) {
    const uint8_t* row = source + static_cast<uint64_t>(r) * bpr * 210u;
    float sum = 0.0f;
    if (fast) {
      const uint32_t half = lane >> 4, s0 = (lane >> 3) & 1u, t = (lane & 7u) * 4u, g = (lane >> 2) & 1u;
      const uint32_t col = half * 128u + s0 * 32u + t;
      const uint32_t scale_at = 192u + half * 8u + s0 * 2u + g;
      for (uint32_t b = 0; b < bpr; ++b) {
        const uint8_t* blk = row + static_cast<uint64_t>(b) * 210u;
        const float d = q6k_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
        const uint32_t ql = q6k_load4(blk + 4u * lane);
        const uint32_t qh = q6k_load4(blk + 128u + half * 32u + t);
        const float dl = d * static_cast<float>(static_cast<int8_t>(blk[scale_at]));
        const float dh = d * static_cast<float>(static_cast<int8_t>(blk[scale_at + 4u]));
        const float4 xa = *reinterpret_cast<const float4*>(vec + static_cast<uint64_t>(b) * 256u + col);
        const float4 xb = *reinterpret_cast<const float4*>(vec + static_cast<uint64_t>(b) * 256u + col + 64u);
        const uint32_t sh = 2u * s0;
        sum += dl * static_cast<float>(static_cast<int32_t>((ql & 0x0fu) | (((qh >> sh) & 3u) << 4)) - 32) * xa.x;
        sum += dh * static_cast<float>(static_cast<int32_t>(((ql >> 4) & 0x0fu) | (((qh >> (sh + 4u)) & 3u) << 4)) - 32) * xb.x;
        sum += dl * static_cast<float>(static_cast<int32_t>(((ql >> 8) & 0x0fu) | (((qh >> (sh + 8u)) & 3u) << 4)) - 32) * xa.y;
        sum += dh * static_cast<float>(static_cast<int32_t>(((ql >> 12) & 0x0fu) | (((qh >> (sh + 12u)) & 3u) << 4)) - 32) * xb.y;
        sum += dl * static_cast<float>(static_cast<int32_t>(((ql >> 16) & 0x0fu) | (((qh >> (sh + 16u)) & 3u) << 4)) - 32) * xa.z;
        sum += dh * static_cast<float>(static_cast<int32_t>(((ql >> 20) & 0x0fu) | (((qh >> (sh + 20u)) & 3u) << 4)) - 32) * xb.z;
        sum += dl * static_cast<float>(static_cast<int32_t>(((ql >> 24) & 0x0fu) | (((qh >> (sh + 24u)) & 3u) << 4)) - 32) * xa.w;
        sum += dh * static_cast<float>(static_cast<int32_t>((ql >> 28) | (((qh >> (sh + 28u)) & 3u) << 4)) - 32) * xb.w;
      }
    } else {
      for (uint32_t b = 0; b < bpr; ++b) {
        const uint8_t* block = row + static_cast<uint64_t>(b) * 210u;
        const float d = q6k_f16_to_f32(static_cast<uint16_t>(block[208]) | (static_cast<uint16_t>(block[209]) << 8));
        const float* xv = vec + static_cast<uint64_t>(b) * 256u;
        for (uint32_t half = 0; half < 2u; ++half) {
          for (uint32_t section = 0; section < 4u; ++section) {
            const uint32_t base = half * 128u + section * 32u;
            const uint32_t scale_at = 192u + half * 8u + section * 2u;
            const uint8_t ql_byte = block[half * 64u + lane + ((section & 1u) != 0u ? 32u : 0u)];
            const uint32_t nibble = section >= 2u ? (ql_byte >> 4) : (ql_byte & 0x0fu);
            const uint32_t high = (block[128u + half * 32u + lane] >> (section * 2u)) & 0x03u;
            const int32_t q = static_cast<int32_t>(nibble | (high << 4));
            const float sc = static_cast<float>(static_cast<int8_t>(block[scale_at + (lane >> 4u)]));
            sum += (d * sc) * static_cast<float>(q - 32) * xv[base + lane];
          }
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
    if (lane == 0u) result[r] = sum;
  }
}
// ABI 1.26, SILU_MUL: (a * sigmoid(a)) * b elementwise, the reciprocal, the add and both products
// separate float32 rounds (the compiler keeps them un-fused as written); out may alias a.
ZETHUS_KERNEL void zethus_silu_mul_f32(const void* a, const void* b, void* out, uint32_t elements) {
  const float* g_in = static_cast<const float*>(a);
  const float* u_in = static_cast<const float*>(b);
  float* result = static_cast<float*>(out);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x) {
    const float g = g_in[i];
    const float s = 1.0f / (1.0f + expf(-g));
    result[i] = (g * s) * u_in[i];
  }
}

// ABI 1.26, F32_GEMM: the dense-weight batch matmul (the Prompt+ checkpoints' F32 ssm_alpha/ssm_beta
// projections). One thread per output row, its weight row cache-hot across the batch.
ZETHUS_KERNEL void zethus_f32_gemm_f32(const void* w, const void* x, void* out, uint32_t rows, uint32_t cols,
                                       uint32_t batch) {
  const float* wm = static_cast<const float*>(w);
  const float* vec = static_cast<const float*>(x);
  float* result = static_cast<float*>(out);
  if (batch == 1u) {
    // one warp per row: 32-row projections on 32 threads left the whole card idle while each
    // thread walked its row serially (0.19 ms a call at 32x4096, 48 calls a decode token)
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = (gridDim.x * blockDim.x) / 32u;
    const bool vec4 = cols % 4u == 0u && (reinterpret_cast<uintptr_t>(wm) & 15u) == 0u &&
                      (reinterpret_cast<uintptr_t>(vec) & 15u) == 0u;
    for (uint32_t r = (blockIdx.x * blockDim.x + threadIdx.x) / 32u; r < rows; r += warps) {
      const float* wr = wm + static_cast<uint64_t>(r) * cols;
      float sum = 0.0f;
      if (vec4) {
        for (uint32_t c = lane * 4u; c < cols; c += 128u) {
          const float4 wv = *reinterpret_cast<const float4*>(wr + c);
          const float4 xv = *reinterpret_cast<const float4*>(vec + c);
          sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
      } else {
        for (uint32_t c = lane; c < cols; c += 32u) sum += wr[c] * vec[c];
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
      if (lane == 0u) result[r] = sum;
    }
    return;
  }
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    const float* wr = wm + static_cast<uint64_t>(r) * cols;
    for (uint32_t t = 0; t < batch; ++t) {
      const float* xv = vec + static_cast<uint64_t>(t) * cols;
      float sum = 0.0f;
      for (uint32_t c = 0; c < cols; ++c) sum += wr[c] * xv[c];
      result[static_cast<uint64_t>(t) * rows + r] = sum;
    }
  }
}

// ABI 1.26, the Prompt+ (Qwen3.5 GDN) fused stage kernels. blockDim is 256 for all four.

// One block sums over a pair of head rows (lane = row element), then broadcasts the full-row value.
static __device__ __forceinline__ float qwen_block_sum(float v, float* scratch, int threads) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float s = v;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
  if (lane == 0) scratch[warp] = s;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w * 32 < threads; ++w) total += scratch[w];
  return total;
}

// QWEN_GDN_CONV: depthwise causal conv1d (kernel 4) + silu over T positions for two head-rows of
// channels per block, then the l2 normalization (q rows scaled) of the q and k regions.
ZETHUS_KERNEL void zethus_qwen_gdn_conv_f32(void* qkv, const void* conv_w, void* conv_state, uint32_t t_rows,
                                            uint32_t channels, uint32_t dim, float eps) {
  __shared__ float lane_vals[256];
  float* m = static_cast<float*>(qkv);
  const float* cw = static_cast<const float*>(conv_w);
  float* hist_all = static_cast<float*>(conv_state);
  const uint32_t groups = channels / dim;               // 64 head-rows of channels (16 q, 16 k, 32 v)
  const uint32_t half = threadIdx.x >> 7;               // two groups per block, 128 lanes each
  const uint32_t lane = threadIdx.x & 127u;             // element within the head-row (dim == 128)
  const uint32_t g = blockIdx.x * 2u + half;            // the grid is exactly groups/2 blocks (groups is even)
  const uint32_t c = g * dim + lane;                    // the channel this thread owns
  const bool is_q = g < groups / 4u;                    // q region [0, 2048)
  const bool is_k = g >= groups / 4u && g < groups / 2u;
  const float* w = cw + static_cast<uint64_t>(c) * 4u;
  float* hist = hist_all + static_cast<uint64_t>(c) * 3u;
  float h0 = hist[0], h1 = hist[1], h2 = hist[2];
  for (uint32_t t = 0; t < t_rows; ++t) {
    float* x = m + static_cast<uint64_t>(t) * channels + c;
    const float xt = *x;
    const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * xt;
    h0 = h1; h1 = h2; h2 = xt;
    *x = acc / (1.0f + expf(-acc));
  }
  hist[0] = h0; hist[1] = h1; hist[2] = h2;
  if (!is_q && !is_k) return;
  const float scale = is_q ? rsqrtf(static_cast<float>(dim)) : 1.0f;
  for (uint32_t t = 0; t < t_rows; ++t) {
    float* row = m + static_cast<uint64_t>(t) * channels + g * dim;
    const float v = row[lane];
    // each group of the block reduces over its own half of the shared array
    lane_vals[threadIdx.x] = v * v;
    __syncthreads();
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 128; ++i) ss += lane_vals[half * 128u + i];
    const float inv = 1.0f / sqrtf(ss + eps) * scale;
    row[lane] *= inv;
    __syncthreads();
  }
}

// QWEN_GDN_HEADS: one block per value head. Each thread holds half a state row (dim/2 = 64 floats) in
// registers across the whole T scan: the row's mem and read are a two-thread shuffle, so the recurrent
// state crosses the bus exactly once per call.
ZETHUS_KERNEL void zethus_qwen_gdn_heads_f32(const void* qkv, const void* z, const void* a_in, const void* b_in,
                                             const void* ssm, const void* ssn, void* rec, void* out, uint32_t t_rows,
                                             uint32_t heads, uint32_t dim, float eps) {
  __shared__ float s_q[128], s_k[128], s_v[128], s_o[128];
  __shared__ float s_g, s_beta;
  const uint32_t h = blockIdx.x;
  if (h >= heads) return;
  const uint32_t kh = h / 2u, th = (h % 2u) * 16u + h / 2u;
  const uint32_t i = threadIdx.x >> 1;          // the state row (value index) this thread pair owns
  const uint32_t part = threadIdx.x & 1u;       // which half of the row (part*64..)
  const uint32_t qk = (heads / 2u) * dim;       // 2048: the width of the q (and k) region
  const uint32_t row_stride = qk * 2u + heads * dim;
  float* S = static_cast<float*>(rec) + static_cast<uint64_t>(h) * dim * dim;
  float srow[64];
  const uint32_t base = part * (dim / 2u);
  #pragma unroll 4
  for (uint32_t jj = 0; jj < dim / 2u; ++jj) srow[jj] = S[static_cast<uint64_t>(i) * dim + base + jj];
  for (uint32_t t = 0; t < t_rows; ++t) {
    const float* qkv_t = static_cast<const float*>(qkv) + static_cast<uint64_t>(t) * row_stride;
    if (threadIdx.x < dim) {
      s_q[threadIdx.x] = qkv_t[kh * dim + threadIdx.x];
      s_k[threadIdx.x] = qkv_t[qk + kh * dim + threadIdx.x];
      s_v[threadIdx.x] = qkv_t[qk * 2u + th * dim + threadIdx.x];
    }
    if (threadIdx.x == 0) {
      const float* ssm_f = static_cast<const float*>(ssm);
      const float a = static_cast<const float*>(a_in)[static_cast<uint64_t>(t) * heads + th];
      const float b = static_cast<const float*>(b_in)[static_cast<uint64_t>(t) * heads + th];
      const float sp = a + ssm_f[heads + th];
      const float soft = sp > 20.0f ? sp : log1pf(expf(sp));
      s_g = expf(ssm_f[th] * soft);
      s_beta = 1.0f / (1.0f + expf(-b));
    }
    __syncthreads();
    const float g = s_g, beta = s_beta;
    float mem = 0.0f;
    #pragma unroll 4
    for (uint32_t jj = 0; jj < dim / 2u; ++jj) {
      srow[jj] *= g;
      mem += srow[jj] * s_k[base + jj];
    }
    mem += __shfl_xor(mem, 1u);
    const float delta = beta * (s_v[i] - mem);
    float read = 0.0f;
    #pragma unroll 4
    for (uint32_t jj = 0; jj < dim / 2u; ++jj) {
      srow[jj] += s_k[base + jj] * delta;
      read += srow[jj] * s_q[base + jj];
    }
    read += __shfl_xor(read, 1u);
    if (part == 0u) s_o[i] = read;
    __syncthreads();
    // gated RMSNorm over the head's row of reads, times silu(z at the tiled head), written tiled
    float ss = 0.0f;
    #pragma unroll
    for (int j2 = 0; j2 < 128; ++j2) ss += s_o[j2] * s_o[j2];
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(dim) + eps);
    if (part == 0u) {
      const float* z_t = static_cast<const float*>(z) + static_cast<uint64_t>(t) * heads * dim;
      const float zv = z_t[th * dim + i];
      static_cast<float*>(out)[(static_cast<uint64_t>(t) * heads + th) * dim + i] =
          s_o[i] * inv * static_cast<const float*>(ssn)[i] * (zv / (1.0f + expf(-zv)));
    }
    __syncthreads();
  }
  #pragma unroll 4
  for (uint32_t jj = 0; jj < dim / 2u; ++jj) S[static_cast<uint64_t>(i) * dim + base + jj] = srow[jj];
}

// QWEN_ATTN_PREP: one block per (position, head-row): the 16 query heads' q halves and the 4 key heads,
// each normalized (weights are the 1 + w deltas), partially rotated (first 64 dims, theta 1e7, pairs
// (i, i+32)); the k row and the v row then append to the arenas at the position's row.
ZETHUS_KERNEL void zethus_qwen_attn_prep_f32(void* qg, void* k, const void* v, const void* qk_w, void* kcache,
                                             void* vcache, const float* pos, uint32_t t_rows, uint32_t heads, uint32_t dim,
                                             uint32_t capacity, float eps, uint32_t flags) {
  __shared__ float scratch[8];
  const int32_t p0 = static_cast<int32_t>(floorf(pos[0]));  // ABI 1.27: the position buffer
  const bool mrope = (flags & kQwenAttnMrope) != 0u;        // ABI 1.29: pos = [2 + 3 * rows], per-row (t, h, w) rope positions
  const uint32_t kv = heads / 4u;
  const uint32_t unit = blockIdx.x;                 // t * (heads + kv) + r
  const uint32_t per = heads + kv;
  const uint32_t t = unit / per, r = unit % per;
  if (t >= t_rows) return;
  const bool is_q = r < heads;
  const uint32_t tid = threadIdx.x;                 // dim == 256 == blockDim
  const float* w_all = static_cast<const float*>(qk_w);
  float* row;
  const float* w;
  if (is_q) {
    row = static_cast<float*>(qg) + (static_cast<uint64_t>(t) * heads + r) * dim * 2u;
    w = w_all;
  } else {
    row = static_cast<float*>(k) + (static_cast<uint64_t>(t) * kv + (r - heads)) * dim;
    w = w_all + dim;
  }
  const float x = row[tid];
  const float ss = qwen_block_sum(x * x, scratch, 256);
  __syncthreads();
  const float normed = x * (1.0f / sqrtf(ss / static_cast<float>(dim) + eps)) * w[tid];  // the checkpoint stores final scales
  row[tid] = normed;
  __syncthreads();
  // partial RoPE over the first 64 dims; only lanes under 32 on each side of a pair move, and the pair
  // lives in one thread (i and i+32 of the same head), so read the partner from shared after the store.
  if (tid < 32u) {
    double rope_pos = static_cast<double>(p0) + static_cast<double>(t);
    if (mrope) {
      // Interleaved mrope (mrope_section [11, 11, 10]): H on i % 3 == 1, W on i % 3 == 2, T otherwise.
      const float* trip = pos + 2u + 3u * t;
      rope_pos = static_cast<double>(trip[tid % 3u == 1u ? 1u : (tid % 3u == 2u ? 2u : 0u)]);
    }
    const double freq = rope_pos / pow(1.0e7, static_cast<double>(2 * tid) / 64.0);
    const float c = static_cast<float>(cos(freq)), sn = static_cast<float>(sin(freq));
    const float a = row[tid], b = row[tid + 32u];
    row[tid] = a * c - b * sn;
    row[tid + 32u] = b * c + a * sn;
  }
  __syncthreads();
  if (!is_q) {
    const uint32_t kh = r - heads;
    const int64_t pos = static_cast<int64_t>(p0) + static_cast<int64_t>(t);
    float* dst = static_cast<float*>(kcache) + (static_cast<uint64_t>(pos) * kv + kh) * dim;
    dst[tid] = row[tid];
    const float* vrow = static_cast<const float*>(v) + (static_cast<uint64_t>(t) * kv + kh) * dim;
    static_cast<float*>(vcache)[(static_cast<uint64_t>(pos) * kv + kh) * dim + tid] = vrow[tid];
  }
  (void)capacity;
}

// QWEN_ATTN_CORE: one block per (position, query head): causal scores against the arena rows through
// the head's own position, softmax, the value mix, and the sigmoid gate from the head's second half.
// thread 0 forms the (short) score vector serially against L2-hot arena rows; every thread then owns
// one output dimension of the value mix, so the only block-wide traffic is reading the shared scores.
ZETHUS_KERNEL void zethus_qwen_attn_core_f32(const void* qg, const void* kcache, const void* vcache, void* attn,
                                             const float* pos, uint32_t t_rows, uint32_t heads, uint32_t dim) {
  __shared__ float s_q[256], s_score[2048], scratch[8];
  const int32_t p0 = static_cast<int32_t>(floorf(pos[0]));  // ABI 1.27: the position buffer
  const uint32_t kv = heads / 4u;
  const uint32_t unit = blockIdx.x;
  const uint32_t t = unit / heads, h = unit % heads;
  if (t >= t_rows) return;
  const uint32_t tid = threadIdx.x;                 // dim == 256 == blockDim
  const uint32_t kh = h / 4u;
  const float* qg_t = static_cast<const float*>(qg) + (static_cast<uint64_t>(t) * heads + h) * dim * 2u;
  s_q[tid] = qg_t[tid];
  __syncthreads();
  const int32_t last = p0 + static_cast<int32_t>(t);
  const float scale = rsqrtf(static_cast<float>(dim));
  // scores: one row per arena step, a block-wide dot exactly as PREP's reductions run them
  for (int32_t tp = 0; tp <= last; ++tp) {
    const float* kt = static_cast<const float*>(kcache) + (static_cast<uint64_t>(tp) * kv + kh) * dim;
    float d = qwen_block_sum(s_q[tid] * kt[tid], scratch, 256);
    __syncthreads();
    if (tid == 0) s_score[tp] = d * scale;
    __syncthreads();
  }
  float mx = s_score[0];
  for (int32_t tp = 1; tp <= last; ++tp) mx = fmaxf(mx, s_score[tp]);
  float denom = 0.0f, acc = 0.0f;
  for (int32_t tp = 0; tp <= last; ++tp) denom += expf(s_score[tp] - mx);  // uniform across the block
  for (int32_t tp = 0; tp <= last; ++tp) {
    const float* vt = static_cast<const float*>(vcache) + (static_cast<uint64_t>(tp) * kv + kh) * dim;
    acc += expf(s_score[tp] - mx) * vt[tid];
  }
  const float gate = qg_t[dim + tid];
  static_cast<float*>(attn)[(static_cast<uint64_t>(t) * heads + h) * dim + tid] =
      (acc / denom) * (1.0f / (1.0f + expf(-gate)));  // plain sigmoid: the engine gates with sigmoid_f, not silu
}

// ABI 1.17 / Z-278: DEQUANT_W4 entry points (float32 scales, result F32 or BF16)
#define ZETHUS_DEQUANT_W4(A, an)                                                                                    \
  ZETHUS_KERNEL void zethus_dequant_w4_##an##_f32(const void* q4, const void* scales, void* out,                    \
                                                 uint32_t rows, uint32_t cols, uint32_t group_size) {              \
    dequant_w4<A>(q4, scales, out, rows, cols, group_size);                                                        \
  }

ZETHUS_DEQUANT_W4(F32, f32)
ZETHUS_DEQUANT_W4(BF16, bf16)

// O5 / Z-820: EXPORT_U8_RGB entry points (float32 / bf16 -> packed uint8 RGB with atomic non-finite count)
#define ZETHUS_EXPORT_U8_RGB(A, an)                                                                                 \
  ZETHUS_KERNEL void zethus_export_u8_rgb_##an(const void* in, void* out, unsigned long long* non_finite_count,      \
                                              uint32_t count) {                                                     \
    export_u8_rgb<A>(in, out, non_finite_count, count);                                                             \
  }

ZETHUS_EXPORT_U8_RGB(F32, f32)
ZETHUS_EXPORT_U8_RGB(BF16, bf16)

// ABI 1.18: DEQUANT_NVFP4. The codes and the block scales are bytes, the tensor scale is a float, the result is F32 or BF16.
#define ZETHUS_DEQUANT_NVFP4(A, an)                                                                                        \
  ZETHUS_KERNEL void zethus_dequant_nvfp4_##an##_f32(const void* packed, const void* scales, void* out, uint32_t rows,     \
                                                     uint32_t cols, float tensor_scale) {                                  \
    dequant_nvfp4<A>(packed, scales, out, rows, cols, tensor_scale);                                                       \
  }

ZETHUS_DEQUANT_NVFP4(F32, f32)
ZETHUS_DEQUANT_NVFP4(BF16, bf16)

// ABI 1.20: DEQUANT_W4A8. The indices, the group scales and the codebook are bytes and floats, the result is int8: no activation type in the name.
ZETHUS_KERNEL void zethus_dequant_w4a8(const void* packed, const void* scales, const void* codebook, void* out, uint32_t rows, uint32_t cols) {
  dequant_w4a8(packed, scales, codebook, out, rows, cols);
}

// ABI 1.9: DEQUANT_ACC (float32 scales, the result F32 or BF16).
#define ZETHUS_DEQUANT_ACC(A, an)                                                                                          \
  ZETHUS_KERNEL void zethus_dequant_acc_##an##_f32(const void* acc, const void* row_scale, const void* col_scale, void* out, \
                                                   uint32_t rows, uint32_t cols) {                                          \
    dequant_acc<A>(acc, row_scale, col_scale, out, rows, cols);                                                              \
  }

ZETHUS_DEQUANT_ACC(F32, f32)
ZETHUS_DEQUANT_ACC(BF16, bf16)

// ABI 1.12: SWIGLU_ACC (float32 scales, the result F32 or BF16). A thread takes four columns when the tensors allow it, so the host launches
// ceil(rows * cols / 4 / 256) blocks (one thread a column when they do not: the grid-stride loop covers it either way).
#define ZETHUS_SWIGLU_ACC(A, an)                                                                                                 \
  ZETHUS_KERNEL void zethus_swiglu_acc_##an##_f32(const void* gate_acc, const void* value_acc, const void* row_scale,             \
                                                  const void* gate_scale, const void* value_scale, void* out, uint32_t rows,     \
                                                  uint32_t cols) {                                                               \
    swiglu_acc<A>(gate_acc, value_acc, row_scale, gate_scale, value_scale, out, rows, cols);                                      \
  }

ZETHUS_SWIGLU_ACC(F32, f32)
ZETHUS_SWIGLU_ACC(BF16, bf16)

// ABI 1.13: VSA_SELECT (float32 scores, int32 tables), one block a (head, video query tile) row: the host launches heads * video blocks (the grid-stride loop
// covers the rest when there are more rows than the cap). The LDS is the row's keys (4 KB) and one byte a tile for the chosen ones (1 KB).
ZETHUS_KERNEL void zethus_vsa_select_f32(const void* scores, const void* regions, void* index, uint32_t heads, uint32_t tiles, uint32_t prefix) {
  __shared__ float keys[kSelectMaxTiles];
  __shared__ uint8_t chosen[kSelectMaxTiles];
  vsa_select(scores, regions, index, heads, tiles, prefix, keys, chosen);
}

// ABI 1.14: CONVERT_ROWS. Named for the type of the source and the type of the result (neither is an activation next to a vector); the factor and
// shift are float32 and read only when the AFFINE flag is set. A thread takes four columns when the tensors allow it, so the host launches
// ceil(rows * cols / 4 / 256) blocks (the grid-stride loop covers the rest either way).
#define ZETHUS_CONVERT_ROWS(S, sn, D, dn)                                                                                              \
  ZETHUS_KERNEL void zethus_convert_rows_##sn##_to_##dn(const void* src, void* dst, const void* factor, const void* shift,            \
                                                        uint32_t rows, uint32_t cols, uint32_t flags) {                               \
    convert_rows<S, D>(src, dst, factor, shift, rows, cols, flags);                                                                  \
  }

ZETHUS_CONVERT_ROWS(F32, f32, F32, f32)
ZETHUS_CONVERT_ROWS(F32, f32, BF16, bf16)
ZETHUS_CONVERT_ROWS(BF16, bf16, F32, f32)
ZETHUS_CONVERT_ROWS(BF16, bf16, BF16, bf16)

// ABI 1.9: ROTATE_QUANT_INT8 (bf16 activations, float32 scales). One entry point per LDS size (the row of rotated values lives in LDS: a
// row of at most 8192 columns takes 16 KB, one of at most 16384 takes 32 KB).
#define ZETHUS_ROTATE_QUANT_INT8(name, max_cols)                                                              \
  ZETHUS_KERNEL void name(const void* x, void* q, void* scale, uint32_t rows, uint32_t cols) {                \
    __shared__ uint16_t row_lds[max_cols];                                                                    \
    __shared__ float exchange[16 * kExchangeGroup];                                                           \
    __shared__ float lds[kThreads];                                                                           \
    rotate_quant_int8(x, q, scale, rows, cols, row_lds, exchange, lds);                                       \
  }

ZETHUS_ROTATE_QUANT_INT8(zethus_rotate_quant_int8_bf16_f32, 8192)
ZETHUS_ROTATE_QUANT_INT8(zethus_rotate_quant_int8_bf16_f32_wide, 16384)

// ABI 1.28: scalar 0, identity quantization. No ConvRot scratch is needed; the same scale and rounding applies.
ZETHUS_KERNEL void zethus_quant_int8_bf16_f32(const void* x, void* q, void* scale_out, uint32_t rows, uint32_t cols) {
  const uint16_t* source = static_cast<const uint16_t*>(x);
  int8_t* target = static_cast<int8_t*>(q);
  float* scales = static_cast<float*>(scale_out);
  __shared__ float lds[kThreads];
  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const uint16_t* in = source + static_cast<uint64_t>(row) * cols;
    float peak = 0.0f;
    uint32_t non_finite = 0u;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const uint16_t bits = in[c];
      if ((bits & 0x7f80u) == 0x7f80u) {
        non_finite = 1u;
      } else {
        peak = fmaxf(peak, fabsf(__uint_as_float(static_cast<uint32_t>(bits) << 16)));
      }
    }
    int8_t* out = target + static_cast<uint64_t>(row) * cols;
    if (block_any(non_finite != 0u, lds)) {
      if (threadIdx.x == 0) scales[row] = __uint_as_float(0x7fc00000u);
      for (uint32_t c = threadIdx.x; c < cols; c += kThreads) out[c] = 0;
    } else {
      const float amax = fmaxf(block_max(peak, lds), 1e-10f);
      if (threadIdx.x == 0) scales[row] = amax * (1.0f / 127.0f);
      const float inverse = 127.0f * (1.0f / amax);
      for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        const float value = __uint_as_float(static_cast<uint32_t>(in[c]) << 16);
        out[c] = static_cast<int8_t>(quantize_value(value, inverse));
      }
    }
    __syncthreads();
  }
}

// ABI 1.2: ADD, DEPTH_TO_SPACE and CONV. ABI 1.3: CONV_TRANSPOSE.
#include "zethus_conv_kernels.hpp"
