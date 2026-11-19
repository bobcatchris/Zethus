// The operations of backend ABI 1.1 to 1.15 as NVIDIA GPU kernels. The 1.2 operations ADD, DEPTH_TO_SPACE and CONV are in
// zethus_conv_kernels.cuh, which is included at the end of this file; ROW_NORM's SILU flag (also 1.2) is handled here.
//
// PROVENANCE. This file is the CUDA port of zethus_ops_kernels.hip (the HIP plugin's operation kernels, as of commit 88316a44),
// written as separate code on purpose (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md: HIP and CUDA are two code bases with no
// portability macro layer between them). It keeps the HIP file's entry-point names, argument lists and arithmetic contract, so
// zethus_ops_cuda.cpp, the runner, maps an operation request on to it the way zethus_ops_hip.cpp does, and the shared conformance
// suites (native/tests/backends/ops_conformance.hpp) hold both to the same ABI. What changed in the port is only what NVIDIA's
// toolchain needs: the warp shuffles take their _sync forms, and the infinity is spelled with __int_as_float. The row reductions
// keep the HIP file's fixed 256-thread tree, which does not depend on the warp width, so a run is repeatable.
//
// The CUDA plugin's CMake compiles this file with nvcc into one cubin per architecture in ZETHUS_CUDA_OFFLOAD_ARCH
// (nvcc -cubin -arch=sm_120: native code for exactly that architecture, no PTX to JIT behind the caller's back), embeds the bytes
// in the plugin and loads them with the driver API's cuModuleLoadData. Nothing here is linked into a host program and nothing here
// runs unless a context asks for an operation.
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
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kLanes = 32;                       // the lanes that hold one row in the wave-a-row norm (row_norm_wave): one warp
constexpr unsigned kFullWarp = 0xffffffffu;            // every lane of the warp takes part in a shuffle (a warp is all-in or all-out of a row)
constexpr uint32_t kRowsPerBlock = kThreads / kLanes;  // and the rows a block of it covers

// Flag bits: the values of ZETHUS_ROWNORM_* in zethus/abi/backend.h.
constexpr uint32_t kRms = 1u << 0;
constexpr uint32_t kWeight = 1u << 1;
constexpr uint32_t kScale = 1u << 2;
constexpr uint32_t kShift = 1u << 3;
constexpr uint32_t kScalePlusOne = 1u << 4;
constexpr uint32_t kSilu = 1u << 5;  // ABI 1.2: after the shift, v = v * sigmoid(v)
constexpr uint32_t kHeadRopeNorm = 1u << 0;  // ABI 1.11: HEAD_ROPE's flag, the head's RMS norm with a weight before the rotation
constexpr uint32_t kConvertAffine = 1u << 0;  // ABI 1.14: CONVERT_ROWS' flag, x * factor[c] + shift[c] before the rounding to the result's type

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

// -------------------------------------------------------------------------------------------------- operations

// y = ((rms ? x / sqrt(mean(x^2) + eps) : x) * weight) * (scale or 1 + scale) + shift, per row of `cols`.
//
// The arithmetic contract (what tests/backends/cuda_row_norm_test.cpp holds this kernel to, bit for bit, and what the HIP build of this kernel
// does): the sum of squares is one fused multiply-add a step, `partial = fma(v, v, partial)` (a thread's first square is the product rounded
// once, fma(v, v, 0)); the epilogue is separate operations, each rounded to float32: a product never fuses into the shift that follows it
// (v * scale + shift is two roundings). The HIP file leaves both to its compiler; nvcc's default contraction would fuse the epilogue (one
// rounding less, measured on the 5070 Ti: 1 ulp in a third of the words with WEIGHT and SHIFT), so the epilogue is written __fmul_rn /
// __fadd_rn, which nvcc never fuses, and the sum is written fmaf, so neither depends on a compiler's choice.
template <class A, class X>
__device__ __forceinline__ void row_norm(const void* x, void* y, const void* weight, const void* scale, const void* shift, uint32_t cols,
                                         float eps, uint32_t flags, float* lds) {
  const uint32_t base = blockIdx.x * cols;
  float inverse = 1.0f;
  if ((flags & kRms) != 0u) {
    float partial = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
      const float v = A::load(x, base + c);
      partial = fmaf(v, v, partial);
    }
    const float total = block_sum(partial, lds);
    inverse = 1.0f / sqrtf(__fadd_rn(total / static_cast<float>(cols), eps));
  }
  for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
    float v = A::load(x, base + c);
    if ((flags & kRms) != 0u) v = __fmul_rn(v, inverse);
    if ((flags & kWeight) != 0u) v = __fmul_rn(v, X::load(weight, c));
    if ((flags & kScale) != 0u) {
      const float s = X::load(scale, c);
      v = __fmul_rn(v, (flags & kScalePlusOne) != 0u ? __fadd_rn(1.0f, s) : s);
    }
    if ((flags & kShift) != 0u) v = __fadd_rn(v, X::load(shift, c));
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
// carry a width of 32: a warp is one row.
// CUDA: nvcc has no per-function switch for contraction (the HIP file's `#pragma clang fp contract(off)`), and the file as a whole keeps the
// default contraction for the convolution; the products and sums that must stay two roundings are written __fmul_rn and __fadd_rn, which the
// compiler never fuses.
template <class A, class X, uint32_t kSlots>
__device__ __forceinline__ void row_norm_wave(const void* x, void* y, const void* weight, const void* scale, const void* shift, uint32_t cols,
                                              uint32_t rows, float eps, uint32_t flags) {
  const uint32_t row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanes;
  if (row >= rows) return;  // the whole warp: a row is a warp, so the shuffles below see all 32 lanes or none
  const uint32_t lane = threadIdx.x % kLanes;
  const uint32_t base = row * cols;
  float v[kSlots];
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    v[j] = c < cols ? A::load(x, base + c) : 0.0f;
  }
  float inverse = 1.0f;
  if ((flags & kRms) != 0u) {
    float p[kSlots];
#pragma unroll
    for (uint32_t j = 0; j < kSlots; ++j) p[j] = __fmul_rn(v[j], v[j]);
#pragma unroll
    for (uint32_t distance = kSlots / 2u; distance > 0u; distance >>= 1) {
#pragma unroll
      for (uint32_t j = 0; j < distance; ++j) p[j] = __fadd_rn(p[j], p[j + distance]);
    }
    float total = p[0];
#pragma unroll
    for (uint32_t half = kLanes / 2u; half > 0u; half >>= 1) total = __fadd_rn(total, __shfl_down_sync(kFullWarp, total, half, static_cast<int>(kLanes)));
    total = __shfl_sync(kFullWarp, total, 0, static_cast<int>(kLanes));
    inverse = 1.0f / sqrtf(__fadd_rn(total / static_cast<float>(cols), eps));
  }
#pragma unroll
  for (uint32_t j = 0; j < kSlots; ++j) {
    const uint32_t c = lane + kLanes * j;
    if (c >= cols) continue;
    float t = v[j];
    if ((flags & kRms) != 0u) t = __fmul_rn(t, inverse);
    if ((flags & kWeight) != 0u) t = __fmul_rn(t, X::load(weight, c));
    if ((flags & kScale) != 0u) {
      const float s = X::load(scale, c);
      t = __fmul_rn(t, (flags & kScalePlusOne) != 0u ? __fadd_rn(1.0f, s) : s);
    }
    if ((flags & kShift) != 0u) t = __fadd_rn(t, X::load(shift, c));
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
// for F32): every product and sum is __fmul_rn / __fadd_rn, which nvcc never fuses. The exchange product is an exact (+0) zero on the channels
// it does not fill and the multiplications by 1 and by 0 are exact, so a channel that is not rotated is the normalised value plus +0, and the
// exchange product of a zero is a positive zero: `+ 0.0f` is how that comes out here, which is what turns a negative zero into a positive one, as
// it does in the chain (__fadd_rn so that no optimiser folds the addition of a zero away).
template <class A, class X, uint32_t kSlots>
__device__ __forceinline__ void head_rope(const void* x, void* y, const void* weight, const void* cos_table, const void* sin_table, uint32_t head_dim,
                                          uint32_t pairs, uint32_t heads, uint32_t head_rows, float eps, uint32_t flags, float* staged) {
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
    for (uint32_t j = 0; j < kSlots; ++j) p[j] = __fmul_rn(n[j], n[j]);
#pragma unroll
    for (uint32_t distance = kSlots / 2u; distance > 0u; distance >>= 1) {
#pragma unroll
      for (uint32_t j = 0; j < distance; ++j) p[j] = __fadd_rn(p[j], p[j + distance]);
    }
    float total = p[0];
#pragma unroll
    for (uint32_t half = kLanes / 2u; half > 0u; half >>= 1) total = __fadd_rn(total, __shfl_down_sync(kFullWarp, total, half, static_cast<int>(kLanes)));
    total = __shfl_sync(kFullWarp, total, 0, static_cast<int>(kLanes));
    const float inverse = 1.0f / sqrtf(__fadd_rn(total / static_cast<float>(head_dim), eps));
#pragma unroll
    for (uint32_t j = 0; j < kSlots; ++j) {
      const uint32_t c = lane + kLanes * j;
      if (c >= head_dim) continue;
      const float scaled = __fmul_rn(n[j], inverse);
      n[j] = A::round(__fmul_rn(scaled, w[j]));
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
    float result = __fadd_rn(n[j], 0.0f);
    if (c < 2u * pairs) {
      const bool low = c < pairs;
      const float partner = mine[low ? c + pairs : c - pairs];
      // low: a = n[c], b = partner: rnd(rnd(a * cos) + rnd(-b * sin)); high: b = n[c], a = partner: rnd(rnd(b * cos) + rnd(a * sin))
      const float exchanged = low ? __fadd_rn(-partner, 0.0f) : __fadd_rn(partner, 0.0f);
      result = A::round(__fadd_rn(A::round(__fmul_rn(n[j], cosine[j])), A::round(__fmul_rn(exchanged, sine[j]))));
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
      const float g = X::load(gate, t * heads + h);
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

// ABI 1.19, QUANT_NVFP4: an activation rounded to NVFP4 the way ComfyUI's quantize_nvfp4 does it, and the way formats/nvfp4's quantize_rows does on the host
// (the definition is in the header; the bytes are the host's). Four launches on the stream, in order:
//   begin   alpha[0] = 0 (the scratch the largest magnitude is gathered in)
//   amax    the largest |x| of the tensor: a thread's own maximum, a warp's by shuffles, one atomicMax of the bits per warp (a magnitude is not negative,
//           so the order of its bits is the order of the floats; the grid is capped so that the atomics are few)
//   quant   one thread per byte of the swizzled scale storage (so the scale stores are one run of bytes, and the padding of a tile is written 0): the
//           thread of a real (row, group) reads its 16 values, forms b = their largest magnitude, v = (b / 6) / t clamped to 448, the E4M3 byte nearest to
//           v (ties to the even code; formed from the bits, so nothing depends on a conversion instruction), u = t * s, and the E2M1 codes of x / u
//   finish  alpha[0] = t * tensor_scale
// Every division and product is one rounded float32 operation (__fdiv_rn, __fmul_rn), nothing is fused, and t is amax / 2688 (1 when amax is 0).
__device__ __forceinline__ float nvfp4_tensor_scale(uint32_t amax_bits) {
  const float amax = __uint_as_float(amax_bits);
  return amax == 0.0f ? 1.0f : __fdiv_rn(amax, 2688.0f);
}

// The E4M3 byte nearest to v in [0, 448], a tie to the even code. Below 2^-6 the values are m * 2^-9 and the nearest m is a round to nearest even of
// v * 512 (exact: a power of two); from 2^-6 up the byte is the float's exponent and its top three mantissa bits, rounded to nearest even by the
// usual addition (a carry out of the mantissa is the next exponent, which is the next code), and the largest finite value, 448, is code 126.
__device__ __forceinline__ uint32_t nvfp4_encode_e4m3(float v) {
  if (!(v > 0.0f)) return 0u;
  if (v < 0.015625f) return static_cast<uint32_t>(__float2int_rn(v * 512.0f));
  const uint32_t bits = __float_as_uint(v);
  const uint32_t rounded = bits + 0x7ffffu + ((bits >> 20) & 1u);
  const uint32_t code = (rounded >> 20) - (120u << 3);
  return code > 126u ? 126u : code;
}

// The E2M1 code of x in [-6, 6]: the number of thresholds the magnitude passes (ties to the even code: 0.25, 1.25, 2.5 and 5 are not passed by a tie,
// 0.75, 1.75 and 3.5 are), the sign in bit 3.
__device__ __forceinline__ uint32_t nvfp4_encode_e2m1(float x) {
  const float m = fabsf(x);
  uint32_t index = 0u;
  index += m > 0.25f ? 1u : 0u;
  index += m >= 0.75f ? 1u : 0u;
  index += m > 1.25f ? 1u : 0u;
  index += m >= 1.75f ? 1u : 0u;
  index += m > 2.5f ? 1u : 0u;
  index += m >= 3.5f ? 1u : 0u;
  index += m > 5.0f ? 1u : 0u;
  return index | ((__float_as_uint(x) >> 28) & 8u);
}

template <class A>
__device__ __forceinline__ void quant_nvfp4_amax(const void* in, void* alpha, uint32_t count) {
  float peak = 0.0f;
  const uint32_t stride = gridDim.x * kThreads;
  if ((reinterpret_cast<uintptr_t>(in) & 15u) == 0u) {
    for (uint32_t quad = blockIdx.x * kThreads + threadIdx.x; quad < count / 4u; quad += stride) {
      const float4 v = A::load_quad(in, quad * 4u);
      peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < count; i += stride) peak = fmaxf(peak, fabsf(A::load(in, i)));
  }
  for (uint32_t offset = kLanes / 2; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(kFullWarp, peak, offset));
  if ((threadIdx.x & (kLanes - 1u)) == 0u) atomicMax(static_cast<uint32_t*>(alpha), __float_as_uint(peak));
}

template <class A>
__device__ __forceinline__ void quant_nvfp4(const void* in, void* packed, void* scales, const void* alpha, uint32_t rows, uint32_t cols) {
  const float t = nvfp4_tensor_scale(*static_cast<const uint32_t*>(alpha));
  const uint32_t groups = cols / 16u;
  const uint32_t k_tiles = (cols + 63u) / 64u;
  const uint32_t scale_bytes = ((rows + 127u) / 128u) * k_tiles * 512u;
  uint8_t* scale_out = static_cast<uint8_t*>(scales);
  const bool vector_loads = (reinterpret_cast<uintptr_t>(in) & 15u) == 0u;
  const bool vector_stores = (reinterpret_cast<uintptr_t>(packed) & 7u) == 0u;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < scale_bytes; i += gridDim.x * kThreads) {
    // the inverse of the swizzle: i = ((tile * 32 + row % 32) * 16) + (row / 32 % 4) * 4 + group % 4, tile = tile_row * k_tiles + k_tile
    const uint32_t tile = i >> 9;
    const uint32_t within = i & 511u;
    const uint32_t row = (tile / k_tiles) * 128u + ((within >> 2) & 3u) * 32u + (within >> 4);
    const uint32_t group = (tile % k_tiles) * 4u + (within & 3u);
    if (row >= rows || group >= groups) {
      scale_out[i] = 0u;
      continue;
    }
    const uint32_t first = row * cols + group * 16u;
    float v[16];
    if (vector_loads) {
#pragma unroll
      for (uint32_t q = 0; q < 4u; ++q) {
        const float4 w = A::load_quad(in, first + q * 4u);
        v[q * 4u + 0u] = w.x;
        v[q * 4u + 1u] = w.y;
        v[q * 4u + 2u] = w.z;
        v[q * 4u + 3u] = w.w;
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 16u; ++j) v[j] = A::load(in, first + j);
    }
    float b = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) b = fmaxf(b, fabsf(v[j]));
    float scaled = __fdiv_rn(__fdiv_rn(b, 6.0f), t);
    scaled = fminf(scaled, 448.0f);
    const uint32_t byte = nvfp4_encode_e4m3(scaled);
    scale_out[i] = static_cast<uint8_t>(byte);
    const float u = __fmul_rn(t, nvfp4_e4m3(byte));
    uint32_t codes[16];
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
      codes[j] = u != 0.0f ? nvfp4_encode_e2m1(fminf(fmaxf(__fdiv_rn(v[j], u), -6.0f), 6.0f)) : 0u;
    }
    uint32_t words[2];
#pragma unroll
    for (uint32_t w = 0; w < 2u; ++w) {
      uint32_t word = 0u;
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) word |= ((codes[w * 8u + j * 2u] << 4) | codes[w * 8u + j * 2u + 1u]) << (8u * j);
      words[w] = word;
    }
    uint8_t* destination = static_cast<uint8_t*>(packed) + (first >> 1);
    if (vector_stores) {
      *reinterpret_cast<uint2*>(destination) = make_uint2(words[0], words[1]);
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) destination[j] = static_cast<uint8_t>(words[j >> 2] >> (8u * (j & 3u)));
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
// into one fused multiply-add, whose result differs from the host's two operations in the last bit). CUDA's __fmul_rn and __fadd_rn are the
// operations nvcc never fuses (on HIP they are plain operators that clang fuses as well, which is why the HIP file uses a pragma); the rounding
// to the result's type is `D::round`, once. Where the tensors allow it a thread takes four columns (a 16-byte load of float32 or an 8-byte one of
// bf16, one 16- or 8-byte store); otherwise one column.
template <class S, class D>
__device__ __forceinline__ void convert_rows(const void* src, void* dst, const void* factor, const void* shift, uint32_t rows, uint32_t cols,
                                             uint32_t flags) {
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
        const float4 scaled = make_float4(__fmul_rn(v.x, f.x), __fmul_rn(v.y, f.y), __fmul_rn(v.z, f.z), __fmul_rn(v.w, f.w));  // each product rounded to float32 before the sum
        v.x = __fadd_rn(scaled.x, s.x);
        v.y = __fadd_rn(scaled.y, s.y);
        v.z = __fadd_rn(scaled.z, s.z);
        v.w = __fadd_rn(scaled.w, s.w);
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
      const float scaled = __fmul_rn(v, factors[c]);  // rounded to float32 before the sum
      v = __fadd_rn(scaled, shifts[c]);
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
          peak = fmaxf(peak, fabsf(__uint_as_float(static_cast<uint32_t>(bits) << 16)));
        }
      }
      __syncthreads();  // the exchange is written again by the next sixteen groups
    }
    const float amax = fmaxf(block_max(peak, lds), 1e-10f);  // the barrier inside makes every rotated value visible
    if (threadIdx.x == 0) scales[row] = amax * (1.0f / 127.0f);
    // 127 * (1 / amax), the correctly rounded division the host reference uses (zethus/abi/backend.h): the device multiplies by this, it does
    // not divide each value.
    const float inverse = 127.0f * (1.0f / amax);
    int8_t* out = target + static_cast<uint64_t>(row) * cols;
    const bool word_stores = (reinterpret_cast<uintptr_t>(out) & 3u) == 0u;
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
  const float lowest = __int_as_float(0xff800000);  // -infinity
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

// ABI 1.19: QUANT_NVFP4, its four launches (the first, the third's inputs and the last do not depend on the activation's type; the second and the third do).
extern "C" __global__ __launch_bounds__(1) void zethus_quant_nvfp4_begin(void* alpha) { *static_cast<uint32_t*>(alpha) = 0u; }
extern "C" __global__ __launch_bounds__(1) void zethus_quant_nvfp4_finish(void* alpha, float tensor_scale) {
  *static_cast<float*>(alpha) = __fmul_rn(nvfp4_tensor_scale(*static_cast<const uint32_t*>(alpha)), tensor_scale);
}
#define ZETHUS_QUANT_NVFP4(A, an)                                                                                          \
  ZETHUS_KERNEL void zethus_quant_nvfp4_amax_##an(const void* in, void* alpha, uint32_t count) {                           \
    quant_nvfp4_amax<A>(in, alpha, count);                                                                                 \
  }                                                                                                                        \
  ZETHUS_KERNEL void zethus_quant_nvfp4_##an##_f32(const void* in, void* packed, void* scales, const void* alpha,          \
                                                   uint32_t rows, uint32_t cols) {                                         \
    quant_nvfp4<A>(in, packed, scales, alpha, rows, cols);                                                                 \
  }

ZETHUS_QUANT_NVFP4(F32, f32)
ZETHUS_QUANT_NVFP4(BF16, bf16)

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

// ABI 1.9: ROTATE_QUANT_INT8 (bf16 activations, float32 scales). One entry point per shared-memory size (the row of rotated values lives in shared
// memory: a row of at most 8192 columns takes 16 KB, one of at most 16384 takes 32 KB, and the exchange and the reduction scratch take 17 KB and 1 KB
// more).
// The narrow entry point keeps its arrays static: 34,816 bytes, under the 48 KB (49,152 bytes) a static allocation may take on NVIDIA hardware.
#define ZETHUS_ROTATE_QUANT_INT8(name, max_cols)                                                              \
  ZETHUS_KERNEL void name(const void* x, void* q, void* scale, uint32_t rows, uint32_t cols) {                \
    __shared__ uint16_t row_lds[max_cols];                                                                    \
    __shared__ float exchange[16 * kExchangeGroup];                                                           \
    __shared__ float lds[kThreads];                                                                           \
    rotate_quant_int8(x, q, scale, rows, cols, row_lds, exchange, lds);                                       \
  }

ZETHUS_ROTATE_QUANT_INT8(zethus_rotate_quant_int8_bf16_f32, 8192)

// The wide one needs 16384 * 2 + 16 * kExchangeGroup * 4 + kThreads * 4 = 51,200 bytes, which is past that limit, so (CUDA only; HIP's LDS holds it
// static) it takes the same three arrays from dynamic shared memory, which the launch opts in to: the runner (zethus_ops_cuda.cpp,
// kRotateQuantWideSharedBytes, with a static_assert on this layout) passes 51,200 as the launch's dynamic bytes, and CudaContext::launch raises the
// function's CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES to it first. The device's own opt-in limit (99 KB on every consumer Blackwell part,
// cudaDevAttrMaxSharedMemoryPerBlockOptin) is read at run time, never assumed.
ZETHUS_KERNEL void zethus_rotate_quant_int8_bf16_f32_wide(const void* x, void* q, void* scale, uint32_t rows, uint32_t cols) {
  extern __shared__ __align__(16) unsigned char dynamic_shared[];
  uint16_t* const row_lds = reinterpret_cast<uint16_t*>(dynamic_shared);                              // 16384 columns of bf16 bits
  float* const exchange = reinterpret_cast<float*>(dynamic_shared + 16384u * sizeof(uint16_t));       // 16 groups of kExchangeGroup floats
  float* const lds = exchange + 16u * kExchangeGroup;                                                // kThreads floats
  rotate_quant_int8(x, q, scale, rows, cols, row_lds, exchange, lds);
}

// ABI 1.2: ADD, DEPTH_TO_SPACE and CONV. ABI 1.3: CONV_TRANSPOSE.
#include "zethus_conv_kernels.cuh"
