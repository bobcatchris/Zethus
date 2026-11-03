// The attention kernels of the CUDA plugin: FLASH_ATTN of ABI 1.4 (dense softmax attention, bf16, heads of 128) on the matrix cores.
//
// PROVENANCE. The HIP plugin carries its own flash forward (flash_rdna3.hip, written for RDNA3's WMMA); this file is written from the
// ABI's definition for NVIDIA's mma.sync, as separate code on purpose (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md: HIP and CUDA are two
// code bases with no portability macro layer between them). It shares its entry-point name and argument meaning with the HIP kernel so
// that zethus_attn_cuda.cpp maps an operation request on to it the way zethus_attn_hip.cpp does, and the same host reference
// (native/backends/common/src/host_attn.cpp) judges both. Nothing is derived from another project's attention kernels.
//
// THE KERNEL. One block is 8 warps and works on 128 query rows of one (sequence, head); a warp owns 16 of them. The block walks the
// keys 64 at a time:
//
//   S = Q K^T     mma.sync.m16n8k16 (bf16 products, float32 accumulation). Q is read once into registers as A fragments (8 of 4 registers:
//                 128 channels in steps of 16); K tiles are the B operand, read from shared memory with ldmatrix as stored (a key row is
//                 the "column-major" B the instruction wants).
//   softmax       online, in the base-2 domain the ABI quotes. The maximum is tracked on the raw dot product (the scale is positive, so
//                 the order is the same) and the exponent of an element is  scale * s - scale * m  as one fused multiply-add; the
//                 running sum and the output accumulator are rescaled when the maximum grows. exp2 is the hardware's ex2.approx.
//   O += P V      P is rounded to bf16 (round to nearest even), and because the accumulator layout of two adjacent 8-key tiles IS the
//                 A-fragment layout of a 16-key step, it feeds the second product without touching shared memory. V is the B operand,
//                 read with ldmatrix.trans (a V tile is stored [key][channel], and the instruction wants pairs of consecutive keys per
//                 register), so there is no transposed copy of V: the vt_scratch buffer the ABI hands every backend is not used.
//   epilogue      out = O / l, one rounding to bf16 (round to nearest even).
//
// The K and V tiles of the next 64 keys are fetched with cp.async into the other half of a double buffer while the current ones are
// consumed; one barrier an iteration orders the copy against the reads. Shared tiles are 64 rows of 256 bytes, stored with an XOR swizzle on
// the 16-byte piece (piece ^ (row & 7)) so that ldmatrix reads eight rows without a bank conflict. Rows past the end of the keys, and
// query rows past the end of the queries, are zero filled by the copy itself (cp.async with a zero source size), and the scores of keys
// past the end are -infinity, so a ragged tail is exact. Dynamic shared memory: 64 KiB.
//
// WHAT THE ABI LEAVES TO THE BACKEND, and what this kernel chose: the accumulation order (above), the rounding of the probabilities to bf16
// before the second product, and exp2's last bit. The result agrees with the exact one to bf16 resolution and is not bit-identical across
// backends, which is what the ABI says of FLASH_ATTN.
//
// Requirements the runner checks and the kernel assumes: q, k, v, out 16-byte aligned, the row stride a multiple of 8 elements (a 16-byte piece
// of a row is then whole and aligned), 32-bit row counts and strides.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kHeadDim = 128;
constexpr int kQueryTile = 128;       // query rows of one block
constexpr int kKeyBlock = 64;         // keys per iteration
constexpr int kThreads = 256;         // 8 warps of 16 query rows
constexpr int kRowBytes = kHeadDim * 2;                      // 256: one key or query row of one head
constexpr int kTileBytes = kKeyBlock * kRowBytes;            // 16 KiB: a K or a V tile
constexpr int kSharedBytes = 4 * kTileBytes;                 // K and V, double buffered: 64 KiB
static_assert(kSharedBytes == 65536, "zethus_attn_cuda.cpp launches the kernel with 64 KiB of dynamic shared memory");
static_assert(kQueryTile * kRowBytes <= kSharedBytes, "the query tile is staged in the K and V buffers");
static_assert(kThreads / 32 * 16 == kQueryTile, "a warp owns 16 query rows");
constexpr unsigned kFullWarp = 0xffffffffu;

// ------------------------------------------------------------------------------------------------------------------- PTX wrappers

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

// A 16-byte copy global -> shared that does not go through registers; `valid` false copies nothing and fills the 16 bytes with zeros.
__device__ __forceinline__ void copy_piece_async(uint32_t destination, const void* source, bool valid) {
  const uint32_t bytes = valid ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(destination), "l"(source), "r"(bytes) : "memory");
}

__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int kPending>
__device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Four 8x8 b16 matrices; the lane addresses the row (lane & 7) of matrix (lane >> 3).
__device__ __forceinline__ void load_matrices(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

// The same, each matrix transposed on the way into the registers.
__device__ __forceinline__ void load_matrices_transposed(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

// c += a * b: a 16x16 bf16 tile times a 16x8 one into a 16x8 float32 accumulator.
__device__ __forceinline__ void multiply_accumulate(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 2^x, the hardware approximation (flush-to-zero: exp2(-inf) is 0, and a result below 2^-126 is 0, which is what a probability that small is).
__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// Two float32 values rounded to bf16 (round to nearest even) and packed, `low` in the low half.
__device__ __forceinline__ uint32_t pack_bf16(float low, float high) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(packed) : "f"(high), "f"(low));
  return packed;
}

// float32 to bf16, round to nearest even, NaN payloads quieted (the operation file's rounding).
__device__ __forceinline__ uint32_t round_bf16(float value) {
  const uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x0040u;
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// The byte offset of 16-byte piece `piece` (0..15) of tile row `row`, swizzled.
__device__ __forceinline__ uint32_t tile_offset(uint32_t row, uint32_t piece) { return row * kRowBytes + ((piece ^ (row & 7u)) << 4); }

// Copies the 64 key rows starting at `first_key` of one head (k or v: rows `stride` elements apart) into a shared tile. A thread moves four
// 16-byte pieces; sixteen consecutive threads move one row, so the global reads are whole 256-byte segments.
__device__ __forceinline__ void load_key_tile(uint32_t tile, const uint16_t* base, int64_t stride, int first_key, int key_rows) {
  const int thread = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int id = thread + i * kThreads;
    const int row = id >> 4;
    const int piece = id & 15;
    const int key = first_key + row;
    const bool valid = key < key_rows;
    const uint16_t* source = base + (valid ? static_cast<int64_t>(key) * stride : 0) + piece * 8;
    copy_piece_async(tile + tile_offset(row, piece), source, valid);
  }
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------------------- the kernel

// Grid (ceil(query_rows / 128), heads, batch); 256 threads; kSharedBytes of dynamic shared memory.
//   q, out   sequence b starts at row b * query_rows (query_batch_stride = query_rows * row_stride elements)
//   k, v     sequence b starts at row b * key_rows (key_batch_stride = key_rows * row_stride elements)
//   element (row r, head h, channel d) of any of the four is at r * row_stride + h * 128 + d
//   scale    LOG2E / sqrt(128), float32: the factor a raw q.k product is multiplied by before the base-2 exponential
extern "C" __global__ __launch_bounds__(kThreads, 1) void zethus_flash_fwd_bf16(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, uint16_t* __restrict__ out, int query_rows,
    int key_rows, int64_t row_stride, int64_t query_batch_stride, int64_t key_batch_stride, float scale) {
  extern __shared__ __align__(128) unsigned char shared[];
  const uint32_t shared_base = shared_address(shared);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;  // the row this lane holds in an accumulator (and group + 8)
  const int quad = lane & 3;    // which pair of columns
  const int head = blockIdx.y;
  const int sequence = blockIdx.z;
  const int query_first = blockIdx.x * kQueryTile;

  const int64_t head_offset = static_cast<int64_t>(head) * kHeadDim;
  const uint16_t* q_base = q + sequence * query_batch_stride + head_offset;
  const uint16_t* k_base = k + sequence * key_batch_stride + head_offset;
  const uint16_t* v_base = v + sequence * key_batch_stride + head_offset;
  uint16_t* out_base = out + sequence * query_batch_stride + head_offset;

  // ---- Q: the block's 128 rows through shared memory into the A fragments of every warp (the K buffers are free until the first key block)
  {
    for (int i = 0; i < 8; ++i) {
      const int id = threadIdx.x + i * kThreads;
      const int row = id >> 4;
      const int piece = id & 15;
      const int query = query_first + row;
      const bool valid = query < query_rows;
      const uint16_t* source = q_base + (valid ? static_cast<int64_t>(query) * row_stride : 0) + piece * 8;
      copy_piece_async(shared_base + tile_offset(row, piece), source, valid);
    }
    copy_commit();
    copy_wait<0>();
    __syncthreads();
  }
  uint32_t q_fragment[8][4];
  {
    // A fragment of 16 rows x 16 channels: matrices (rows 0-7, first 8 channels), (rows 8-15, first 8), (rows 0-7, last 8), (rows 8-15, last 8)
    const int matrix = lane >> 3;
    const uint32_t row = static_cast<uint32_t>(warp * 16 + (lane & 7) + 8 * (matrix & 1));
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const uint32_t piece = static_cast<uint32_t>(2 * step + (matrix >> 1));
      load_matrices(q_fragment[step], shared_base + tile_offset(row, piece));
    }
  }
  __syncthreads();  // every warp has its Q: the buffers are free for K and V

  const int key_blocks = (key_rows + kKeyBlock - 1) / kKeyBlock;
  // Buffer b: K at b * 2 tiles, V one tile after.
  const auto k_tile = [&](int buffer) { return shared_base + static_cast<uint32_t>(buffer) * 2u * kTileBytes; };
  const auto v_tile = [&](int buffer) { return shared_base + static_cast<uint32_t>(buffer) * 2u * kTileBytes + kTileBytes; };

  load_key_tile(k_tile(0), k_base, row_stride, 0, key_rows);
  load_key_tile(v_tile(0), v_base, row_stride, 0, key_rows);
  copy_commit();

  float output[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    output[t][0] = output[t][1] = output[t][2] = output[t][3] = 0.0f;
  }
  float row_max[2] = {-INFINITY, -INFINITY};  // raw dot-product domain, rows `group` and `group + 8`
  float row_sum[2] = {0.0f, 0.0f};            // this lane's share of the row's sum (the four lanes of a quad are added at the end)

  // The lane's ldmatrix row addresses. K (not transposed): matrix m of an x4 is (keys +8 * (m >> 1), channel piece +(m & 1)). V (transposed):
  // matrix m is (keys +8 * (m & 1), channel piece +(m >> 1)).
  const int matrix = lane >> 3;
  const uint32_t k_row = static_cast<uint32_t>((lane & 7) + 8 * (matrix >> 1));
  const uint32_t k_piece = static_cast<uint32_t>(matrix & 1);
  const uint32_t v_row = static_cast<uint32_t>((lane & 7) + 8 * (matrix & 1));
  const uint32_t v_piece = static_cast<uint32_t>(matrix >> 1);

  for (int block = 0; block < key_blocks; ++block) {
    copy_wait<0>();    // this block's K and V have arrived (the only group in flight)
    __syncthreads();   // visible to every warp; and every warp is done with the buffer the next block is about to overwrite
    if (block + 1 < key_blocks) {
      load_key_tile(k_tile((block + 1) & 1), k_base, row_stride, (block + 1) * kKeyBlock, key_rows);
      load_key_tile(v_tile((block + 1) & 1), v_base, row_stride, (block + 1) * kKeyBlock, key_rows);
    }
    copy_commit();  // an empty group on the last block keeps copy_wait<0> uniform

    const uint32_t k_smem = k_tile(block & 1);
    const uint32_t v_smem = v_tile(block & 1);

    // ---- S = Q K^T: 8 tiles of 8 keys, 128 channels in 8 steps of 16
    float s[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        uint32_t b[4];
        load_matrices(b, k_smem + tile_offset(static_cast<uint32_t>(pair * 16) + k_row, static_cast<uint32_t>(2 * step) + k_piece));
        multiply_accumulate(s[2 * pair], q_fragment[step], b[0], b[1]);
        multiply_accumulate(s[2 * pair + 1], q_fragment[step], b[2], b[3]);
      }
    }

    // ---- the keys past the end of the sequence are -infinity (only the last block can have any)
    const int key_first = block * kKeyBlock;
    if (key_first + kKeyBlock > key_rows) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int key = key_first + t * 8 + 2 * quad;
        if (key >= key_rows) {
          s[t][0] = -INFINITY;
          s[t][2] = -INFINITY;
        }
        if (key + 1 >= key_rows) {
          s[t][1] = -INFINITY;
          s[t][3] = -INFINITY;
        }
      }
    }

    // ---- online softmax. Rows: 0 is `group` (s[t][0], s[t][1]), 1 is `group + 8` (s[t][2], s[t][3]).
    float block_max[2] = {s[0][0], s[0][2]};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      block_max[0] = fmaxf(block_max[0], fmaxf(s[t][0], s[t][1]));
      block_max[1] = fmaxf(block_max[1], fmaxf(s[t][2], s[t][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      block_max[r] = fmaxf(block_max[r], __shfl_xor_sync(kFullWarp, block_max[r], 1));
      block_max[r] = fmaxf(block_max[r], __shfl_xor_sync(kFullWarp, block_max[r], 2));
    }
    float alpha[2];
    float shift[2];  // scale * (the new maximum): subtracted from scale * s inside the fused multiply-add
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float new_max = fmaxf(row_max[r], block_max[r]);
      // A row whose keys so far are all masked has a maximum of -infinity; its factors are 1 and its probabilities 0, never NaN.
      const bool finite = new_max != -INFINITY;
      alpha[r] = finite ? exp2_approx(__fmul_rn(row_max[r] - new_max, scale)) : 1.0f;
      shift[r] = finite ? __fmul_rn(new_max, scale) : 0.0f;
      row_max[r] = new_max;
    }

    uint32_t p_fragment[4][4];  // the probabilities as the A fragments of the four 16-key steps of the second product
    float block_sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float p0 = exp2_approx(__fmaf_rn(s[t][0], scale, -shift[0]));
      const float p1 = exp2_approx(__fmaf_rn(s[t][1], scale, -shift[0]));
      const float p2 = exp2_approx(__fmaf_rn(s[t][2], scale, -shift[1]));
      const float p3 = exp2_approx(__fmaf_rn(s[t][3], scale, -shift[1]));
      block_sum[0] += p0 + p1;
      block_sum[1] += p2 + p3;
      // Two adjacent 8-key tiles are the A fragment of one 16-key step: registers (row, first 8 keys), (row + 8, first 8), (row, last 8), (row + 8, last 8).
      p_fragment[t >> 1][(t & 1) * 2 + 0] = pack_bf16(p0, p1);
      p_fragment[t >> 1][(t & 1) * 2 + 1] = pack_bf16(p2, p3);
    }
    row_sum[0] = __fmaf_rn(row_sum[0], alpha[0], block_sum[0]);
    row_sum[1] = __fmaf_rn(row_sum[1], alpha[1], block_sum[1]);
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      output[t][0] = __fmul_rn(output[t][0], alpha[0]);
      output[t][1] = __fmul_rn(output[t][1], alpha[0]);
      output[t][2] = __fmul_rn(output[t][2], alpha[1]);
      output[t][3] = __fmul_rn(output[t][3], alpha[1]);
    }

    // ---- O += P V: four steps of 16 keys; 16 tiles of 8 channels, two at a time
#pragma unroll
    for (int step = 0; step < 4; ++step) {
#pragma unroll
      for (int pair = 0; pair < 8; ++pair) {
        uint32_t b[4];
        load_matrices_transposed(b, v_smem + tile_offset(static_cast<uint32_t>(step * 16) + v_row, static_cast<uint32_t>(2 * pair) + v_piece));
        multiply_accumulate(output[2 * pair], p_fragment[step], b[0], b[1]);
        multiply_accumulate(output[2 * pair + 1], p_fragment[step], b[2], b[3]);
      }
    }
  }

  // ---- epilogue: the row sums of the four lanes of a quad are one row's; out = O / l, rounded once
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    row_sum[r] += __shfl_xor_sync(kFullWarp, row_sum[r], 1);
    row_sum[r] += __shfl_xor_sync(kFullWarp, row_sum[r], 2);
  }
  const int row0 = query_first + warp * 16 + group;
  const int row1 = row0 + 8;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const int channel = t * 8 + 2 * quad;
    if (row0 < query_rows) {
      const uint32_t packed = round_bf16(__fdiv_rn(output[t][0], row_sum[0])) | (round_bf16(__fdiv_rn(output[t][1], row_sum[0])) << 16);
      *reinterpret_cast<uint32_t*>(out_base + static_cast<int64_t>(row0) * row_stride + channel) = packed;
    }
    if (row1 < query_rows) {
      const uint32_t packed = round_bf16(__fdiv_rn(output[t][2], row_sum[1])) | (round_bf16(__fdiv_rn(output[t][3], row_sum[1])) << 16);
      *reinterpret_cast<uint32_t*>(out_base + static_cast<int64_t>(row1) * row_stride + channel) = packed;
    }
  }
}
