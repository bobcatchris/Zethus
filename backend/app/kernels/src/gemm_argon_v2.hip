// _diag/wmma_ext/gemm_argon_v2.hip
// Zero-Spill RDNA3 (gfx1100) INT8 WMMA GEMM: 2x4, 3x4 and 4x4 High-Intensity Tiles
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

using v16i = int8_t __attribute__((ext_vector_type(16)));
using v8i  = int32_t __attribute__((ext_vector_type(8)));

// Epilogue variants (compile-time, so EPI_NONE keeps the original instruction stream). They fuse the passes that used to
// follow the GEMM (`out.add_(bias)`, then GELU) and keep the rounding boundaries of those passes: the tensor between two
// passes was a bf16 tensor, so the fused value is rounded to bf16 at the same places and the result is the unfused chain's:
//   EPI_NONE : out = bf16(acc * sa * sw)
//   EPI_BIAS : out = bf16(bf16(acc * sa * sw) + bias[n])
//   EPI_GELU : out = bf16(gelu_tanh(bf16(bf16(acc * sa * sw) + bias[n])))      (the FFN up-projection, no separate GELU pass)
constexpr int EPI_NONE = 0;
constexpr int EPI_BIAS = 1;
constexpr int EPI_GELU = 2;

__device__ __forceinline__ float bf16_round(float v)
{
    return __bfloat162float(__float2bfloat16(v)); // round to nearest even, as the bf16 tensor store of the unfused chain
}

__device__ __forceinline__ float gelu_tanh_f32(float x)
{
    // GELU(approximate='tanh') exactly as PyTorch evaluates a bf16 tensor: float32 opmath, 0.5 * x * (1 + tanh(inner)).
    const float kBeta = 0.7978845608028654f; // M_SQRT2 * M_2_SQRTPI * 0.5
    const float kKappa = 0.044715f;
    const float x_cube = x * x * x;
    const float inner = kBeta * (x + kKappa * x_cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

template <
    int WM,           // Warps along M (e.g., 4 for 2x4 / 3x4, 2 for 4x4)
    int WN,           // Warps along N (e.g., 2 for 2x4 / 3x4, 4 for 4x4)
    int MT,           // WMMA 16x16 tiles per warp along M (2, 3, or 4)
    int NT,           // WMMA 16x16 tiles per warp along N (4)
    int BK = 64,      // K tile size in bytes (must be 64)
    int GROUP_M = 8,  // L2 cache swizzle group size
    int EPI = 0       // epilogue variant (EPI_NONE / EPI_BIAS / EPI_GELU)
>
__global__
__launch_bounds__(WM * WN * 32, 1)
__attribute__((amdgpu_waves_per_eu(1, 4)))
void gemm_int8_wmma_argon_kernel(
    const int8_t* __restrict__ A,        // [M, K] row-major
    const int8_t* __restrict__ W,        // [N, K] row-major (transposed B)
    const float*  __restrict__ scale_a,  // [M] per-row FP32 scale
    const float*  __restrict__ scale_w,  // [N] per-col FP32 scale
    __hip_bfloat16* __restrict__ Out,    // [M, N] row-major BF16 output
    const __hip_bfloat16* __restrict__ bias, // [N] BF16 bias (only read when EPI != EPI_NONE)
    int M, int N, int K)
{
    static_assert(BK == 64, "BK must be 64 for 4x int4 coalesced row loads");
    constexpr int BM = WM * MT * 16;
    constexpr int BN = WN * NT * 16;
    constexpr int NUM_WARPS = WM * WN;
    constexpr int BLOCK_THREADS = NUM_WARPS * 32;

    // 16-byte LDS row padding eliminates 32-bank conflicts on ds_read_b128
    constexpr int BKS = BK + 16; // 80 bytes per row

    // -------------------------------------------------------------------------
    // 1. 2D Threadblock Swizzling for L2 Cache Reuse
    // -------------------------------------------------------------------------
    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = blockIdx.x / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (blockIdx.x % group_size_m);
    const int pid_n = (blockIdx.x % num_pid_in_group) / group_size_m;

    const int bm = pid_m * BM;
    const int bn = pid_n * BN;
    if (bm >= M || bn >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WN;
    const int warp_n = warp_id % WN;

    // -------------------------------------------------------------------------
    // 2. Double-Buffered LDS Allocation
    // -------------------------------------------------------------------------
    extern __shared__ int8_t smem[];
    int8_t* lds_a_base = smem;
    int8_t* lds_b_base = smem + 2 * BM * BKS;

    // -------------------------------------------------------------------------
    // 3. Minimal-VGPR Cooperative Global -> LDS Load Addressing
    // -------------------------------------------------------------------------
    static_assert((BM * BK) % (BLOCK_THREADS * 16) == 0, "BM*BK must be divisible by BLOCK_THREADS*16");
    static_assert((BN * BK) % (BLOCK_THREADS * 16) == 0, "BN*BK must be divisible by BLOCK_THREADS*16");
    constexpr int A_PER_THR = (BM * BK) / (BLOCK_THREADS * 16);
    constexpr int B_PER_THR = (BN * BK) / (BLOCK_THREADS * 16);
    constexpr int ROWS_PER_STEP = BLOCK_THREADS / 4; // 64 rows per step for 256 threads

    const int load_row_sub = tid >> 2;        // 0 .. ROWS_PER_STEP - 1
    const int load_col_byte = (tid & 3) << 4; // 0, 16, 32, 48

    const uint32_t lds_write_off = load_row_sub * BKS + load_col_byte;

    // Clamped global row offsets (100% branchless loads inside K-loop)
    const int8_t* gA_ptr[A_PER_THR];
    #pragma unroll
    for (int i = 0; i < A_PER_THR; ++i) {
        int gm_i = min(bm + load_row_sub + i * ROWS_PER_STEP, M - 1);
        gA_ptr[i] = A + static_cast<size_t>(gm_i) * K + load_col_byte;
    }

    const int8_t* gW_ptr[B_PER_THR];
    #pragma unroll
    for (int i = 0; i < B_PER_THR; ++i) {
        int gn_i = min(bn + load_row_sub + i * ROWS_PER_STEP, N - 1);
        gW_ptr[i] = W + static_cast<size_t>(gn_i) * K + load_col_byte;
    }

    // -------------------------------------------------------------------------
    // 4. Branchless Wave32 WMMA LDS Read Offsets
    // -------------------------------------------------------------------------
    const int wmma_row = lane >> 1; // 0..15 (uniform across half-pairs, 0 branches)
    const int b_col = lane & 15;
    const uint32_t lds_a_read_off = (warp_m * MT * 16 + wmma_row) * BKS;
    const uint32_t lds_b_read_off = (warp_n * NT * 16 + b_col) * BKS;

    // -------------------------------------------------------------------------
    // 5. Prologue: Load K-Tile 0 into LDS Buffer 0
    // -------------------------------------------------------------------------
    {
        int8_t* lds_a_wr0 = lds_a_base + lds_write_off;
        int8_t* lds_b_wr0 = lds_b_base + lds_write_off;
        #pragma unroll
        for (int i = 0; i < A_PER_THR; ++i) {
            int4 v = (load_col_byte < K)
                ? *reinterpret_cast<const int4*>(gA_ptr[i])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(lds_a_wr0 + i * ROWS_PER_STEP * BKS) = v;
        }
        #pragma unroll
        for (int i = 0; i < B_PER_THR; ++i) {
            int4 v = (load_col_byte < K)
                ? *reinterpret_cast<const int4*>(gW_ptr[i])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(lds_b_wr0 + i * ROWS_PER_STEP * BKS) = v;
        }
    }

    // Initialize INT32 accumulators to zero
    v8i acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    __syncthreads();

    // -------------------------------------------------------------------------
    // 6. Main Pipelined K-Loop (Single Basic Block, Zero Spills)
    // -------------------------------------------------------------------------
    const int num_k_tiles = (K + BK - 1) / BK;
    const int full_k_tiles = K / BK;
    int read_buf = 0;

    constexpr int M_HALF = (MT + 1) / 2;
    constexpr int M_REM  = MT - M_HALF;

    for (int kt = 0; kt < num_k_tiles - 1; ++kt) {
        const int next_k = (kt + 1) * BK;
        const int write_buf = read_buf ^ 1;

        // --- PHASE 1: Issue Global Prefetch for next_k into VGPRs pa / pw ---
        __builtin_amdgcn_sched_barrier(0);
        int4 pa[A_PER_THR];
        int4 pw[B_PER_THR];

        if (__builtin_expect(kt + 1 < full_k_tiles, 1)) {
            #pragma unroll
            for (int i = 0; i < A_PER_THR; ++i) {
                pa[i] = *reinterpret_cast<const int4*>(gA_ptr[i] + next_k);
            }
            #pragma unroll
            for (int i = 0; i < B_PER_THR; ++i) {
                pw[i] = *reinterpret_cast<const int4*>(gW_ptr[i] + next_k);
            }
        } else {
            const bool k_ok = (next_k + load_col_byte < K);
            #pragma unroll
            for (int i = 0; i < A_PER_THR; ++i) {
                pa[i] = k_ok ? *reinterpret_cast<const int4*>(gA_ptr[i] + next_k)
                             : make_int4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int i = 0; i < B_PER_THR; ++i) {
                pw[i] = k_ok ? *reinterpret_cast<const int4*>(gW_ptr[i] + next_k)
                             : make_int4(0, 0, 0, 0);
            }
        }

        __builtin_amdgcn_sched_barrier(0);

        // --- PHASE 2: Compute K-Substeps ks = 0..3 with Strict VGPR Reuse ---
        const int8_t* lds_a_rd = lds_a_base + read_buf * (BM * BKS) + lds_a_read_off;
        const int8_t* lds_b_rd = lds_b_base + read_buf * (BN * BKS) + lds_b_read_off;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            __builtin_amdgcn_sched_barrier(0);

            v16i bv[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                bv[n] = *reinterpret_cast<const v16i*>(
                    lds_b_rd + (n * 16 * BKS + ks * 16));
            }

            // First half of M sub-tiles (m = 0 .. M_HALF - 1)
            {
                v16i av_lo[M_HALF];
                #pragma unroll
                for (int m = 0; m < M_HALF; ++m) {
                    av_lo[m] = *reinterpret_cast<const v16i*>(
                        lds_a_rd + (m * 16 * BKS + ks * 16));
                }
                #pragma unroll
                for (int m = 0; m < M_HALF; ++m) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, av_lo[m], true, bv[n], acc[m][n], false);
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);

            // Second half of M sub-tiles (reuses av_lo's physical VGPRs)
            if constexpr (M_REM > 0) {
                v16i av_hi[M_REM];
                #pragma unroll
                for (int m = 0; m < M_REM; ++m) {
                    av_hi[m] = *reinterpret_cast<const v16i*>(
                        lds_a_rd + ((m + M_HALF) * 16 * BKS + ks * 16));
                }
                #pragma unroll
                for (int m = 0; m < M_REM; ++m) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[m + M_HALF][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, av_hi[m], true, bv[n], acc[m + M_HALF][n], false);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        // --- PHASE 3: Commit Prefetched Registers pa / pw to LDS write_buf ---
        int8_t* lds_a_wr = lds_a_base + write_buf * (BM * BKS) + lds_write_off;
        int8_t* lds_b_wr = lds_b_base + write_buf * (BN * BKS) + lds_write_off;

        #pragma unroll
        for (int i = 0; i < A_PER_THR; ++i) {
            *reinterpret_cast<int4*>(lds_a_wr + i * ROWS_PER_STEP * BKS) = pa[i];
        }
        #pragma unroll
        for (int i = 0; i < B_PER_THR; ++i) {
            *reinterpret_cast<int4*>(lds_b_wr + i * ROWS_PER_STEP * BKS) = pw[i];
        }

        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        read_buf = write_buf;
    }

    // -------------------------------------------------------------------------
    // 7. Epilogue Compute: Final K-Tile (kt = num_k_tiles - 1)
    // -------------------------------------------------------------------------
    {
        const int8_t* lds_a_rd = lds_a_base + read_buf * (BM * BKS) + lds_a_read_off;
        const int8_t* lds_b_rd = lds_b_base + read_buf * (BN * BKS) + lds_b_read_off;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            __builtin_amdgcn_sched_barrier(0);

            v16i bv[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                bv[n] = *reinterpret_cast<const v16i*>(
                    lds_b_rd + (n * 16 * BKS + ks * 16));
            }

            {
                v16i av_lo[M_HALF];
                #pragma unroll
                for (int m = 0; m < M_HALF; ++m) {
                    av_lo[m] = *reinterpret_cast<const v16i*>(
                        lds_a_rd + (m * 16 * BKS + ks * 16));
                }
                #pragma unroll
                for (int m = 0; m < M_HALF; ++m) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, av_lo[m], true, bv[n], acc[m][n], false);
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);

            if constexpr (M_REM > 0) {
                v16i av_hi[M_REM];
                #pragma unroll
                for (int m = 0; m < M_REM; ++m) {
                    av_hi[m] = *reinterpret_cast<const v16i*>(
                        lds_a_rd + ((m + M_HALF) * 16 * BKS + ks * 16));
                }
                #pragma unroll
                for (int m = 0; m < M_REM; ++m) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[m + M_HALF][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, av_hi[m], true, bv[n], acc[m + M_HALF][n], false);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 8. Dequantize & Write BF16 Output (Bit-exact Proven Mapping)
    // ABI: lane<16 -> (row=reg, col=lane); lane>=16 -> (row=8+reg, col=lane-16)
    // -------------------------------------------------------------------------
    const int lane_row_off = (lane & 16) >> 1; // 0 for lane<16, 8 for lane>=16
    const int lane_col_off = lane & 15;

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int base_gm = bm + (warp_m * MT + m) * 16 + lane_row_off;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            __builtin_amdgcn_sched_barrier(0);
            const int gn = bn + (warp_n * NT + n) * 16 + lane_col_off;
            if (gn < N) {
                const float sw = scale_w[gn];
                float bv = 0.0f;
                if constexpr (EPI != EPI_NONE) {
                    bv = __bfloat162float(bias[gn]);
                }
                #pragma unroll
                for (int elem = 0; elem < 8; ++elem) {
                    const int gm = base_gm + elem;
                    if (gm < M) {
                        float val = static_cast<float>(acc[m][n][elem]) * scale_a[gm] * sw;
                        if constexpr (EPI != EPI_NONE) val = bf16_round(bf16_round(val) + bv);
                        if constexpr (EPI == EPI_GELU) val = gelu_tanh_f32(val);
                        Out[static_cast<size_t>(gm) * N + gn] = __float2bfloat16(val);
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// -----------------------------------------------------------------------------
// Explicit Template Instantiations
// -----------------------------------------------------------------------------
template __global__ void gemm_int8_wmma_argon_kernel<4, 2, 2, 4, 64, 8, EPI_NONE>(
    const int8_t*, const int8_t*, const float*, const float*, __hip_bfloat16*, const __hip_bfloat16*, int, int, int);

template __global__ void gemm_int8_wmma_argon_kernel<4, 2, 3, 4, 64, 8, EPI_NONE>(
    const int8_t*, const int8_t*, const float*, const float*, __hip_bfloat16*, const __hip_bfloat16*, int, int, int);

template __global__ void gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_NONE>(
    const int8_t*, const int8_t*, const float*, const float*, __hip_bfloat16*, const __hip_bfloat16*, int, int, int);

template __global__ void gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_BIAS>(
    const int8_t*, const int8_t*, const float*, const float*, __hip_bfloat16*, const __hip_bfloat16*, int, int, int);

template __global__ void gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_GELU>(
    const int8_t*, const int8_t*, const float*, const float*, __hip_bfloat16*, const __hip_bfloat16*, int, int, int);

// -----------------------------------------------------------------------------
// Python Raw Entrypoints
// -----------------------------------------------------------------------------
// Returns 0 on success, 1 for an unsupported (mode, epilogue) pair, 2 for a failed launch.
int gemm_argon_v2_launch(const int8_t* a, const int8_t* w, const float* sa, const float* sw,
                         __hip_bfloat16* out, const __hip_bfloat16* bias, int M, int N, int K, int mode, int epi,
                         hipStream_t stream)
{
    if (mode == 24 && epi == EPI_NONE) { // 2x4 tile: BM=128, BN=128, MT=2, NT=4
        constexpr int BM = 128, BN = 128, BKS = 80;
        constexpr size_t smem = 2 * (BM + BN) * BKS; // 40,960 bytes
        dim3 grid(((M + BM - 1) / BM) * ((N + BN - 1) / BN));
        dim3 block(256);
        gemm_int8_wmma_argon_kernel<4, 2, 2, 4, 64, 8, EPI_NONE><<<grid, block, smem, stream>>>(a, w, sa, sw, out, bias, M, N, K);
    } else if (mode == 34 && epi == EPI_NONE) { // 3x4 tile: BM=192, BN=128, MT=3, NT=4
        constexpr int BM = 192, BN = 128, BKS = 80;
        constexpr size_t smem = 2 * (BM + BN) * BKS; // 51,200 bytes
        dim3 grid(((M + BM - 1) / BM) * ((N + BN - 1) / BN));
        dim3 block(256);
        gemm_int8_wmma_argon_kernel<4, 2, 3, 4, 64, 8, EPI_NONE><<<grid, block, smem, stream>>>(a, w, sa, sw, out, bias, M, N, K);
    } else if (mode == 44) { // 4x4 tile: BM=128, BN=256, MT=4, NT=4
        constexpr int BM = 128, BN = 256, BKS = 80;
        constexpr size_t smem = 2 * (BM + BN) * BKS; // 61,440 bytes
        dim3 grid(((M + BM - 1) / BM) * ((N + BN - 1) / BN));
        dim3 block(256);
        if (epi == EPI_NONE)
            gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_NONE><<<grid, block, smem, stream>>>(a, w, sa, sw, out, bias, M, N, K);
        else if (epi == EPI_BIAS)
            gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_BIAS><<<grid, block, smem, stream>>>(a, w, sa, sw, out, bias, M, N, K);
        else if (epi == EPI_GELU)
            gemm_int8_wmma_argon_kernel<2, 4, 4, 4, 64, 8, EPI_GELU><<<grid, block, smem, stream>>>(a, w, sa, sw, out, bias, M, N, K);
        else
            return 1;
    } else {
        return 1;
    }
    return hipGetLastError() == hipSuccess ? 0 : 2;
}

// Original entrypoint (default stream, no epilogue): kept so existing callers behave exactly as before.
void gemm_argon_v2_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws,
                       int64_t M, int64_t N, int64_t K, int64_t mode)
{
    gemm_argon_v2_launch(reinterpret_cast<const int8_t*>(a),
                         reinterpret_cast<const int8_t*>(w),
                         reinterpret_cast<const float*>(xs),
                         reinterpret_cast<const float*>(ws),
                         reinterpret_cast<__hip_bfloat16*>(c),
                         nullptr, (int)M, (int)N, (int)K, (int)mode, EPI_NONE, (hipStream_t)0);
}

// Epilogue entrypoint: launches on the caller's stream (PyTorch's current stream), `bias` is a bf16 [N] device pointer
// (0 allowed for epi == 0). Returns the launch status code described above.
int64_t gemm_argon_v2_epi_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws, uintptr_t bias,
                              int64_t M, int64_t N, int64_t K, int64_t mode, int64_t epi, uintptr_t stream)
{
    return gemm_argon_v2_launch(reinterpret_cast<const int8_t*>(a),
                                reinterpret_cast<const int8_t*>(w),
                                reinterpret_cast<const float*>(xs),
                                reinterpret_cast<const float*>(ws),
                                reinterpret_cast<__hip_bfloat16*>(c),
                                reinterpret_cast<const __hip_bfloat16*>(bias),
                                (int)M, (int)N, (int)K, (int)mode, (int)epi,
                                reinterpret_cast<hipStream_t>(stream));
}
