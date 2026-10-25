// _diag/wmma_ext/flash_rdna3.hip
// From-scratch RDNA3 (gfx1100) bf16 flash-attention forward, head_dim = 128.
//
//  * S^T = K Q^T on bf16 WMMA: Q^T lives in registers as the B operand (loaded once), K tiles are streamed
//    through LDS and read as the A operand.
//  * The accumulator of S^T has lane = query, VGPR = key, i.e. it already is the B-operand layout of
//    O^T = V^T P^T except that the 16 keys of a column are split across the two lane halves. P is rounded to
//    bf16, packed two-per-VGPR and the halves are exchanged with v_permlanex16 -- P never touches LDS.
//  * V^T is produced by a one-pass prepass (v_transpose_kernel) so its tiles are plain contiguous LDS rows.
//  * online softmax with exp2: the softmax scale is folded into one FMA (s*c - m*c), and the O accumulator
//    is only rescaled when the running max grew by more than 2^FA_THRESH (wave-uniform branch), so the
//    64-multiply rescale of every iteration is gone in steady state.
//  * One CTA = 8 waves = 128 queries of one (batch, head); one wave = 16 queries. The LDS tile holds BN keys
//    (double buffered, one barrier per tile); softmax/PV run on 16-key sub-tiles so the live state stays at
//    235 VGPRs (a 32-key softmax needs more than the 256 a wave has and spills).
//  * CTA order: groups of `hg` heads sweep the q-tiles together, so the CTAs resident at one time share pages
//    of Q/O (all heads of a row live in the same few KB) and re-read the same K/V -- see fa_fwd_kernel.
//
// Nothing here is derived from SageAttention, FlashAttention, xformers, FLA, CK or any vendor bundle.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

#ifndef FA_L2
#define FA_L2 1            // accumulator row map: 1 -> row = 2*i + half (gfx1100, measured by probe_wmma.hip); 0 -> row = i + 8*half
#endif
#ifndef FA_THRESH
#define FA_THRESH 8.0f     // lazy-rescale threshold in log2 units (P <= 2^8 before the final division)
#endif
#ifndef FA_BN
#define FA_BN 32           // keys per LDS tile used by the host launcher (16 or 32)
#endif
__device__ __forceinline__ v8f wmma_bf16(const v8u a, const v8u b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}
__device__ __forceinline__ uint32_t xlane16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ float xlane16f(float v) {
    return __builtin_bit_cast(float, xlane16(__builtin_bit_cast(uint32_t, v)));
}
// P is finite and >= 0: round-half-up to bf16 is two ops per pair (one add each, one byte-permute).
__device__ __forceinline__ uint32_t pack_bf16x2_p(float lo, float hi) {
    const uint32_t a = __builtin_bit_cast(uint32_t, lo) + 0x8000u;
    const uint32_t b = __builtin_bit_cast(uint32_t, hi) + 0x8000u;
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}
// output rounding: proper round-to-nearest-even (finite values)
__device__ __forceinline__ uint16_t f2bf_rn(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    return (uint32_t)f2bf_rn(lo) | ((uint32_t)f2bf_rn(hi) << 16);
}
template <int L2> __device__ __forceinline__ int acc_row(int i, int half) { return L2 ? (2 * i + half) : (i + 8 * half); }
// a 32-byte WMMA operand fragment (16 bf16) from LDS: two ds_read_b128
__device__ __forceinline__ v8u lds_frag(const uint8_t* p) {
    const v4u a0 = *reinterpret_cast<const v4u*>(p);
    const v4u a1 = *reinterpret_cast<const v4u*>(p + 16);
    return (v8u){a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
}

// ------------------------------------------------------------------------------------------------
// V^T prepass: Vt[(b*H+h)][d][col], col = g*16 + p holds key g*16 + keyOf(p). keyOf matches the K-order the
// P^T operand is built in (identity when the accumulator rows are i + 8*half, even-then-odd otherwise).
// Columns >= Sk are zero (p is 0 there as well, but 0 * finite must stay 0).
// ------------------------------------------------------------------------------------------------
template <int L2>
__global__ __launch_bounds__(256) void v_transpose_kernel(const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt,
                                                          int H, int Sk, int Sk_pad,
                                                          int64_t sv_b, int64_t sv_m, int64_t sv_h) {
    __shared__ uint16_t tile[64][128 + 2];
    const int bh = blockIdx.y, b = bh / H, h = bh - b * H;
    const int key0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256, row = c >> 4, col = c & 15;
        const int key = key0 + row;
        v4u v = {0u, 0u, 0u, 0u};
        if (key < Sk) v = *reinterpret_cast<const v4u*>(V + b * sv_b + (int64_t)key * sv_m + h * sv_h + col * 8);
        uint32_t* tp = reinterpret_cast<uint32_t*>(&tile[row][col * 8]);
        tp[0] = v.x; tp[1] = v.y; tp[2] = v.z; tp[3] = v.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256, d = c >> 3, kc = c & 7;
        uint16_t e[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dest = kc * 8 + j, g = dest >> 4, p = dest & 15;
            const int srcp = L2 ? (p < 8 ? 2 * p : 2 * (p - 8) + 1) : p;
            e[j] = (key0 + g * 16 + srcp < Sk) ? tile[g * 16 + srcp][d] : (uint16_t)0;
        }
        v4u o;
        o.x = (uint32_t)e[0] | ((uint32_t)e[1] << 16);
        o.y = (uint32_t)e[2] | ((uint32_t)e[3] << 16);
        o.z = (uint32_t)e[4] | ((uint32_t)e[5] << 16);
        o.w = (uint32_t)e[6] | ((uint32_t)e[7] << 16);
        *reinterpret_cast<v4u*>(Vt + ((int64_t)bh * 128 + d) * Sk_pad + key0 + kc * 8) = o;
    }
}

// ------------------------------------------------------------------------------------------------
// Flash forward. Grid: (ceil(Sq/128) * H, B).
// ------------------------------------------------------------------------------------------------
template <int BN, int L2>
__global__ __launch_bounds__(256, 1) __attribute__((amdgpu_waves_per_eu(1, 4)))
void fa_fwd_kernel(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                   uint16_t* __restrict__ O, int H, int Sq, int Sk, int Sk_pad, int HG,
                   int64_t sq_b, int64_t sq_m, int64_t sq_h,
                   int64_t sk_b, int64_t sk_m, int64_t sk_h,
                   int64_t so_b, int64_t so_m, int64_t so_h, float c) {
    static_assert(L2 == 1, "the P^T / V^T operand construction below is written for the gfx1100 accumulator layout (row = 2*i + half)");
    constexpr int NSUB = BN / 16;         // 16-key sub-tiles per LDS tile
    constexpr int KS = 272;               // K row stride in LDS (bytes): 256 + 16 pad -> conflict-free b128 fragment reads
    constexpr int VS = BN * 2 + 16;       // Vt row stride in LDS (bytes)
    constexpr int KBUF = BN * KS;
    constexpr int VBUF = 128 * VS;
    constexpr int KCH = BN * 16 / 256;    // 16-byte K chunks per thread per tile
    constexpr int VCH = 128 * (BN / 8) / 256;
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    uint8_t* Kl = smem;
    uint8_t* Vl = smem + 2 * KBUF;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, n = lane & 15, half = lane >> 4;
    // CTA order: groups of HG heads sweep the q-tiles together (heads fastest inside a group). The CTAs resident on the GPU at the same
    // time then cover few distinct 64 KB pages of Q/O (every head of a row shares the row's page) and re-read the same K/V stream out of L2;
    // plain "q-tile fastest" touches ~120 tiles x 40 pages and thrashes the TLB once the [S, H, 128] tensors exceed ~128 MB (2.3x slower
    // on 24960 x 40 x 128 cross attention). With long K/V loops the order hardly matters, so the host passes HG = 1 there.
    const int nqt = (Sq + 127) >> 7;
    const int grp = blockIdx.x / (nqt * HG);
    const int rem = blockIdx.x - grp * (nqt * HG);
    const int hg = min(HG, H - grp * HG);
    const int qtile = rem / hg;
    const int h = grp * HG + (rem - qtile * hg);
    const int b = blockIdx.y, bh = b * H + h;
    const int q0 = qtile * 128 + wave * 16;

    // ---- Q^T fragments (B operand of S^T = K Q^T): lane column n = query, 16 consecutive d per fragment
    v8u qf[8];
    {
        const int qr = min(q0 + n, Sq - 1);
        const v4u* qp = reinterpret_cast<const v4u*>(Q + b * sq_b + (int64_t)qr * sq_m + h * sq_h);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v4u a = qp[2 * ks], bq = qp[2 * ks + 1];
            qf[ks] = (v8u){a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
        }
        // Make the Q^T loads complete HERE. Left alone, the compiler sinks them below the prologue barrier into the loop pre-header and puts a
        // chain of s_waitcnt vmcnt(14..0) in front of the first S^T WMMAs; those waits stay in the loop body, where they count the K/V
        // prefetch loads issued at the top of every iteration, i.e. every tile waits out the full global-memory latency of its own prefetch.
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) asm volatile("" ::"v"(qf[ks]));
    }

    v8f o[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o[db] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run = -INFINITY, l_run = 0.f;

    const uint16_t* kbase = K + b * sk_b + h * sk_h;
    const uint16_t* vbase = Vt + ((int64_t)bh * 128) * Sk_pad;
    const int nt = (Sk + BN - 1) / BN;

    v4u kr[KCH], vr[VCH];
    // prologue: tile 0 -> LDS buffer 0
#pragma unroll
    for (int i = 0; i < KCH; ++i) {
        const int cc = tid + i * 256, row = cc >> 4, col = cc & 15;
        const int key = min(row, Sk - 1);
        kr[i] = *reinterpret_cast<const v4u*>(kbase + (int64_t)key * sk_m + col * 8);
    }
#pragma unroll
    for (int i = 0; i < VCH; ++i) {
        const int cc = tid + i * 256, d = cc / (BN / 8), kc = cc % (BN / 8);
        vr[i] = *reinterpret_cast<const v4u*>(vbase + (int64_t)d * Sk_pad + kc * 8);
    }
#pragma unroll
    for (int i = 0; i < KCH; ++i) {
        const int cc = tid + i * 256, row = cc >> 4, col = cc & 15;
        *reinterpret_cast<v4u*>(Kl + row * KS + col * 16) = kr[i];
    }
#pragma unroll
    for (int i = 0; i < VCH; ++i) {
        const int cc = tid + i * 256, d = cc / (BN / 8), kc = cc % (BN / 8);
        *reinterpret_cast<v4u*>(Vl + d * VS + kc * 16) = vr[i];
    }
    __syncthreads();

    for (int kt = 0; kt < nt; ++kt) {
        const int buf = kt & 1;
        const bool has_next = (kt + 1 < nt);
        if (has_next) {
            const int key0 = (kt + 1) * BN;
#pragma unroll
            for (int i = 0; i < KCH; ++i) {
                const int cc = tid + i * 256, row = cc >> 4, col = cc & 15;
                const int key = min(key0 + row, Sk - 1);
                kr[i] = *reinterpret_cast<const v4u*>(kbase + (int64_t)key * sk_m + col * 8);
            }
#pragma unroll
            for (int i = 0; i < VCH; ++i) {
                const int cc = tid + i * 256, d = cc / (BN / 8), kc = cc % (BN / 8);
                vr[i] = *reinterpret_cast<const v4u*>(vbase + (int64_t)d * Sk_pad + key0 + kc * 8);
            }
        }

        const uint8_t* kl = Kl + buf * KBUF;
        const uint8_t* vl = Vl + buf * VBUF;
#pragma unroll
        for (int sub = 0; sub < NSUB; ++sub) {
            const int kfirst = kt * BN + sub * 16;       // first key of this 16-key block
            if (NSUB > 1 && kfirst >= Sk) break;         // wave-uniform; only the last tile can end early

            // ---------------- S^T = K Q^T  (16 keys x 16 queries). K fragments are read one k-step ahead (two live sets) and the scheduler may not
            // hoist further: its default whole-tile hoisting needs more VGPRs than the wave has (Q^T and O^T alone are 128).
            v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v8u kf[2];
            kf[0] = lds_frag(kl + (sub * 16 + n) * KS);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if (ks + 1 < 8) kf[(ks + 1) & 1] = lds_frag(kl + (sub * 16 + n) * KS + (ks + 1) * 32);
                s = wmma_bf16(kf[ks & 1], qf[ks], s);
                __builtin_amdgcn_sched_barrier(0);
            }
            // ---------------- online softmax (lane = query n; the two lane halves hold complementary keys)
            if (kfirst + 16 > Sk) {                      // ragged tail (wave-uniform)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (kfirst + acc_row<L2>(i, half) >= Sk) s[i] = -INFINITY;
            }
            float mt = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) mt = fmaxf(mt, s[i]);
            mt = fmaxf(mt, xlane16f(mt));
            const float m_new = fmaxf(m_run, mt);
            const bool need = (m_new - m_run) * c > FA_THRESH;
            if (__ballot(need) != 0) {
                const float alpha = need ? __builtin_amdgcn_exp2f((m_run - m_new) * c) : 1.0f;
                m_run = need ? m_new : m_run;
                l_run *= alpha;
#pragma unroll
                for (int db = 0; db < 8; ++db)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[db][i] *= alpha;
            }
            const float mc = m_run * c;
            uint32_t pk[4];
            float lsum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[2 * j], c, -mc));
                const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[2 * j + 1], c, -mc));
                lsum += p0 + p1;
                pk[j] = pack_bf16x2_p(p0, p1);
            }
            l_run += lsum;

            // ---------------- O^T += V^T P^T  (B operand = own 8 keys + partner's 8 keys)
            // Both lane halves of a WMMA operand must carry the same 16 elements (probe: garbage in the upper half corrupts the result), in the
            // same K order: [keys 2i (even rows, held by the lower half), keys 2i+1 (odd rows, upper half)] -- the order v_transpose_kernel uses.
            // (Swapping the chunk order of the V^T fragment read in the upper lanes instead of selecting here measured 10% slower: the two lane
            // halves then no longer read the same LDS addresses, which the LDS serves as one broadcast.)
            uint32_t other[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) other[j] = xlane16(pk[j]);
            const v8u bfr = half ? (v8u){other[0], other[1], other[2], other[3], pk[0], pk[1], pk[2], pk[3]}
                                 : (v8u){pk[0], pk[1], pk[2], pk[3], other[0], other[1], other[2], other[3]};
            v8u vf[2];
            vf[0] = lds_frag(vl + n * VS + sub * 32);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                if (db + 1 < 8) vf[(db + 1) & 1] = lds_frag(vl + ((db + 1) * 16 + n) * VS + sub * 32);
                o[db] = wmma_bf16(vf[db & 1], bfr, o[db]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            uint8_t* kd = Kl + (buf ^ 1) * KBUF;
            uint8_t* vd = Vl + (buf ^ 1) * VBUF;
#pragma unroll
            for (int i = 0; i < KCH; ++i) {
                const int cc = tid + i * 256, row = cc >> 4, col = cc & 15;
                *reinterpret_cast<v4u*>(kd + row * KS + col * 16) = kr[i];
            }
#pragma unroll
            for (int i = 0; i < VCH; ++i) {
                const int cc = tid + i * 256, d = cc / (BN / 8), kc = cc % (BN / 8);
                *reinterpret_cast<v4u*>(vd + d * VS + kc * 16) = vr[i];
            }
        }
        __syncthreads();
    }

    // ---------------- epilogue: O = O^T / l
    l_run += xlane16f(l_run);
    const float inv = 1.0f / l_run;
    if (q0 + n < Sq) {
        uint16_t* op = O + b * so_b + (int64_t)(q0 + n) * so_m + h * so_h;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            if (L2 == 0) {
                v4u w;
                w.x = pack_bf16x2_rn(o[db][0] * inv, o[db][1] * inv);
                w.y = pack_bf16x2_rn(o[db][2] * inv, o[db][3] * inv);
                w.z = pack_bf16x2_rn(o[db][4] * inv, o[db][5] * inv);
                w.w = pack_bf16x2_rn(o[db][6] * inv, o[db][7] * inv);
                *reinterpret_cast<v4u*>(op + 16 * db + 8 * half) = w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[16 * db + 2 * i + half] = f2bf_rn(o[db][i] * inv);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Host entry points (the extension module binds fa_fwd_raw; the Python test harness loads the code object directly)
// ------------------------------------------------------------------------------------------------
template <int BN>
static inline size_t fa_smem_bytes() { return (size_t)2 * BN * 272 + (size_t)2 * 128 * (BN * 2 + 16); }

// vt_scratch must hold B*H*128*Sk_pad bf16, Sk_pad = round_up(Sk, 64). Returns a hipError_t (0 = success).
int fa_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch,
               int64_t B, int64_t H, int64_t Sq, int64_t Sk,
               int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h,
               int64_t sv_b, int64_t sv_m, int64_t sv_h, int64_t so_b, int64_t so_m, int64_t so_h,
               float scale_log2e, int64_t head_group, uintptr_t stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int Sk_pad = (int)(((Sk + 63) / 64) * 64);
    hipLaunchKernelGGL((v_transpose_kernel<FA_L2>), dim3(Sk_pad / 64, (unsigned)(B * H)), dim3(256), 0, stream,
                       (const uint16_t*)v, (uint16_t*)vt_scratch, (int)H, (int)Sk, Sk_pad, sv_b, sv_m, sv_h);
    const unsigned grid_x = (unsigned)(((Sq + 127) / 128) * H);
    hipLaunchKernelGGL((fa_fwd_kernel<FA_BN, FA_L2>), dim3(grid_x, (unsigned)B), dim3(256), fa_smem_bytes<FA_BN>(), stream,
                       (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)vt_scratch, (uint16_t*)out, (int)H, (int)Sq, (int)Sk, Sk_pad,
                       (int)(head_group < 1 ? 1 : head_group), sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b, so_m, so_h, scale_log2e);
    return (int)hipGetLastError();
}

// Explicit instantiations for the code-object route (hipmod.py compiles with --cuda-device-only, where host launchers are not instantiated).
#ifdef FA_INSTANTIATE_ALL
#define FA_INST(BN_)                                                                                                                         \
    template __global__ void fa_fwd_kernel<BN_, FA_L2>(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int, int, int, int, int,    \
                                                       int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float);
FA_INST(16)
FA_INST(32)
template __global__ void v_transpose_kernel<FA_L2>(const uint16_t*, uint16_t*, int, int, int, int64_t, int64_t, int64_t);
#endif