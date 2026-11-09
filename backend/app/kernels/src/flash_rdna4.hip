// backend/app/kernels/src/flash_rdna4.hip
// RDNA4 (gfx1201) bf16 flash-attention forward, head_dim = 128 and 64: the twin of flash_rdna3.hip for the gfx12 matrix core.
//
// Heads of 64 (ABI 1.17, the LTX audio stream, its cross attentions and the video VAE's attention) are the same kernel with the head width as a
// template parameter, not another kernel: every statement below that mentions "8 k-steps" or "8 d tiles" is HD / 16 of them (4 for heads of 64), the
// K row is HD * 2 + 16 bytes in LDS (the odd number of 16-byte slots is what keeps the fragment reads conflict-free, for either width) and the V^T tile
// has HD rows. The arithmetic of a k-step, the softmax, the rescale and the epilogue is the same code. (The 128-wide kernels the H3 and LTX routes were
// judged with were disassembled before and after the parameter was added; the result is in the commit message that added it.)
//
// The algorithm, the LDS layout, the barrier structure, the CTA order and the lazy-rescale online softmax are flash_rdna3.hip's, line for line. What
// changes is the matrix core's lane layout (v_wmma_f32_16x16x16_bf16 on gfx12, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12), and with it every
// place that depended on the RDNA3 layout:
//
//                      gfx11 (flash_rdna3.hip)                         gfx12 (this file)
//   operand A / B      16 bf16 per lane, both lane halves carry the    8 bf16 per lane: lane % 16 = row / column, lane / 16 picks
//                      same 16 values                                  K 0-7 or K 8-15
//   accumulator        8 fp32 per lane, row = 2*i + half               8 fp32 per lane, row = i + 8 * half (8 consecutive rows)
//   Q^T fragment       two 16-byte loads (the 16 d of the k-step)      one 16-byte load (this half's 8 d): 32 VGPRs for all 8 k-steps, not 64
//   K / V^T fragment   two ds_read_b128                                one ds_read_b128 at + 16 * half bytes
//   P^T operand        own 8 keys + the partner half's 8 keys, built   own 8 P values: the accumulator rows 8 * half .. 8 * half + 7 are
//                      with v_permlanex16 (4 exchanges per sub-tile)   exactly the K slots this lane half supplies. No exchange.
//   V^T prepass order  keys interleaved (even, then odd) to match the  natural key order (the prepass's L2 = 0 path)
//                      exchange above
//   epilogue           2-byte stores, 8 lanes' d interleaved           one 16-byte store per 16-column d tile (8 consecutive d)
//
// Everything that is a statement about the arithmetic is unchanged: S^T = K Q^T accumulates the 8 k-steps of 16 in order, P is rounded to bf16 with
// the round-half-up pair pack, the row sum is the fp32 sum of the P values before rounding, O is rescaled only when the running maximum grew by more
// than 2^FA_THRESH (wave-uniform branch), the output is O * (1 / l) rounded to nearest even.
//
// Status: written against the gfx12 layout (AMD's ISA reference; the same numbers as CK-Tile's WmmaTraitsBase<gfx12_t>) and checked on the CPU by
// native/tools/rdna_emu (run_attn_emu.py --gfx 12), which runs this source under the gfx12 lane model against the host reference. No card has run it.
// The occupancy attributes below are flash_rdna3.hip's, not tuned for this architecture.
//
// Nothing here is derived from SageAttention, FlashAttention, xformers, FLA, CK or any vendor bundle.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));

#ifndef FA_L2
#define FA_L2 0            // the V^T prepass key order / accumulator row map: 0 -> row = i + 8*half (gfx12, this file); 1 -> flash_rdna3.hip's
#endif
#ifndef FA_THRESH
#define FA_THRESH 8.0f     // lazy-rescale threshold in log2 units (P <= 2^8 before the final division)
#endif
#ifndef FA_BN
#define FA_BN 32           // keys per LDS tile used by the host launcher (16 or 32)
#endif
__device__ __forceinline__ v8f wmma_bf16(const v4u a, const v4u b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(v8bf, a), __builtin_bit_cast(v8bf, b), c);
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
// accumulator row map of gfx12: this lane holds the 8 consecutive rows 8 * half .. 8 * half + 7
__device__ __forceinline__ int acc_row(int i, int half) { return i + 8 * half; }
// a 16-byte WMMA operand fragment (8 bf16: this lane half's K slots) from LDS: one ds_read_b128
__device__ __forceinline__ v4u lds_frag(const uint8_t* p) {
    return *reinterpret_cast<const v4u*>(p);
}

// ------------------------------------------------------------------------------------------------
// V^T prepass: Vt[(b*H+h)][d][col], col = g*16 + p holds key g*16 + p (natural order inside the 16-key block: the P^T operand's K slot k of a lane
// half is the key 8 * half + k, which is the accumulator row it came from). Columns >= Sk are zero (p is 0 there as well, but 0 * finite must stay 0).
// ------------------------------------------------------------------------------------------------
template <int HD, int L2>
__device__ __forceinline__ void v_transpose_body(const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt,
                                                 int H, int Sk, int Sk_pad,
                                                 int64_t sv_b, int64_t sv_m, int64_t sv_h) {
    static_assert(L2 == 0, "this file is written for the gfx12 accumulator layout (row = i + 8*half): the V^T prepass keeps the keys in natural order");
    static_assert(HD == 128 || HD == 64, "the dense forward is written for heads of 128 and 64");
    constexpr int CPR = HD / 8;           // 16-byte chunks of one row of one head
    constexpr int CPR_LOG2 = (HD == 128) ? 4 : 3;  // shifts, not divisions: the index is known to be non-negative, the compiler is not
    constexpr int NLOAD = 64 * CPR / 256; // chunks each thread moves into the tile (4 for heads of 128, 2 for heads of 64)
    constexpr int NSTORE = HD * 8 / 256;  // 16-byte V^T stores each thread writes (4, 2): HD rows of d, 8 chunks of 8 keys
    __shared__ uint16_t tile[64][HD + 2];
    const int bh = blockIdx.y, b = bh / H, h = bh - b * H;
    const int key0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < NLOAD; ++i) {
        const int c = tid + i * 256, row = c >> CPR_LOG2, col = c & (CPR - 1);
        const int key = key0 + row;
        v4u v = {0u, 0u, 0u, 0u};
        if (key < Sk) v = *reinterpret_cast<const v4u*>(V + b * sv_b + (int64_t)key * sv_m + h * sv_h + col * 8);
        uint32_t* tp = reinterpret_cast<uint32_t*>(&tile[row][col * 8]);
        tp[0] = v.x; tp[1] = v.y; tp[2] = v.z; tp[3] = v.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NSTORE; ++i) {
        const int c = tid + i * 256, d = c >> 3, kc = c & 7;
        uint16_t e[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dest = kc * 8 + j, g = dest >> 4, p = dest & 15;
            e[j] = (key0 + g * 16 + p < Sk) ? tile[g * 16 + p][d] : (uint16_t)0;
        }
        v4u o;
        o.x = (uint32_t)e[0] | ((uint32_t)e[1] << 16);
        o.y = (uint32_t)e[2] | ((uint32_t)e[3] << 16);
        o.z = (uint32_t)e[4] | ((uint32_t)e[5] << 16);
        o.w = (uint32_t)e[6] | ((uint32_t)e[7] << 16);
        *reinterpret_cast<v4u*>(Vt + ((int64_t)bh * HD + d) * Sk_pad + key0 + kc * 8) = o;
    }
}
// The two entry kernels: heads of 128 (the kernel every route so far was judged with) and heads of 64.
template <int L2>
__global__ __launch_bounds__(256) void v_transpose_kernel(const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt,
                                                          int H, int Sk, int Sk_pad,
                                                          int64_t sv_b, int64_t sv_m, int64_t sv_h) {
    v_transpose_body<128, L2>(V, Vt, H, Sk, Sk_pad, sv_b, sv_m, sv_h);
}
template <int L2>
__global__ __launch_bounds__(256) void v_transpose_kernel_d64(const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt,
                                                              int H, int Sk, int Sk_pad,
                                                              int64_t sv_b, int64_t sv_m, int64_t sv_h) {
    v_transpose_body<64, L2>(V, Vt, H, Sk, Sk_pad, sv_b, sv_m, sv_h);
}

// ------------------------------------------------------------------------------------------------
// Flash forward. Grid: (ceil(Sq/128) * H, B).
// ------------------------------------------------------------------------------------------------
template <int BN, int HD, int L2>
__device__ __forceinline__
void fa_fwd_body(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                 uint16_t* __restrict__ O, int H, int Sq, int Sk, int Sk_pad, int HG,
                 int64_t sq_b, int64_t sq_m, int64_t sq_h,
                 int64_t sk_b, int64_t sk_m, int64_t sk_h,
                 int64_t so_b, int64_t so_m, int64_t so_h, float c) {
    static_assert(L2 == 0, "the P^T / V^T operand construction below is written for the gfx12 accumulator layout (row = i + 8*half)");
    static_assert(HD == 128 || HD == 64, "the dense forward is written for heads of 128 and 64");
    constexpr int NSUB = BN / 16;         // 16-key sub-tiles per LDS tile
    constexpr int KSTEPS = HD / 16;       // k-steps of S^T = K Q^T, and 16-wide d tiles of O (8 for heads of 128, 4 for heads of 64)
    constexpr int CPR = HD / 8;           // 16-byte chunks of one K row
    constexpr int CPR_LOG2 = (HD == 128) ? 4 : 3;  // shifts, not divisions: the index is known to be non-negative, the compiler is not
    constexpr int KS = HD * 2 + 16;       // K row stride in LDS (bytes): a row + 16 pad (an odd number of 16-byte slots) -> conflict-free b128 fragment reads
    constexpr int VS = BN * 2 + 16;       // Vt row stride in LDS (bytes)
    constexpr int KBUF = BN * KS;
    constexpr int VBUF = HD * VS;
    static_assert((BN * CPR) % 256 == 0 && (HD * (BN / 8)) % 256 == 0, "every thread moves a whole number of 16-byte chunks per tile: BN = 32 for heads of 64");
    constexpr int KCH = BN * CPR / 256;   // 16-byte K chunks per thread per tile
    constexpr int VCH = HD * (BN / 8) / 256;
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    uint8_t* Kl = smem;
    uint8_t* Vl = smem + 2 * KBUF;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, n = lane & 15, half = lane >> 4;
    // CTA order: groups of HG heads sweep the q-tiles together (heads fastest inside a group); see flash_rdna3.hip for the TLB argument.
    const int nqt = (Sq + 127) >> 7;
    const int grp = blockIdx.x / (nqt * HG);
    const int rem = blockIdx.x - grp * (nqt * HG);
    const int hg = min(HG, H - grp * HG);
    const int qtile = rem / hg;
    const int h = grp * HG + (rem - qtile * hg);
    const int b = blockIdx.y, bh = b * H + h;
    const int q0 = qtile * 128 + wave * 16;

    // ---- Q^T fragments (B operand of S^T = K Q^T): lane column n = query; k-step ks of this lane half = the 8 d of 16*ks + 8*half
    v4u qf[KSTEPS];
    {
        const int qr = min(q0 + n, Sq - 1);
        const v4u* qp = reinterpret_cast<const v4u*>(Q + b * sq_b + (int64_t)qr * sq_m + h * sq_h);
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) qf[ks] = qp[2 * ks + half];
        // Make the Q^T loads complete HERE (see flash_rdna3.hip: left alone, the compiler sinks them into the loop pre-header and every tile then waits
        // out the full global-memory latency of its own prefetch).
#pragma unroll
        for (int ks = 0; ks < KSTEPS; ++ks) asm volatile("" ::"v"(qf[ks]));
    }

    v8f o[KSTEPS];
#pragma unroll
    for (int db = 0; db < KSTEPS; ++db) o[db] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run = -INFINITY, l_run = 0.f;

    const uint16_t* kbase = K + b * sk_b + h * sk_h;
    const uint16_t* vbase = Vt + ((int64_t)bh * HD) * Sk_pad;
    const int nt = (Sk + BN - 1) / BN;

    v4u kr[KCH], vr[VCH];
    // prologue: tile 0 -> LDS buffer 0
#pragma unroll
    for (int i = 0; i < KCH; ++i) {
        const int cc = tid + i * 256, row = cc >> CPR_LOG2, col = cc & (CPR - 1);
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
        const int cc = tid + i * 256, row = cc >> CPR_LOG2, col = cc & (CPR - 1);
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
                const int cc = tid + i * 256, row = cc >> CPR_LOG2, col = cc & (CPR - 1);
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
            // hoist further. Lane (half, n) reads the 8 d of k-step ks of key sub*16 + n: byte 32*ks + 16*half of the row.
            v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            v4u kf[2];
            kf[0] = lds_frag(kl + (sub * 16 + n) * KS + half * 16);
#pragma unroll
            for (int ks = 0; ks < KSTEPS; ++ks) {
                if (ks + 1 < KSTEPS) kf[(ks + 1) & 1] = lds_frag(kl + (sub * 16 + n) * KS + (ks + 1) * 32 + half * 16);
                s = wmma_bf16(kf[ks & 1], qf[ks], s);
                __builtin_amdgcn_sched_barrier(0);
            }
            // ---------------- online softmax (lane = query n; the two lane halves hold complementary keys: s[i] is key 8*half + i of the block)
            if (kfirst + 16 > Sk) {                      // ragged tail (wave-uniform)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (kfirst + acc_row(i, half) >= Sk) s[i] = -INFINITY;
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
                for (int db = 0; db < KSTEPS; ++db)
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

            // ---------------- O^T += V^T P^T. The B operand is this lane's own P values: K slot k of lane half `half` is key 8*half + k of the
            // block, and that is the accumulator row the lane holds in s[k]. The A operand (V^T) supplies the same 8 keys: bytes 32*sub + 16*half of
            // the V^T tile row of d = 16*db + n.
            const v4u bfr = (v4u){pk[0], pk[1], pk[2], pk[3]};
            v4u vf[2];
            vf[0] = lds_frag(vl + n * VS + sub * 32 + half * 16);
#pragma unroll
            for (int db = 0; db < KSTEPS; ++db) {
                if (db + 1 < KSTEPS) vf[(db + 1) & 1] = lds_frag(vl + ((db + 1) * 16 + n) * VS + sub * 32 + half * 16);
                o[db] = wmma_bf16(vf[db & 1], bfr, o[db]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (has_next) {
            uint8_t* kd = Kl + (buf ^ 1) * KBUF;
            uint8_t* vd = Vl + (buf ^ 1) * VBUF;
#pragma unroll
            for (int i = 0; i < KCH; ++i) {
                const int cc = tid + i * 256, row = cc >> CPR_LOG2, col = cc & (CPR - 1);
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

    // ---------------- epilogue: O = O^T / l. The accumulator o[db] holds d = 16*db + 8*half + i of query n: eight consecutive d, one 16-byte store.
    l_run += xlane16f(l_run);
    const float inv = 1.0f / l_run;
    if (q0 + n < Sq) {
        uint16_t* op = O + b * so_b + (int64_t)(q0 + n) * so_m + h * so_h;
#pragma unroll
        for (int db = 0; db < KSTEPS; ++db) {
            v4u w;
            w.x = pack_bf16x2_rn(o[db][0] * inv, o[db][1] * inv);
            w.y = pack_bf16x2_rn(o[db][2] * inv, o[db][3] * inv);
            w.z = pack_bf16x2_rn(o[db][4] * inv, o[db][5] * inv);
            w.w = pack_bf16x2_rn(o[db][6] * inv, o[db][7] * inv);
            *reinterpret_cast<v4u*>(op + 16 * db + 8 * half) = w;
        }
    }
}

// The two entry kernels: heads of 128 (the kernel every route so far was judged with) and heads of 64.
template <int BN, int L2>
__global__ __launch_bounds__(256, 1) __attribute__((amdgpu_waves_per_eu(1, 4)))
void fa_fwd_kernel(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                   uint16_t* __restrict__ O, int H, int Sq, int Sk, int Sk_pad, int HG,
                   int64_t sq_b, int64_t sq_m, int64_t sq_h,
                   int64_t sk_b, int64_t sk_m, int64_t sk_h,
                   int64_t so_b, int64_t so_m, int64_t so_h, float c) {
    fa_fwd_body<BN, 128, L2>(Q, K, Vt, O, H, Sq, Sk, Sk_pad, HG, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b, so_m, so_h, c);
}
template <int BN, int L2>
__global__ __launch_bounds__(256, 1) __attribute__((amdgpu_waves_per_eu(1, 4)))
void fa_fwd_kernel_d64(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                       uint16_t* __restrict__ O, int H, int Sq, int Sk, int Sk_pad, int HG,
                       int64_t sq_b, int64_t sq_m, int64_t sq_h,
                       int64_t sk_b, int64_t sk_m, int64_t sk_h,
                       int64_t so_b, int64_t so_m, int64_t so_h, float c) {
    fa_fwd_body<BN, 64, L2>(Q, K, Vt, O, H, Sq, Sk, Sk_pad, HG, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b, so_m, so_h, c);
}

// ------------------------------------------------------------------------------------------------
// Host entry points (the extension module binds fa_fwd_raw; the Python test harness loads the code object directly)
// ------------------------------------------------------------------------------------------------
template <int BN, int HD = 128>
static constexpr size_t fa_smem_bytes() { return (size_t)2 * BN * (HD * 2 + 16) + (size_t)2 * HD * (BN * 2 + 16); }

// vt_scratch must hold B*H*HD*Sk_pad bf16, Sk_pad = round_up(Sk, 64). Returns a hipError_t (0 = success).
template <int HD>
static inline int fa_fwd_launch(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch,
                                int64_t B, int64_t H, int64_t Sq, int64_t Sk,
                                int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h,
                                int64_t sv_b, int64_t sv_m, int64_t sv_h, int64_t so_b, int64_t so_m, int64_t so_h,
                                float scale_log2e, int64_t head_group, uintptr_t stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int Sk_pad = (int)(((Sk + 63) / 64) * 64);
    if constexpr (HD == 128) {
        hipLaunchKernelGGL((v_transpose_kernel<FA_L2>), dim3(Sk_pad / 64, (unsigned)(B * H)), dim3(256), 0, stream,
                           (const uint16_t*)v, (uint16_t*)vt_scratch, (int)H, (int)Sk, Sk_pad, sv_b, sv_m, sv_h);
    } else {
        hipLaunchKernelGGL((v_transpose_kernel_d64<FA_L2>), dim3(Sk_pad / 64, (unsigned)(B * H)), dim3(256), 0, stream,
                           (const uint16_t*)v, (uint16_t*)vt_scratch, (int)H, (int)Sk, Sk_pad, sv_b, sv_m, sv_h);
    }
    const unsigned grid_x = (unsigned)(((Sq + 127) / 128) * H);
    if constexpr (HD == 128) {
        hipLaunchKernelGGL((fa_fwd_kernel<FA_BN, FA_L2>), dim3(grid_x, (unsigned)B), dim3(256), fa_smem_bytes<FA_BN, 128>(), stream,
                           (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)vt_scratch, (uint16_t*)out, (int)H, (int)Sq, (int)Sk, Sk_pad,
                           (int)(head_group < 1 ? 1 : head_group), sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b, so_m, so_h, scale_log2e);
    } else {
        hipLaunchKernelGGL((fa_fwd_kernel_d64<32, FA_L2>), dim3(grid_x, (unsigned)B), dim3(256), fa_smem_bytes<32, 64>(), stream,
                           (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)vt_scratch, (uint16_t*)out, (int)H, (int)Sq, (int)Sk, Sk_pad,
                           (int)(head_group < 1 ? 1 : head_group), sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, so_b, so_m, so_h, scale_log2e);
    }
    return (int)hipGetLastError();
}
int fa_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch,
               int64_t B, int64_t H, int64_t Sq, int64_t Sk,
               int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h,
               int64_t sv_b, int64_t sv_m, int64_t sv_h, int64_t so_b, int64_t so_m, int64_t so_h,
               float scale_log2e, int64_t head_group, uintptr_t stream_ptr) {
    return fa_fwd_launch<128>(q, k, v, out, vt_scratch, B, H, Sq, Sk, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, sv_b, sv_m, sv_h, so_b, so_m, so_h,
                              scale_log2e, head_group, stream_ptr);
}
// The same for heads of 64 (the strides are in elements of a 64-wide head: sq_h = sk_h = sv_h = so_h = 64 for a packed row).
int fa_fwd_raw_d64(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch,
                   int64_t B, int64_t H, int64_t Sq, int64_t Sk,
                   int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h,
                   int64_t sv_b, int64_t sv_m, int64_t sv_h, int64_t so_b, int64_t so_m, int64_t so_h,
                   float scale_log2e, int64_t head_group, uintptr_t stream_ptr) {
    return fa_fwd_launch<64>(q, k, v, out, vt_scratch, B, H, Sq, Sk, sq_b, sq_m, sq_h, sk_b, sk_m, sk_h, sv_b, sv_m, sv_h, so_b, so_m, so_h,
                             scale_log2e, head_group, stream_ptr);
}

// Explicit instantiations for the code-object route (hipmod.py compiles with --cuda-device-only, where host launchers are not instantiated).
#ifdef FA_INSTANTIATE_ALL
#define FA_INST(BN_)                                                                                                                         \
    template __global__ void fa_fwd_kernel<BN_, FA_L2>(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int, int, int, int, int,    \
                                                       int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float);
FA_INST(16)
FA_INST(32)
template __global__ void fa_fwd_kernel_d64<32, FA_L2>(const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, int, int, int, int, int,
                                                      int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float);
template __global__ void v_transpose_kernel<FA_L2>(const uint16_t*, uint16_t*, int, int, int, int64_t, int64_t, int64_t);
template __global__ void v_transpose_kernel_d64<FA_L2>(const uint16_t*, uint16_t*, int, int, int, int64_t, int64_t, int64_t);
#endif
