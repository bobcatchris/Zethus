// backend/app/kernels/src/veda_sparse_rdna4.hip
// Veda block-sparse bf16 attention forward for RDNA4 (gfx1201), head_dim = 128: the twin of veda_sparse_rdna3.hip for the gfx12 matrix core.
//
// Data, selection lists, CTA order, descriptor expansion, LDS layout (K 272-byte rows, V^T 80-byte rows, the list of 32-key tiles behind them), the
// double-buffered tile loop and the one-barrier-per-tile structure are veda_sparse_rdna3.hip's, line for line; read its header for what the kernel
// is and for the measurements behind the structure (one tile step for every 32-key tile, the -inf mask for a ragged tile, the two register-allocation
// anchors, -ffp-contract=off). What changes is the matrix core's lane layout (v_wmma_f32_16x16x16_bf16 on gfx12,
// __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12) and with it everything that depended on the RDNA3 layout:
//
//                      gfx11 (veda_sparse_rdna3.hip)                   gfx12 (this file)
//   operand A / B      16 bf16 per lane, both lane halves carry the    8 bf16 per lane: lane % 16 = row / column, lane / 16 picks
//                      same 16 values                                  K 0-7 or K 8-15
//   accumulator        8 fp32 per lane, row = 2*i + half               8 fp32 per lane, row = i + 8 * half (8 consecutive rows)
//   Q^T fragment       two 16-byte loads per k-step                    one 16-byte load (this half's 8 d): 32 VGPRs for 8 k-steps, not 64
//   K / V^T fragment   two ds_read_b128                                one ds_read_b128 at + 16 * half bytes
//   P^T operand        own 8 values + the partner half's, exchanged    own 8 values: the accumulator rows 8 * half .. 8 * half + 7 are the K slots
//                      with v_permlanex16 and merged with 8 v_perm     this lane half supplies, in natural key order. No exchange, no v_perm.
//   ragged-tile mask   key kbase + 2*i + half                          key kbase + i + 8 * half
//   epilogue           2-byte stores                                   one 16-byte store per 16-column d tile (8 consecutive d)
//
// Arithmetic: the same operations in the same order as the RDNA3 kernel, and nothing was reordered to suit the new layout: the score is scaled by a
// separately rounded multiply, the maximum is taken over the 32 keys of the block before any P exists, alpha = exp2(m_old - m_new), P = exp2(s - m)
// with a separate subtract and a round-to-nearest-even bf16 conversion, the row sum is a sequential fp32 chain over the lane's 16 P values (sub-block 0
// first) plus one cross-lane add, folded into the running sum with one fma, every PV product has its keys in natural order (K slot k of a 16-key
// block holds key k, here and on gfx11), and the output is acc / l (IEEE division) rounded to bf16 RNE. The file must be compiled with
// -ffp-contract=off for the reason the RDNA3 header gives.
//
// What is NOT claimed: that this kernel is bit-identical to the Triton kernel on gfx1201. On gfx1100 that was measured (0 differing bits). Two things
// can differ on gfx12 and only the card can say: the order the hardware sums the 16 products of one matrix instruction in, and the order Triton's own
// row-sum reduction takes over the accumulator rows of this layout (this file's chain runs over 8 consecutive keys per sub-block, the RDNA3 kernel's
// over every second one). The first rung is the agreement with the CPU reference the device test checks (hip_veda_test.cpp), which the Veda goldens
// record for the gfx1100 kernel as 6e-5 .. 2e-4 relative L2 on random data and 6e-7 on integer-valued scores.
//
// Status: written against the gfx12 layout (AMD's ISA reference; the same numbers as CK-Tile's WmmaTraitsBase<gfx12_t>) and checked on the CPU by
// native/tools/rdna_emu (run_attn_emu.py --gfx 12), which runs this source under the gfx12 lane model against the host reference and the Veda goldens.
// No card has run it. The occupancy attributes are the RDNA3 kernel's, not tuned for this architecture (the fragments need fewer VGPRs here).
//
// Nothing here is derived from SageAttention, FlashAttention, xformers, FLA, CK or any vendor bundle.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));

constexpr int TILE = 128;                    // tokens per Veda tile
constexpr int MAX_LIST = 512;                // kept key tiles per (head, query tile) the LDS list can hold (the host declines larger problems)
constexpr int BN = 32;                       // keys per LDS tile
constexpr int MAX_DESC = MAX_LIST * (TILE / BN);   // 32-key LDS tiles one CTA can walk
constexpr int K_STRIDE = 272;                // K row stride in LDS (bytes): 256 + 16 pad -> conflict-free b128 fragment reads
constexpr int V_STRIDE = 80;                 // V^T row stride in LDS (bytes) of a 32-key tile: 64 + 16 pad
constexpr int K_BUF = BN * K_STRIDE;         // bytes of one K tile buffer
constexpr int V_BUF = 128 * V_STRIDE;        // bytes of one V^T tile buffer

__device__ __forceinline__ v8f wmma_bf16(const v4u a, const v4u b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(v8bf, a), __builtin_bit_cast(v8bf, b), c);
}
__device__ __forceinline__ uint32_t xlane16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ float xlane16f(float v) {
    return __builtin_bit_cast(float, xlane16(__builtin_bit_cast(uint32_t, v)));
}
// round-to-nearest-even bf16 (finite values): the conversion Triton's .to(bf16) emits
__device__ __forceinline__ uint32_t rn_bits(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return u + 0x7fffu + ((u >> 16) & 1u);               // the rounded bf16 sits in the upper half
}
// two finite values to a packed bf16 pair, round to nearest even: the upper halves of both rounded words in one v_perm
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    return __builtin_amdgcn_perm(rn_bits(hi), rn_bits(lo), 0x07060302u);
}
// accumulator row map of gfx12: this lane holds the 8 consecutive rows 8 * half .. 8 * half + 7
__device__ __forceinline__ int acc_row(int i, int half) { return i + 8 * half; }
// a 16-byte WMMA operand fragment (8 bf16: this lane half's K slots) from LDS: one ds_read_b128
__device__ __forceinline__ v4u lds_frag(const uint8_t* p) {
    return *reinterpret_cast<const v4u*>(p);
}

// ------------------------------------------------------------------------------------------------
// V^T prepass (as flash_rdna4.hip's, batch 1): Vt[h*128 + d][col], col = g*16 + p holds key g*16 + p (natural order inside the 16-key block, the order
// the P V product has: K slot k of a lane half is the key 8 * half + k of the block).
// ------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void v_transpose_kernel(const uint16_t* __restrict__ V, uint16_t* __restrict__ Vt,
                                                          int H, int Sk, int Sk_pad, int64_t sv_m, int64_t sv_h) {
    __shared__ uint16_t tile[64][128 + 2];
    const int h = blockIdx.y;
    const int key0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 256, row = c >> 4, col = c & 15;
        const int key = key0 + row;
        v4u v = {0u, 0u, 0u, 0u};
        if (key < Sk) v = *reinterpret_cast<const v4u*>(V + (int64_t)key * sv_m + h * sv_h + col * 8);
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
            e[j] = (key0 + g * 16 + p < Sk) ? tile[g * 16 + p][d] : (uint16_t)0;
        }
        v4u o;
        o.x = (uint32_t)e[0] | ((uint32_t)e[1] << 16);
        o.y = (uint32_t)e[2] | ((uint32_t)e[3] << 16);
        o.z = (uint32_t)e[4] | ((uint32_t)e[5] << 16);
        o.w = (uint32_t)e[6] | ((uint32_t)e[7] << 16);
        *reinterpret_cast<v4u*>(Vt + ((int64_t)h * 128 + d) * Sk_pad + key0 + kc * 8) = o;
    }
}

// ------------------------------------------------------------------------------------------------
// P of one 16-key sub-block (accumulator values s, scaled and masked already) against the running maximum m_new, then O^T += V^T P^T. The B operand
// is this lane's own 8 values: the lane holds the accumulator rows 8 * half .. 8 * half + 7 = the keys 8 * half + k of the block, and those are the K
// slots its lane half supplies (register r = keys 2r, 2r + 1 of the half, low half-word first). The A operand reads the same 8 keys of the V^T tile.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void veda_pv(const v8f s, const float m_new, float& lsum, v8f (&o)[8], const uint8_t* vl, const int sub, const int n,
                                        const int half) {
#pragma clang fp contract(off)      // a fused (c * s - m) would round once where the Triton kernel rounds twice
    uint32_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float p0 = __builtin_amdgcn_exp2f(__fsub_rn(s[2 * j], m_new));
        const float p1 = __builtin_amdgcn_exp2f(__fsub_rn(s[2 * j + 1], m_new));
        lsum = __fadd_rn(lsum, p0);
        lsum = __fadd_rn(lsum, p1);
        pk[j] = pack_bf16x2_rn(p0, p1);
    }
    const v4u bfr = (v4u){pk[0], pk[1], pk[2], pk[3]};
    // The V^T fragments are read after P exists. Without this dependency the compiler hoists the 16 LDS reads of both sub-blocks ahead of the S phase.
    int nd = n;
    asm volatile("" : "+v"(nd) : "v"(bfr[0]));
    v4u vf[2];
    vf[0] = lds_frag(vl + nd * V_STRIDE + sub * 32 + half * 16);
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        if (db + 1 < 8) vf[(db + 1) & 1] = lds_frag(vl + ((db + 1) * 16 + nd) * V_STRIDE + sub * 32 + half * 16);
        o[db] = wmma_bf16(vf[db & 1], bfr, o[db]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

// ------------------------------------------------------------------------------------------------
// One 32-key LDS tile whose first key is the absolute slot kbase0; end_c = absolute slot after its last real row (kbase0 + 32 for a full tile).
// Both 16-key sub-blocks are always computed: S^T = K Q^T (K is the A operand, Q^T the B operand: lane column n = query, the lane holds the keys
// 8 * half .. 8 * half + 7 of the sub-block), scaled with a rounded multiply, the ragged tail masked with -inf (a wave-uniform branch around the masks
// only), the maximum over the 32 keys, alpha = exp2(m_old - m_new) rescaling O and l whenever the maximum moved (a multiplication by an alpha of 1 is
// exact, so the wave-uniform skip changes no bit), P = exp2 of a rounded difference rounded to bf16, l = fma(l, alpha, sum of P) with the sum of P taken
// as one sequential fp32 chain over the lane's 16 registers (sub-block 0 first) plus the partner lane half's chain.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void veda_tile_step(const uint8_t* kl, const uint8_t* vl, const int kbase0, const int end_c, const v4u (&qf)[8], v8f (&o)[8],
                                               float& m_run, float& l_run, const float c, const int n, const int half) {
#pragma clang fp contract(off)
    v8f s0 = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f s1 = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        v4u kf[2];
        kf[0] = lds_frag(kl + n * K_STRIDE + half * 16);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (ks + 1 < 8) kf[(ks + 1) & 1] = lds_frag(kl + n * K_STRIDE + (ks + 1) * 32 + half * 16);
            s0 = wmma_bf16(kf[ks & 1], qf[ks], s0);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    {
        v4u kf[2];
        kf[0] = lds_frag(kl + (16 + n) * K_STRIDE + half * 16);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (ks + 1 < 8) kf[(ks + 1) & 1] = lds_frag(kl + (16 + n) * K_STRIDE + (ks + 1) * 32 + half * 16);
            s1 = wmma_bf16(kf[ks & 1], qf[ks], s1);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { s0[i] = __fmul_rn(s0[i], c); s1[i] = __fmul_rn(s1[i], c); }
    if (kbase0 + 32 > end_c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (kbase0 + acc_row(i, half) >= end_c) s0[i] = -INFINITY;
            if (kbase0 + 16 + acc_row(i, half) >= end_c) s1[i] = -INFINITY;
        }
    }
    float mt = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) { mt = fmaxf(mt, s0[i]); mt = fmaxf(mt, s1[i]); }
    mt = fmaxf(mt, xlane16f(mt));
    const float m_new = fmaxf(m_run, mt);
    const float alpha = __builtin_amdgcn_exp2f(__fsub_rn(m_run, m_new));
    if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
        for (int db = 0; db < 8; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[db][i] *= alpha;
    }
    m_run = m_new;
    __builtin_amdgcn_sched_barrier(0);
    float lsum = 0.f;
    veda_pv(s0, m_new, lsum, o, vl, 0, n, half);
    veda_pv(s1, m_new, lsum, o, vl, 1, n, half);
    lsum = __fadd_rn(lsum, xlane16f(lsum));                    // the row sum over both lane halves (l is a row total in both halves)
    l_run = __builtin_fmaf(l_run, alpha, lsum);
    // keep the 16 PV WMMAs in front of the next tile's LDS stores: otherwise the compiler sinks them below the stores while their V^T loads stay above
#pragma unroll
    for (int db = 0; db < 8; ++db) asm volatile("" : "+v"(o[db]));
    __builtin_amdgcn_sched_barrier(0);
}

// ------------------------------------------------------------------------------------------------
// Sparse flash forward. Grid: n_tiles * H CTAs (groups of HG heads sweep the query tiles together, last query tile first).
// LDS: K tiles (2 x 32 rows), V^T tiles (2 x 128 rows), then the list of 32-key LDS tiles of the CTA (first key slot | real rows << 16) and its length.
// ------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1) __attribute__((amdgpu_waves_per_eu(1, 4)))
void veda_fwd_kernel(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                     uint16_t* __restrict__ O, const int32_t* __restrict__ Index, const int32_t* __restrict__ Count,
                     const int32_t* __restrict__ Valid, int H, int n_tiles, int Sk_pad, int HG,
                     int64_t s_m, int64_t i_h, int64_t i_q, float c) {
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    uint8_t* Kl = smem;
    uint8_t* Vl = smem + 2 * K_BUF;
    int32_t* s_desc = reinterpret_cast<int32_t*>(smem + 2 * K_BUF + 2 * V_BUF);   // MAX_DESC descriptors and the count
    int32_t* s_stage = reinterpret_cast<int32_t*>(Kl + K_BUF);                     // K buffer 1 is free until the first tile has been computed

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, n = lane & 15, half = lane >> 4;
    const int grp = blockIdx.x / (n_tiles * HG);
    const int rem = blockIdx.x - grp * (n_tiles * HG);
    const int hg = min(HG, H - grp * HG);
    const int qrev = rem / hg;
    const int qtile = n_tiles - 1 - qrev;
    const int h = grp * HG + (rem - qrev * hg);
    const int q0 = qtile * TILE + wave * 16;
    const int n_sel = min((int)Count[h * n_tiles + qtile], MAX_LIST);

    // ---- the kept key tiles (id | real rows << 16) -> LDS staging, issued before the Q^T loads so the two latencies overlap
    const int32_t* idx = Index + (int64_t)h * i_h + (int64_t)qtile * i_q;
    for (int i = tid; i < n_sel; i += 256) {
        const int t = idx[i];
        s_stage[i] = t | (Valid[t] << 16);
    }

    // ---- Q^T fragments (B operand of S^T = K Q^T): lane column n = query; k-step ks of this lane half = the 8 d of 16*ks + 8*half, in VGPRs for the
    // whole loop
    v4u qf[8];
    {
        const v4u* qp = reinterpret_cast<const v4u*>(Q + (int64_t)(q0 + n) * s_m + h * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qf[ks] = qp[2 * ks + half];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) asm volatile("" ::"v"(qf[ks]));
    }
    v8f o[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o[db] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run = -1e30f, l_run = 0.f;      // finite initial maximum: a fully masked tile (all -inf) must not make (-inf) - (-inf) = NaN in the exponent

    __syncthreads();   // the staged list is visible
    // ---- wave 0 expands it, in list order, into the 32-key LDS tiles that hold real rows (an inclusive scan over the 32 key tiles of a chunk)
    if (wave == 0) {
        int base = 0;
        for (int c0 = 0; c0 < n_sel; c0 += 32) {
            const int i = c0 + lane;
            int t = 0, valid = 0;
            if (i < n_sel) { const int e = s_stage[i]; t = e & 0xffff; valid = e >> 16; }
            const int cnt = (valid + 31) >> 5;
            int scan = cnt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int v = __shfl_up(scan, d, 32);
                if (lane >= d) scan += v;
            }
            const int first = base + scan - cnt;
            for (int j = 0; j < cnt; ++j) s_desc[first + j] = (t * TILE + 32 * j) | (min(valid - 32 * j, 32) << 16);
            base += __shfl(scan, 31, 32);
        }
        if (lane == 0) s_desc[MAX_DESC] = base;
    }
    __syncthreads();
    const int nt = __builtin_amdgcn_readfirstlane(s_desc[MAX_DESC]);      // 32-key LDS tiles of this CTA

    // ---- loop-invariant per-thread offsets of the K / V^T prefetch (global, bytes) and of its LDS stores
    const char* const kb = reinterpret_cast<const char*>(K + h * 128);
    const char* const vb = reinterpret_cast<const char*>(Vt + ((int64_t)h * 128) * Sk_pad);
    uint32_t koff[2], voff[2], kst[2], vst[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int cc = tid + i * 256, row = cc >> 4, col = cc & 15;      // K: 32 rows x 16 chunks of 16 B
        koff[i] = (uint32_t)((int64_t)row * s_m * 2 + col * 16);
        kst[i] = (uint32_t)(row * K_STRIDE + col * 16);
        const int d = cc >> 2, kc = cc & 3;                              // V^T: 128 d-rows x 4 chunks of 16 B
        voff[i] = (uint32_t)(((int64_t)d * Sk_pad + kc * 8) * 2);
        vst[i] = (uint32_t)(d * V_STRIDE + kc * 16);
    }
    v4u kr[2], vr[2];
    int d_c = 0, d_nx = 0;
    if (nt > 0) {
        d_c = __builtin_amdgcn_readfirstlane(s_desc[0]);
        if (nt > 1) d_nx = __builtin_amdgcn_readfirstlane(s_desc[1]);
        const int key0 = d_c & 0xffff;
        const char* kp = kb + (int64_t)key0 * (s_m * 2);
        const char* vp = vb + (int64_t)key0 * 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            kr[i] = *reinterpret_cast<const v4u*>(kp + koff[i]);
            vr[i] = *reinterpret_cast<const v4u*>(vp + voff[i]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<v4u*>(Kl + kst[i]) = kr[i];
            *reinterpret_cast<v4u*>(Vl + vst[i]) = vr[i];
        }
    }
    __syncthreads();

    for (int kt = 0; kt < nt; ++kt) {
        const int buf = kt & 1;
        const bool has_next = (kt + 1 < nt);
        if (has_next) {
            const int key0 = d_nx & 0xffff;
            const char* kp = kb + (int64_t)key0 * (s_m * 2);
            const char* vp = vb + (int64_t)key0 * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                kr[i] = *reinterpret_cast<const v4u*>(kp + koff[i]);
                vr[i] = *reinterpret_cast<const v4u*>(vp + voff[i]);
            }
        }
        // the descriptor of LDS tile kt + 2 is read now and used two iterations later
        const int d_nn = (kt + 2 < nt) ? __builtin_amdgcn_readfirstlane(s_desc[kt + 2]) : 0;
        const int kbase0 = d_c & 0xffff;
        const int end_c = kbase0 + (d_c >> 16);
        veda_tile_step(Kl + buf * K_BUF, Vl + buf * V_BUF, kbase0, end_c, qf, o, m_run, l_run, c, n, half);
        if (has_next) {
            uint8_t* kd = Kl + (buf ^ 1) * K_BUF;
            uint8_t* vd = Vl + (buf ^ 1) * V_BUF;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                *reinterpret_cast<v4u*>(kd + kst[i]) = kr[i];
                *reinterpret_cast<v4u*>(vd + vst[i]) = vr[i];
            }
        }
        d_c = d_nx; d_nx = d_nn;
        __syncthreads();
    }

    // ---------------- epilogue: O = O^T / l (the IEEE quotient, not a reciprocal product; a query tile that kept nothing divides by 1).
    // The accumulator o[db] holds d = 16*db + 8*half + i of query n: eight consecutive d, one 16-byte store.
    uint16_t* op = O + (int64_t)(q0 + n) * s_m + h * 128;
    const float l_div = l_run > 0.f ? l_run : 1.0f;
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        v4u w;
        w.x = pack_bf16x2_rn(o[db][0] / l_div, o[db][1] / l_div);
        w.y = pack_bf16x2_rn(o[db][2] / l_div, o[db][3] / l_div);
        w.z = pack_bf16x2_rn(o[db][4] / l_div, o[db][5] / l_div);
        w.w = pack_bf16x2_rn(o[db][6] / l_div, o[db][7] / l_div);
        *reinterpret_cast<v4u*>(op + 16 * db + 8 * half) = w;
    }
}

// ------------------------------------------------------------------------------------------------
// Host entry point (the extension module binds veda_fwd_raw). vt_scratch must hold H*128*slots bf16, slots = n_tiles*128.
// All of q/k/v/out are (slots, H, 128) bf16 with row stride s_m = H*128 elements. Returns a hipError_t (0 = success).
// ------------------------------------------------------------------------------------------------
static inline size_t veda_smem_bytes() {
    return (size_t)2 * K_BUF + (size_t)2 * V_BUF + (size_t)(MAX_DESC + 1) * 4;
}

int veda_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch, uintptr_t index, uintptr_t count, uintptr_t valid,
                 int64_t H, int64_t n_tiles, int64_t s_m, int64_t i_h, int64_t i_q, float scale_log2e, int64_t head_group,
                 uintptr_t stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int slots = (int)(n_tiles * TILE);
    hipLaunchKernelGGL((v_transpose_kernel), dim3(slots / 64, (unsigned)H), dim3(256), 0, stream,
                       (const uint16_t*)v, (uint16_t*)vt_scratch, (int)H, slots, slots, s_m, (int64_t)128);
    const unsigned grid_x = (unsigned)(n_tiles * H);
    hipLaunchKernelGGL((veda_fwd_kernel), dim3(grid_x), dim3(256), veda_smem_bytes(), stream,
                       (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)vt_scratch, (uint16_t*)out,
                       (const int32_t*)index, (const int32_t*)count, (const int32_t*)valid, (int)H, (int)n_tiles, slots,
                       (int)(head_group < 1 ? 1 : head_group), s_m, i_h, i_q, scale_log2e);
    return (int)hipGetLastError();
}
