// _diag/wmma_ext/vsa_sparse_rdna3.hip
// VSA block-sparse bf16 attention forward for RDNA3 (gfx1100), head_dim = 128.
//
// Fork of veda_sparse_rdna3.hip (same measured WMMA fragment layouts, same double-buffered LDS tiles, P^T handed from
// the softmax to the P V product through v_permlanex16 only) with the geometry of models/minimax_h3/vsa/kernel.py:
// one CTA = 8 waves = one 128-query TILE of one head (two 64-row query blocks), the key loop driven by the
// per-(head, query block) lists of 64-row key BLOCK ids that VSA's block_index builds (prefix blocks first, then the
// kept video blocks). block_index builds one list per 128-token tile and repeat_interleaves it over the tile's two
// blocks, so the two query blocks of a tile share one list and one CTA walks it once for 128 queries — twice the
// arithmetic intensity per loaded key byte of a 64-query CTA, which is what the 4-wave version was DRAM-bound at.
// The host only offers the kernel problems where that sharing holds (128-token tiles, even row counts).
//
//   Q, K, V, O : (slots, H, 128) bf16, slots = a whole number of 64-row blocks; the real rows of a block are a prefix
//   Index      : int32 (H, n_rows, width): the first Count[h][r] entries of row (h, r) are the key blocks query
//                block (row_offset + r) keeps (ascending)
//   Valid      : int32 (n_blocks): real rows of every 64-row block; a partially padded block is masked at its last
//                real row, one that is entirely padding never appears in a list
//
// Arithmetic mirrors the Triton kernel's flash scheme (fp32 online softmax in log2 space, bf16 P, fp32 accumulation,
// IEEE division at the end) with the rescale taken every 32 keys instead of every 64: the two kernels are not
// bit-identical, they agree to bf16 rounding (checked by dev_vsa_hip_probe.py). The file must be compiled with
// -ffp-contract=off (build_vsa.ps1 does) so the scaled score and the subtraction round separately, as in Triton.
//
// Nothing here is derived from SageAttention, FlashAttention, xformers, FLA, CK or any vendor bundle.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

constexpr int QB = 64;                       // query rows (and key rows) per block / CTA
constexpr int MAX_LIST = 2048;               // kept key blocks per (head, query block) the LDS staging can hold (K buffer 1: 2176 int32)
constexpr int BN = 32;                       // keys per LDS tile
// The descriptor array sits after the K / V^T buffers in dynamic LDS; its capacity (desc_cap, 2 descriptors per list
// entry) is sized per launch by the host, so the wide dense prefix lists pay for their descriptors only on that launch.
constexpr int K_STRIDE = 272;                // K row stride in LDS (bytes): 256 + 16 pad -> conflict-free b128 fragment reads
constexpr int V_STRIDE = 80;                 // V^T row stride in LDS (bytes) of a 32-key tile: 64 + 16 pad
constexpr int K_BUF = BN * K_STRIDE;         // bytes of one K tile buffer
constexpr int V_BUF = 128 * V_STRIDE;        // bytes of one V^T tile buffer

__device__ __forceinline__ v8f wmma_bf16(const v8u a, const v8u b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}
__device__ __forceinline__ uint32_t xlane16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ float xlane16f(float v) {
    return __builtin_bit_cast(float, xlane16(__builtin_bit_cast(uint32_t, v)));
}
// round-to-nearest-even bf16 (finite values): the conversion Triton's .to(bf16) emits
__device__ __forceinline__ uint16_t f2bf_rn(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t rn_bits(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return u + 0x7fffu + ((u >> 16) & 1u);               // the rounded bf16 sits in the upper half
}
// two finite values to a packed bf16 pair, round to nearest even: the upper halves of both rounded words in one v_perm
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    return __builtin_amdgcn_perm(rn_bits(hi), rn_bits(lo), 0x07060302u);
}
// accumulator row map of gfx1100 (measured by probe_wmma.hip): row = 2*i + half
__device__ __forceinline__ int acc_row(int i, int half) { return 2 * i + half; }
// a 32-byte WMMA operand fragment (16 bf16) from LDS: two ds_read_b128
__device__ __forceinline__ v8u lds_frag(const uint8_t* p) {
    const v4u a0 = *reinterpret_cast<const v4u*>(p);
    const v4u a1 = *reinterpret_cast<const v4u*>(p + 16);
    return (v8u){a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
}

// ------------------------------------------------------------------------------------------------
// V^T prepass (as flash_rdna3.hip's, batch 1): Vt[h*128 + d][col], col = g*16 + p holds key g*16 + p (natural order inside the 16-key block, the order
// the Triton kernel's P V product has).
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
// P of one 16-key sub-block (accumulator values s, scaled and masked already) against the running maximum m_new, then O^T += V^T P^T. The B operand holds
// the 16 keys of the block in natural order: register r = keys (2r, 2r+1) = (P of accumulator row r of the low lane half, P of accumulator row r of the
// high half). Both lane halves hold the same fragment, so the half that owns the first key puts its own value low and the partner's high, the other
// half the reverse (the v_perm selectors sel_e / sel_o).
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void vsa_pv(const v8f s, const float m_new, float& lsum, v8f (&o)[8], const uint8_t* vl, const int sub, const int n,
                                       const uint32_t sel_e, const uint32_t sel_o) {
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
    uint32_t other[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) other[j] = xlane16(pk[j]);
    const v8u bfr = (v8u){__builtin_amdgcn_perm(other[0], pk[0], sel_e), __builtin_amdgcn_perm(other[0], pk[0], sel_o),
                          __builtin_amdgcn_perm(other[1], pk[1], sel_e), __builtin_amdgcn_perm(other[1], pk[1], sel_o),
                          __builtin_amdgcn_perm(other[2], pk[2], sel_e), __builtin_amdgcn_perm(other[2], pk[2], sel_o),
                          __builtin_amdgcn_perm(other[3], pk[3], sel_e), __builtin_amdgcn_perm(other[3], pk[3], sel_o)};
    // The V^T fragments are read after P exists. Without this dependency the compiler hoists the 16 LDS reads of both sub-blocks (128 VGPRs) ahead of
    // the S phase.
    int nd = n;
    asm volatile("" : "+v"(nd) : "v"(bfr[0]));
    v8u vf[2];
    vf[0] = lds_frag(vl + nd * V_STRIDE + sub * 32);
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        if (db + 1 < 8) vf[(db + 1) & 1] = lds_frag(vl + ((db + 1) * 16 + nd) * V_STRIDE + sub * 32);
        o[db] = wmma_bf16(vf[db & 1], bfr, o[db]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

// ------------------------------------------------------------------------------------------------
// One 32-key LDS tile whose first key is the absolute slot kbase0; end_c = absolute slot after its last real row (kbase0 + 32 for a full tile).
// Both 16-key sub-blocks are always computed: S^T = K Q^T (the Triton kernel's operand roles: K is the A operand, Q^T the B operand), scaled with a
// rounded multiply, the ragged tail masked with -inf (a wave-uniform branch around the masks only), the maximum over the 32 keys, alpha = exp2(m_old -
// m_new) rescaling O and l whenever the maximum moved (a multiplication by an alpha of 1 is exact, so the wave-uniform skip changes no bit),
// P = exp2 of a rounded difference rounded to bf16, l = fma(l, alpha, sum of P) with the sum of P taken as one sequential fp32 chain over the lane's 16
// registers (sub-block 0 first) plus the partner lane half's chain.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void vsa_tile_step(const uint8_t* kl, const uint8_t* vl, const int kbase0, const int end_c, const v8u (&qf)[8], v8f (&o)[8],
                                              float& m_run, float& l_run, const float c, const int n, const int half) {
#pragma clang fp contract(off)
    v8f s0 = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    v8f s1 = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        v8u kf[2];
        kf[0] = lds_frag(kl + n * K_STRIDE);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (ks + 1 < 8) kf[(ks + 1) & 1] = lds_frag(kl + n * K_STRIDE + (ks + 1) * 32);
            s0 = wmma_bf16(kf[ks & 1], qf[ks], s0);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    {
        v8u kf[2];
        kf[0] = lds_frag(kl + (16 + n) * K_STRIDE);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (ks + 1 < 8) kf[(ks + 1) & 1] = lds_frag(kl + (16 + n) * K_STRIDE + (ks + 1) * 32);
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
    const uint32_t sel_e = half ? 0x01000504u : 0x05040100u;   // low 16 bits of (own, partner), the partner's first for the high half
    const uint32_t sel_o = half ? 0x03020706u : 0x07060302u;   // high 16 bits of (own, partner)
    float lsum = 0.f;
    vsa_pv(s0, m_new, lsum, o, vl, 0, n, sel_e, sel_o);
    vsa_pv(s1, m_new, lsum, o, vl, 1, n, sel_e, sel_o);
    lsum = __fadd_rn(lsum, xlane16f(lsum));                    // the row sum over both lane halves (l is a row total in both halves)
    l_run = __builtin_fmaf(l_run, alpha, lsum);
    // keep the 16 PV WMMAs in front of the next tile's LDS stores: otherwise the compiler sinks them below the stores while their V^T loads stay above
    // (all 16 fragments, 128 VGPRs, live at once)
#pragma unroll
    for (int db = 0; db < 8; ++db) asm volatile("" : "+v"(o[db]));
    __builtin_amdgcn_sched_barrier(0);
}

// ------------------------------------------------------------------------------------------------
// Sparse flash forward. Grid: (n_rows / 2) * H CTAs (groups of HG heads sweep the query tiles together, last query
// tile first); n_rows counts 64-row blocks and is even, one CTA covering blocks (2t, 2t + 1) through the shared list
// of block row 2t. LDS: K tiles (2 x 32 rows), V^T tiles (2 x 128 rows), then the list of 32-key LDS tiles of the
// CTA (first key slot | real rows << 20) and its length. Descriptors pack the slot in 20 bits (< 2^20 rows).
// ------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1)
void vsa_fwd_kernel(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ Vt,
                    uint16_t* __restrict__ O, const int32_t* __restrict__ Index, const int32_t* __restrict__ Count,
                    const int32_t* __restrict__ Valid, int H, int n_rows, int row_offset, int Sk_pad, int HG,
                    int desc_cap, int64_t s_m, int64_t i_h, int64_t i_q, float c) {
    extern __shared__ __attribute__((aligned(16))) uint8_t smem[];
    uint8_t* Kl = smem;
    uint8_t* Vl = smem + 2 * K_BUF;
    int32_t* s_desc = reinterpret_cast<int32_t*>(smem + 2 * K_BUF + 2 * V_BUF);   // desc_cap descriptors and the count at s_desc[desc_cap]
    int32_t* s_stage = reinterpret_cast<int32_t*>(Kl + K_BUF);                     // K buffer 1 is free until the first tile has been computed

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, n = lane & 15, half = lane >> 4;
    // Grid order measured, not theorised (round 2): this HG head-group sweep (heads fastest, query tiles last-first)
    // beats a head-major order (query tiles of one head consecutive, for Infinity-Cache reuse of its K / V^T tiles)
    // 85.0 ms against 112.2 ms on the two-launch probe — the head-major order camps every WGP on one head's DRAM rows,
    // while the head-group order spreads the resident CTAs over HG heads' address ranges.
    const int n_pairs = n_rows / 2;
    const int grp = blockIdx.x / (n_pairs * HG);
    const int rem = blockIdx.x - grp * (n_pairs * HG);
    const int hg = min(HG, H - grp * HG);
    const int qrev = rem / hg;
    const int qpair = n_pairs - 1 - qrev;
    const int h = grp * HG + (rem - qrev * hg);
    const int qrow = qpair * 2;   // first block row of this tile; its list is the tile's shared list
    const int q0 = (row_offset + qrow) * QB + wave * 16;
    const int n_sel = min((int)Count[h * n_rows + qrow], MAX_LIST);

    // ---- the kept key blocks (id | real rows << 16) -> LDS staging, issued before the Q^T loads so the two latencies overlap
    const int32_t* idx = Index + (int64_t)h * i_h + (int64_t)qrow * i_q;
    for (int i = tid; i < n_sel; i += 256) {
        const int t = idx[i];
        s_stage[i] = t | (Valid[t] << 16);
    }

    // ---- Q^T fragments (B operand of S^T = K Q^T): lane column n = query, 16 consecutive d per fragment, in VGPRs for the whole loop
    v8u qf[8];
    {
        const v4u* qp = reinterpret_cast<const v4u*>(Q + (int64_t)(q0 + n) * s_m + h * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v4u a = qp[2 * ks], bq = qp[2 * ks + 1];
            qf[ks] = (v8u){a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) asm volatile("" ::"v"(qf[ks]));
    }
    v8f o[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o[db] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_run = -1e30f, l_run = 0.f;      // finite initial maximum: a fully masked tile (all -inf) must not make (-inf) - (-inf) = NaN in the exponent

    __syncthreads();   // the staged list is visible
    // ---- wave 0 expands it, in list order, into the 32-key LDS tiles that hold real rows (an inclusive scan over the 32 blocks of a chunk)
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
            for (int j = 0; j < cnt; ++j) s_desc[first + j] = (t * QB + 32 * j) | (min(valid - 32 * j, 32) << 20);
            base += __shfl(scan, 31, 32);
        }
        if (lane == 0) s_desc[desc_cap] = base;
    }
    __syncthreads();
    const int nt = __builtin_amdgcn_readfirstlane(s_desc[desc_cap]);      // 32-key LDS tiles of this CTA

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
        const int key0 = d_c & 0xFFFFF;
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
            const int key0 = d_nx & 0xFFFFF;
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
        const int kbase0 = d_c & 0xFFFFF;
        const int end_c = kbase0 + ((d_c >> 20) & 0x7F);
        vsa_tile_step(Kl + buf * K_BUF, Vl + buf * V_BUF, kbase0, end_c, qf, o, m_run, l_run, c, n, half);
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

    // ---------------- epilogue: O = O^T / l (the IEEE quotient, not a reciprocal product; a query block that kept nothing divides by 1)
    uint16_t* op = O + (int64_t)(q0 + n) * s_m + h * 128;
    const float l_div = l_run > 0.f ? l_run : 1.0f;
#pragma unroll
    for (int db = 0; db < 8; ++db) {
#pragma unroll
        for (int i = 0; i < 8; ++i) op[16 * db + 2 * i + half] = f2bf_rn(o[db][i] / l_div);
    }
}

// ------------------------------------------------------------------------------------------------
// Host entry point (the extension module binds vsa_fwd_raw). vt_scratch must hold H*128*slots bf16, slots = a multiple of 64.
// All of q/k/v/out are (slots, H, 128) bf16 with row stride s_m = H*128 elements. Returns a hipError_t (0 = success).
// ------------------------------------------------------------------------------------------------
static inline size_t vsa_smem_bytes(int width) {
    return (size_t)2 * K_BUF + (size_t)2 * V_BUF + (size_t)(2 * width + 1) * 4;
}

int vsa_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch, uintptr_t index, uintptr_t count, uintptr_t valid,
                int64_t H, int64_t n_rows, int64_t row_offset, int64_t slots, int64_t width, int64_t s_m, int64_t i_h, int64_t i_q,
                float scale_log2e, int64_t head_group, int64_t vt_ready, uintptr_t stream_ptr) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    // vt_ready: the caller shares one V^T buffer between the two launches of an attention call (same V) and the
    // transpose prepass of the first launch already filled it.
    if (!vt_ready)
        hipLaunchKernelGGL((v_transpose_kernel), dim3((unsigned)slots / 64, (unsigned)H), dim3(256), 0, stream,
                           (const uint16_t*)v, (uint16_t*)vt_scratch, (int)H, (int)slots, (int)slots, s_m, (int64_t)128);
    const unsigned grid_x = (unsigned)((n_rows / 2) * H);
    hipLaunchKernelGGL((vsa_fwd_kernel), dim3(grid_x), dim3(256), vsa_smem_bytes((int)width), stream,
                       (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)vt_scratch, (uint16_t*)out,
                       (const int32_t*)index, (const int32_t*)count, (const int32_t*)valid, (int)H, (int)n_rows, (int)row_offset,
                       (int)slots, (int)(head_group < 1 ? 1 : head_group), (int)(2 * width), s_m, i_h, i_q, scale_log2e);
    return (int)hipGetLastError();
}
