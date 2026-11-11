#include <pybind11/pybind11.h>
#include <cstdint>

void wmma_frag_raw(uintptr_t a, uintptr_t b, uintptr_t c, uintptr_t d);
void quant_rowwise_raw(uintptr_t x, uintptr_t q, uintptr_t scale, int64_t M, int64_t K);
void gemm_int8_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws,
                   int64_t M, int64_t N, int64_t K);
void mma_peak_raw(uintptr_t a, uintptr_t out, int64_t blocks, int64_t warps, int64_t ilp, int64_t iters);
void gemm_cfg_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws,
                  int64_t M, int64_t N, int64_t K, int64_t mt, int64_t warps);
void gemm_argon_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws,
                    int64_t M, int64_t N, int64_t K);
void gemm_argon_v2_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws,
                       int64_t M, int64_t N, int64_t K, int64_t mode);
int64_t gemm_argon_v2_epi_raw(uintptr_t a, uintptr_t w, uintptr_t c, uintptr_t xs, uintptr_t ws, uintptr_t bias,
                              int64_t M, int64_t N, int64_t K, int64_t mode, int64_t epi, uintptr_t stream);
int fa_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch,
               int64_t B, int64_t H, int64_t Sq, int64_t Sk,
               int64_t sq_b, int64_t sq_m, int64_t sq_h, int64_t sk_b, int64_t sk_m, int64_t sk_h,
               int64_t sv_b, int64_t sv_m, int64_t sv_h, int64_t so_b, int64_t so_m, int64_t so_h,
               float scale_log2e, int64_t head_group, uintptr_t stream_ptr);

extern "C" {
void fused_qknorm_rope_quant_int8_raw(
    uintptr_t x_in, uintptr_t norm_w, uintptr_t rope_cs,
    uintptr_t out_i8, uintptr_t out_scale,
    int64_t B, int64_t N_tokens, float eps, uintptr_t stream);
void sage2_rdna3_iu8_attn_raw(
    uintptr_t q_i8, uintptr_t q_scale,
    uintptr_t k_i8, uintptr_t k_scale,
    uintptr_t vt_i8, uintptr_t v_scale,
    uintptr_t out, int64_t batch_heads, int64_t N_q, int64_t N_kv, int64_t head_dim,
    float sm_scale, uintptr_t stream);
}

PYBIND11_MODULE(zethus_wmma, m) {
    m.doc() = "from-scratch RDNA3 int8 WMMA kernels";
    m.def("frag_raw", &wmma_frag_raw);
    m.def("quant_rowwise", &quant_rowwise_raw);
    m.def("gemm_int8", &gemm_int8_raw);
    m.def("mma_peak", &mma_peak_raw);
    m.def("gemm_cfg", &gemm_cfg_raw);
    m.def("gemm_argon", &gemm_argon_raw);
    m.def("gemm_argon_v2", &gemm_argon_v2_raw);
    m.def("gemm_argon_v2_epi", &gemm_argon_v2_epi_raw);
    m.def("fused_qknorm_rope_quant_int8", &fused_qknorm_rope_quant_int8_raw);
    m.def("sage2_rdna3_iu8_attn", &sage2_rdna3_iu8_attn_raw);
    m.def("fa_fwd", &fa_fwd_raw);
}