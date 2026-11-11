#include <pybind11/pybind11.h>
#include <cstdint>

int vsa_fwd_raw(uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t vt_scratch, uintptr_t index, uintptr_t count, uintptr_t valid,
                int64_t H, int64_t n_rows, int64_t row_offset, int64_t slots, int64_t width, int64_t s_m, int64_t i_h, int64_t i_q,
                float scale_log2e, int64_t head_group, int64_t vt_ready, uintptr_t stream_ptr);

PYBIND11_MODULE(zethus_vsa, m) {
    m.doc() = "from-scratch RDNA3 block-sparse (VSA) bf16 attention";
    m.def("vsa_fwd", &vsa_fwd_raw);
}
