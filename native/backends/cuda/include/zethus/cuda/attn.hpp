// The device half of the CUDA plugin's attention operations (ABI 1.4): the plugin's own kernels (zethus_attn_kernels.cu, compiled into
// their own device image with -fmad=false) launched on a context's stream.
//
// The kernel source carries the arithmetic; native/backends/common/src/host_attn.cpp carries the reference it is judged against.
// Separate code from the HIP plugin's runner of the same role on purpose: the two plugins share the ABI and the reference, and nothing else.
#pragma once

#include <cstdint>

#include "zethus/backend/attn.hpp"
#include "zethus/cuda/cuda_context.hpp"

namespace zethus::cuda {

class CudaAttnRunner final {
 public:
  // Enqueues the dense flash forward over `batch` sequences: one launch, no host synchronisation. The vt_scratch buffer the ABI hands every
  // backend is not read or written (V is read through ldmatrix.trans); it is validated as a pointer only.
  Status flash(CudaContext& ctx, const backend::AttnGeometry& geometry, const backend::AttnTensors& tensors, const void* vt_scratch);
};

}  // namespace zethus::cuda
