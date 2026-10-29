// The device half of the two attention operations: the plugin's own kernels (zethus_attn_entry.hip, compiled into
// their own code object with -ffp-contract=off) launched on a context's stream.
//
// The kernel sources carry the arithmetic; native/backends/common/src/host_attn.cpp carries the reference it is
// judged against; zethus_attn_args.h carries the launch contract both sides share.
#pragma once

#include <cstdint>

#include "zethus/backend/attn.hpp"
#include "zethus/hip/hip_context.hpp"

namespace zethus::hip {

class HipAttnRunner final {
 public:
  // Enqueues the Veda block-sparse forward: the V^T prepass and then the forward over the selection lists. The
  // scratch buffer is bf16 device memory of veda_scratch_elements(geometry).
  Status veda_sparse(HipContext& ctx, const backend::AttnGeometry& geometry, const backend::AttnTensors& tensors, void* vt_scratch);

  // Enqueues the dense flash forward over the whole sequence (batch 1): the V^T prepass and the forward. The
  // scratch buffer is bf16 device memory of flash_scratch_elements(geometry).
  Status flash(HipContext& ctx, const backend::AttnGeometry& geometry, const backend::AttnTensors& tensors, void* vt_scratch);

  // Scratch each operation needs, in elements (bf16), for a geometry.
  static std::int64_t veda_scratch_elements(const backend::AttnGeometry& g) noexcept { return backend::veda_v_transpose_elements(g); }
  static std::int64_t flash_scratch_elements(const backend::AttnGeometry& g) noexcept { return backend::flash_v_transpose_elements(g); }
};

}  // namespace zethus::hip
