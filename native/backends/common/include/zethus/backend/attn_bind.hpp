// The bridge between an ABI 1.4 operation descriptor and the attention contract the kernels and the host reference
// are written against: every backend that runs the two attention operations maps a validated OpProblem through here,
// so none of them re-derives the layout or the strides.
#pragma once

#include <cstdint>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/ops.hpp"

namespace zethus::backend {

// The attention geometry a validated descriptor describes. VEDA_SPARSE_ATTN is self attention over one sequence, so
// its key rows are its own rows and its batch is 1; FLASH_ATTN carries both. A head_group of 0 (the ABI's "the
// backend chooses") becomes 1, which is always valid.
AttnGeometry attn_geometry_of(const OpProblem& p);

// The tensors an op_run call names, in the ABI's buffer order q, k, v, out, vt_scratch, index, count, valid. The dense
// forward has no tables, so index, count and valid stay null for it.
AttnTensors attn_tensors_of(const OpOperands& o);

// The elements of the vt_scratch buffer the geometry needs (the ABI's fifth buffer).
std::uint64_t attn_scratch_elements(const OpProblem& p);

}  // namespace zethus::backend
