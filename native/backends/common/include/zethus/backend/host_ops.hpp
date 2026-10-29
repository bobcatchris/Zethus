// The ABI's operations as plain host code: the reference every device implementation is held to.
//
// Each operation reads its tensors a row at a time into float32, does the arithmetic of the definition in
// zethus/abi/backend.h in float32 (row sums in double), and rounds each result once to the output type.
// There is no vectorisation trick and no fusion; it is meant to be read. The mock backend serves it, and the
// block-level tests run on it before any device is involved. CONV (ABI 1.2) sums its window in double and
// splits the output positions over a few threads when the work is large; each output element is still one
// fixed-order sum, so the result does not depend on the threads. TILE_SCORES (ABI 1.7) is the Veda predictor's own
// host computation (zethus/veda/predictor.hpp, float32 sums in index order), so the operation has one definition.
#pragma once

#include "zethus/backend/ops.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

// F32, BF16 and F16 are the types the host reference stores tensors in.
bool host_ops_dtype_supported(DType type) noexcept;

// Unsupported (with the reason) unless the problem's dtypes are ones the host reference stores. Extents are
// not limited: the host reference indexes with 64 bits.
Status host_ops_supports(const OpProblem& problem);

// Runs the operation. The operands have been validated against op_buffers(): right count, extents inside
// their buffers, no overlap other than the permitted exact alias.
Status host_op_run(const OpProblem& problem, const OpOperands& operands);

}  // namespace zethus::backend
