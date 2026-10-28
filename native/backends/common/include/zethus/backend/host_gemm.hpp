// A plain host implementation of the column-major BLAS GEMM the vendor libraries provide, for the mock
// backend and for nothing else. It is deliberately simple (a triple loop in double, or in exact 64-bit
// integers) and deliberately written as the column-major call, so the operand swap in to_column_major
// is exercised by the mock the same way it is by a vendor library.
//
// Types handled: F32, F64, F16 and BF16 floating storage with F32 or F64 compute; I8 x I8 -> I32 with
// I32 compute. Floating products accumulate in double (more precise than a GPU's float accumulator;
// the conformance tests choose data for which both are exact).
#pragma once

#include <span>

#include "zethus/backend/gemm.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

// The combinations host_gemm_colmajor can run.
std::span<const GemmCombo> host_gemm_combos() noexcept;

// True when host_gemm_colmajor can run this combination.
bool host_gemm_supports(const GemmCombo& combo) noexcept;

Status host_gemm_colmajor(const ColumnMajorGemm& call, const ColumnMajorOperands& operands);

}  // namespace zethus::backend
