// Host-side model of a GEMM request: validation of the C descriptor, byte extents of the three
// operands, and the mapping of the row-major problem onto the column-major BLAS interface the vendor
// libraries expose.
//
// Row-major problem (the ABI's definition, see zethus/abi/backend.h):
//
//   C[m x n] = alpha * op(A)[m x k] * op(B)[k x n] + beta * C
//
// Nothing in here touches a device or a vendor library, so every plugin can answer gemm_check from it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

struct GemmCombo {
  DType a{DType::Invalid};
  DType b{DType::Invalid};
  DType c{DType::Invalid};
  DType compute{DType::Invalid};
  constexpr bool operator==(const GemmCombo&) const noexcept = default;
};

// What an implementation says about itself, statically.
struct GemmImplInfo {
  std::string name;     // "rocblas_gemm_ex"
  std::string library;  // "rocblas"
  bool strided_batch{true};
  std::vector<GemmCombo> combos;  // at most ZETHUS_GEMM_MAX_COMBOS
};

// A validated request. Every field has been range-checked against the ABI rules; nothing here says
// that a particular implementation supports it.
struct GemmProblem {
  std::int64_t m{0}, n{0}, k{0}, batch{1};
  bool trans_a{false}, trans_b{false};
  DType a_type{DType::Invalid}, b_type{DType::Invalid}, c_type{DType::Invalid}, compute_type{DType::Invalid};
  std::int64_t lda{0}, ldb{0}, ldc{0};
  std::int64_t stride_a{0}, stride_b{0}, stride_c{0};  // meaningful only when batch > 1
  double alpha{1.0}, beta{0.0};
  std::string implementation;  // the name the caller asked for; empty means "first that supports it"
};

// Minimum extent of one operand, in elements and in bytes: the span from its first element to one
// past its last, including leading-dimension padding and batch strides.
struct Extent {
  std::uint64_t elements{0};
  std::uint64_t bytes{0};
};

struct GemmExtents {
  Extent a, b, c;
};

bool is_integer_dtype(DType t) noexcept;
bool is_floating_dtype(DType t) noexcept;

// Checks a descriptor against the ABI rules (see zethus_gemm_desc). Failure is always
// ZETHUS_ERROR_INVALID_ARGUMENT with a message that names the offending field.
Result<GemmProblem> validate_gemm_desc(const zethus_gemm_desc* desc);

// Extents of A, B and C, all overflow checked. Fails with InvalidArgument when one does not fit in 64
// bits.
Result<GemmExtents> gemm_extents(const GemmProblem& problem);

// "F16 x F16 -> F32 (compute F32), m=64 n=32 k=16 batch=1, transA=0 transB=1"
std::string describe_problem(const GemmProblem& problem);

bool combo_listed(const GemmImplInfo& info, const GemmProblem& problem) noexcept;

// Unsupported unless the problem's type combination is one of info's combos. The message names the
// implementation and the four types.
Status check_combo(const GemmImplInfo& info, const GemmProblem& problem);

// Unsupported when m, n, k, batch or a leading dimension does not fit the 32-bit integers the BLAS
// interfaces take. `api` names the vendor entry point for the message.
Status check_int32_dimensions(const GemmProblem& problem, const char* api);

// --------------------------------------------------------------------------- column-major mapping

// The same product as a column-major BLAS call. A row-major matrix with leading dimension ld is the
// column-major matrix of the transposed shape with the same ld, and (A*B)^T = B^T * A^T, so the call
// multiplies B by A:
//
//   first  = B, op trans_b,  m_blas = n
//   second = A, op trans_a,  n_blas = m
//
// This is the only place that swap is written down; the vendor runners and the host reference backend
// all go through it.
struct ColumnMajorGemm {
  bool trans_first{false}, trans_second{false};
  std::int64_t m{0}, n{0}, k{0}, batch{1};
  DType first_type{DType::Invalid}, second_type{DType::Invalid}, c_type{DType::Invalid},
      compute_type{DType::Invalid};
  std::int64_t ld_first{0}, ld_second{0}, ldc{0};
  std::int64_t stride_first{0}, stride_second{0}, stride_c{0};
  double alpha{1.0}, beta{0.0};
};

ColumnMajorGemm to_column_major(const GemmProblem& problem) noexcept;

// Device (or host) addresses of the operands, offsets already applied and extents already checked.
struct GemmOperands {
  const void* a{nullptr};
  const void* b{nullptr};
  void* c{nullptr};
};

struct ColumnMajorOperands {
  const void* first{nullptr};   // B
  const void* second{nullptr};  // A
  void* c{nullptr};
};

ColumnMajorOperands to_column_major(const GemmOperands& operands) noexcept;

// The bytes a BLAS call reads through its `const void* alpha` / `beta` pointer. The pointee type follows
// the compute type: F32 -> float, F64 -> double, F16 -> the 16-bit half, I32 -> int32_t.
struct ScalarBlob {
  alignas(8) unsigned char bytes[8]{};
  std::size_t size{0};
  const void* data() const noexcept { return bytes; }
};

// Encodes a scalar for the given compute type. The scalar has already been validated (finite; integral
// and inside the int32 range for an integer compute type). A compute type the BLAS interfaces have no
// scalar for is Unsupported.
Result<ScalarBlob> encode_scalar(double value, DType compute_type);

}  // namespace zethus::backend
