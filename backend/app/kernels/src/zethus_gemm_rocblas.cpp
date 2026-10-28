// rocBLAS GEMM runner for the zethus-core HIP backend plugin (native/backends/hip).
//
// Row-major C = alpha * op(A) * op(B) + beta * C, as the plugin ABI defines it, becomes one call to
// rocblas_gemm_ex (batch == 1) or rocblas_gemm_strided_batched_ex (batch > 1) on the column-major
// interface, with the operands swapped by backend::to_column_major. C is also the D operand: the
// product accumulates in place, with identical type and leading dimension.
//
// The combinations below are the ones the rocBLAS documentation lists for gemm_ex. Anything else is
// reported as unsupported by name; it is never routed to another implementation. Float16 *compute*
// (accumulating in half precision) is deliberately not offered: every half-precision product here
// accumulates in float32.
//
// This file is compiled into the plugin only when the HIP backend is enabled (ZETHUS_ENABLE_HIP). It
// reaches rocBLAS through the function table in zethus/hip/vendor.hpp, resolved at run time on the
// first context; nothing is linked against the vendor import libraries.
#include <optional>

#include "zethus/backend/gemm.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::hip {
namespace {

using backend::ColumnMajorGemm;
using backend::ColumnMajorOperands;
using backend::GemmCombo;
using backend::GemmImplInfo;
using backend::GemmOperands;
using backend::GemmProblem;

constexpr const char* kImplementationName = "rocblas_gemm_ex";

std::optional<rocblas_datatype> to_rocblas_type(DType t) noexcept {
  switch (t) {
    case DType::F32: return rocblas_datatype_f32_r;
    case DType::F64: return rocblas_datatype_f64_r;
    case DType::F16: return rocblas_datatype_f16_r;
    case DType::BF16: return rocblas_datatype_bf16_r;
    case DType::I8: return rocblas_datatype_i8_r;
    case DType::I32: return rocblas_datatype_i32_r;
    default: return std::nullopt;
  }
}

rocblas_operation to_rocblas_op(bool transposed) noexcept {
  return transposed ? rocblas_operation_transpose : rocblas_operation_none;
}

class RocblasGemmRunner final : public backend::GemmRunner {
 public:
  RocblasGemmRunner() {
    info_.name = kImplementationName;
    info_.library = "rocblas";
    info_.strided_batch = true;
    info_.combos = {
        {DType::F32, DType::F32, DType::F32, DType::F32},
        {DType::F64, DType::F64, DType::F64, DType::F64},
        {DType::F16, DType::F16, DType::F16, DType::F32},
        {DType::F16, DType::F16, DType::F32, DType::F32},
        {DType::BF16, DType::BF16, DType::BF16, DType::F32},
        {DType::BF16, DType::BF16, DType::F32, DType::F32},
        {DType::I8, DType::I8, DType::I32, DType::I32},
    };
  }

  const GemmImplInfo& info() const noexcept override { return info_; }

  Status supports(const GemmProblem& p) const override {
    if (Status combo = backend::check_combo(info_, p); !combo.ok()) return combo;
    // rocblas_int is 32 bits: a larger dimension is refused, not truncated.
    return backend::check_int32_dimensions(p, kImplementationName);
  }

  Status run(backend::DeviceContext& base, const GemmProblem& p, const GemmOperands& operands) override {
    if (Status ok = supports(p); !ok.ok()) return ok;  // the adapter asked already; a direct caller might not have

    auto& ctx = static_cast<HipContext&>(base);
    auto lib = ctx.rocblas();
    if (!lib) return std::move(lib).take_error();
    const RocblasApi& api = *lib.value().api;
    const rocblas_handle handle = lib.value().handle;

    auto alpha = backend::encode_scalar(p.alpha, p.compute_type);
    if (!alpha) return std::move(alpha).take_error();
    auto beta = backend::encode_scalar(p.beta, p.compute_type);
    if (!beta) return std::move(beta).take_error();

    const ColumnMajorGemm g = backend::to_column_major(p);
    const ColumnMajorOperands o = backend::to_column_major(operands);
    const auto first_type = to_rocblas_type(g.first_type);
    const auto second_type = to_rocblas_type(g.second_type);
    const auto c_type = to_rocblas_type(g.c_type);
    const auto compute_type = to_rocblas_type(g.compute_type);
    if (!first_type || !second_type || !c_type || !compute_type) {
      return make_error(Errc::Internal, strf("%s: a listed combination has no rocBLAS data type", kImplementationName));
    }

    const rocblas_int m = static_cast<rocblas_int>(g.m);
    const rocblas_int n = static_cast<rocblas_int>(g.n);
    const rocblas_int k = static_cast<rocblas_int>(g.k);
    const rocblas_int ld_first = static_cast<rocblas_int>(g.ld_first);
    const rocblas_int ld_second = static_cast<rocblas_int>(g.ld_second);
    const rocblas_int ldc = static_cast<rocblas_int>(g.ldc);

    rocblas_status status = rocblas_status_success;
    const char* entry_point = kImplementationName;
    if (g.batch == 1) {
      status = api.gemm_ex(handle, to_rocblas_op(g.trans_first), to_rocblas_op(g.trans_second), m, n, k, alpha.value().data(),
                           o.first, *first_type, ld_first, o.second, *second_type, ld_second, beta.value().data(), o.c,
                           *c_type, ldc, o.c, *c_type, ldc, *compute_type, rocblas_gemm_algo_standard, 0, 0);
    } else {
      entry_point = "rocblas_gemm_strided_batched_ex";
      status = api.gemm_strided_batched_ex(
          handle, to_rocblas_op(g.trans_first), to_rocblas_op(g.trans_second), m, n, k, alpha.value().data(), o.first,
          *first_type, ld_first, static_cast<rocblas_stride>(g.stride_first), o.second, *second_type, ld_second,
          static_cast<rocblas_stride>(g.stride_second), beta.value().data(), o.c, *c_type, ldc,
          static_cast<rocblas_stride>(g.stride_c), o.c, *c_type, ldc, static_cast<rocblas_stride>(g.stride_c),
          static_cast<rocblas_int>(g.batch), *compute_type, rocblas_gemm_algo_standard, 0, 0);
    }
    if (status != rocblas_status_success) return rocblas_failure(api, status, entry_point);
    return {};
  }

 private:
  GemmImplInfo info_;
};

}  // namespace

std::unique_ptr<backend::GemmRunner> make_rocblas_gemm_runner() { return std::make_unique<RocblasGemmRunner>(); }

}  // namespace zethus::hip
