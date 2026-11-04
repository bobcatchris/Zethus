// hipBLAS GEMM runner for the zethus-core HIP backend plugin (native/backends/hip).
//
// The same row-major product as the rocBLAS runner, through hipBLAS's hipDataType / hipblasComputeType_t
// interface: hipblasGemmEx for batch == 1 and hipblasGemmStridedBatchedEx for batch > 1, on the column-major
// interface with the operands swapped by backend::to_column_major. hipBLAS 2.x (ROCm 6.x) names those entry
// points *_v2 (hipblasGemmEx_v2, hipblasGemmStridedBatchedEx_v2); hipBLAS 3.x (ROCm 7.x) dropped the suffix
// (zethus/hip/vendor.hpp picks the names by the header's major version). hipBLAS has no separate D operand;
// C is read and written in place.
//
// The combinations are the ones hipBLAS documents for GemmEx on its rocBLAS backend. Anything else is
// reported as unsupported by name and never rerouted. Half-precision products accumulate in float32.
//
// Compiled into the plugin only when the HIP backend is enabled (ZETHUS_ENABLE_HIP). hipBLAS is reached
// through the function table in zethus/hip/vendor.hpp, resolved at run time on the first context.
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

constexpr const char* kImplementationName = "hipblas_gemm_ex";

std::optional<hipDataType> to_hip_type(DType t) noexcept {
  switch (t) {
    case DType::F32: return HIP_R_32F;
    case DType::F64: return HIP_R_64F;
    case DType::F16: return HIP_R_16F;
    case DType::BF16: return HIP_R_16BF;
    case DType::I8: return HIP_R_8I;
    case DType::I32: return HIP_R_32I;
    default: return std::nullopt;
  }
}

std::optional<hipblasComputeType_t> to_hipblas_compute(DType t) noexcept {
  switch (t) {
    case DType::F32: return HIPBLAS_COMPUTE_32F;
    case DType::F64: return HIPBLAS_COMPUTE_64F;
    case DType::I32: return HIPBLAS_COMPUTE_32I;
    default: return std::nullopt;
  }
}

hipblasOperation_t to_hipblas_op(bool transposed) noexcept { return transposed ? HIPBLAS_OP_T : HIPBLAS_OP_N; }

class HipblasGemmRunner final : public backend::GemmRunner {
 public:
  HipblasGemmRunner() {
    info_.name = kImplementationName;
    info_.library = "hipblas";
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
    // hipBLAS takes plain int dimensions: a larger one is refused, not truncated.
    return backend::check_int32_dimensions(p, kImplementationName);
  }

  Status run(backend::DeviceContext& base, const GemmProblem& p, const GemmOperands& operands) override {
    if (Status ok = supports(p); !ok.ok()) return ok;  // the adapter asked already; a direct caller might not have

    auto& ctx = static_cast<HipContext&>(base);
    auto lib = ctx.hipblas();
    if (!lib) return std::move(lib).take_error();
    const HipblasApi& api = *lib.value().api;
    const hipblasHandle_t handle = lib.value().handle;

    auto alpha = backend::encode_scalar(p.alpha, p.compute_type);
    if (!alpha) return std::move(alpha).take_error();
    auto beta = backend::encode_scalar(p.beta, p.compute_type);
    if (!beta) return std::move(beta).take_error();

    const ColumnMajorGemm g = backend::to_column_major(p);
    const ColumnMajorOperands o = backend::to_column_major(operands);
    const auto first_type = to_hip_type(g.first_type);
    const auto second_type = to_hip_type(g.second_type);
    const auto c_type = to_hip_type(g.c_type);
    const auto compute_type = to_hipblas_compute(g.compute_type);
    if (!first_type || !second_type || !c_type || !compute_type) {
      return make_error(Errc::Internal, strf("%s: a listed combination has no hipBLAS data type", kImplementationName));
    }

    const int m = static_cast<int>(g.m);
    const int n = static_cast<int>(g.n);
    const int k = static_cast<int>(g.k);
    const int ld_first = static_cast<int>(g.ld_first);
    const int ld_second = static_cast<int>(g.ld_second);
    const int ldc = static_cast<int>(g.ldc);

    hipblasStatus_t status = HIPBLAS_STATUS_SUCCESS;
    const char* entry_point = kHipblasGemmExSymbol;
    if (g.batch == 1) {
      status = api.gemm_ex(handle, to_hipblas_op(g.trans_first), to_hipblas_op(g.trans_second), m, n, k, alpha.value().data(),
                           o.first, *first_type, ld_first, o.second, *second_type, ld_second, beta.value().data(), o.c,
                           *c_type, ldc, *compute_type, HIPBLAS_GEMM_DEFAULT);
    } else {
      entry_point = kHipblasGemmStridedBatchedExSymbol;
      status = api.gemm_strided_batched_ex(
          handle, to_hipblas_op(g.trans_first), to_hipblas_op(g.trans_second), m, n, k, alpha.value().data(), o.first,
          *first_type, ld_first, static_cast<hipblasStride>(g.stride_first), o.second, *second_type, ld_second,
          static_cast<hipblasStride>(g.stride_second), beta.value().data(), o.c, *c_type, ldc,
          static_cast<hipblasStride>(g.stride_c), static_cast<int>(g.batch), *compute_type, HIPBLAS_GEMM_DEFAULT);
    }
    if (status != HIPBLAS_STATUS_SUCCESS) return hipblas_failure(api, status, entry_point);
    return {};
  }

 private:
  GemmImplInfo info_;
};

}  // namespace

std::unique_ptr<backend::GemmRunner> make_hipblas_gemm_runner() { return std::make_unique<HipblasGemmRunner>(); }

}  // namespace zethus::hip
