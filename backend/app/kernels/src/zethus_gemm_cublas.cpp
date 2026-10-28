// cuBLAS GEMM runner for the zethus-core CUDA backend plugin (native/backends/cuda).
//
// Row-major C = alpha * op(A) * op(B) + beta * C, as the plugin ABI defines it, becomes one call to
// cublasGemmEx (batch == 1) or cublasGemmStridedBatchedEx (batch > 1) on the column-major interface, with
// the operands swapped by backend::to_column_major. C is read and written in place.
//
// The combinations are the ones the cuBLAS reference lists for cublasGemmEx: float32, float64, float16 and
// bfloat16 inputs accumulating in float32 (with a float16/bfloat16 or float32 output), and int8 inputs with
// an int32 output. Anything else is reported as unsupported by name and never rerouted. Float16 *compute*
// (accumulating in half precision) is deliberately not offered, as in the other vendor plugins.
//
// STATUS: this runner has been compiled against in-tree declarations only (the machine that wrote it has
// no CUDA toolkit and no NVIDIA device). It has never been compiled against NVIDIA's headers and never run.
// cuBLAS is stricter than rocBLAS about int8 shapes (m, k and the leading dimensions of the int8 operands
// are expected to be multiples of four); a shape it refuses comes back as UNSUPPORTED with cuBLAS's own
// status, never as a wrong answer.
//
// It reaches cuBLAS through the function table in zethus/cuda/vendor.hpp, resolved at run time on the first
// context; nothing is linked against the vendor import libraries.
#include <optional>

#include "zethus/backend/gemm.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

using backend::ColumnMajorGemm;
using backend::ColumnMajorOperands;
using backend::GemmImplInfo;
using backend::GemmOperands;
using backend::GemmProblem;

constexpr const char* kImplementationName = "cublas_gemm_ex";

std::optional<cudaDataType> to_cuda_type(DType t) noexcept {
  switch (t) {
    case DType::F32: return CUDA_R_32F;
    case DType::F64: return CUDA_R_64F;
    case DType::F16: return CUDA_R_16F;
    case DType::BF16: return CUDA_R_16BF;
    case DType::I8: return CUDA_R_8I;
    case DType::I32: return CUDA_R_32I;
    default: return std::nullopt;
  }
}

std::optional<cublasComputeType_t> to_cublas_compute(DType t) noexcept {
  switch (t) {
    case DType::F32: return CUBLAS_COMPUTE_32F;
    case DType::F64: return CUBLAS_COMPUTE_64F;
    case DType::I32: return CUBLAS_COMPUTE_32I;
    default: return std::nullopt;
  }
}

cublasOperation_t to_cublas_op(bool transposed) noexcept { return transposed ? CUBLAS_OP_T : CUBLAS_OP_N; }

class CublasGemmRunner final : public backend::GemmRunner {
 public:
  CublasGemmRunner() {
    info_.name = kImplementationName;
    info_.library = "cublas";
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
    // cuBLAS takes plain int dimensions: a larger one is refused, not truncated. Batch strides are 64-bit.
    return backend::check_int32_dimensions(p, kImplementationName);
  }

  Status run(backend::DeviceContext& base, const GemmProblem& p, const GemmOperands& operands) override {
    if (Status ok = supports(p); !ok.ok()) return ok;  // the adapter asked already; a direct caller might not have

    auto& ctx = static_cast<CudaContext&>(base);
    auto lib = ctx.cublas();
    if (!lib) return std::move(lib).take_error();
    const CublasApi& api = *lib.value().api;
    const cublasHandle_t handle = lib.value().handle;

    auto alpha = backend::encode_scalar(p.alpha, p.compute_type);
    if (!alpha) return std::move(alpha).take_error();
    auto beta = backend::encode_scalar(p.beta, p.compute_type);
    if (!beta) return std::move(beta).take_error();

    const ColumnMajorGemm g = backend::to_column_major(p);
    const ColumnMajorOperands o = backend::to_column_major(operands);
    const auto first_type = to_cuda_type(g.first_type);
    const auto second_type = to_cuda_type(g.second_type);
    const auto c_type = to_cuda_type(g.c_type);
    const auto compute_type = to_cublas_compute(g.compute_type);
    if (!first_type || !second_type || !c_type || !compute_type) {
      return make_error(Errc::Internal, strf("%s: a listed combination has no cuBLAS data type", kImplementationName));
    }

    const int m = static_cast<int>(g.m);
    const int n = static_cast<int>(g.n);
    const int k = static_cast<int>(g.k);
    const int ld_first = static_cast<int>(g.ld_first);
    const int ld_second = static_cast<int>(g.ld_second);
    const int ldc = static_cast<int>(g.ldc);

    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    const char* entry_point = "cublasGemmEx";
    if (g.batch == 1) {
      status = api.gemm_ex(handle, to_cublas_op(g.trans_first), to_cublas_op(g.trans_second), m, n, k, alpha.value().data(),
                           o.first, *first_type, ld_first, o.second, *second_type, ld_second, beta.value().data(), o.c,
                           *c_type, ldc, *compute_type, CUBLAS_GEMM_DEFAULT);
    } else {
      entry_point = "cublasGemmStridedBatchedEx";
      status = api.gemm_strided_batched_ex(
          handle, to_cublas_op(g.trans_first), to_cublas_op(g.trans_second), m, n, k, alpha.value().data(), o.first,
          *first_type, ld_first, static_cast<long long>(g.stride_first), o.second, *second_type, ld_second,
          static_cast<long long>(g.stride_second), beta.value().data(), o.c, *c_type, ldc,
          static_cast<long long>(g.stride_c), static_cast<int>(g.batch), *compute_type, CUBLAS_GEMM_DEFAULT);
    }
    if (status != CUBLAS_STATUS_SUCCESS) return cublas_failure(api, status, entry_point);
    return {};
  }

 private:
  GemmImplInfo info_;
};

}  // namespace

std::unique_ptr<backend::GemmRunner> make_cublas_gemm_runner() { return std::make_unique<CublasGemmRunner>(); }

}  // namespace zethus::cuda
