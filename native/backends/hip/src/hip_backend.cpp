// zethus_backend_hip: the AMD backend plugin (HIP runtime, rocBLAS, hipBLAS).
//
// Static queries (describe, the implementation list, gemm_check, op_check) never load a vendor library. The first
// context_create loads the HIP runtime; the first GEMM on a context loads rocBLAS or hipBLAS; the first operation
// loads the plugin's own device image into the context.
#include <memory>
#include <span>
#include <vector>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/dispatch.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/build_info.hpp"

// ROCBLAS_VERSION_* come in through rocblas.h (zethus/hip/vendor.hpp includes it).
#include <hip/hip_version.h>
#include <hipblas/hipblas-version.h>

namespace zethus::hip {
namespace {

class HipBackend final : public backend::Backend {
 public:
  HipBackend() {
    runners_.push_back(make_rocblas_gemm_runner());  // listed first: an unnamed request takes rocBLAS
    runners_.push_back(make_hipblas_gemm_runner());
    for (const auto& runner : runners_) runner_ptrs_.push_back(runner.get());
    ops_ = make_hip_op_runner_all();  // static: a device image is read the first time a context runs an operation
  }

  backend::BackendInfo describe() const override {
    backend::BackendInfo info;
    info.name = "hip";
    info.vendor = "amd";
    info.version = zethus::build_info::version;
    info.build_libraries = strf("hip %d.%d.%d; rocblas %d.%d.%d; hipblas %d.%d.%d", HIP_VERSION_MAJOR, HIP_VERSION_MINOR,
                                HIP_VERSION_PATCH, ROCBLAS_VERSION_MAJOR, ROCBLAS_VERSION_MINOR, ROCBLAS_VERSION_PATCH,
                                hipblasVersionMajor, hipblasVersionMinor, hipblasVersionPatch);
    info.device = true;
    return info;
  }

  std::span<backend::GemmRunner* const> gemm_runners() const noexcept override {
    return std::span<backend::GemmRunner* const>(runner_ptrs_);
  }

  backend::OpRunner* op_runner() noexcept override { return ops_.get(); }

  // ABI 1.16: every context of this backend answers Context::device_memory() from its own counter (hip_memory.cpp), so the
  // description's ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS is set and the host may ask.
  bool counts_device_memory() const noexcept override { return true; }

  // The copy counters (the side-channel export zethus_backend_copy_stats): every context of this backend counts its copies where it hands
  // them to the driver (hip_context.cpp), so the host may ask any of them.
  Result<backend::CopyStats> copy_stats(backend::DeviceContext& context) override { return context.copy_stats(); }

  Status w4a8_decode(backend::DeviceContext& context, const backend::W4a8DecodeOperands& operands) override {
    W4A8DecodeProblem problem;
    problem.packed = operands.packed;
    problem.scales = operands.scales;
    problem.codebook = operands.codebook;
    problem.out = operands.out;
    problem.out_features = operands.out_features;
    problem.in_features = operands.in_features;
    problem.row_begin = 0;
    problem.row_end = operands.out_features;
    return HipW4A8Runner{}.decode(static_cast<HipContext&>(context), problem);
  }

  Status nvfp4_decode(backend::DeviceContext& context, const backend::Nvfp4DecodeOperands& operands) override {
    Nvfp4DecodeProblem problem;
    problem.packed = operands.packed;
    problem.scales = operands.scales;
    problem.tensor_scale = operands.tensor_scale;
    problem.out = operands.out;
    problem.out_features = operands.out_features;
    problem.in_features = operands.in_features;
    problem.row_begin = 0;
    problem.row_end = operands.out_features;
    problem.output_dtype = operands.output_dtype;
    return HipNvfp4Runner{}.decode(static_cast<HipContext&>(context), problem);
  }

  Result<std::unique_ptr<backend::DeviceContext>> create_context(const backend::ContextOptions& options) override {
    auto ctx = HipContext::create(options.device_ordinal);
    if (!ctx) return std::move(ctx).take_error();
    return std::unique_ptr<backend::DeviceContext>(std::move(ctx).value());
  }

 private:
  std::vector<std::unique_ptr<backend::GemmRunner>> runners_;
  std::vector<backend::GemmRunner*> runner_ptrs_;
  std::unique_ptr<backend::OpRunner> ops_;
};

}  // namespace
}  // namespace zethus::hip

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                              const zethus_backend_api** out, zethus_error* err) {
  return zethus::backend::serve_get_api<zethus::hip::HipBackend>(abi_major, abi_minor, out, err);
}

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_w4a8_decode(
    zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
    const zethus_buffer_ref* codebook, const zethus_buffer_ref* out, std::uint32_t out_features,
    std::uint32_t in_features, zethus_error* err) {
  return zethus::backend::dispatch_w4a8_decode(ctx, packed, scales, codebook, out, out_features, in_features, err);
}

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_nvfp4_decode(
    zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
    float tensor_scale, const zethus_buffer_ref* out, std::uint32_t out_features,
    std::uint32_t in_features, zethus_dtype output_dtype, zethus_error* err) {
  return zethus::backend::dispatch_nvfp4_decode(ctx, packed, scales, tensor_scale, out, out_features, in_features, output_dtype, err);
}

// The copy counters (a side-channel export like the two above): what this context's copies cost by the plugin's own count.
extern "C" ZETHUS_EXPORT zethus_status zethus_backend_copy_stats(zethus_context* ctx, zethus_context_copy_stats* out, zethus_error* err) {
  return zethus::backend::dispatch_copy_stats(ctx, out, err);
}

