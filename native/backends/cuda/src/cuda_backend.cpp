// zethus_backend_cuda: the NVIDIA backend plugin (CUDA runtime and driver API, cuBLAS).
//
// Static queries (describe, the implementation list, gemm_check, op_check) never load a vendor library. The first
// context_create loads the CUDA runtime; the first GEMM on a context loads cuBLAS; the first operation on a context
// loads the plugin's own device image into it.
//
// A build against the in-tree stub headers (ZETHUS_CUDA_STUB_HEADERS) is a compile and static-surface check
// only. It answers every static query, and it refuses to create a context: its vendor declarations were
// never checked against NVIDIA's, and a device that is not there cannot be tested.
#include <memory>
#include <span>
#include <vector>

#include "zethus/backend/adapter.hpp"
#include "zethus/build_info.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

class CudaBackend final : public backend::Backend {
 public:
  CudaBackend() {
    runners_.push_back(make_cublas_gemm_runner());
    for (const auto& runner : runners_) runner_ptrs_.push_back(runner.get());
    ops_ = make_cuda_op_runner_all();  // static: a device image is read the first time a context runs an operation
  }

  backend::BackendInfo describe() const override {
    backend::BackendInfo info;
    info.name = "cuda";
    info.vendor = "nvidia";
    info.version = zethus::build_info::version;
#if defined(ZETHUS_CUDA_STUB_HEADERS)
    info.build_libraries = "cuda stub headers (compile and static-surface check only; cannot create a context)";
#else
    info.build_libraries = strf("cuda %d.%d; cublas %d.%d.%d", CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10,
                                CUBLAS_VER_MAJOR, CUBLAS_VER_MINOR, CUBLAS_VER_PATCH);
#endif
    info.device = true;
    return info;
  }

  std::span<backend::GemmRunner* const> gemm_runners() const noexcept override {
    return std::span<backend::GemmRunner* const>(runner_ptrs_);
  }

  backend::OpRunner* op_runner() noexcept override { return ops_.get(); }

  // ABI 1.16: every context counts the device memory it holds (CudaContext::memory_stats), and the description says so.
  bool counts_device_memory() const noexcept override { return true; }

  // The copy counters (the side-channel export zethus_backend_copy_stats): every context of this backend counts its copies where it hands
  // them to the driver (cuda_context.cpp), so the host may ask any of them.
  Result<backend::CopyStats> copy_stats(backend::DeviceContext& context) override { return context.copy_stats(); }

  Result<std::unique_ptr<backend::DeviceContext>> create_context(const backend::ContextOptions& options) override {
#if defined(ZETHUS_CUDA_STUB_HEADERS)
    (void)options;
    return make_error(Errc::Unsupported,
                      "this build of zethus_backend_cuda was compiled against in-tree stub headers, which is a compile and "
                      "static-surface check only; it cannot create a context. Rebuild with the CUDA toolkit headers "
                      "(ZETHUS_CUDA_USE_STUB_HEADERS=OFF).");
#else
    auto ctx = CudaContext::create(options.device_ordinal);
    if (!ctx) return std::move(ctx).take_error();
    return std::unique_ptr<backend::DeviceContext>(std::move(ctx).value());
#endif
  }

 private:
  std::vector<std::unique_ptr<backend::GemmRunner>> runners_;
  std::vector<backend::GemmRunner*> runner_ptrs_;
  std::unique_ptr<backend::OpRunner> ops_;
};

}  // namespace
}  // namespace zethus::cuda

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                              const zethus_backend_api** out, zethus_error* err) {
  return zethus::backend::serve_get_api<zethus::cuda::CudaBackend>(abi_major, abi_minor, out, err);
}

// The copy counters (a side-channel export): what this context's copies cost by the plugin's own count.
extern "C" ZETHUS_EXPORT zethus_status zethus_backend_copy_stats(zethus_context* ctx, zethus_context_copy_stats* out, zethus_error* err) {
  return zethus::backend::dispatch_copy_stats(ctx, out, err);
}
