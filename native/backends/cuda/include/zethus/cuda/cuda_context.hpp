// One CUDA device context: the device, one stream, and the cuBLAS handle bound to that stream. Created by
// the plugin's context_create, which is the first call allowed to load the vendor runtime. A context is
// used from one thread at a time (the ABI says so); the CUDA "current device" is a per-thread setting, so
// every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>

#include "zethus/backend/adapter.hpp"
#include "zethus/cuda/vendor.hpp"

namespace zethus::cuda {

struct CublasHandle {
  const CublasApi* api{nullptr};
  cublasHandle_t handle{nullptr};
};

class CudaContext final : public backend::DeviceContext {
 public:
  // Loads the CUDA runtime, checks the ordinal, creates the stream.
  static Result<std::unique_ptr<CudaContext>> create(std::int32_t device_ordinal);

  ~CudaContext() override;
  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  Result<backend::ContextInfo> info() override;
  Status synchronize() override;
  Result<void*> allocate(std::uint64_t bytes) override;
  Status release(void* device_ptr) override;
  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override;
  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override;

  // For the GEMM runner.
  const CudaRuntime& runtime() const noexcept { return cuda_; }
  cudaStream_t stream() const noexcept { return stream_; }
  std::int32_t device_ordinal() const noexcept { return ordinal_; }
  Status make_current();
  // Created on first use (the first call that loads cuBLAS) and bound to stream().
  Result<CublasHandle> cublas();

 private:
  CudaContext(const CudaRuntime& cuda, std::int32_t ordinal) : cuda_(cuda), ordinal_(ordinal) {}

  const CudaRuntime& cuda_;
  std::int32_t ordinal_;
  cudaStream_t stream_{nullptr};
  CublasHandle cublas_{};
};

}  // namespace zethus::cuda
