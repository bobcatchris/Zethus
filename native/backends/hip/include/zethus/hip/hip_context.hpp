// One HIP device context: the device, one stream, and the rocBLAS and hipBLAS handles bound to that
// stream. Created by the plugin's context_create, which is the first call allowed to load the vendor
// runtime. A context is used from one thread at a time (the ABI says so); HIP's "current device" is a
// per-thread setting, so every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/vendor.hpp"

namespace zethus::hip {

struct RocblasHandle {
  const RocblasApi* api{nullptr};
  rocblas_handle handle{nullptr};
};

struct HipblasHandle {
  const HipblasApi* api{nullptr};
  hipblasHandle_t handle{nullptr};
};

class HipContext final : public backend::DeviceContext {
 public:
  // Loads the HIP runtime, checks the ordinal, creates the stream.
  static Result<std::unique_ptr<HipContext>> create(std::int32_t device_ordinal);

  ~HipContext() override;
  HipContext(const HipContext&) = delete;
  HipContext& operator=(const HipContext&) = delete;

  Result<backend::ContextInfo> info() override;
  Status synchronize() override;
  Result<void*> allocate(std::uint64_t bytes) override;
  Status release(void* device_ptr) override;
  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override;
  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override;

  // For the GEMM runners.
  const HipRuntime& runtime() const noexcept { return hip_; }
  hipStream_t stream() const noexcept { return stream_; }
  std::int32_t device_ordinal() const noexcept { return ordinal_; }
  Status make_current();
  // Created on first use (this is the first call that loads rocBLAS / hipBLAS) and bound to stream().
  Result<RocblasHandle> rocblas();
  Result<HipblasHandle> hipblas();

 private:
  HipContext(const HipRuntime& hip, std::int32_t ordinal) : hip_(hip), ordinal_(ordinal) {}

  const HipRuntime& hip_;
  std::int32_t ordinal_;
  hipStream_t stream_{nullptr};
  RocblasHandle rocblas_{};
  HipblasHandle hipblas_{};
};

}  // namespace zethus::hip
