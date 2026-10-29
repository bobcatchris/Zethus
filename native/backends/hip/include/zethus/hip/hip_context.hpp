// One HIP device context: the device, one stream, and the rocBLAS and hipBLAS handles bound to that
// stream. Created by the plugin's context_create, which is the first call allowed to load the vendor
// runtime. A context is used from one thread at a time (the ABI says so); HIP's "current device" is a
// per-thread setting, so every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/runners.hpp"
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

  // For the operation runner: a kernel of the plugin's own device code. The image for this device's architecture is
  // picked from `images` and loaded into this context the first time a kernel of THAT list is asked for (so a machine
  // that never runs an operation never reads it); the modules are unloaded with the context. The plugin has more than
  // one code object (the operation kernels, and the attention kernels, which are built with their own flags), so a
  // module is kept per image list: a context that has run an operation must still find the attention kernels in the
  // attention image and not search the operation module for them. A device whose architecture has no image is
  // Unsupported, and the message names the architectures that were built. The handle belongs to the context and stays
  // valid until the context is destroyed.
  Result<hipFunction_t> kernel(std::span<const DeviceImage> images, const std::string& name);

  // Enqueues `function` on stream() over `blocks` blocks of `threads` threads (one-dimensional). `args` holds one
  // pointer per kernel parameter, each pointing at a value of exactly that parameter's type.
  Status launch(hipFunction_t function, std::uint32_t blocks, std::uint32_t threads, void** args);

  // The same with a two- or three-dimensional grid and dynamic shared memory (the attention kernels are one CTA per
  // (query tile, head), and their LDS tiles are the shared memory of the launch, not a static array).
  Status launch(hipFunction_t function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z,
                std::uint32_t threads, std::uint32_t shared_bytes, void** args);

 private:
  HipContext(const HipRuntime& hip, std::int32_t ordinal) : hip_(hip), ordinal_(ordinal) {}

  // Picks this device's image from `images` and loads it as a module.
  Result<hipModule_t> load_device_image(std::span<const DeviceImage> images);

  // One loaded code object and the kernels already looked up in it.
  struct LoadedImage {
    hipModule_t module{nullptr};
    std::unordered_map<std::string, hipFunction_t> kernels;
  };

  const HipRuntime& hip_;
  std::int32_t ordinal_;
  hipStream_t stream_{nullptr};
  RocblasHandle rocblas_{};
  HipblasHandle hipblas_{};
  std::string architecture_;  // of this device, read the first time device code is needed
  // Keyed by the storage of the image list the caller passed (each list is a static array, so its address is its identity).
  std::unordered_map<const void*, LoadedImage> images_;
};

}  // namespace zethus::hip
