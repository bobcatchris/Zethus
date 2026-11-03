// One CUDA device context: the device, one stream, and the cuBLAS handle bound to that stream. Created by
// the plugin's context_create, which is the first call allowed to load the vendor runtime. A context is
// used from one thread at a time (the ABI says so); the CUDA "current device" is a per-thread setting, so
// every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

#include "zethus/backend/adapter.hpp"
#include "zethus/cuda/runners.hpp"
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

  // ABI 1.16: the plugin's own count of the device memory it holds for this context (what CudaBackend::counts_device_memory() promises the
  // host). Every device byte the plugin asks the runtime for goes through allocate() and every byte it gives back through release(): there
  // is no other cudaMalloc in the plugin (vendor.cpp only resolves the symbol, and the operation kernels take no scratch). Not counted, and
  // the ABI header says so: workspaces cuBLAS takes inside a GEMM call, the driver's own per-context memory (about 294 MiB on the 5070 Ti, the
  // difference between this count and what nvidia-smi shows), and any pinned host memory.
  Result<backend::DeviceMemoryStats> memory_stats() override;

  // For the GEMM runner.
  const CudaRuntime& runtime() const noexcept { return cuda_; }
  cudaStream_t stream() const noexcept { return stream_; }
  std::int32_t device_ordinal() const noexcept { return ordinal_; }
  Status make_current();
  // Created on first use (the first call that loads cuBLAS) and bound to stream().
  Result<CublasHandle> cublas();

  // For the operation runner: a kernel of the plugin's own device code. The image for this device's architecture ("sm_120": the
  // compute capability, exactly) is loaded into the device's primary context the first time any of its kernels is asked for, and
  // each kernel is looked up by name once. `images` is one of the plugin's embedded lists (ops_device_images()); a context keeps one
  // loaded module per list, so a later image (attention, tile order) is its own list and not a search of the operation module for
  // names it does not hold. A device whose architecture has no image is Unsupported, and the message names the architectures that
  // were built. The handle belongs to the context and stays valid until it is destroyed.
  Result<CUfunction> kernel(std::span<const DeviceImage> images, const std::string& name);

  // Enqueues a kernel on stream() with a one-dimensional grid of `blocks` blocks of `threads` threads, or with a three-dimensional one
  // and `shared_bytes` of dynamic shared memory. `args` holds the address of every argument, in order, as cuLaunchKernel wants it. The
  // work is enqueued and not waited for; a failure of the work itself shows at the next synchronize or download, as the ABI says. A
  // dynamic size above the 48 KB a launch may take by default opts the function in first (cuFuncSetAttribute), up to the device's own
  // limit, which is read, never assumed.
  Status launch(CUfunction function, std::uint32_t blocks, std::uint32_t threads, void** args);
  Status launch(CUfunction function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z, std::uint32_t threads,
                std::uint32_t shared_bytes, void** args);

 private:
  CudaContext(const CudaRuntime& cuda, std::int32_t ordinal) : cuda_(cuda), ordinal_(ordinal) {}

  struct LoadedImage {
    CUmodule module{nullptr};
    std::unordered_map<std::string, CUfunction> functions;
  };

  // "sm_120", from the device's compute capability; read the first time device code is needed.
  Result<std::string> architecture();
  Result<CUmodule> load_device_image(std::span<const DeviceImage> images);

  // ABI 1.16's counter, incremented where the memory is obtained and given back (allocate / release).
  void count_allocated(std::uint64_t bytes);
  void count_released(std::uint64_t bytes);
  std::uint64_t live_bytes_{0};
  std::uint64_t peak_bytes_{0};
  std::uint64_t allocations_{0};
  std::uint64_t frees_{0};
  // The size of each live allocation, so a release brings the live total down by exactly what went up and needs no size from the caller.
  std::unordered_map<void*, std::uint64_t> allocated_sizes_;

  const CudaRuntime& cuda_;
  std::int32_t ordinal_;
  cudaStream_t stream_{nullptr};
  CublasHandle cublas_{};
  const CudaDriver* driver_{nullptr};               // set with the first loaded image
  std::string architecture_;
  std::unordered_map<const void*, LoadedImage> images_;
  std::unordered_map<CUfunction, std::uint32_t> dynamic_shared_;  // per function: the largest dynamic size opted in to so far
};

}  // namespace zethus::cuda
