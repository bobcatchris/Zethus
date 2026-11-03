// What the CUDA plugin lists. Each runner lives in its own source file next to the repository's other native
// kernels (backend/app/kernels/src):
//
//   zethus_gemm_cublas.cpp   the GEMM implementation (cublasGemmEx / cublasGemmStridedBatchedEx)
//   zethus_ops_cuda.cpp      the ABI operations, launched from the device code in zethus_ops_kernels.cu
#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "zethus/backend/adapter.hpp"

namespace zethus::cuda {

// cublasGemmEx / cublasGemmStridedBatchedEx.
std::unique_ptr<backend::GemmRunner> make_cublas_gemm_runner();

// The ABI operations as GPU kernels: float32 and bfloat16 storage, float32 arithmetic. A request the kernels do not
// cover (float16, a tensor beyond 32-bit indexing, an operation this runner does not yet qualify) is Unsupported and
// says why; nothing is substituted.
std::unique_ptr<backend::OpRunner> make_cuda_op_runner();

// One compiled image of the plugin's own device code, for one GPU architecture ("sm_120"). The build compiles
// zethus_ops_kernels.cu with nvcc once per architecture in ZETHUS_CUDA_OFFLOAD_ARCH into a cubin (native code for exactly
// that architecture; the plugin ships no PTX, so no driver JIT can ever stand in for a missing build) and embeds the
// bytes; nothing reads them until a context asks for a kernel.
struct DeviceImage {
  const char* architecture;
  const unsigned char* data;
  std::size_t size;
};

// Defined by the source the build generates (native/backends/cuda/cmake/embed_device_images.cmake); an empty list in the
// stub-header configuration, which has no compiler for device code.
std::span<const DeviceImage> ops_device_images() noexcept;

}  // namespace zethus::cuda
