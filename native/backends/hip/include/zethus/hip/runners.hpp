// The two GEMM implementations the HIP plugin lists, in the order it lists them (so an unnamed request
// takes rocBLAS first). Each lives in its own source file next to the repository's other native
// kernels: backend/app/kernels/src/zethus_gemm_rocblas.cpp and zethus_gemm_hipblas.cpp.
#pragma once

#include <memory>

#include "zethus/backend/adapter.hpp"

namespace zethus::hip {

// rocblas_gemm_ex / rocblas_gemm_strided_batched_ex.
std::unique_ptr<backend::GemmRunner> make_rocblas_gemm_runner();

// hipblasGemmEx_v2 / hipblasGemmStridedBatchedEx_v2 (hipBLAS 2.x, hipDataType interface).
std::unique_ptr<backend::GemmRunner> make_hipblas_gemm_runner();

}  // namespace zethus::hip
