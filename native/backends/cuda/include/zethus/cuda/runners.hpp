// The GEMM implementation the CUDA plugin lists. It lives next to the repository's other native kernels:
// backend/app/kernels/src/zethus_gemm_cublas.cpp.
#pragma once

#include <memory>

#include "zethus/backend/adapter.hpp"

namespace zethus::cuda {

// cublasGemmEx / cublasGemmStridedBatchedEx.
std::unique_ptr<backend::GemmRunner> make_cublas_gemm_runner();

}  // namespace zethus::cuda
