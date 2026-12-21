// The NVIDIA vendor stack as the CUDA plugin sees it: the CUDA runtime, the driver API entry points the runtime hands out,
// and cuBLAS.
//
// Built the way the HIP plugin is (native/backends/hip/include/zethus/hip/vendor.hpp): the vendor headers
// supply types and constants only, the plugin links no vendor import library, and each library is opened by
// absolute path the first time a context needs it. Loading the plugin, describing it and listing its GEMM
// implementations never touches a vendor DLL, and the process PATH is never searched.
//
// Two details that are particular to CUDA:
//
//   - cudaDeviceProp changes size between toolkits, so the plugin never declares one. The device name is the
//     first field of the structure in every toolkit; cudaGetDeviceProperties_v2 is handed a buffer far larger
//     than any known layout and only the name is read from it. The compute capability comes from
//     cudaDeviceGetAttribute, which has a stable signature.
//   - cuBLAS reports its version through cublasGetProperty, which needs no handle.
//   - The plugin's own device code (zethus_ops_kernels.cu, built to a cubin) is loaded and launched through the driver API
//     (cuModuleLoadData, cuLaunchKernel). Those entry points are not looked up in libcuda by a search of the plugin's own: the
//     runtime hands them out by name (cudaGetDriverEntryPointByVersion), from the very driver library it loaded, so the plugin
//     can never end up with a different libcuda than the runtime's, and there is one more place a stray copy cannot hide.
//
// Entry points are named after the vendor's own without the library prefix (cuda.malloc is cudaMalloc).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include "zethus/runtime/dynlib.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::cuda {

struct CudaRuntime {
  DynLib library;
  cudaError_t (*get_device_count)(int*) = nullptr;
  cudaError_t (*set_device)(int) = nullptr;
  cudaError_t (*device_get_attribute)(int*, cudaDeviceAttr, int) = nullptr;
  cudaError_t (*get_device_properties)(void*, int) = nullptr;  // an opaque cudaDeviceProp, see above
  cudaError_t (*stream_create_with_flags)(cudaStream_t*, unsigned int) = nullptr;
  cudaError_t (*stream_destroy)(cudaStream_t) = nullptr;
  cudaError_t (*stream_synchronize)(cudaStream_t) = nullptr;
  // ABI 1.10 (the copy stream, its staging ring and the events that order it against the compute stream).
  cudaError_t (*stream_wait_event)(cudaStream_t, cudaEvent_t, unsigned int) = nullptr;
  cudaError_t (*event_create_with_flags)(cudaEvent_t*, unsigned int) = nullptr;
  cudaError_t (*event_record)(cudaEvent_t, cudaStream_t) = nullptr;
  cudaError_t (*event_synchronize)(cudaEvent_t) = nullptr;
  // Elapsed device time between two recorded events (the copy counters time a mark wait with a pair).
  cudaError_t (*event_elapsed_time)(float*, cudaEvent_t, cudaEvent_t) = nullptr;
  cudaError_t (*event_destroy)(cudaEvent_t) = nullptr;
  cudaError_t (*host_alloc)(void**, std::size_t, unsigned int) = nullptr;
  cudaError_t (*free_host)(void*) = nullptr;
  cudaError_t (*malloc)(void**, std::size_t) = nullptr;
  cudaError_t (*free)(void*) = nullptr;
  cudaError_t (*memcpy_async)(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t) = nullptr;
  cudaError_t (*mem_get_info)(std::size_t*, std::size_t*) = nullptr;
  cudaError_t (*runtime_get_version)(int*) = nullptr;
  cudaError_t (*driver_get_version)(int*) = nullptr;
  // CUDA 12.5 and later; the runtime of any toolkit that knows Blackwell (12.8) exports it.
  cudaError_t (*get_driver_entry_point_by_version)(const char*, void**, unsigned int, unsigned long long,
                                                   enum cudaDriverEntryPointQueryResult*) = nullptr;
  const char* (*get_error_name)(cudaError_t) = nullptr;
  const char* (*get_error_string)(cudaError_t) = nullptr;
};

// The two GEMM entry points are spelled out instead of taken with decltype(&name): NVIDIA's cublas_api.h adds
// static inline C++ overloads of cublasGemmEx and cublasGemmStridedBatchedEx that accept the old cudaDataType
// compute type ("wrappers to accept old code ... when referenced from c++ code"), so the name is an overload set
// and decltype cannot resolve it. The plugin binds the exported C symbol by name at run time, which is the
// cublasComputeType_t form written here. (Found on the first build against NVIDIA's real headers, CUDA 13.2.)
using CublasGemmExFn = cublasStatus_t (*)(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                          int m, int n, int k, const void* alpha, const void* A, cudaDataType Atype,
                                          int lda, const void* B, cudaDataType Btype, int ldb, const void* beta, void* C,
                                          cudaDataType Ctype, int ldc, cublasComputeType_t computeType,
                                          cublasGemmAlgo_t algo);
using CublasGemmStridedBatchedExFn = cublasStatus_t (*)(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void* alpha,
    const void* A, cudaDataType Atype, int lda, long long int strideA, const void* B, cudaDataType Btype, int ldb,
    long long int strideB, const void* beta, void* C, cudaDataType Ctype, int ldc, long long int strideC,
    int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo);

// The driver API's module and launch entry points, written out for the same reason as the cuBLAS ones (a name in NVIDIA's headers
// can be a macro that renames it for the per-thread default stream, and a decltype of such a name is the wrong thing to bind).
struct CudaDriver {
  CUresult (*module_load_data)(CUmodule*, const void*) = nullptr;
  CUresult (*module_unload)(CUmodule) = nullptr;
  CUresult (*module_get_function)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*launch_kernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                            unsigned int, CUstream, void**, void**) = nullptr;
  CUresult (*func_set_attribute)(CUfunction, CUfunction_attribute, int) = nullptr;
  CUresult (*func_get_attribute)(int*, CUfunction_attribute, CUfunction) = nullptr;
  CUresult (*get_error_name)(CUresult, const char**) = nullptr;
  CUresult (*get_error_string)(CUresult, const char**) = nullptr;
};

struct CublasApi {
  DynLib library;
  decltype(&cublasCreate_v2) create = nullptr;
  decltype(&cublasDestroy_v2) destroy = nullptr;
  decltype(&cublasSetStream_v2) set_stream = nullptr;
  decltype(&cublasGetProperty) get_property = nullptr;
  decltype(&cublasGetStatusName) status_name = nullptr;
  decltype(&cublasGetStatusString) status_string = nullptr;
  CublasGemmExFn gemm_ex = nullptr;
  CublasGemmStridedBatchedExFn gemm_strided_batched_ex = nullptr;
};

// cuBLASLt, the library behind GEMM_NVFP4 (ABI 1.19): the block-scaled FP4 matrix product has no cublasGemmEx form. Named after the vendor's entry points
// without the prefix (cublasLtMatmulDescCreate is matmul_desc_create).
struct CublasLtApi {
  DynLib library;
  decltype(&cublasLtCreate) create = nullptr;
  decltype(&cublasLtDestroy) destroy = nullptr;
  decltype(&cublasLtGetVersion) get_version = nullptr;
  decltype(&cublasLtMatmulDescCreate) matmul_desc_create = nullptr;
  decltype(&cublasLtMatmulDescDestroy) matmul_desc_destroy = nullptr;
  decltype(&cublasLtMatmulDescSetAttribute) matmul_desc_set_attribute = nullptr;
  decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
  decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = nullptr;
  decltype(&cublasLtMatmulPreferenceCreate) preference_create = nullptr;
  decltype(&cublasLtMatmulPreferenceDestroy) preference_destroy = nullptr;
  decltype(&cublasLtMatmulPreferenceSetAttribute) preference_set_attribute = nullptr;
  decltype(&cublasLtMatmulAlgoGetHeuristic) algo_get_heuristic = nullptr;
  decltype(&cublasLtMatmul) matmul = nullptr;
};

// Each loads its library on first use and returns the process-wide table afterwards. A failure is not
// cached: the next call tries again. The libraries are never unloaded.
Result<const CudaRuntime*> load_cuda_runtime();
Result<const CublasApi*> load_cublas();
// cuBLASLt (libcublasLt next to libcublas in the toolkit), loaded on first use like the others; a missing library or entry point is an error that names it.
Result<const CublasLtApi*> load_cublaslt();
// The driver entry points above, fetched through the runtime (which this loads first). Needs no context: nothing is called.
Result<const CudaDriver*> load_cuda_driver();

// Where vendor libraries are looked for, in order: ZETHUS_BACKEND_DLL_DIRS (path-list separated), then the
// toolkit's own directories from CUDA_PATH / CUDA_HOME (bin and bin/x64 on Windows, lib64 on Linux) and on
// Linux the conventional /usr/local/cuda/lib64 (left out when ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS=1, which the
// static tests set so that their pinned search path holds on a machine that has a toolkit installed). Nothing
// else: the process PATH is never consulted.
std::vector<std::filesystem::path> vendor_search_directories();

// Vendor failures as Errors: the vendor entry point and the vendor's own code are carried along.
Error cuda_failure(const CudaRuntime& api, cudaError_t code, const char* entry_point);
Error cublas_failure(const CublasApi& api, cublasStatus_t code, const char* entry_point);
// The same for cuBLASLt's own calls (a cuBLAS status; the names come from the cuBLAS table, which cuBLASLt's statuses belong to).
Error cublaslt_failure(const CublasApi& api, cublasStatus_t code, const char* entry_point);
Error driver_failure(const CudaDriver& api, CUresult code, const char* entry_point);

// "12.4" from the integer cudaRuntimeGetVersion() returns (12040).
std::string format_cuda_version(int version);

}  // namespace zethus::cuda
