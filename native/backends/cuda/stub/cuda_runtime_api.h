/* In-tree declarations of the part of the CUDA runtime API that zethus_backend_cuda uses.
 *
 * THIS IS NOT NVIDIA'S HEADER. It exists so the plugin's sources can be compiled and its static surface
 * (description, GEMM implementation list, descriptor validation) tested on a machine that has no CUDA
 * toolkit. A plugin built against it refuses to create a context (see ZETHUS_CUDA_STUB_HEADERS in
 * cuda_backend.cpp), because nothing here has been checked against the real runtime. The declarations are
 * copied from the CUDA Runtime API reference; the first build against a real toolkit is the real test.
 *
 * Only what the plugin names is declared. Values are those of the public headers where it matters for
 * reading the code; no run-time behaviour depends on them in a stub build.
 */
#ifndef ZETHUS_STUB_CUDA_RUNTIME_API_H
#define ZETHUS_STUB_CUDA_RUNTIME_API_H

#include <stddef.h>

#include "library_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CUDART_VERSION 0 /* not a real toolkit: the plugin reports "stub headers" instead of a version */

enum cudaError {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInsufficientDriver = 35,
  cudaErrorNoDevice = 100,
  cudaErrorInvalidDevice = 101
};
typedef enum cudaError cudaError_t;

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4
};

#define cudaStreamNonBlocking 0x01
#define cudaEventDisableTiming 0x02
#define cudaHostAllocDefault 0x00

enum cudaDeviceAttr {
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};

/* The driver API's entry points are fetched through the runtime (see zethus/cuda/vendor.hpp). */
enum cudaDriverEntryPointQueryResult {
  cudaDriverEntryPointSuccess = 0,
  cudaDriverEntryPointSymbolNotFound = 1,
  cudaDriverEntryPointVersionNotSufficent = 2
};
#define cudaEnableDefault 0x0

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaDeviceGetAttribute(int* value, enum cudaDeviceAttr attr, int device);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaHostAlloc(void** host_ptr, size_t size, unsigned int flags);
cudaError_t cudaFreeHost(void* host_ptr);
cudaError_t cudaMalloc(void** dev_ptr, size_t size);
cudaError_t cudaFree(void* dev_ptr);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes);
cudaError_t cudaRuntimeGetVersion(int* runtime_version);
cudaError_t cudaDriverGetVersion(int* driver_version);
cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** func_ptr, unsigned int cuda_version, unsigned long long flags,
                                             enum cudaDriverEntryPointQueryResult* driver_status);
const char* cudaGetErrorName(cudaError_t error);
const char* cudaGetErrorString(cudaError_t error);

#ifdef __cplusplus
}
#endif

#endif /* ZETHUS_STUB_CUDA_RUNTIME_API_H */
