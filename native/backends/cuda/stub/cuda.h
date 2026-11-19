/* In-tree declarations of the part of the CUDA driver API (cuda.h) that zethus_backend_cuda uses.
 *
 * THIS IS NOT NVIDIA'S HEADER. Like cuda_runtime_api.h beside it, it exists so that the plugin's sources can be
 * compiled on a machine with no CUDA toolkit; a plugin built against it refuses to create a context, so none of
 * these entry points is ever called. The declarations are those of the CUDA Driver API reference.
 */
#ifndef ZETHUS_STUB_CUDA_H
#define ZETHUS_STUB_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError_enum {
  CUDA_SUCCESS = 0,
  CUDA_ERROR_INVALID_VALUE = 1,
  CUDA_ERROR_OUT_OF_MEMORY = 2,
  CUDA_ERROR_NO_BINARY_FOR_GPU = 209,
  CUDA_ERROR_NOT_FOUND = 500
} CUresult;

struct CUmod_st;
typedef struct CUmod_st* CUmodule;
struct CUfunc_st;
typedef struct CUfunc_st* CUfunction;
struct CUstream_st;
typedef struct CUstream_st* CUstream;

typedef enum CUfunction_attribute_enum {
  CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
  CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
  CU_FUNC_ATTRIBUTE_NUM_REGS = 4,
  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
} CUfunction_attribute;

CUresult cuModuleLoadData(CUmodule* module, const void* image);
CUresult cuModuleUnload(CUmodule module);
CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name);
CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ, unsigned int blockDimX,
                        unsigned int blockDimY, unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream, void** kernelParams,
                        void** extra);
CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value);
CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute attrib, CUfunction hfunc);
CUresult cuGetErrorName(CUresult error, const char** pStr);
CUresult cuGetErrorString(CUresult error, const char** pStr);

#ifdef __cplusplus
}
#endif

#endif /* ZETHUS_STUB_CUDA_H */
