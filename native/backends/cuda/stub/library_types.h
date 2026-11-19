/* In-tree stand-in for NVIDIA's library_types.h: the data-type and property enumerators the plugin names.
 * Not NVIDIA's header; see cuda_runtime_api.h in this directory for what that means. */
#ifndef ZETHUS_STUB_LIBRARY_TYPES_H
#define ZETHUS_STUB_LIBRARY_TYPES_H

typedef enum cudaDataType_t {
  CUDA_R_32F = 0,
  CUDA_R_64F = 1,
  CUDA_R_16F = 2,
  CUDA_R_8I = 3,
  CUDA_R_32I = 10,
  CUDA_R_16BF = 14,
  CUDA_R_4F_E2M1 = 33
} cudaDataType;

typedef enum libraryPropertyType_t { MAJOR_VERSION = 0, MINOR_VERSION = 1, PATCH_LEVEL = 2 } libraryPropertyType;

#endif /* ZETHUS_STUB_LIBRARY_TYPES_H */
