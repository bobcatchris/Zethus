// The AMD vendor stack as the HIP plugin sees it: HIP runtime, rocBLAS and hipBLAS.
//
// The plugin includes the vendor headers for types and constants only. It is not linked against the
// vendor import libraries: each library is opened by absolute path the first time a context needs it
// and its entry points are resolved into the tables below. Consequences worth having:
//
//   - loading the plugin, describing it and listing its GEMM implementations never loads a vendor
//     DLL, so a machine with no ROCm (or a busy GPU) can still inspect it;
//   - the directories searched are exactly the ones listed by vendor_search_directories(), never the
//     process PATH, so a stray copy of a vendor DLL cannot be picked up;
//   - a missing library or entry point is an error that names the file and the directories tried.
//
// Entry points are named after the vendor's own, without the library prefix (hip.malloc is hipMalloc).
// A member never carries the exact vendor name because several of those are macros in the vendor
// headers (hipGetDeviceProperties, rocblas_gemm_ex).
#pragma once

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include "zethus/runtime/dynlib.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::hip {

struct HipRuntime {
  DynLib library;
  hipError_t (*get_device_count)(int*) = nullptr;
  hipError_t (*set_device)(int) = nullptr;
  hipError_t (*get_device_properties)(hipDeviceProp_t*, int) = nullptr;
  hipError_t (*stream_create_with_flags)(hipStream_t*, unsigned int) = nullptr;
  hipError_t (*stream_destroy)(hipStream_t) = nullptr;
  hipError_t (*stream_synchronize)(hipStream_t) = nullptr;
  // ABI 1.27 step graph: stream capture and execution-graph submit. Resolved optionally; a runtime
  // without them leaves the pointers null and the context answers Unsupported from graph_begin.
  hipError_t (*stream_begin_capture)(hipStream_t, int mode) = nullptr;  // hipStreamCaptureMode
  hipError_t (*stream_end_capture)(hipStream_t, hipGraph_t*) = nullptr;
  hipError_t (*graph_instantiate)(hipGraphExec_t*, hipGraph_t, unsigned long long flags) = nullptr;
  hipError_t (*graph_launch)(hipGraphExec_t, hipStream_t) = nullptr;
  hipError_t (*graph_upload)(hipGraphExec_t, hipStream_t) = nullptr;
  hipError_t (*graph_destroy)(hipGraph_t) = nullptr;
  hipError_t (*graph_exec_destroy)(hipGraphExec_t) = nullptr;
  hipError_t (*malloc)(void**, std::size_t) = nullptr;
  hipError_t (*free)(void*) = nullptr;
  hipError_t (*memcpy_async)(void*, const void*, std::size_t, hipMemcpyKind, hipStream_t) = nullptr;
  // Pinned host memory and events, for the uploads that overlap the compute (ABI 1.10): a copy stream, a ring of pinned staging
  // slots, and the events that order the copy stream against the compute stream and tell the host when a slot is free again.
  hipError_t (*host_malloc)(void**, std::size_t, unsigned int) = nullptr;
  hipError_t (*host_free)(void*) = nullptr;
  hipError_t (*event_create_with_flags)(hipEvent_t*, unsigned int) = nullptr;
  hipError_t (*event_destroy)(hipEvent_t) = nullptr;
  hipError_t (*event_record)(hipEvent_t, hipStream_t) = nullptr;
  hipError_t (*event_synchronize)(hipEvent_t) = nullptr;
  // Z-277 / plan A.3 H-1: the device half of the exchange, read off two timing events on the copy stream.
  hipError_t (*event_elapsed_time)(float*, hipEvent_t, hipEvent_t) = nullptr;
  hipError_t (*stream_wait_event)(hipStream_t, hipEvent_t, unsigned int) = nullptr;
  hipError_t (*mem_get_info)(std::size_t*, std::size_t*) = nullptr;
  hipError_t (*runtime_get_version)(int*) = nullptr;
  hipError_t (*driver_get_version)(int*) = nullptr;
  const char* (*get_error_name)(hipError_t) = nullptr;
  const char* (*get_error_string)(hipError_t) = nullptr;
  // The module API, for the plugin's own device code (the ABI 1.1 operations).
  hipError_t (*module_load_data)(hipModule_t*, const void*) = nullptr;
  hipError_t (*module_get_function)(hipFunction_t*, hipModule_t, const char*) = nullptr;
  hipError_t (*module_launch_kernel)(hipFunction_t, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                     unsigned int, unsigned int, hipStream_t, void**, void**) = nullptr;
  hipError_t (*module_unload)(hipModule_t) = nullptr;
};

struct RocblasApi {
  DynLib library;
  rocblas_status (*create_handle)(rocblas_handle*) = nullptr;
  rocblas_status (*destroy_handle)(rocblas_handle) = nullptr;
  rocblas_status (*set_stream)(rocblas_handle, hipStream_t) = nullptr;
  // Optional (a library without it keeps its own mode): whether a kernel may add partial sums with atomics, whose float rounding then
  // depends on the order the work-groups finish in. Spelled out and not as decltype(&rocblas_set_atomics_mode): ROCm 6.3's header marks that function
  // deprecated ("will be turned off by default in future releases"), which -Werror turns into a build failure although the plugin only reaches it through
  // dlsym on purpose, because switching atomics off is what keeps a GEMM's bits the same from run to run (hip_context.cpp).
  rocblas_status (*set_atomics_mode)(rocblas_handle, rocblas_atomics_mode) = nullptr;
  decltype(&rocblas_gemm_ex) gemm_ex = nullptr;
  decltype(&rocblas_gemm_strided_batched_ex) gemm_strided_batched_ex = nullptr;
  const char* (*status_to_string)(rocblas_status) = nullptr;
  rocblas_status (*get_version_string)(char*, std::size_t) = nullptr;
};

// hipBLAS 2.x (ROCm 6.x) exports the hipDataType / hipblasComputeType_t entry points as *_v2 next to the legacy
// hipblasDatatype_t ones; those are the interface this plugin speaks. hipBLAS 3.x (ROCm 7.x) dropped the legacy
// entry points and the suffix: its plain hipblasGemmEx / hipblasGemmStridedBatchedEx take the same arguments
// (hipDataType, hipblasComputeType_t). The names are chosen by the major version of the header the plugin is
// built against; the library it loads at run time must be of the same major version, and a mismatch is a failed
// symbol lookup that names the symbol (the plugin does not guess which interface a library speaks).
#if defined(hipblasVersionMajor) && hipblasVersionMajor >= 3
#define ZETHUS_HIPBLAS_GEMM_EX hipblasGemmEx
#define ZETHUS_HIPBLAS_GEMM_STRIDED_BATCHED_EX hipblasGemmStridedBatchedEx
inline constexpr const char* kHipblasGemmExSymbol = "hipblasGemmEx";
inline constexpr const char* kHipblasGemmStridedBatchedExSymbol = "hipblasGemmStridedBatchedEx";
#else
#define ZETHUS_HIPBLAS_GEMM_EX hipblasGemmEx_v2
#define ZETHUS_HIPBLAS_GEMM_STRIDED_BATCHED_EX hipblasGemmStridedBatchedEx_v2
inline constexpr const char* kHipblasGemmExSymbol = "hipblasGemmEx_v2";
inline constexpr const char* kHipblasGemmStridedBatchedExSymbol = "hipblasGemmStridedBatchedEx_v2";
#endif

struct HipblasApi {
  DynLib library;
  hipblasStatus_t (*create)(hipblasHandle_t*) = nullptr;
  hipblasStatus_t (*destroy)(hipblasHandle_t) = nullptr;
  hipblasStatus_t (*set_stream)(hipblasHandle_t, hipStream_t) = nullptr;
  decltype(&hipblasSetAtomicsMode) set_atomics_mode = nullptr;  // optional, as rocBLAS's
  decltype(&ZETHUS_HIPBLAS_GEMM_EX) gemm_ex = nullptr;
  decltype(&ZETHUS_HIPBLAS_GEMM_STRIDED_BATCHED_EX) gemm_strided_batched_ex = nullptr;
  const char* (*status_to_string)(hipblasStatus_t) = nullptr;
};

// Each loads its library on first use and returns the process-wide table afterwards. A failure is not
// cached: the next call tries again, so fixing the environment does not need a restart. The libraries
// are never unloaded (the vendor runtime does not tolerate it, and nothing here needs it to).
Result<const HipRuntime*> load_hip_runtime();
Result<const RocblasApi*> load_rocblas();
Result<const HipblasApi*> load_hipblas();

// Where vendor libraries are looked for, in order: ZETHUS_BACKEND_DLL_DIRS (path-list separated), then
// the SDK's own directory from HIP_PATH / ROCM_PATH (the SDK installer sets HIP_PATH on Windows), and
// on Linux, only when ZETHUS_BACKEND_DLL_DIRS is not set, the conventional /opt/rocm/lib. Nothing else: the
// process PATH is never consulted.
std::vector<std::filesystem::path> vendor_search_directories();

// Vendor failures as Errors: the vendor entry point and the vendor's own code are carried along.
Error hip_failure(const HipRuntime& api, hipError_t code, const char* entry_point);
Error rocblas_failure(const RocblasApi& api, rocblas_status code, const char* entry_point);
Error hipblas_failure(const HipblasApi& api, hipblasStatus_t code, const char* entry_point);

// "6.4.50101" from the integer hipRuntimeGetVersion() returns.
std::string format_hip_version(int version);

}  // namespace zethus::hip
