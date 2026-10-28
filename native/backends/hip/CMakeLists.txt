# The AMD plugin: zethus_backend_hip.dll / libzethus_backend_hip.so.
#
# Built only with -DZETHUS_ENABLE_HIP=ON (the windows-msvc-hip-release preset). The plugin takes types and
# constants from the HIP SDK headers and nothing else: it is not linked against the vendor import
# libraries, so it builds and loads on a machine whose GPU is busy or whose ROCm runtime is absent, and
# its static queries never touch a vendor DLL (see zethus/hip/vendor.hpp).
set(ZETHUS_HIP_ROOT "" CACHE PATH "HIP SDK root; defaults to HIP_PATH, then ROCM_PATH, then /opt/rocm")

set(_zethus_hip_candidates "${ZETHUS_HIP_ROOT}")
foreach(_zethus_hip_var IN ITEMS HIP_PATH ROCM_PATH)
  if(DEFINED ENV{${_zethus_hip_var}})
    set(_zethus_hip_env "$ENV{${_zethus_hip_var}}")
    file(TO_CMAKE_PATH "${_zethus_hip_env}" _zethus_hip_env)
    list(APPEND _zethus_hip_candidates "${_zethus_hip_env}")
  endif()
endforeach()
list(APPEND _zethus_hip_candidates "/opt/rocm")

set(ZETHUS_HIP_INCLUDE_DIR "")
foreach(_zethus_hip_root IN LISTS _zethus_hip_candidates)
  if(_zethus_hip_root AND EXISTS "${_zethus_hip_root}/include/hip/hip_runtime_api.h")
    set(ZETHUS_HIP_INCLUDE_DIR "${_zethus_hip_root}/include")
    set(ZETHUS_HIP_ROOT_USED "${_zethus_hip_root}")
    break()
  endif()
endforeach()
if(NOT ZETHUS_HIP_INCLUDE_DIR)
  message(FATAL_ERROR "ZETHUS_ENABLE_HIP is ON but include/hip/hip_runtime_api.h was not found under any of: "
                      "${_zethus_hip_candidates}. Install the HIP SDK or pass -DZETHUS_HIP_ROOT=<sdk root>.")
endif()
message(STATUS "HIP SDK headers: ${ZETHUS_HIP_INCLUDE_DIR}")

# The two GEMM runners live beside the repository's other native kernels.
set(_zethus_kernels_src "${ZETHUS_REPO_ROOT}/backend/app/kernels/src")
add_library(zethus_backend_hip SHARED
    src/hip_backend.cpp
    src/hip_context.cpp
    src/vendor.cpp
    "${_zethus_kernels_src}/zethus_gemm_rocblas.cpp"
    "${_zethus_kernels_src}/zethus_gemm_hipblas.cpp")
target_include_directories(zethus_backend_hip PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
zethus_vendor_include(zethus_backend_hip "${ZETHUS_HIP_INCLUDE_DIR}")
target_compile_definitions(zethus_backend_hip PRIVATE __HIP_PLATFORM_AMD__=1)
target_link_libraries(zethus_backend_hip PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_hip)
