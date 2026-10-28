# The NVIDIA plugin: zethus_backend_cuda.dll / libzethus_backend_cuda.so.
#
# Built only with -DZETHUS_ENABLE_CUDA=ON. Like the HIP plugin it takes types and constants from the vendor
# headers and nothing else: it is not linked against the vendor import libraries, so it builds and loads on a
# machine whose GPU is busy or whose CUDA install is absent, and its static queries never touch a vendor DLL
# (see zethus/cuda/vendor.hpp).
#
# Two ways to configure it:
#
#   real headers (default)    include/cuda_runtime_api.h and include/cublas_v2.h under ZETHUS_CUDA_ROOT,
#                             CUDA_PATH, CUDA_HOME or /usr/local/cuda. This is the build that can run.
#   -DZETHUS_CUDA_USE_STUB_HEADERS=ON
#                             compile against the declarations in stub/ (the windows-msvc-cuda-syntax preset).
#                             For a machine with no toolkit: the sources are compiled and the plugin's static
#                             surface can be tested, but the plugin refuses to create a context. It proves
#                             nothing about NVIDIA's headers or runtime.
option(ZETHUS_CUDA_USE_STUB_HEADERS "Compile the CUDA plugin against the in-tree stub headers (no toolkit; cannot create a context)" OFF)
set(ZETHUS_CUDA_ROOT "" CACHE PATH "CUDA Toolkit root; defaults to CUDA_PATH, then CUDA_HOME, then /usr/local/cuda")

if(ZETHUS_CUDA_USE_STUB_HEADERS)
  set(ZETHUS_CUDA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/stub")
  message(STATUS "CUDA plugin: compiling against the in-tree STUB headers; the plugin will refuse to create a context")
else()
  set(_zethus_cuda_candidates "${ZETHUS_CUDA_ROOT}")
  foreach(_zethus_cuda_var IN ITEMS CUDA_PATH CUDA_HOME)
    if(DEFINED ENV{${_zethus_cuda_var}})
      set(_zethus_cuda_env "$ENV{${_zethus_cuda_var}}")
      file(TO_CMAKE_PATH "${_zethus_cuda_env}" _zethus_cuda_env)
      list(APPEND _zethus_cuda_candidates "${_zethus_cuda_env}")
    endif()
  endforeach()
  list(APPEND _zethus_cuda_candidates "/usr/local/cuda")

  set(ZETHUS_CUDA_INCLUDE_DIR "")
  foreach(_zethus_cuda_root IN LISTS _zethus_cuda_candidates)
    if(_zethus_cuda_root AND EXISTS "${_zethus_cuda_root}/include/cuda_runtime_api.h"
       AND EXISTS "${_zethus_cuda_root}/include/cublas_v2.h")
      set(ZETHUS_CUDA_INCLUDE_DIR "${_zethus_cuda_root}/include")
      break()
    endif()
  endforeach()
  if(NOT ZETHUS_CUDA_INCLUDE_DIR)
    message(FATAL_ERROR "ZETHUS_ENABLE_CUDA is ON but include/cuda_runtime_api.h and include/cublas_v2.h were not "
                        "found under any of: ${_zethus_cuda_candidates}. Install the CUDA toolkit, pass "
                        "-DZETHUS_CUDA_ROOT=<toolkit root>, or pass -DZETHUS_CUDA_USE_STUB_HEADERS=ON for a "
                        "compile-only check.")
  endif()
  message(STATUS "CUDA toolkit headers: ${ZETHUS_CUDA_INCLUDE_DIR}")
endif()

# The GEMM runner lives beside the repository's other native kernels.
set(_zethus_kernels_src "${ZETHUS_REPO_ROOT}/backend/app/kernels/src")
add_library(zethus_backend_cuda SHARED
    src/cuda_backend.cpp
    src/cuda_context.cpp
    src/vendor.cpp
    "${_zethus_kernels_src}/zethus_gemm_cublas.cpp")
target_include_directories(zethus_backend_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
zethus_vendor_include(zethus_backend_cuda "${ZETHUS_CUDA_INCLUDE_DIR}")
if(ZETHUS_CUDA_USE_STUB_HEADERS)
  target_compile_definitions(zethus_backend_cuda PRIVATE ZETHUS_CUDA_STUB_HEADERS=1)
endif()
target_link_libraries(zethus_backend_cuda PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_cuda)
