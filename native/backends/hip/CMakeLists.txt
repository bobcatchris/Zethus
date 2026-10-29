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

# The runners and the kernels live beside the repository's other native kernels.
set(_zethus_kernels_src "${ZETHUS_REPO_ROOT}/backend/app/kernels/src")

# ---- the operation kernels -------------------------------------------------------------------------------------
# zethus_ops_kernels.hip (the ABI 1.1 and 1.2 operations as GPU kernels; the 1.2 convolution kernels are in
# zethus_conv_kernels.hpp, which it includes) is compiled with the SDK's own clang into one device
# code object per architecture in ZETHUS_HIP_OFFLOAD_ARCH, and the bytes are embedded in the plugin as a generated
# source. Building needs no GPU; a context loads the image for its device the first time it runs an operation, and a
# device whose architecture was not built is Unsupported with a message that says which were.
set(ZETHUS_HIP_OFFLOAD_ARCH "gfx1100" CACHE STRING
    "GPU architectures the HIP plugin's operation kernels are compiled for (a ;-separated list; a device must match one)")
string(REGEX REPLACE "/+$" "" _zethus_hip_sdk "${ZETHUS_HIP_ROOT_USED}")
find_program(ZETHUS_HIP_CLANG NAMES clang++ clang
    HINTS "${_zethus_hip_sdk}/bin" "${_zethus_hip_sdk}/llvm/bin"
    NO_DEFAULT_PATH)
if(NOT ZETHUS_HIP_CLANG)
  message(FATAL_ERROR "ZETHUS_ENABLE_HIP is ON but the HIP SDK's clang was not found under ${_zethus_hip_sdk}/bin or "
                      "${_zethus_hip_sdk}/llvm/bin. The operation kernels (backend/app/kernels/src/zethus_ops_kernels.hip) "
                      "are compiled with it. Install the HIP SDK or pass -DZETHUS_HIP_CLANG=<path to clang++>.")
endif()
message(STATUS "HIP operation kernels: ${ZETHUS_HIP_CLANG} for ${ZETHUS_HIP_OFFLOAD_ARCH}")

set(_zethus_ops_source "${_zethus_kernels_src}/zethus_ops_kernels.hip")
set(_zethus_ops_images "")
set(_zethus_ops_image_files "")
foreach(_zethus_arch IN LISTS ZETHUS_HIP_OFFLOAD_ARCH)
  set(_zethus_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_ops_${_zethus_arch}.co")
  # --no-gpu-bundle-output: the raw ELF code object, which hipModuleLoadData takes directly (the default is a
  # clang offload bundle wrapping it).
  add_custom_command(
      OUTPUT "${_zethus_image}"
      COMMAND "${ZETHUS_HIP_CLANG}" -x hip "--offload-arch=${_zethus_arch}" --offload-device-only --no-gpu-bundle-output
              -O3 -std=c++17 "--rocm-path=${_zethus_hip_sdk}" -Wall -Wextra -Werror
              "${_zethus_ops_source}" -o "${_zethus_image}"
      DEPENDS "${_zethus_ops_source}" "${_zethus_kernels_src}/zethus_conv_kernels.hpp" "${_zethus_kernels_src}/zethus_conv_args.h"
      COMMENT "Compiling the HIP operation kernels for ${_zethus_arch}"
      VERBATIM)
  list(APPEND _zethus_ops_images "${_zethus_arch}=${_zethus_image}")
  list(APPEND _zethus_ops_image_files "${_zethus_image}")
endforeach()
list(JOIN _zethus_ops_images "|" _zethus_ops_images_arg)

set(_zethus_ops_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_ops_images.cpp")
add_custom_command(
    OUTPUT "${_zethus_ops_images_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_zethus_ops_images_arg}" "-DOUTPUT=${_zethus_ops_images_cpp}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_ops_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP operation kernels in the plugin"
    VERBATIM)

# The code objects themselves, for the test that reads them without a GPU (native/tests/backends/hip_image_test.cpp).
set_property(GLOBAL PROPERTY ZETHUS_HIP_OPS_IMAGES "${_zethus_ops_images_arg}")

add_library(zethus_backend_hip SHARED
    src/hip_backend.cpp
    src/hip_context.cpp
    src/vendor.cpp
    "${_zethus_kernels_src}/zethus_gemm_rocblas.cpp"
    "${_zethus_kernels_src}/zethus_gemm_hipblas.cpp"
    "${_zethus_kernels_src}/zethus_ops_hip.cpp"
    "${_zethus_ops_images_cpp}")
target_include_directories(zethus_backend_hip PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
zethus_vendor_include(zethus_backend_hip "${ZETHUS_HIP_INCLUDE_DIR}")
target_compile_definitions(zethus_backend_hip PRIVATE __HIP_PLATFORM_AMD__=1)
target_link_libraries(zethus_backend_hip PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_hip)
