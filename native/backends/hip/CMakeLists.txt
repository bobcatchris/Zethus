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
            "-DFUNCTION=ops_device_images" "-DSOURCE=zethus_ops_kernels.hip"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_ops_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP operation kernels in the plugin"
    VERBATIM)

# The code objects themselves, for the test that reads them without a GPU (native/tests/backends/hip_image_test.cpp).
set_property(GLOBAL PROPERTY ZETHUS_HIP_OPS_IMAGES "${_zethus_ops_images_arg}")

# ---- the attention kernels -------------------------------------------------------------------------------------
# veda_sparse_rdna3.hip and flash_rdna3.hip are wrapped by zethus_attn_entry.hip and compiled into their OWN device
# code object, zethus_attn_<arch>.co, with -ffp-contract=off. The flag is not a tuning knob: with the default
# contraction the backend fuses the score's scale multiply and the softmax's subtraction into one fma wherever that
# helps register allocation, and the bits change. Veda selects the tiles of the next layer and step by a discrete
# top-k of this kernel's output, so a kernel that was 5e-5 off in relative L2 drifted the final latents to cosine
# 0.95-0.98 on a 20-step run. The file must never be #included into zethus_ops_kernels.hip: one code object per
# source is what keeps these flags their own.
set(_zethus_attn_source "${_zethus_kernels_src}/zethus_attn_entry.hip")
set(_zethus_attn_images "")
set(_zethus_attn_image_files "")
foreach(_zethus_arch IN LISTS ZETHUS_HIP_OFFLOAD_ARCH)
  set(_zethus_attn_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_attn_${_zethus_arch}.co")
  add_custom_command(
      OUTPUT "${_zethus_attn_image}"
      COMMAND "${ZETHUS_HIP_CLANG}" -x hip "--offload-arch=${_zethus_arch}" --offload-device-only --no-gpu-bundle-output
              -O3 -std=c++17 -ffp-contract=off "--rocm-path=${_zethus_hip_sdk}" -Wall -Wextra -Werror
              -Wno-unused-parameter -Wno-unused-variable
              -I${_zethus_kernels_src} -I${ZETHUS_REPO_ROOT}/native/runtime/include
              -I${ZETHUS_REPO_ROOT}/native/backends/common/include
              "${_zethus_attn_source}" -o "${_zethus_attn_image}"
      DEPENDS "${_zethus_attn_source}" "${_zethus_kernels_src}/zethus_attn_args.h"
              "${_zethus_kernels_src}/veda_sparse_rdna3.hip" "${_zethus_kernels_src}/flash_rdna3.hip"
              "${ZETHUS_REPO_ROOT}/native/backends/common/include/zethus/backend/attn.hpp"
      COMMENT "Compiling the HIP attention kernels for ${_zethus_arch} (-ffp-contract=off)"
      VERBATIM)
  list(APPEND _zethus_attn_images "${_zethus_arch}=${_zethus_attn_image}")
  list(APPEND _zethus_attn_image_files "${_zethus_attn_image}")
endforeach()
list(JOIN _zethus_attn_images "|" _zethus_attn_images_arg)

set(_zethus_attn_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_attn_images.cpp")
add_custom_command(
    OUTPUT "${_zethus_attn_images_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_zethus_attn_images_arg}" "-DOUTPUT=${_zethus_attn_images_cpp}"
            "-DFUNCTION=attn_device_images" "-DSOURCE=zethus_attn_entry.hip"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_attn_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP attention kernels in the plugin"
    VERBATIM)

# The attention code objects, for hip_veda_test (native/tests/backends/hip_veda_test.cpp).
set_property(GLOBAL PROPERTY ZETHUS_HIP_ATTN_IMAGES "${_zethus_attn_images_arg}")

# ---- the Veda tile-order kernels --------------------------------------------------------------------------------
# The ABI 1.5 operations (GATHER_TILES, SCATTER_TILES, TRIP_POOL) in their own code object: they move and pool the packed
# sequence, they share nothing with the attention kernels' arithmetic, and keeping them apart keeps each object's flags
# and its measurements readable.
set(_zethus_veda_source "${_zethus_kernels_src}/zethus_veda_kernels.hip")
set(_zethus_veda_images "")
set(_zethus_veda_image_files "")
foreach(_zethus_arch IN LISTS ZETHUS_HIP_OFFLOAD_ARCH)
  set(_zethus_veda_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_veda_${_zethus_arch}.co")
  add_custom_command(
      OUTPUT "${_zethus_veda_image}"
      COMMAND "${ZETHUS_HIP_CLANG}" -x hip "--offload-arch=${_zethus_arch}" --offload-device-only --no-gpu-bundle-output
              -O3 -std=c++17 -ffp-contract=off "--rocm-path=${_zethus_hip_sdk}" -Wall -Wextra -Werror
              -Wno-unused-parameter -Wno-unused-variable
              -I${_zethus_kernels_src}
              "${_zethus_veda_source}" -o "${_zethus_veda_image}"
      DEPENDS "${_zethus_veda_source}" "${_zethus_kernels_src}/zethus_veda_args.h"
      COMMENT "Compiling the HIP Veda tile-order kernels for ${_zethus_arch}"
      VERBATIM)
  list(APPEND _zethus_veda_images "${_zethus_arch}=${_zethus_veda_image}")
  list(APPEND _zethus_veda_image_files "${_zethus_veda_image}")
endforeach()
list(JOIN _zethus_veda_images "|" _zethus_veda_images_arg)

set(_zethus_veda_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_veda_images.cpp")
add_custom_command(
    OUTPUT "${_zethus_veda_images_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_zethus_veda_images_arg}" "-DOUTPUT=${_zethus_veda_images_cpp}"
            "-DFUNCTION=veda_device_images" "-DSOURCE=zethus_veda_kernels.hip"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_veda_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP Veda tile-order kernels in the plugin"
    VERBATIM)
set_property(GLOBAL PROPERTY ZETHUS_HIP_VEDA_IMAGES "${_zethus_veda_images_arg}")

# ---- the W4A8 decode kernel (Z-823) -----------------------------------------------------------------------------
# zethus_w4a8_kernels.hip compiled into its own code object per architecture. The decode is integer rounding (the
# ties-to-even is done in integer arithmetic so no float flag can move it), it shares nothing with the ops, attention
# or Veda kernels, and keeping it apart keeps its object and its measurements readable. Reached through the dispatch
# table (zethus/hip/dispatch.hpp) by the symbol name in zethus_w4a8_args.h.
set(_zethus_w4a8_source "${_zethus_kernels_src}/zethus_w4a8_kernels.hip")
set(_zethus_w4a8_images "")
set(_zethus_w4a8_image_files "")
foreach(_zethus_arch IN LISTS ZETHUS_HIP_OFFLOAD_ARCH)
  set(_zethus_w4a8_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_w4a8_${_zethus_arch}.co")
  add_custom_command(
      OUTPUT "${_zethus_w4a8_image}"
      COMMAND "${ZETHUS_HIP_CLANG}" -x hip "--offload-arch=${_zethus_arch}" --offload-device-only --no-gpu-bundle-output
              -O3 -std=c++17 -ffp-contract=off "--rocm-path=${_zethus_hip_sdk}" -Wall -Wextra -Werror
              -Wno-unused-parameter -Wno-unused-variable
              -I${_zethus_kernels_src}
              "${_zethus_w4a8_source}" -o "${_zethus_w4a8_image}"
      DEPENDS "${_zethus_w4a8_source}" "${_zethus_kernels_src}/zethus_w4a8_args.h"
      COMMENT "Compiling the HIP W4A8 decode kernel for ${_zethus_arch}"
      VERBATIM)
  list(APPEND _zethus_w4a8_images "${_zethus_arch}=${_zethus_w4a8_image}")
  list(APPEND _zethus_w4a8_image_files "${_zethus_w4a8_image}")
endforeach()
list(JOIN _zethus_w4a8_images "|" _zethus_w4a8_images_arg)

set(_zethus_w4a8_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_w4a8_images.cpp")
add_custom_command(
    OUTPUT "${_zethus_w4a8_images_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_zethus_w4a8_images_arg}" "-DOUTPUT=${_zethus_w4a8_images_cpp}"
            "-DFUNCTION=w4a8_device_images" "-DSOURCE=zethus_w4a8_kernels.hip"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_w4a8_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP W4A8 decode kernel in the plugin"
    VERBATIM)
set_property(GLOBAL PROPERTY ZETHUS_HIP_W4A8_IMAGES "${_zethus_w4a8_images_arg}")

# ---- the NVFP4 decode kernel ------------------------------------------------------------------------------------
set(_zethus_nvfp4_source "${_zethus_kernels_src}/zethus_nvfp4_kernels.hip")
set(_zethus_nvfp4_images "")
set(_zethus_nvfp4_image_files "")
foreach(_zethus_arch IN LISTS ZETHUS_HIP_OFFLOAD_ARCH)
  set(_zethus_nvfp4_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_nvfp4_${_zethus_arch}.co")
  add_custom_command(
      OUTPUT "${_zethus_nvfp4_image}"
      COMMAND "${ZETHUS_HIP_CLANG}" -x hip "--offload-arch=${_zethus_arch}" --offload-device-only --no-gpu-bundle-output
              -O3 -std=c++17 -ffp-contract=off "--rocm-path=${_zethus_hip_sdk}" -Wall -Wextra -Werror
              -Wno-unused-parameter -Wno-unused-variable
              -I${_zethus_kernels_src}
              "${_zethus_nvfp4_source}" -o "${_zethus_nvfp4_image}"
      DEPENDS "${_zethus_nvfp4_source}" "${_zethus_kernels_src}/zethus_nvfp4_args.h"
      COMMENT "Compiling the HIP NVFP4 decode kernel for ${_zethus_arch}"
      VERBATIM)
  list(APPEND _zethus_nvfp4_images "${_zethus_arch}=${_zethus_nvfp4_image}")
  list(APPEND _zethus_nvfp4_image_files "${_zethus_nvfp4_image}")
endforeach()
list(JOIN _zethus_nvfp4_images "|" _zethus_nvfp4_images_arg)

set(_zethus_nvfp4_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_nvfp4_images.cpp")
add_custom_command(
    OUTPUT "${_zethus_nvfp4_images_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_zethus_nvfp4_images_arg}" "-DOUTPUT=${_zethus_nvfp4_images_cpp}"
            "-DFUNCTION=nvfp4_device_images" "-DSOURCE=zethus_nvfp4_kernels.hip"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    DEPENDS ${_zethus_nvfp4_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
    COMMENT "Embedding the HIP NVFP4 decode kernel in the plugin"
    VERBATIM)
set_property(GLOBAL PROPERTY ZETHUS_HIP_NVFP4_IMAGES "${_zethus_nvfp4_images_arg}")

# ---- the plugin ------------------------------------------------------------------------------------------------
# The implementation is an object library so that the attention test can link the very same objects the DLL is made
# of: the plugin exports one symbol (zethus_backend_get_api) and nothing else, by design, so a test that needs the
# runner classes links them instead of importing them.
add_library(zethus_hip_impl OBJECT
    src/hip_backend.cpp
    src/hip_context.cpp
    src/hip_memory.cpp
    src/vendor.cpp
    "${_zethus_kernels_src}/zethus_gemm_rocblas.cpp"
    "${_zethus_kernels_src}/zethus_gemm_hipblas.cpp"
    "${_zethus_kernels_src}/zethus_ops_hip.cpp"
    "${_zethus_kernels_src}/zethus_attn_hip.cpp"
    "${_zethus_kernels_src}/zethus_veda_hip.cpp"
    "${_zethus_kernels_src}/zethus_w4a8_hip.cpp"
    "${_zethus_kernels_src}/zethus_nvfp4_hip.cpp"

    "${_zethus_ops_images_cpp}"
    "${_zethus_attn_images_cpp}"
    "${_zethus_veda_images_cpp}"
    "${_zethus_w4a8_images_cpp}"
    "${_zethus_nvfp4_images_cpp}")

target_include_directories(zethus_hip_impl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The runner translates between the ABI's descriptor and the kernels' arguments; both headers are in-tree.
target_include_directories(zethus_hip_impl PRIVATE "${_zethus_kernels_src}")
zethus_vendor_include(zethus_hip_impl "${ZETHUS_HIP_INCLUDE_DIR}")
target_compile_definitions(zethus_hip_impl PRIVATE __HIP_PLATFORM_AMD__=1)
target_link_libraries(zethus_hip_impl PUBLIC zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_hip_impl)

add_library(zethus_backend_hip SHARED $<TARGET_OBJECTS:zethus_hip_impl>)
target_link_libraries(zethus_backend_hip PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_hip)

# ---- the attention test ----------------------------------------------------------------------------------------
# hip_veda_test.cpp lives with the other backend tests, but it is registered here: it links zethus_hip_impl (the
# plugin's own objects) because the attention runners are not (yet) reachable through the C ABI, which freezes them
# at ABI 1.4. Registering it from this directory also keeps native/tests/CMakeLists.txt free of targets that only
# exist under ZETHUS_ENABLE_HIP. The test skips its GPU cases when no lease is held (it is not registered as a GPU
# test: its CPU cases check the reference and the code objects on every machine).
zethus_add_test(hip_veda_test
    SOURCES "${ZETHUS_REPO_ROOT}/native/tests/backends/hip_veda_test.cpp"
    LIBS zethus_hip_impl zethus_backend_kit zethus_backend_host zethus_h3_vsa zethus_formats
    DEPENDS zethus_backend_hip
    SKIPPABLE
    TIMEOUT 1800)
target_include_directories(hip_veda_test PRIVATE "${_zethus_kernels_src}")
zethus_vendor_include(hip_veda_test "${ZETHUS_HIP_INCLUDE_DIR}")
target_compile_definitions(hip_veda_test PRIVATE
    ZETHUS_HIP_ATTN_IMAGES="${_zethus_attn_images_arg}"
    ZETHUS_HIP_OPS_IMAGES="${_zethus_ops_images_arg}")

# The W4A8 device decode on the card (Z-823 build half, native/tests/backends/hip_w4a8_device_test.cpp). The kernel is
# reached through the dispatch table (zethus/hip/dispatch.hpp) and its code object is this plugin's own, so the test
# links zethus_hip_impl. It gates on the GPU lease and SKIPS without one, never passing vacuously, so it is safe to
# land and run in CI before a card window; without a lease every case skips, exactly as hip_veda_test's do.
zethus_add_test(hip_w4a8_device_test
    SOURCES "${ZETHUS_REPO_ROOT}/native/tests/backends/hip_w4a8_device_test.cpp"
    LIBS zethus_hip_impl zethus_backend_kit zethus_formats
    DEPENDS zethus_backend_hip
    SKIPPABLE
    TIMEOUT 600)
target_include_directories(hip_w4a8_device_test PRIVATE "${_zethus_kernels_src}")
zethus_vendor_include(hip_w4a8_device_test "${ZETHUS_HIP_INCLUDE_DIR}")

# FastH3's VSA provider against the engine's own layer, on the inputs the engine ran it with (Z-148, native/tests/core/h3_vsa_legacy_test.cpp). It
# loads the plugin through the C ABI as the pipeline does, so it links no HIP object; it is registered here because the card case needs the HIP
# plugin built (and a GPU lease: the two CPU cases run without). It reads what native/tools/gateway_session/h3_probe.ps1 writes under
# Temp/golden/ and is skipped without it.
zethus_add_test(h3_vsa_legacy_test
    SOURCES "${ZETHUS_REPO_ROOT}/native/tests/core/h3_vsa_legacy_test.cpp"
    LIBS zethus_backend_host zethus_h3_vsa zethus_formats
    DEPENDS zethus_backend_hip
    LABELS real-files
    SKIPPABLE
    TIMEOUT 3600)

# What the card's GEMM implementations reach at the shapes FastH3 runs (native/tests/backends/hip_gemm_bench_test.cpp): a table, not a check. It
# takes the GPU for a minute, so it carries the real-files label and runs only when asked for, under a lease.
zethus_add_test(hip_gemm_bench_test
    SOURCES "${ZETHUS_REPO_ROOT}/native/tests/backends/hip_gemm_bench_test.cpp"
    LIBS zethus_backend_host
    DEPENDS zethus_backend_hip
    LABELS real-files
    SKIPPABLE
    TIMEOUT 1800)