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
  # For the device tests that drive the vendor stack themselves through zethus/cuda/vendor.hpp (cuda_veda_oracle_test launches a module of its
  # own next to the plugin's kernels); the tests' directory is a sibling of this one, so a variable local to this scope does not reach it. Set only
  # for the real headers: against the stub headers (no toolkit) there is nothing to launch.
  set(ZETHUS_CUDA_TOOLKIT_INCLUDE_DIR "${ZETHUS_CUDA_INCLUDE_DIR}" CACHE INTERNAL "CUDA toolkit headers the plugin was configured with")
endif()

# The runners and the kernels live beside the repository's other native kernels.
set(_zethus_kernels_src "${ZETHUS_REPO_ROOT}/backend/app/kernels/src")

# ---- the device images -----------------------------------------------------------------------------------------
# The plugin's device code is a few images (zethus_cuda_device_image below): the operation kernels, the Veda tile-order kernels and, as they
# arrive, the attention kernels. Each is compiled with nvcc into one cubin per architecture in ZETHUS_CUDA_OFFLOAD_ARCH and the bytes are
# embedded in the plugin as a generated source. A cubin is native code for exactly one architecture and the plugin ships no PTX: a driver can
# never JIT something for a card the build did not name, so a missing architecture is a clear Unsupported at the first operation and not a
# silent slow path. Building needs no GPU. All consumer Blackwell parts (the RTX 5050 to the RTX 5090, desktop and laptop) are compute
# capability 12.0, so the one default, sm_120, covers the family; a different architecture is a different entry in the list.
set(ZETHUS_CUDA_OFFLOAD_ARCH "sm_120" CACHE STRING
    "GPU architectures the CUDA plugin's device code is compiled for (a ;-separated list of real architectures; a device must match one exactly)")

# The nvcc that compiles the plugin's device code (found once, below, in the real-header configuration).
set(_zethus_nvcc_host_compiler "")
if(NOT ZETHUS_CUDA_USE_STUB_HEADERS)
  get_filename_component(_zethus_cuda_toolkit_root "${ZETHUS_CUDA_INCLUDE_DIR}/.." ABSOLUTE)
  # ZETHUS_NVCC (a cache entry find_program creates) is the nvcc that compiles the plugin's device code: bin/nvcc under the toolkit that supplied
  # the headers unless -DZETHUS_NVCC=<path> says otherwise. It is not declared with set(... CACHE) first: an empty cache value would stop the search.
  find_program(ZETHUS_NVCC NAMES nvcc nvcc.exe
      HINTS "${_zethus_cuda_toolkit_root}/bin"
      NO_DEFAULT_PATH)
  if(NOT ZETHUS_NVCC)
    message(FATAL_ERROR "ZETHUS_ENABLE_CUDA is ON but nvcc was not found under ${_zethus_cuda_toolkit_root}/bin. The device kernels "
                        "(backend/app/kernels/src/zethus_*_kernels.cu) are compiled with it. Install the CUDA toolkit's compiler or pass "
                        "-DZETHUS_NVCC=<path to nvcc>, or -DZETHUS_CUDA_USE_STUB_HEADERS=ON for a compile-only check.")
  endif()
  message(STATUS "CUDA device kernels: ${ZETHUS_NVCC} for ${ZETHUS_CUDA_OFFLOAD_ARCH}")
  if(NOT WIN32 AND CMAKE_CXX_COMPILER)
    # The host compiler the rest of the build uses, so that nvcc does not pick another one off the PATH.
    set(_zethus_nvcc_host_compiler -ccbin "${CMAKE_CXX_COMPILER}")
  endif()
endif()

# One device image of the plugin: zethus_cuda_device_image(<id> SOURCE <file.cu in the kernels directory> FUNCTION <the zethus::cuda function
# that returns it> [FLAGS <extra nvcc flags>] [DEPENDS <extra files>]).
#
# The source is compiled with nvcc into one cubin per architecture in ZETHUS_CUDA_OFFLOAD_ARCH, and the bytes are embedded in the plugin as a
# generated source that defines FUNCTION(). A cubin is native code for exactly one architecture and the plugin ships no PTX: a driver can never
# JIT something for a card the build did not name, so a missing architecture is a clear Unsupported at the first operation and not a silent slow
# path. Building needs no GPU. Each image is its own module on the device because its flags are its own: -lineinfo gives the profiler and the
# sanitizer source lines and changes no code; no image uses -use_fast_math.
#
# Sets ZETHUS_CUDA_<ID>_IMAGES_CPP (the generated source, for the plugin's source list) and the global property ZETHUS_CUDA_<ID>_IMAGES
# ("arch=cubin|arch=cubin", for the tests that read the cubins without a GPU; empty without device code).
function(zethus_cuda_device_image ID)
  cmake_parse_arguments(IMG "" "SOURCE;FUNCTION" "FLAGS;DEPENDS" ${ARGN})
  string(TOUPPER "${ID}" _upper)
  set(_images_cpp "${CMAKE_CURRENT_BINARY_DIR}/zethus_${ID}_images.cpp")
  set(_images_arg "")
  if(ZETHUS_CUDA_USE_STUB_HEADERS)
    # No compiler for device code in this configuration: the image list is empty, and the first operation that needs it says so.
    file(WRITE "${_images_cpp}.tmp"
"// Generated by native/backends/cuda/CMakeLists.txt for the stub-header configuration: there is no nvcc, so there is no device code. Do not edit.
#include <span>

#include \"zethus/cuda/runners.hpp\"

namespace zethus::cuda {

std::span<const DeviceImage> ${IMG_FUNCTION}() noexcept { return {}; }

}  // namespace zethus::cuda
")
    configure_file("${_images_cpp}.tmp" "${_images_cpp}" COPYONLY)
  else()
    set(_source "${_zethus_kernels_src}/${IMG_SOURCE}")
    set(_images "")
    set(_image_files "")
    foreach(_arch IN LISTS ZETHUS_CUDA_OFFLOAD_ARCH)
      set(_image "${CMAKE_CURRENT_BINARY_DIR}/zethus_${ID}_${_arch}.cubin")
      add_custom_command(
          OUTPUT "${_image}"
          COMMAND "${ZETHUS_NVCC}" ${_zethus_nvcc_host_compiler} -cubin "-arch=${_arch}" -O3 -std=c++17 -lineinfo
                  -Werror all-warnings ${IMG_FLAGS} "-I${_zethus_kernels_src}" -o "${_image}" "${_source}"
          DEPENDS "${_source}" ${IMG_DEPENDS}
          COMMENT "Compiling the CUDA ${ID} kernels for ${_arch}"
          VERBATIM)
      list(APPEND _images "${_arch}=${_image}")
      list(APPEND _image_files "${_image}")
    endforeach()
    list(JOIN _images "|" _images_arg)

    add_custom_command(
        OUTPUT "${_images_cpp}"
        COMMAND "${CMAKE_COMMAND}" "-DIMAGES=${_images_arg}" "-DOUTPUT=${_images_cpp}"
                "-DFUNCTION=${IMG_FUNCTION}" "-DSOURCE=${IMG_SOURCE}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
        DEPENDS ${_image_files} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_device_images.cmake"
        COMMENT "Embedding the CUDA ${ID} kernels in the plugin"
        VERBATIM)
  endif()
  set_property(GLOBAL PROPERTY ZETHUS_CUDA_${_upper}_IMAGES "${_images_arg}")
  set(ZETHUS_CUDA_${_upper}_IMAGES_CPP "${_images_cpp}" PARENT_SCOPE)
endfunction()

# The operations of ABI 1.1 to 1.16 (the convolution kernels are in zethus_conv_kernels.cuh, which zethus_ops_kernels.cu includes). No
# -use_fast_math and no -fmad=false: the file's own contract (zethus_ops_kernels.cu) is default precision, with the products that must stay two
# roundings written __fmul_rn / __fadd_rn.
zethus_cuda_device_image(ops SOURCE zethus_ops_kernels.cu FUNCTION ops_device_images
    DEPENDS "${_zethus_kernels_src}/zethus_conv_kernels.cuh" "${_zethus_kernels_src}/zethus_conv_args.h")
# The Veda tile-order operations (ABI 1.5, 1.7, 1.8): moves, TripPool, the predictor's scores, the gated return.
zethus_cuda_device_image(veda SOURCE zethus_veda_kernels.cu FUNCTION veda_device_images)
# The attention operations (ABI 1.4). -fmad=false so that no multiply is silently fused into an add: the products the kernels want fused (the dense
# kernel's exponent, scale * s - scale * m) are written __fmaf_rn, and the one operation that is defined bit for bit (VEDA_SPARSE_ATTN) says which of
# its products are fused (one: the running row sum) and which are not (the ABI: "must not contract the scale multiply").
zethus_cuda_device_image(attn SOURCE zethus_attn_kernels.cu FUNCTION attn_device_images FLAGS -fmad=false)

# ---- the plugin ------------------------------------------------------------------------------------------------
add_library(zethus_backend_cuda SHARED
    src/cuda_backend.cpp
    src/cuda_context.cpp
    src/vendor.cpp
    "${_zethus_kernels_src}/zethus_gemm_cublas.cpp"
    "${_zethus_kernels_src}/zethus_ops_cuda.cpp"
    "${_zethus_kernels_src}/zethus_veda_cuda.cpp"
    "${_zethus_kernels_src}/zethus_attn_cuda.cpp"
    "${_zethus_kernels_src}/zethus_nvfp4_cuda.cpp"
    "${ZETHUS_CUDA_OPS_IMAGES_CPP}"
    "${ZETHUS_CUDA_VEDA_IMAGES_CPP}"
    "${ZETHUS_CUDA_ATTN_IMAGES_CPP}")
target_include_directories(zethus_backend_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The runner translates between the ABI's descriptor and the kernels' arguments; the argument headers are in-tree.
target_include_directories(zethus_backend_cuda PRIVATE "${_zethus_kernels_src}")
zethus_vendor_include(zethus_backend_cuda "${ZETHUS_CUDA_INCLUDE_DIR}")
if(ZETHUS_CUDA_USE_STUB_HEADERS)
  target_compile_definitions(zethus_backend_cuda PRIVATE ZETHUS_CUDA_STUB_HEADERS=1)
endif()
target_link_libraries(zethus_backend_cuda PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_cuda)
