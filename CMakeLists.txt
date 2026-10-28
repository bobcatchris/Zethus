# Zethus native backend: top-level CMake project.
#
# Everything C++ lives under native/ (see docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md, section 5). This
# file only pins the toolchain contract and hands over to native/. Configure with a preset:
#
#     cmake --preset windows-msvc-release
#     cmake --build --preset windows-msvc-release
#     ctest --preset windows-msvc-release
#
# or run native/tools/build.ps1, which also sets up the MSVC environment and keeps every temp file
# on the repository drive (AGENTS.md rule 2).
cmake_minimum_required(VERSION 3.28)

project(zethus
        VERSION 0.1.0
        DESCRIPTION "Zethus native inference backend (zethus-core)"
        LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- build-tree hygiene -----------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not allowed. Configure with a preset, for example:\n"
                      "  cmake --preset windows-msvc-release")
endif()

option(ZETHUS_ALLOW_ANY_BUILD_DIR
       "Allow a build tree on a different drive than the sources (Windows only; the default refuses it)" OFF)
if(WIN32 AND NOT ZETHUS_ALLOW_ANY_BUILD_DIR)
  # Scratch output stays on the repository drive; the system drive is small and shared.
  cmake_path(GET CMAKE_SOURCE_DIR ROOT_NAME _zethus_src_drive)
  cmake_path(GET CMAKE_BINARY_DIR ROOT_NAME _zethus_bin_drive)
  string(TOUPPER "${_zethus_src_drive}" _zethus_src_drive)
  string(TOUPPER "${_zethus_bin_drive}" _zethus_bin_drive)
  if(NOT _zethus_src_drive STREQUAL _zethus_bin_drive)
    message(FATAL_ERROR "The build tree (${CMAKE_BINARY_DIR}) is not on the drive of the sources "
                        "(${CMAKE_SOURCE_DIR}). Build under <repo>/Temp/build, or pass "
                        "-DZETHUS_ALLOW_ANY_BUILD_DIR=ON when you really mean it.")
  endif()
  foreach(_zethus_tmpvar IN ITEMS TEMP TMP)
    if(DEFINED ENV{${_zethus_tmpvar}})
      set(_zethus_tmp_path "$ENV{${_zethus_tmpvar}}")
      cmake_path(GET _zethus_tmp_path ROOT_NAME _zethus_tmp_drive)
      string(TOUPPER "${_zethus_tmp_drive}" _zethus_tmp_drive)
      if(NOT _zethus_tmp_drive STREQUAL _zethus_src_drive)
        message(WARNING "%${_zethus_tmpvar}% points at ${_zethus_tmp_path}, which is not on the "
                        "repository drive; compilers will write scratch files there. "
                        "native/tools/build.ps1 redirects it into <repo>/Temp.")
      endif()
    endif()
  endforeach()
endif()

# --- options ---------------------------------------------------------------------------------------
option(ZETHUS_BUILD_TESTS "Build the host test executables and register them with CTest" ON)
option(ZETHUS_ENABLE_HIP  "Build the HIP backend plugin (rocBLAS and hipBLAS GEMM runners)" OFF)
option(ZETHUS_ENABLE_CUDA "Build the CUDA backend plugin (cuBLAS GEMM runner)" OFF)
option(ZETHUS_WARNINGS_AS_ERRORS "Treat warnings in Zethus code as errors" ON)
set(ZETHUS_SANITIZERS "" CACHE STRING
    "Sanitizers for host code, semicolon separated: address;undefined (GCC/Clang) or address (MSVC)")
set(ZETHUS_GPU_ARCH "" CACHE STRING
    "GPU architecture this build targets, recorded in the build metadata: gfx1100, gfx1201 or sm_120")

enable_testing()
add_subdirectory(native)
