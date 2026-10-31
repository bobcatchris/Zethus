# Build metadata for `zethus-core --version`, backend manifests and receipts.
#
# `zethus_generate_build_info()` writes the header once at configure time, so the include directory exists before the first compile, and adds
# the `zethus_build_info_refresh` target, which every build runs first: it reads the git commit and the state of the native sources again and
# rewrites the header only if a value changed. A binary therefore reports the tree it was built from, not the tree the last CMake configure saw,
# and a build with nothing new in git leaves the header alone, so the five files that include it stay compiled.
#
# There is no timestamp. The working-tree state only looks at the paths this domain owns: the repository is shared with other agents, and their
# uncommitted edits must not make a native build report itself dirty.
include_guard(GLOBAL)

# Sets <commit_var> to the short HEAD and <state_var> to "clean", "modified" or "unknown" (no git, or not a checkout). Needs ZETHUS_REPO_ROOT
# and, to find anything, GIT_EXECUTABLE; it is also what the refresh script (cmake -P, no project around it) calls.
function(zethus_read_git_state commit_var state_var)
  set(_commit "unknown")
  set(_state "unknown")
  if(GIT_EXECUTABLE)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short=12 HEAD
        WORKING_DIRECTORY "${ZETHUS_REPO_ROOT}"
        OUTPUT_VARIABLE _git_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _git_rc)
    if(_git_rc EQUAL 0 AND NOT _git_head STREQUAL "")
      set(_commit "${_git_head}")
      execute_process(
          COMMAND "${GIT_EXECUTABLE}" status --porcelain --
                  native CMakeLists.txt CMakePresets.json
                  backend/app/kernels/src/zethus_gemm_rocblas.cpp
                  backend/app/kernels/src/zethus_gemm_hipblas.cpp
                  backend/app/kernels/src/zethus_gemm_cublas.cpp
          WORKING_DIRECTORY "${ZETHUS_REPO_ROOT}"
          OUTPUT_VARIABLE _git_status
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
          RESULT_VARIABLE _git_rc2)
      if(_git_rc2 EQUAL 0)
        if(_git_status STREQUAL "")
          set(_state "clean")
        else()
          set(_state "modified")
        endif()
      endif()
    endif()
  endif()
  set(${commit_var} "${_commit}" PARENT_SCOPE)
  set(${state_var} "${_state}" PARENT_SCOPE)
endfunction()

function(zethus_generate_build_info)
  find_package(Git QUIET)
  zethus_read_git_state(ZETHUS_GIT_COMMIT ZETHUS_GIT_STATE)
  if(CMAKE_BUILD_TYPE)
    set(ZETHUS_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
  else()
    set(ZETHUS_BUILD_TYPE "multi-config")
  endif()
  string(REPLACE ";" "+" ZETHUS_SANITIZERS_TEXT "${ZETHUS_SANITIZERS}")
  if(ZETHUS_ENABLE_HIP)
    set(ZETHUS_HIP_ENABLED_BOOL "true")
  else()
    set(ZETHUS_HIP_ENABLED_BOOL "false")
  endif()
  if(ZETHUS_ENABLE_CUDA)
    set(ZETHUS_CUDA_ENABLED_BOOL "true")
  else()
    set(ZETHUS_CUDA_ENABLED_BOOL "false")
  endif()

  set(_out_dir "${CMAKE_BINARY_DIR}/generated/zethus")
  set(_template "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/build_info.hpp.in")
  configure_file("${_template}" "${_out_dir}/build_info.hpp" @ONLY)

  # Everything in the header that a build cannot change, for the refresh script (which has no project to read it from). Written only when
  # it differs, so a re-configure of the same tree does not make the refresh target look newer.
  set(_vars_file "${_out_dir}/build_info_vars.cmake")
  file(CONFIGURE OUTPUT "${_vars_file}" @ONLY CONTENT [==[
set(PROJECT_VERSION "@PROJECT_VERSION@")
set(ZETHUS_BUILD_TYPE "@ZETHUS_BUILD_TYPE@")
set(CMAKE_CXX_COMPILER_ID "@CMAKE_CXX_COMPILER_ID@")
set(CMAKE_CXX_COMPILER_VERSION "@CMAKE_CXX_COMPILER_VERSION@")
set(ZETHUS_GPU_ARCH "@ZETHUS_GPU_ARCH@")
set(ZETHUS_SANITIZERS_TEXT "@ZETHUS_SANITIZERS_TEXT@")
set(ZETHUS_HIP_ENABLED_BOOL "@ZETHUS_HIP_ENABLED_BOOL@")
set(ZETHUS_CUDA_ENABLED_BOOL "@ZETHUS_CUDA_ENABLED_BOOL@")
]==])

  if(NOT TARGET zethus_build_info)
    add_library(zethus_build_info INTERFACE)
    target_include_directories(zethus_build_info INTERFACE "${CMAKE_BINARY_DIR}/generated")
  endif()
  if(NOT TARGET zethus_build_info_refresh)
    # Always out of date (no output of its own), so it runs at the start of every build; the header is its byproduct, and CMake's Ninja rules
    # re-stat it afterwards, so a header left as it was does not rebuild what includes it.
    add_custom_target(zethus_build_info_refresh
        COMMAND "${CMAKE_COMMAND}"
                "-DZETHUS_REPO_ROOT=${ZETHUS_REPO_ROOT}"
                "-DZETHUS_GIT_EXECUTABLE=${GIT_EXECUTABLE}"
                "-DZETHUS_BUILD_INFO_VARS=${_vars_file}"
                "-DZETHUS_BUILD_INFO_TEMPLATE=${_template}"
                "-DZETHUS_BUILD_INFO_OUT=${_out_dir}/build_info.hpp"
                -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ZethusBuildInfoRefresh.cmake"
        BYPRODUCTS "${_out_dir}/build_info.hpp"
        COMMENT "Reading the git commit and state of the native sources"
        VERBATIM)
    add_dependencies(zethus_build_info zethus_build_info_refresh)
  endif()
endfunction()
