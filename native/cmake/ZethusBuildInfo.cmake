# Build metadata for `zethus-core --version`, backend manifests and receipts.
#
# Recorded at configure time. There is no timestamp, so two configures of the same tree produce an
# identical header and incremental builds stay incremental. The working-tree state only looks at the
# paths this domain owns: the repository is shared with other agents, and their uncommitted edits
# must not make a native build report itself dirty.
include_guard(GLOBAL)

function(zethus_generate_build_info)
  set(_commit "unknown")
  set(_state "unknown")
  find_package(Git QUIET)
  if(Git_FOUND)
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

  set(ZETHUS_GIT_COMMIT "${_commit}")
  set(ZETHUS_GIT_STATE "${_state}")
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
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/build_info.hpp.in"
                 "${_out_dir}/build_info.hpp" @ONLY)

  if(NOT TARGET zethus_build_info)
    add_library(zethus_build_info INTERFACE)
    target_include_directories(zethus_build_info INTERFACE "${CMAKE_BINARY_DIR}/generated")
  endif()
endfunction()
