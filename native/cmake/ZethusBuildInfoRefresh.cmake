# Run by the `zethus_build_info_refresh` target at the start of every build (see ZethusBuildInfo.cmake):
#
#   cmake -DZETHUS_REPO_ROOT=... -DZETHUS_GIT_EXECUTABLE=... -DZETHUS_BUILD_INFO_VARS=... -DZETHUS_BUILD_INFO_TEMPLATE=...
#         -DZETHUS_BUILD_INFO_OUT=... -P ZethusBuildInfoRefresh.cmake
#
# Reads the git commit and the state of the native sources and writes the header from the template. `configure_file` leaves an output that
# already has the same content untouched (not even its timestamp), which is what keeps an unchanged tree from recompiling the files that
# include the header.
cmake_minimum_required(VERSION 3.28)

foreach(_required ZETHUS_REPO_ROOT ZETHUS_BUILD_INFO_VARS ZETHUS_BUILD_INFO_TEMPLATE ZETHUS_BUILD_INFO_OUT)
  if(NOT DEFINED ${_required})
    message(FATAL_ERROR "ZethusBuildInfoRefresh.cmake: ${_required} is not set")
  endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/ZethusBuildInfo.cmake")
include("${ZETHUS_BUILD_INFO_VARS}")
set(GIT_EXECUTABLE "${ZETHUS_GIT_EXECUTABLE}")
zethus_read_git_state(ZETHUS_GIT_COMMIT ZETHUS_GIT_STATE)
configure_file("${ZETHUS_BUILD_INFO_TEMPLATE}" "${ZETHUS_BUILD_INFO_OUT}" @ONLY)
