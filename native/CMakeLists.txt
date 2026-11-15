# zethus-core: the native inference backend. Layout and ownership: docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md,
# section 5. Everything under this directory is C++20 (the plugin ABI header is plain C).
set(ZETHUS_REPO_ROOT "${CMAKE_SOURCE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(ZethusCompile)
include(ZethusBuildInfo)
include(ZethusTest)

zethus_generate_build_info()

# One flat output directory per build tree: plugins sit next to the executables that load them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

add_subdirectory(abi)
add_subdirectory(runtime)
add_subdirectory(formats)
add_subdirectory(tokenizers)
add_subdirectory(media)
add_subdirectory(models)
add_subdirectory(backends)
add_subdirectory(core)

if(ZETHUS_BUILD_TESTS)
  add_subdirectory(tools)
add_subdirectory(tests)
endif()
