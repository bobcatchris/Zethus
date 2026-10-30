# Host runtime primitives: results, checked arithmetic, memory-mapped files (and the helpers that fault their
# pages in ahead of a reader), dynamic libraries, SHA-256 and float16 conversion. Nothing here knows about GPUs,
# models or file formats.
add_library(zethus_runtime STATIC
    src/dynlib.cpp
    src/mapped_file.cpp
    src/paths.cpp
    src/prefault.cpp
    src/sha256.cpp
    src/errc.cpp)
target_include_directories(zethus_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(zethus_runtime PUBLIC cxx_std_20)
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(zethus_runtime PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
endif()
zethus_target_defaults(zethus_runtime)
