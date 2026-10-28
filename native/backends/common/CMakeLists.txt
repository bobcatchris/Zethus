# The plugin-side half of the ABI, shared by every backend plugin. No vendor header is included here.
add_library(zethus_backend_kit STATIC
    src/adapter.cpp
    src/gemm.cpp
    src/host_gemm.cpp
    src/status.cpp)
target_include_directories(zethus_backend_kit PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_backend_kit PUBLIC zethus_runtime zethus_abi zethus_formats)
zethus_target_defaults(zethus_backend_kit)
