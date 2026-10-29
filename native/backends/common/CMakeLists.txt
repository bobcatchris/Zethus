# The plugin-side half of the ABI, shared by every backend plugin. No vendor header is included here.
add_library(zethus_backend_kit STATIC
    src/adapter.cpp
    src/attn.cpp
    src/attn_bind.cpp
    src/gemm.cpp
    src/host_attn.cpp
    src/host_gemm.cpp
    src/host_ops.cpp
    src/ops.cpp
    src/status.cpp
    src/veda_layout.cpp
    src/veda_plan.cpp
    src/veda_predictor.cpp
    src/veda_selection.cpp
    src/veda_pool.cpp)
target_include_directories(zethus_backend_kit PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The host reference GEMM spreads big products over threads.
find_package(Threads REQUIRED)
target_link_libraries(zethus_backend_kit PUBLIC zethus_runtime zethus_abi zethus_formats Threads::Threads)
zethus_target_defaults(zethus_backend_kit)
