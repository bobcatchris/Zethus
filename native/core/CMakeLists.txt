# zethus-core: the host side of the native backend.
#
#   zethus_backend_host  loads backend plugins and calls them through the C ABI (no vendor header)
#   zethus_ipc           the gateway <-> core protocol: the wire codec, the message set and the framed channel
#   zethus_cli           the command-line front end (static, so the tests can drive it)
#   zethus-core          the executable
find_package(Threads REQUIRED)

add_library(zethus_backend_host STATIC src/backend_host.cpp)
target_include_directories(zethus_backend_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_backend_host PUBLIC zethus_runtime zethus_abi)
zethus_target_defaults(zethus_backend_host)

add_library(zethus_ipc STATIC
    src/ipc_wire.cpp
    src/ipc_messages.cpp
    src/ipc_channel.cpp)
target_include_directories(zethus_ipc PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_ipc PUBLIC zethus_backend_host zethus_models zethus_formats zethus_runtime
                                        Threads::Threads)
zethus_target_defaults(zethus_ipc)

add_library(zethus_cli STATIC src/cli.cpp)
target_include_directories(zethus_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_cli PUBLIC zethus_models zethus_backend_host zethus_build_info)
zethus_target_defaults(zethus_cli)

add_executable(zethus-core src/main.cpp)
target_link_libraries(zethus-core PRIVATE zethus_cli)
zethus_target_defaults(zethus-core)
