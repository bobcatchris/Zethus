# zethus-core: the command-line front end over the native libraries.
add_library(zethus_cli STATIC src/cli.cpp)
target_include_directories(zethus_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_cli PUBLIC zethus_models zethus_build_info)
zethus_target_defaults(zethus_cli)

add_executable(zethus-core src/main.cpp)
target_link_libraries(zethus-core PRIVATE zethus_cli)
zethus_target_defaults(zethus-core)
