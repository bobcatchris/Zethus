# File formats read from untrusted input: UTF-8, JSON, base64 and safetensors.
add_library(zethus_formats STATIC
    src/base64.cpp
    src/gguf.cpp
    src/json.cpp
    src/nvfp4.cpp
    src/safetensors.cpp
    src/utf8.cpp
    src/w4a8.cpp)
target_include_directories(zethus_formats PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_formats PUBLIC zethus_runtime zethus_abi)
zethus_target_defaults(zethus_formats)
