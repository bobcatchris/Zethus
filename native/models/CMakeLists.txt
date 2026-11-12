# Model-family knowledge: the key rules that map checkpoint tensor names onto component names, the
# LTX 2.5 Distilled, MiniMax H3 FL2VA and Wan 2.2 file sets, and the manifests that pin them.
add_library(zethus_models STATIC
    src/adapter_binding.cpp
    src/adapter_file.cpp
    src/adapter_stack.cpp
    src/adapters.cpp
    src/binding.cpp
    src/digest.cpp
    src/dit2d.cpp
    src/h3.cpp
    src/key_rules.cpp
    src/ltx25.cpp
    src/manifest.cpp
    src/qualification.cpp
    src/wan22.cpp)
target_include_directories(zethus_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_models PUBLIC zethus_formats zethus_runtime)
zethus_target_defaults(zethus_models)
