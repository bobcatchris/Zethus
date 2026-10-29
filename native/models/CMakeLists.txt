# Model-family knowledge: the key rules that map checkpoint tensor names onto component names, the
# LTX 2.5 Distilled file set, and the manifests that pin it.
add_library(zethus_models STATIC
    src/binding.cpp
    src/digest.cpp
    src/key_rules.cpp
    src/ltx25.cpp
    src/manifest.cpp
    src/qualification.cpp)
target_include_directories(zethus_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_models PUBLIC zethus_formats zethus_runtime)
zethus_target_defaults(zethus_models)
