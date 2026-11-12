# Model-family knowledge: the key rules that map checkpoint tensor names onto component names, the
# per-family file sets, and the manifests that pin them.
# Sources are globbed (Z-835): a new family is a new src/<family>.cpp, not an edit to a shared list, so
# parallel lanes stop colliding here. CONFIGURE_DEPENDS re-globs when a file appears or disappears.
file(GLOB ZETHUS_MODELS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(zethus_models STATIC ${ZETHUS_MODELS_SOURCES})
target_include_directories(zethus_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_models PUBLIC zethus_formats zethus_runtime)
zethus_target_defaults(zethus_models)
