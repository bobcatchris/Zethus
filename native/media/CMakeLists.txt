# Native media (Z-839 Step 1c): image decode/resize and the exact outward spatial-outpainting placement
# port. Sources are globbed like the tokenizers and model families (AGENTS.md rule 7): a new codec or
# helper is a new src/<name>.cpp, not an edit to a shared list. CONFIGURE_DEPENDS re-globs.
file(GLOB ZETHUS_MEDIA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(zethus_media STATIC ${ZETHUS_MEDIA_SOURCES})
target_include_directories(zethus_media PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
zethus_target_defaults(zethus_media)