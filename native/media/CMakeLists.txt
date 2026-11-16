# Native media (Z-839 Step 1c / Z-841): image decode/resize/encode (PNG/JPEG via stb, WebP via
# libwebp), EXIF orientation, 16/32/64px grid alignment, and the exact outward spatial-outpainting
# placement port. Sources are globbed like the tokenizers and model families (AGENTS.md rule 7): a new
# codec or helper is a new src/<name>.cpp, not an edit to a shared list. CONFIGURE_DEPENDS re-globs.

set(WEBP_LINK_STATIC ON CACHE BOOL "" FORCE)
set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_LIBWEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_WEBP_JS OFF CACHE BOOL "" FORCE)
set(WEBP_BUILD_FUZZTEST OFF CACHE BOOL "" FORCE)
set(WEBP_ENABLE_WUNUSED_RESULT OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/libwebp EXCLUDE_FROM_ALL)

file(GLOB ZETHUS_MEDIA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(zethus_media STATIC ${ZETHUS_MEDIA_SOURCES})
target_include_directories(zethus_media PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_media PUBLIC zethus_runtime zethus_formats PRIVATE webp)
zethus_vendor_include(zethus_media
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libwebp/src")
zethus_target_defaults(zethus_media)