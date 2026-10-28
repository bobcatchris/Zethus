# The plugin ABI: one plain-C header. Header-only, so it is an INTERFACE library.
add_library(zethus_abi INTERFACE)
target_include_directories(zethus_abi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Compiles the header as C11 and freezes the struct layouts (the 1.0 entries and what 1.1 appended). A
# C++-ism in the header, or an accidental layout change, fails the build here before any plugin sees it.
add_library(zethus_abi_c_check OBJECT check/abi_c_check.c)
target_link_libraries(zethus_abi_c_check PRIVATE zethus_abi)
set_target_properties(zethus_abi_c_check PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
zethus_target_defaults(zethus_abi_c_check)
