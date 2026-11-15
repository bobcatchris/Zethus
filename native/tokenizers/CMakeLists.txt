# Native tokenizers (Z-839 Step 1b): the HF tokenizer.json encode pipeline reproduced in C++20, bit-for-bit.
# Sources are globbed like the model families (Z-835): a new normalizer/model/pre-tokenizer is a new
# src/<name>.cpp, not an edit to a shared list. unicode_tables.cpp is a generated build input committed
# under src/ (regenerate with tools/gen_unicode_tables.py, never hand-edit). CONFIGURE_DEPENDS re-globs.
file(GLOB ZETHUS_TOKENIZERS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(zethus_tokenizers STATIC ${ZETHUS_TOKENIZERS_SOURCES})
target_include_directories(zethus_tokenizers PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(zethus_tokenizers PUBLIC zethus_formats zethus_runtime)
zethus_target_defaults(zethus_tokenizers)