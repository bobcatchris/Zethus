# In-tree test harness and every host test executable.
add_library(zethus_test_support STATIC support/zt_main.cpp)
target_include_directories(zethus_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/support")
target_link_libraries(zethus_test_support PUBLIC zethus_runtime)
zethus_target_defaults(zethus_test_support)

zethus_add_test(runtime_test
    SOURCES runtime/runtime_test.cpp
    LIBS zethus_runtime)

zethus_add_test(formats_test
    SOURCES formats/formats_test.cpp
    LIBS zethus_formats)

zethus_add_test(models_test
    SOURCES models/models_test.cpp
    LIBS zethus_models)

zethus_add_test(cli_test
    SOURCES core/cli_test.cpp
    LIBS zethus_cli)

# Needs the real checkpoints under ckpts/ (or ZETHUS_CKPTS_DIR); reported as skipped without them.
zethus_add_test(models_real_test
    SOURCES models/models_real_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 900)
