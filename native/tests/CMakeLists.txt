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

# ---- backend plugins ----------------------------------------------------------------------------
# The plugin-side kit on its own: status mapping, bounded error records, handle tables, descriptor rules.
zethus_add_test(backend_kit_test
    SOURCES backends/backend_kit_test.cpp
    LIBS zethus_backend_kit)

# The conformance suite against the host-only mock plugin, on every build and every machine.
zethus_add_test(mock_backend_test
    SOURCES backends/mock_backend_test.cpp
    LIBS zethus_backend_host zethus_formats
    DEPENDS zethus_backend_mock)

# The mock with its fault injectors listed: device errors, C++ exceptions and bad_alloc must cross the
# C boundary as statuses. A separate binary because the plugin reads its switch once.
zethus_add_test(mock_fault_test
    SOURCES backends/mock_fault_test.cpp
    LIBS zethus_backend_host zethus_formats
    DEPENDS zethus_backend_mock)

if(ZETHUS_ENABLE_HIP)
  # What the AMD plugin answers without a GPU: its description, its implementation list, the static half
  # of the conformance suite. Pins the vendor search path at an empty directory, so it cannot reach a GPU.
  zethus_add_test(hip_static_test
      SOURCES backends/hip_static_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip)

  # The device half, on the real GPU. Skipped (exit 77) unless the lease-gated runner holds the lease.
  zethus_add_test(hip_gpu_test
      SOURCES backends/hip_gpu_test.cpp
      LIBS zethus_backend_host zethus_formats
      DEPENDS zethus_backend_hip
      GPU
      TIMEOUT 900)
endif()

# Needs the real checkpoints under ckpts/ (or ZETHUS_CKPTS_DIR); reported as skipped without them.
zethus_add_test(models_real_test
    SOURCES models/models_real_test.cpp
    LIBS zethus_models
    LABELS real-files
    SKIPPABLE
    TIMEOUT 900)
