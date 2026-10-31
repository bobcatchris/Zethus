# Test registration.
#
#   zethus_add_test(<name>
#                   SOURCES <files...>
#                   [LIBS <targets...>]
#                   [ARGS <args...>]
#                   [DEPENDS <targets that must be built first>]
#                   [TIMEOUT <seconds>]
#                   [LABELS <labels...>]
#                   [SKIPPABLE]
#                   [GPU])
#
# A GPU test is labelled "gpu", exits 77 (reported by CTest as skipped, never as passed) unless the
# lease-gated runner exported ZETHUS_GPU_LEASE_HELD=1, and is excluded from the default test presets.
# Nothing in this build ever touches a GPU from a plain `ctest` run.
#
# A SKIPPABLE test may exit 77 when an input it needs (the real checkpoints) is absent; CTest then
# reports it as skipped, never as passed.
include_guard(GLOBAL)

set(ZETHUS_TEST_SCRATCH_ROOT "${CMAKE_BINARY_DIR}/test-tmp")

function(zethus_add_test name)
  cmake_parse_arguments(ZT "GPU;SKIPPABLE" "TIMEOUT" "SOURCES;LIBS;ARGS;DEPENDS;LABELS" ${ARGN})
  if(NOT ZT_SOURCES)
    message(FATAL_ERROR "zethus_add_test(${name}): SOURCES is required")
  endif()
  if(NOT ZT_TIMEOUT)
    set(ZT_TIMEOUT 300)
  endif()
  # A sanitizer build runs the same arithmetic several times slower (the W8A8 block test: 77 s optimised, over 300 s under AddressSanitizer
  # and UBSan), so a limit set for the optimised build would report a slow test as a hung one.
  if(ZETHUS_SANITIZERS)
    math(EXPR ZT_TIMEOUT "${ZT_TIMEOUT} * 4")
  endif()

  add_executable(${name} ${ZT_SOURCES})
  zethus_target_defaults(${name})
  target_link_libraries(${name} PRIVATE zethus_test_support ${ZT_LIBS})
  target_compile_definitions(${name} PRIVATE
      ZETHUS_TEST_NAME="${name}"
      ZETHUS_TEST_SCRATCH_DIR="${ZETHUS_TEST_SCRATCH_ROOT}/${name}"
      ZETHUS_REPO_ROOT_DIR="${ZETHUS_REPO_ROOT}"
      ZETHUS_BIN_DIR="${CMAKE_BINARY_DIR}/bin")
  if(ZT_DEPENDS)
    add_dependencies(${name} ${ZT_DEPENDS})
  endif()

  add_test(NAME ${name}
           COMMAND ${name} ${ZT_ARGS}
           WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
  set(_labels ${ZT_LABELS})
  if(ZT_GPU)
    list(APPEND _labels gpu)
    target_compile_definitions(${name} PRIVATE ZETHUS_TEST_GPU=1)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(ZT_SKIPPABLE)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  set_tests_properties(${name} PROPERTIES TIMEOUT ${ZT_TIMEOUT} LABELS "${_labels}")

  # The MSVC AddressSanitizer runtime that ships with VS 17.9 cannot hook one kernel entry point on
  # recent Windows 11 builds and stops at start-up ("Interception failure, stopping early"). Continuing
  # past that is the documented switch; heap, stack and global checking of our own code still run.
  if(MSVC AND ZETHUS_SANITIZERS MATCHES "address")
    set_property(TEST ${name} APPEND PROPERTY ENVIRONMENT "ASAN_WIN_CONTINUE_ON_INTERCEPTION_FAILURE=1")
  endif()
endfunction()
