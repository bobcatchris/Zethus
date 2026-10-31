# Host-side tools that emit data a probe can consume. They are build products beside the tests, not installed programs.
add_executable(lora_fixture lora_fixture.cpp)
target_link_libraries(lora_fixture PRIVATE zethus_lora zethus_models)
zethus_target_defaults(lora_fixture)
