# The host-only golden plugin: zethus_backend_mock.dll / libzethus_backend_mock.so.
add_library(zethus_backend_mock SHARED src/mock_backend.cpp)
target_link_libraries(zethus_backend_mock PRIVATE zethus_backend_kit zethus_build_info)
zethus_target_defaults(zethus_backend_mock)
