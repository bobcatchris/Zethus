zethus_add_test(wan22_device_block_test
    SOURCES models/wan22_device_block_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock)
