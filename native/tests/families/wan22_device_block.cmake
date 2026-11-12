zethus_add_test(wan22_device_block_test
    SOURCES models/wan22_device_block_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock)

zethus_add_test(wan22_device_model_test
    SOURCES models/wan22_device_model_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)

zethus_add_test(wan22_mapped_weights_test
    SOURCES models/wan22_mapped_weights_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)
