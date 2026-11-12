zethus_add_test(wan22_device_vae_test
    SOURCES models/wan22_device_vae_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)

zethus_add_test(wan22_device_vae_encoder_test
    SOURCES models/wan22_device_vae_encoder_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)
