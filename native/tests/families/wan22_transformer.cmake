zethus_add_test(wan22_transformer_test
    SOURCES models/wan22_transformer_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)
