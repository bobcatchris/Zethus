zethus_add_test(wan22_text_test
    SOURCES models/wan22_text_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)