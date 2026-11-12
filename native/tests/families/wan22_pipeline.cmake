zethus_add_test(wan22_pipeline_test
    SOURCES core/wan22_pipeline_test.cpp
    LIBS zethus_wan22_block
    DEPENDS zethus_backend_mock
    TIMEOUT 300)