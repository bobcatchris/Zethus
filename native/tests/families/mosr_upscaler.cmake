# Fast 4x native upscaler (4xNomos2_hq_mosr): tile span / scale rules, synthetic 24-block network
# against exact reference math on the mock backend, and real weights check when present.
zethus_add_test(mosr_upscaler_test
    SOURCES models/mosr_upscaler_test.cpp
    LIBS zethus_mosr zethus_backend_host zethus_media zethus_formats zethus_runtime)
