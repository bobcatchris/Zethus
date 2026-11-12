# The Wan 2.2 Image2Video 14B family (Z-832): its component and file tables against the engine's, the identity
# key rules every component is bound with, its section 7.3 declarations, the family registry the manifest tools
# use, and a manifest seeded from and verified against a synthetic three-file set. Host code only.
zethus_add_test(wan22_test
    SOURCES models/wan22_test.cpp
    LIBS zethus_models)
