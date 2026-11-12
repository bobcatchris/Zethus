# The Wan 2.2 Image2Video 14B family (Z-832): its component and file tables against the engine's, the identity
# key rules every component is bound with, its section 7.3 declarations, the family registry the manifest tools
# use, and a manifest seeded from and verified against a synthetic three-file set. Host code only.
zethus_add_test(wan22_test
    SOURCES models/wan22_test.cpp
    LIBS zethus_models)

# The quanto int8 weight loader (Z-832): per-output-channel dequant, the bias read after, block streaming
# with a cancel, the refusals of a broken pair or a foreign layout, and the tensor inventory. Host code only.
zethus_add_test(wan22_weights_test
    SOURCES models/wan22_weights_test.cpp
    LIBS zethus_models)

# The transformer block's host reference math (Z-832): RMSNorm, LayerNorm, GELU(tanh), the 3D RoPE table
# and rotation, exact scaled dot-product attention and the linear, each against an independent value, then
# the whole block forward against a numpy float64 golden (rel L2 <= 1e-4) and its between-stage cancel. Host only.
zethus_add_test(wan22_block_test
    SOURCES models/wan22_block_test.cpp
    LIBS zethus_models)

zethus_add_test(wan22_sampler_test
    SOURCES models/wan22_sampler_test.cpp
    LIBS zethus_models)

zethus_add_test(wan22_model_test
    SOURCES models/wan22_model_test.cpp
    LIBS zethus_models)

zethus_add_test(wan22_vae_test
    SOURCES models/wan22_vae_test.cpp
    LIBS zethus_models
    TIMEOUT 300)
