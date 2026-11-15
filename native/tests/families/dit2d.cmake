# The still-image families of the native 2D lane (Z-833): the six FAMILY_SPECS keys with their schedules and their
# 32-pixel grid, the plan arithmetic the engine's own rounding gives (down to the grid, the grid as the floor), and
# the two refusals. Host code only, no checkpoint, no plugin.
zethus_add_test(dit2d_test
    SOURCES models/dit2d_test.cpp
    LIBS zethus_models)

# Z-839 Step 1a: Dit2dPipeline::run refuses with Errc::Unsupported until the native 2D DiT path is real (no
# fabricated outcome). Host code only: zethus_dit2d links models + runtime, no checkpoint, no card, no plugin.
zethus_add_test(dit2d_pipeline_test
    SOURCES core/dit2d_pipeline_test.cpp
    LIBS zethus_dit2d)
