# The still-image families of the native 2D lane (Z-833): the six FAMILY_SPECS keys with their schedules and their
# 32-pixel grid, the plan arithmetic the engine's own rounding gives (down to the grid, the grid as the floor), and
# the two refusals. Host code only, no checkpoint, no plugin.
zethus_add_test(dit2d_test
    SOURCES models/dit2d_test.cpp
    LIBS zethus_models)
