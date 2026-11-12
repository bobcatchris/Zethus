# The MiniMax H3 FL2VA family: its key rules (replayed against cases the reference functions produced), its file
# table against the engine's, its section 7.3 declarations, the family registry the manifest tools use, and a
# manifest seeded from and verified against a synthetic six-file set.
zethus_add_test(h3_test
    SOURCES models/h3_test.cpp
    LIBS zethus_models)
