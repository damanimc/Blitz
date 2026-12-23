# Shared CPU geometry/color helpers used by capture import and CUDA reconstruction.
add_library(blitz_reconstruction_support STATIC
    color.cpp
    initialize.cpp)
target_link_libraries(blitz_reconstruction_support PUBLIC blitz_core)
