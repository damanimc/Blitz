add_library(blitz_render_support STATIC
    ppm.cpp
    seed_preview.cpp
    cameras.cpp
    path.cpp)
target_link_libraries(blitz_render_support PUBLIC blitz_core blitz_capture)
