add_library(blitz_effects_model STATIC
    optics_catalog.cpp
    edit_spec.cpp
    timeline.cpp
)
target_compile_features(blitz_effects_model PUBLIC cxx_std_17)
target_include_directories(blitz_effects_model PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(blitz_effects_model PUBLIC blitz_core blitz_capture blitz_render_support)

add_library(blitz_effects STATIC
    wave_cuda.cu
    transitions_cuda.cu
    optics_cuda.cu
    autofocus_cuda.cu
    text3d_cuda.cu
    adapter.cpp
    renderer.cpp
)
target_compile_features(blitz_effects PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(blitz_effects PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(blitz_effects PUBLIC
    blitz_effects_model
    blitz_scene
    blitz_cuda
    CUDA::cudart_static
)
if(WIN32)
    target_link_libraries(blitz_effects PUBLIC ole32 windowscodecs gdi32)
endif()
