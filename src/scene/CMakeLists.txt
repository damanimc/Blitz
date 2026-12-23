add_library(blitz_scene STATIC
    model_io.cpp
    transform.cpp
    partition.cpp
    partition/label_field.cpp
    compression.cpp
    ply.cpp)
target_link_libraries(blitz_scene PUBLIC blitz_core blitz_capture CUDA::cudart_static)
if(WIN32)
    target_link_libraries(blitz_scene PUBLIC cabinet)
endif()
