add_library(blitz_cuda STATIC
    adam_pages.cu
    gaussian_pages.cu
    optimizer.cu
    growth.cu
    pruning.cu
    footprint.cu
    raster.cu
    ray_raster.cu
    target.cu
    ppisp.cu)
target_compile_features(blitz_cuda PUBLIC cuda_std_17)
target_link_libraries(blitz_cuda PUBLIC blitz_core CUDA::cudart_static)
