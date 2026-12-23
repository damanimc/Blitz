#pragma once
#include "core/camera.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>

namespace blitz {
struct FootprintCamera {
    Camera camera;
    unsigned timestamp_offset, timestamp_count;
};

// Find the smallest world-space pixel among observing training views.
// Cache the corresponding log-sigma floor, and apply it to all three axes.
cudaError_t refresh_spatial_floor(float* parameters, std::size_t count,
                                 const FootprintCamera* cameras, std::size_t camera_count,
                                 const float* timestamps, float* log_floor,
                                 float scale = 1.f, cudaStream_t stream = nullptr);
}
