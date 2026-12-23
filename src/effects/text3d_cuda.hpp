#pragma once

#include "core/camera.hpp"
#include "effects/timeline.hpp"

#include <cuda_runtime_api.h>
#include <array>
#include <memory>

namespace blitz::effects {

class GpuText3DRenderer {
public:
    GpuText3DRenderer();
    ~GpuText3DRenderer();
    GpuText3DRenderer(const GpuText3DRenderer&) = delete;
    GpuText3DRenderer& operator=(const GpuText3DRenderer&) = delete;

    // Composites a depth-tested, glowing 3D text plane directly onto device RGB buffer `d_rgb`
    // (interleaved float32 RGB in [0, 1]). If `d_depth` is non-null and `text3d.depth_test` is true,
    // any 4DGS Gaussians in front of the 3D text plane naturally occlude the text.
    void composite(float* d_rgb,
                   const float* d_depth,
                   int width,
                   int height,
                   const Camera& camera,
                   const std::array<double, 12>& c2w,
                   const EvaluatedText3D& text3d,
                   cudaStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blitz::effects
