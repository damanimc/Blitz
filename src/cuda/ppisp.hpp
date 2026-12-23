#pragma once

#include <cuda_runtime_api.h>

namespace blitz {
struct PpispStep {
    float* parameters;
    float* gradient;
    int cameras, frames, camera, frame;
};

constexpr int ppisp_frame_parameters = 9;
constexpr int ppisp_camera_parameters = 27;
constexpr int ppisp_regularization_workspace = 11;

cudaError_t ppisp_apply(PpispStep state, const float* rgb, float* corrected, int width, int height, cudaStream_t stream);
cudaError_t ppisp_adjoint(PpispStep state, const float* rgb, const float* corrected_gradient,
                          float* raw_gradient, int width, int height, cudaStream_t stream);
cudaError_t ppisp_regularize(PpispStep state, float* workspace, cudaStream_t stream);
cudaError_t ppisp_adam(PpispStep state, float* first, float* second, int count,
                       float scale, float variance_scale, cudaStream_t stream);
}
