#pragma once
#include "cuda/raster.hpp"
#include "training/options.hpp"
#include <cstddef>
#include <memory>

namespace blitz {

// Parameters use the same structure-of-arrays layout as the training rasterizer.
void render_gaussian_rays(const float* parameters, std::size_t rows, const Camera& camera,
                          float timestamp, int sh_degree, RayRenderMode mode, float* rgb, bool antialiasing = false,
                          const unsigned short* bf16_sh = nullptr, bool directional = true, int core_size = 0);

// RGB and its adjoint are interleaved device arrays. Gradients match the parameter layout.
// This backward pass supports the three Gaussian compositors using their matching forward RGB.
void backward_gaussian_rays(const float* parameters, std::size_t rows, const Camera& camera,
                            float timestamp, int sh_degree, RayRenderMode mode, const float* rgb,
                            const float* image_gradient, float* gradients, bool antialiasing = false,
                            float core_distortion = 0.f, float core_variance = 0.f, float* core_loss = nullptr,
                            int core_size = 0, DistortionWeights distortion = {});

class GaussianRayTrainer {
public:
    GaussianRayTrainer();
    ~GaussianRayTrainer();
    void step(AdamState adam, const float* rates, std::size_t rows, const Camera& camera, float time,
              RayRenderMode mode, const float* target, const unsigned char* target_bytes, float ssim,
              RgbValidity validity, const PpispStep* photo, bool antialiasing, float* rgb,
              float* position_gradient, float* loss, float core_distortion = 0.f, float core_variance = 0.f,
              float opacity_regularizer = 0.f, float scale_regularizer = 0.f, int core_size = 0,
              DistortionWeights distortion = {});

private:
    struct Workspace;
    std::unique_ptr<Workspace> scratch_;
};

}
