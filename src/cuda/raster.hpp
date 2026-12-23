#pragma once

#include "core/camera.hpp"
#include "cuda/optimizer.hpp"
#include "cuda/ppisp.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>

namespace blitz {

inline constexpr unsigned char valid_rgb = 1, valid_ssim = 2;

struct RgbValidity {
    const unsigned char* pixels = nullptr;
    float inverse_rgb = 0.f;
    float inverse_ssim = 0.f;
};

struct DistortionWeights {
    float depth = 0.f, rgb = 0.f, normal = 0.f;
};

struct DepthSupervision {
    const float* pixels = nullptr;
    float depth_weight = 0.f, visibility_weight = 0.f, normal_weight = 0.f;
    bool gaussian_normals = false;
};

struct ThinLensSample {
    float ox = 0.f;
    float oy = 0.f;
    float weight = 0.f;
};

// Parameters and gradients use [parameter][primitive] layout. RGB is interleaved.
cudaError_t raster_forward(const float* parameters, std::size_t count, const Camera& camera,
                           float timestamp, float* rgb, cudaStream_t stream = nullptr,
                           bool spatial_antialiasing = false, unsigned short* bf16_sh = nullptr,
                           bool directional_sh = true, int sh_degree = 1,
                           const ClusterBounds* cluster_bounds = nullptr);

// Renders per-pixel median transmittance surface depth (camera-space Z; 1e9 for empty sky).
cudaError_t raster_forward_depth(const float* parameters, std::size_t count, const Camera& camera,
                                 float timestamp, float* depth_out, cudaStream_t stream = nullptr,
                                 bool spatial_antialiasing = false, unsigned short* bf16_sh = nullptr,
                                 bool directional_sh = true, int sh_degree = 1,
                                 const ClusterBounds* cluster_bounds = nullptr);

// Single-sort multi-aperture thin-lens bokeh forward rasterizer (up to 256 aperture samples in one pass).
cudaError_t raster_forward_thin_lens(const float* parameters, std::size_t count, const Camera& camera,
                                     float timestamp, float focus, float aperture_radius,
                                     const ThinLensSample* samples, int sample_count,
                                     float* rgb, cudaStream_t stream = nullptr,
                                     bool spatial_antialiasing = false, unsigned short* bf16_sh = nullptr,
                                     bool directional_sh = true, int sh_degree = 1,
                                     const ClusterBounds* cluster_bounds = nullptr);

// Computes mean L1 over all pixels and RGB channels. Every output pointer is device memory.
cudaError_t raster_loss_backward(const float* parameters, std::size_t count, const Camera& camera,
                                float timestamp, const float* target, float* rgb, float* gradient,
                                unsigned char* visibility, float* loss, cudaStream_t stream = nullptr);

// Mixed objective (1 - ssim_weight)*L1 + ssim_weight*(1 - SSIM).
cudaError_t raster_loss_backward(const float* parameters, std::size_t count, const Camera& camera,
                                float timestamp, const float* target, float* rgb, float* gradient,
                                unsigned char* visibility, float* loss, cudaStream_t stream,
                                float ssim_weight, bool spatial_antialiasing = false,
                                DistortionWeights distortion = {}, RgbValidity validity = {}, SparseDropout dropout = {},
                                DepthSupervision geometry = {});

// Objective and RGB adjoint for a renderer that supplies its own compositing pass.
// Coefficient scratch holds 3 * width * height * 3 half values when SSIM is enabled.
cudaError_t rgb_loss_adjoint(const Camera& camera, const float* rgb, const float* target,
                            float ssim_weight, RgbValidity validity, void* coefficients,
                            float* gradient, float* loss, const unsigned char* target_bytes = nullptr);

struct PruningSensitivity {
    float contribution{}, squared{};
    unsigned views{};
};

// Accumulate gradients from a unit RGB adjoint, over valid source pixels.
cudaError_t raster_pruning_sensitivity(const float* parameters, std::size_t count, const Camera& camera,
                                       float timestamp, float* rgb, PruningSensitivity* scores,
                                       RgbValidity validity, bool spatial_antialiasing,
                                       unsigned short* bf16_sh = nullptr, bool directional_sh = true, int sh_degree = 1);

cudaError_t build_cluster_bounds(const float* values, std::size_t rows, ClusterBounds* bounds,
                                 float spatial_margin, float temporal_margin, cudaStream_t stream = nullptr,
                                 const int* row_order = nullptr);

void release_raster_scratch();

cudaError_t morton_4d_order(const float* values, std::size_t rows, unsigned* order,
                            cudaStream_t stream = nullptr);

enum class GradientOutput { full, position };
enum class TrainingSubmit { synchronous, queued };

// Queued mode is for default-stream session calls. Drain the stream before accessing results from another stream or the host.
// Updates visible Gaussian rows in place. Position output stores only XYZ. Gradient and scalar loss outputs are optional.
cudaError_t raster_train(AdamState adam, const float* rates, std::size_t rows, const Camera& camera,
                         float timestamp, const float* target, float* rgb, float* gradients,
                         float* loss, cudaStream_t stream, float ssim_weight,
                         bool spatial_antialiasing = false,
                         GradientOutput gradient_output = GradientOutput::full, const PpispStep* photo = nullptr,
                         TrainingSubmit submit = TrainingSubmit::synchronous, DistortionWeights distortion = {},
                         RgbValidity validity = {}, const unsigned char* target_bytes = nullptr,
                         DepthSupervision geometry = {});

}
