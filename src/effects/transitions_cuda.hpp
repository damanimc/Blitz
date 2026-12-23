#pragma once

#include "effects/edit_spec.hpp"

#include <cuda_runtime_api.h>
#include <filesystem>
#include <vector>

namespace blitz::effects {

// Loads a grayscale mask image (PNG, JPEG, BMP, PPM, PGM) resized bilinearly to (width, height) in [0, 1].
std::vector<float> load_grayscale_mask(const std::filesystem::path& path, int width, int height);

// Blends interleaved float32 RGB buffers `d_outgoing` and `d_incoming` (height * width * 3) into `d_output`.
// `d_mask` is optional device float32 [height * width] required only when `spec.kind == TransitionKind::mask`.
void blend_transition_cuda(const float* d_outgoing,
                           const float* d_incoming,
                           float* d_output,
                           int width,
                           int height,
                           const TransitionSpec& spec,
                           double phase,
                           const float* d_mask = nullptr,
                           cudaStream_t stream = nullptr);

} // namespace blitz::effects
