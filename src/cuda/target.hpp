#pragma once
#include "core/camera.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace blitz {
inline constexpr float used_match_score = -2.f;

struct MatchPixel {
    float x, y;
    std::size_t score_index;
};

struct DepthCandidate {
    float u, v, score;
};

struct GridPixelScore {
    std::uint32_t pixel;
    float score;
};

struct NeighborTargets {
    const unsigned char* previous{};
    const unsigned char* following{};
};

cudaError_t observe_match_pixels(const MatchPixel* pixels, std::size_t count, const Camera& input,
                                 const Camera& resized, NeighborTargets neighbors,
                                 const float* target, const float* rgb, float* scores,
                                 cudaStream_t stream = nullptr, const unsigned char* validity = nullptr,
                                 bool antialias = false, bool motion_normalized = false,
                                 const unsigned char* target_bytes = nullptr);

cudaError_t freeze_timed_errors(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                               const float* target, const float* rgb, const unsigned char* validity,
                               int width, int height, float* scores);
cudaError_t observe_grid_scores(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                                const float* target, const float* rgb, const unsigned char* validity,
                                int width, int height, GridPixelScore* out_scores,
                                unsigned int* count, unsigned int max_scores,
                                cudaStream_t stream = nullptr, bool antialias = false,
                                bool motion_normalized = true,
                                const unsigned char* target_bytes = nullptr,
                                bool strict_thresholds = true);
cudaError_t observe_depth_pixels(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                                 const float* target, const float* rgb, DepthCandidate* candidates,
                                 unsigned int* count, unsigned int max_candidates,
                                 cudaStream_t stream = nullptr, const unsigned char* validity = nullptr,
                                 bool antialias = false, bool motion_normalized = false,
                                 const unsigned char* target_bytes = nullptr);

cudaError_t rgb_target(const unsigned char* bytes, const Camera& input, float* output,
                       const Camera& resized, cudaStream_t stream, bool antialias = false);
}
