#pragma once
#include "core/camera.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace blitz {
struct AdamState;
struct ObservationActivity;
struct RgbValidity;
struct TrainingCameraPosition {
    float x, y, z;
    float first_time, last_time;
    float clearance = gaussian_near_depth;
};

struct DepthGeometryGuard {
    const std::uint64_t* sorted_cells = nullptr;
    std::size_t cell_count = 0;
    float cell_size = 0.f, candidate_log_scale = 0.f;
    float unsupported_log_scale = 0.f, maximum_log_scale = 0.f;
};

inline constexpr float retired_opacity_logit = -30.f;

// Counts newly retired and all parked rows in two device counters.
cudaError_t retire_after_growth(float* parameters, std::size_t count, float opacity_logit_cutoff,
                                unsigned* counters);

enum PruneReason : unsigned char { keep_row, faint_or_degenerate, near_camera, stale_observation, insignificant, oversized };

// Classify device-resident Gaussian rows for recycling during growth.
cudaError_t classify_pruning(const float* parameters, std::size_t count, float opacity_logit_cutoff,
                            const TrainingCameraPosition* cameras, std::size_t camera_count,
                            unsigned char* reasons, cudaStream_t stream = nullptr,
                            const ObservationActivity* activity = nullptr, unsigned iteration = 0,
                            DepthGeometryGuard geometry = {});

cudaError_t clamp_geometry_scales(float* parameters, std::size_t count, DepthGeometryGuard geometry,
                                  cudaStream_t stream = nullptr);
cudaError_t classify_geometry_support(const float* parameters, std::size_t count, DepthGeometryGuard geometry,
                                     unsigned char* supported);

cudaError_t score_pruning_view(const float* rgb, const unsigned char* target, int channels,
                               const RgbValidity& validity, float* squared_error);

// Retired rows keep their slots until the existing growth or spawning code recycles them.
cudaError_t retire_pruned_rows(AdamState state, std::size_t rows,
                               const unsigned* retired, std::size_t count);
}
