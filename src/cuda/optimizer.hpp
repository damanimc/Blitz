#pragma once

#include "core/gaussians.hpp"
#include "core/velocity_constraints.hpp"

#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>
#include <limits>

namespace blitz {

// Copies the per-parameter rates through a stream-ordered kernel launch.
cudaError_t set_adam_rates(float* destination, const std::array<float,max_parameter_count>& values, int fields, cudaStream_t stream = nullptr);

inline constexpr int adam_page_rows = 256;

struct ScreenGradient {
    float magnitude;
    unsigned views;
};

struct ObservationActivity {
    float rate;
    unsigned last_iteration;
};

struct OnlineSensitivity {
    float squared;
    unsigned views;
};

struct SparseDropout {
    unsigned gaussian_threshold = 0;
    unsigned sh_threshold = 0;
    unsigned step = 0;
    float opacity_scale = 1.f;
};

struct ClusterBounds {
    float min_x, min_y, min_z, t_min;
    float max_x, max_y, max_z, t_max;
};
constexpr int cluster_size = 128;

struct AdamState {
    float* value;
    const float* gradient;
    float* first;
    float* second;
    unsigned* observations;
    unsigned* packed_moments = nullptr;
    float minimum_log_width = -std::numeric_limits<float>::infinity();
    const float* spatial_log_floor = nullptr;
    bool host_moments = false;
    unsigned* cached_moments = nullptr;
    const int* moment_pages = nullptr;
    int moment_stride = 0;
    float* cached_values = nullptr;
    unsigned short* cached_appearance = nullptr;
    const int* value_pages = nullptr; // Per-row index into the Gaussian cache, or -1.
    int value_stride = 0;
    float* temporal_metadata = nullptr;
    const int* gaussian_row_order = nullptr;
    unsigned short* bf16_sh = nullptr;
    ScreenGradient* screen_gradients = nullptr;
    unsigned* scale_observations = nullptr;
    float anisotropy = 0.f, effective_rank = 0.f;
    unsigned shape_phase = 0;
    ObservationActivity* activity = nullptr;
    unsigned iteration = 0;
    float activity_bias = 1.f;
    SparseDropout dropout;
    unsigned* sh_observations = nullptr;
    bool directional_sh = true;
    OnlineSensitivity* online_sensitivity = nullptr;
    VelocityConstraints velocity_constraints;
    int sh_degree = 1;
    int fields = parameter_count;
    const ClusterBounds* cluster_bounds = nullptr;
};

// All pointers refer to device memory. A null visibility pointer updates every row.
// Each selected row has its own Adam observation count.
cudaError_t adam_step(AdamState state, const unsigned char* visible,
                      const float* rates, std::size_t rows, cudaStream_t stream);

// Copy old moments into an initialized larger population and reset recycled rows on-device.
// Changes only optimizer state. Appended rows keep the zero state of the destination.
cudaError_t grow_adam_state(AdamState source, std::size_t old_rows, AdamState target,
                           std::size_t new_rows, const unsigned* recycled, std::size_t recycled_count,
                           cudaStream_t stream = nullptr);

struct GaussianSplit {
    unsigned parent, child;
};

cudaError_t split_population_rows(AdamState state, std::size_t rows, const GaussianSplit* splits,
                               std::size_t count, cudaStream_t stream = nullptr);

// Gather scene fields and Adam moments. Out-of-range source indices mark new rows
// that will be filled by the split pass before the destination is used.
cudaError_t remap_population(AdamState source, std::size_t old_rows, AdamState target,
                             std::size_t new_rows, const unsigned* mapping, cudaStream_t stream = nullptr,
                             bool copy_values = true, bool copy_moments = true);

cudaError_t remap_population_auxiliary(const float* source_floors, float* target_floors,
                                      const ScreenGradient* source_screen, ScreenGradient* target_screen,
                                      const float* source_gradient, float* target_gradient,
                                      std::size_t rows, const unsigned* mapping,
                                      cudaStream_t stream = nullptr);

cudaError_t compact_adam_state(AdamState source, std::size_t old_rows, AdamState target,
                               std::size_t new_rows, const unsigned* survivors, cudaStream_t stream = nullptr);
}
