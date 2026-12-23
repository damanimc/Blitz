#pragma once

#include "effects/timeline.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>

namespace blitz::effects {

// Applies sphere-to-Gaussian scale reveal, smoothstep opacity onset, and deterministic
// hashed particle drift onto a structure-of-arrays Gaussian/ellipsoid buffer at `timestamp`.
// `dst_values` only needs the first 16 parameter rows (`0..sh_dc-1`) if SH rows are read
// separately, or all `fields` rows when passed directly to `raster_forward` / `render_gaussian_rays`.
void apply_wave_soa_cuda(const float* src_values,
                         float* dst_values,
                         std::size_t count,
                         int fields,
                         float timestamp,
                         const EvaluatedWave& wave,
                         cudaStream_t stream = nullptr);

// Selects indices of Gaussians temporally active at `timestamp`, matching raster.cu's exact
// `alpha * window > 1/255` visibility test. Returns the number of active Gaussians.
std::size_t select_active_gaussians_cuda(const float* src_values,
                                         std::size_t count,
                                         float timestamp,
                                         int* d_indices,
                                         int* d_num_selected,
                                         void** d_temp,
                                         std::size_t* temp_bytes,
                                         cudaStream_t stream = nullptr);

// Gathers `active_count` rows indexed by `d_indices` from SOA `src_values` (stride `src_count`)
// into compact SOA `dst_values` (stride `active_count`) across all `fields`.
void gather_soa_cuda(const float* src_values,
                     float* dst_values,
                     const int* d_indices,
                     std::size_t src_count,
                     std::size_t active_count,
                     int fields,
                     cudaStream_t stream = nullptr);

} // namespace blitz::effects
