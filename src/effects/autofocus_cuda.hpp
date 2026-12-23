#pragma once

#include "core/camera.hpp"
#include "effects/optics_catalog.hpp"

#include <cstddef>
#include <optional>

namespace blitz::effects {

class SplatAutofocusSensor {
public:
    SplatAutofocusSensor() = default;
    ~SplatAutofocusSensor();

    SplatAutofocusSensor(const SplatAutofocusSensor&) = delete;
    SplatAutofocusSensor& operator=(const SplatAutofocusSensor&) = delete;

    // Measures visible surface focus distance in camera-space depth units using a
    // multi-ray transmittance-resolved log-depth histogram over the autofocus reticle.
    std::optional<double> measure(const float* d_values,
                                  std::size_t count,
                                  const Camera& camera,
                                  float timestamp,
                                  bool epanechnikov,
                                  bool spatial_antialiasing,
                                  const OpticsState& optics);

private:
    float* d_bins_ = nullptr;
    float* d_result_ = nullptr;
};

} // namespace blitz::effects
