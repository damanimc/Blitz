#pragma once

#include <cmath>

#ifdef __CUDACC__
#define BLITZ_MOTION_FN __host__ __device__
#else
#define BLITZ_MOTION_FN
#endif

namespace blitz {

struct VelocityConstraints {
    float maximum_scale{};
    float maximum_displacement{};
    float minimum_sigma{};
    bool full_resolution{};
    float damping_rate_scale = 1.f/30.f;
};

// Studio measures clip time in [0, 3]. Blitz stores sigma and velocity in
// normalized clip units, while spatial scale and displacement stay in world units.
BLITZ_MOTION_FN inline float velocity_constraints_factor(VelocityConstraints policy, float sigma, float scale) {
    const float temporal = 12.f*sigma;
    const float spatial = fmaxf(0.f,scale/policy.maximum_scale-1.f);
    return 4.f/((1.f+temporal*temporal)*(1.f+spatial*spatial));
}

BLITZ_MOTION_FN inline float velocity_minimum_sigma(VelocityConstraints policy, float scale, float speed_squared) {
    const float threshold = .225f*policy.maximum_displacement;
    if (!policy.full_resolution || speed_squared >= threshold*threshold)
        return policy.minimum_sigma;
    const float nyquist = fmaxf(.8f*policy.maximum_scale,1.e-4f);
    if (scale <= nyquist)
        return policy.minimum_sigma;
    const float excess = scale/nyquist-1.f;
    return fminf(.5f,policy.minimum_sigma*(1.f+8.f*excess*excess));
}

BLITZ_MOTION_FN inline float lifetime_displacement_speed(VelocityConstraints policy, float sigma) {
    return policy.maximum_displacement/fmaxf(1.e-4f/3.f,fminf(2.f*sigma,1.f));
}

} // namespace blitz

#undef BLITZ_MOTION_FN
