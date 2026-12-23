#pragma once

#include "core/gaussians.hpp"

#include <array>
#include <cmath>

namespace blitz {

struct Slice {
    std::array<float, 3> center;
    float opacity;
};

inline Slice slice(const Gaussian& gaussian, float timestamp) {
    const auto& p = gaussian.values;
    const float dt = timestamp - p[time];
    const float q = dt * std::exp(-p[log_width]);
    const float alpha = 1 / (1 + std::exp(-p[opacity_logit]));
    return {{p[x] + p[vx]*dt, p[y] + p[vy]*dt, p[z] + p[vz]*dt},
            alpha*std::exp(-.5f*q*q)};
}

inline Gaussian slice_backward(const Gaussian& gaussian, float timestamp, const Slice& gradient) {
    const auto& p = gaussian.values;
    const float dt = timestamp - p[time];
    const float inv_sigma = std::exp(-p[log_width]);
    const float q = dt*inv_sigma;
    const float alpha = 1 / (1 + std::exp(-p[opacity_logit]));
    const float falloff = std::exp(-.5f*q*q);
    const float d_alpha = gradient.opacity * falloff * alpha;
    Gaussian result;
    auto& g = result.values;
    g[opacity_logit] = d_alpha*(1-alpha);
    if (falloff > 0) {
        g[log_width] = d_alpha*q*q;
        g[time] = d_alpha*q*inv_sigma;
    }
    for (int axis = 0; axis < 3; ++axis) {
        const float dc = gradient.center[axis];
        g[x+axis] = dc;
        g[vx+axis] = dc*dt;
        g[time] -= dc*p[vx+axis];
    }
    return result;
}
}
