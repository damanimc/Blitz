#pragma once

#include "core/gaussians.hpp"

#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define BLITZ_DENSITY_CALL __host__ __device__
#else
#define BLITZ_DENSITY_CALL
#endif

namespace blitz {

BLITZ_DENSITY_CALL inline Gaussian split_major_axis(Gaussian& parent, int iteration) {
    auto& a = parent.values;
    int axis = 0;
    for (int i = 1; i < 3; ++i)
        if (a[log_scale_x+i] > a[log_scale_x+axis])
            axis = i;
    float w = a[qw], q[3]{a[qx],a[qy],a[qz]};
    const float norm = w*w+q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
    const float inverse = norm > 1.e-12f && norm <= FLT_MAX ? 1/sqrtf(norm) : 0;
    w = inverse ? w*inverse : 1;
    for (float& v : q)
        v = inverse ? v*inverse : 0;
    const float offset = .5f*expf(fminf(8.f,fmaxf(-16.f,a[log_scale_x+axis])));
    const float diagonal = 1-2*(q[(axis+1)%3]*q[(axis+1)%3]+q[(axis+2)%3]*q[(axis+2)%3]);
    float direction[3];
    direction[axis] = diagonal;
    direction[(axis+1)%3] = 2*(q[(axis+1)%3]*q[axis]+w*q[(axis+2)%3]);
    direction[(axis+2)%3] = 2*(q[(axis+2)%3]*q[axis]-w*q[(axis+1)%3]);

    const float alpha = 1/(1+expf(-a[opacity_logit]));
    const float retention = .5f+.1f*fminf(1.f,iteration/15000.f);
    const float opacity = fminf(1-1.e-6f,fmaxf(1.e-6f,alpha*retention));
    a[opacity_logit] = logf(opacity/(1-opacity));
    for (int i = 0; i < 3; ++i)
        a[log_scale_x+i] += logf(i == axis ? .5f : .85f);
    auto child = parent;
    for (int i = 0; i < 3; ++i) {
        a[x+i] -= offset*direction[i];
        child.values[x+i] += offset*direction[i];
    }
    return child;
}

}

#undef BLITZ_DENSITY_CALL
