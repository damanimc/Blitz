#pragma once

#include <cuda_runtime.h>

namespace blitz {

// Both penalties use standard deviations, represented by log scale.
__device__ inline bool shape_gradient(const float (&raw)[3], float anisotropy, float rank_weight,
                                      float (&gradient)[3]) {
    if (!isfinite(raw[0]) || !isfinite(raw[1]) || !isfinite(raw[2]))
        return false;
    float scale[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        scale[i] = fminf(8.f,fmaxf(-16.f,raw[i]));
    int largest = 0, smallest = 0;
    #pragma unroll
    for (int i = 1; i < 3; ++i) {
        if (scale[i] > scale[largest]) largest = i;
        if (scale[i] < scale[smallest]) smallest = i;
    }
    if (anisotropy > 0 && scale[largest]-scale[smallest] > 2.302585093f) {
        gradient[largest] = anisotropy;
        gradient[smallest] = -anisotropy;
    }
    if (rank_weight > 0) {
        float probability[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            probability[i] = expf(scale[i]-scale[largest]);
        const float inverse = 1.f/(probability[0]+probability[1]+probability[2]);
        const float log_inverse = logf(inverse);
        float entropy = 0.f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            probability[i] *= inverse;
            entropy -= probability[i]*(scale[i]-scale[largest]+log_inverse);
        }
        const float rank = expf(entropy);
        if (rank < 1.5f) {
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                gradient[i] += rank_weight*rank*probability[i]*(scale[i]-scale[largest]+log_inverse+entropy);
        }
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        if (raw[i] != scale[i]) gradient[i] = 0;
    return gradient[0] || gradient[1] || gradient[2];
}

}
