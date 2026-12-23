#pragma once

#include "cuda/optimizer.hpp"
#include "core/gaussians.hpp"

namespace blitz {

struct AdamCorrection { float step_scale; float epsilon; };

constexpr unsigned adam_bias_count = 4096;

__device__ inline AdamCorrection adam_bias(unsigned step) {
    const float second_scale = sqrtf(1-powf(.999f,float(step)));
    return {second_scale/(1-powf(.9f,float(step))), 1e-8f*second_scale};
}

__device__ inline AdamCorrection cached_adam_bias(unsigned step, const AdamCorrection* cache) {
    return cache && step && step <= adam_bias_count ? cache[step-1] : adam_bias(step);
}

__device__ inline AdamCorrection increment_adam_row(AdamState state, std::size_t row,
                                                      const AdamCorrection* cached_bias = nullptr) {
    const auto step = ++state.observations[row];
    return cached_adam_bias(step,cached_bias);
}

// Apply the EMA's skipped zero-observation steps when the row next receives a gradient.
__device__ inline float observation_scale(AdamState state, std::size_t row) {
    if (!state.activity)
        return 1.f;
    auto& activity = state.activity[row];
    const auto elapsed = state.iteration - activity.last_iteration;
    activity.rate = fmaf(activity.rate, __powf(.99f, float(elapsed)), .01f);
    activity.last_iteration = state.iteration;
    return sqrtf(state.activity_bias / activity.rate);
}

__device__ inline unsigned stochastic_bfloat(float value, unsigned sample) {
    const unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) >= 0x7f7f0000u)
        return bits >> 16;
    return (bits+(sample & 0xffffu)) >> 16;
}

__device__ inline unsigned adam_noise(unsigned seed, int parameter) {
    auto noise = seed + unsigned(parameter)*0x9e3779b9u;
    noise = (noise ^ (noise >> 16))*0x7feb352du;
    return noise ^ (noise >> 15);
}

__device__ inline unsigned adam_seed(size_t row, unsigned step) {
    return unsigned(row)*0x85ebca6bu + step*0xc2b2ae35u;
}

__device__ inline int gaussian_cache_row(AdamState state, size_t row) {
    return state.value_pages ? state.value_pages[row] : -1;
}

__device__ inline float& gaussian_parameter(AdamState state, size_t count, size_t row, int parameter) {
    const int cached = gaussian_cache_row(state,row);
    return cached < 0 ? state.value[size_t(parameter)*count+row]
                      : state.cached_values[size_t(parameter)*state.value_stride+cached];
}

__device__ inline unsigned short& gaussian_appearance(AdamState state, size_t count, size_t row, int parameter) {
    const int cached = gaussian_cache_row(state,row);
    return cached < 0 ? state.bf16_sh[size_t(parameter)*count+row]
                      : state.cached_appearance[size_t(parameter)*state.value_stride+cached];
}

__device__ inline float motion_normalized_scale(AdamState state, size_t count, size_t row) {
    const float scale = fmaxf(gaussian_parameter(state,count,row,log_scale_x),
                              fmaxf(gaussian_parameter(state,count,row,log_scale_y),
                                    gaussian_parameter(state,count,row,log_scale_z)));
    return expf(fminf(10.f,fmaxf(-15.f,scale)));
}

__device__ inline float motion_normalized_sigma(float log_width) {
    return expf(fminf(10.f,fmaxf(-15.f,log_width+logf(3.f))))/3.f;
}

__device__ inline void constrain_velocity_constraints(AdamState state, const float* rates, size_t count,
                                                size_t row, float scale, float factor, float cadence_scale = 1.f) {
    const auto policy = state.velocity_constraints;
    float velocity[3]{gaussian_parameter(state,count,row,vx),gaussian_parameter(state,count,row,vy),
                      gaussian_parameter(state,count,row,vz)};
    const float speed_squared = velocity[0]*velocity[0]+velocity[1]*velocity[1]+velocity[2]*velocity[2];
    auto& width = gaussian_parameter(state,count,row,log_width);
    if (policy.minimum_sigma > 0.f)
        width = fmaxf(width,logf(velocity_minimum_sigma(policy,scale,speed_squared)));
    if (state.temporal_metadata)
        state.temporal_metadata[count+row] = width;
    if (speed_squared == 0.f)
        return;
    const float damping = 1.f-fminf(.005f*cadence_scale,fmaxf(0.f,rates[vx]*policy.damping_rate_scale*cadence_scale*(1.f-factor*.25f)));
    const float maximum = lifetime_displacement_speed(policy,motion_normalized_sigma(width));
    const float multiplier = fminf(damping,maximum*rsqrtf(speed_squared));
    for (int i = 0; i < 3; ++i)
        gaussian_parameter(state,count,row,vx+i) = velocity[i]*multiplier;
}

template<bool packed = false, bool paged = false>
__device__ inline void update_adam_value(AdamState state, const float* rates,
                                        AdamCorrection correction, std::size_t count, std::size_t row,
                                        int parameter, float gradient, unsigned seed = 0,
                                        unsigned* cached = nullptr, int cached_row = 0, int cached_stride = 0) {
    const auto i = std::size_t(parameter)*count+row;
    [[maybe_unused]] unsigned* storage = state.packed_moments;
    [[maybe_unused]] auto moment_i = i;
    if constexpr (paged) {
        storage = cached;
        moment_i = size_t(parameter)*cached_stride+cached_row;
    }
    float old_m, old_v;
    if constexpr (packed) {
        const unsigned moments = storage[moment_i];
        if (!moments && gradient == 0.f)
            return;
        old_m = __uint_as_float(moments << 16);
        old_v = __uint_as_float(moments & 0xffff0000u);
    } else {
        old_m = state.first[i];
        old_v = state.second[i];
    }
    const float m = fmaf(.9f,old_m,.1f*gradient);
    const float v = fmaf(.999f,old_v,.001f*gradient*gradient);
    float root, inverse;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(v));
    // Adam's epsilon keeps this divisor positive and well above the subnormal range.
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(root+correction.epsilon));
    const float step = (rates[parameter]*correction.step_scale) * (m*inverse);
    if (parameter >= sh_dc && state.bf16_sh) {
        auto& coefficient = gaussian_appearance(state,count,row,parameter-sh_dc);
        const float updated = __uint_as_float(unsigned(coefficient)<<16)-step;
        const auto noise = adam_noise(seed ^ 0x27d4eb2du,parameter);
        coefficient = static_cast<unsigned short>(stochastic_bfloat(updated,noise));
    } else {
        auto& parameter_value = gaussian_parameter(state,count,row,parameter);
        parameter_value -= step;
        if (state.temporal_metadata) {
            if (parameter == time)
                state.temporal_metadata[row] = parameter_value;
            else if (parameter == log_width)
                state.temporal_metadata[count+row] = parameter_value;
            else if (parameter == opacity_logit)
                state.temporal_metadata[2*count+row] = parameter_value;
        }
    }
    if constexpr (packed) {
        const auto noise = adam_noise(seed,parameter);
        storage[moment_i] = stochastic_bfloat(m,noise) | (stochastic_bfloat(v,noise >> 16) << 16);
    } else {
        state.first[i] = m;
        state.second[i] = v;
    }
}

}
