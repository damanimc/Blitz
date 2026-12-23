#include "cuda/optimizer.hpp"

#include "core/gaussians.hpp"
#include "cuda/adam_update.cuh"
#include "training/densification.hpp"

namespace blitz {
namespace {
struct RateValues {
    float data[max_parameter_count];
};

__global__ void write_rates(float* destination, RateValues values) {
    destination[threadIdx.x] = values.data[threadIdx.x];
}

__global__ void adam(AdamState state, const unsigned char* visible, const float* rates,
                     std::size_t count) {
    const auto row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count || (visible && !visible[row]))
        return;
    const auto correction = increment_adam_row(state, row);
    auto geometry = correction;
    geometry.step_scale *= observation_scale(state,row);
    const auto seed = state.bf16_sh ? adam_seed(row,state.observations[row]) : 0;
    for (int parameter = 0; parameter < state.fields; ++parameter) {
        const auto i = std::size_t(parameter)*count+row;
        update_adam_value(state, rates, parameter < sh_dc+3 ? geometry : correction,
                          count, row, parameter, state.gradient[i],seed);
    }
}
template<bool remap_population>
__global__ void gather_adam(AdamState source, std::size_t old_rows, AdamState target,
                            std::size_t new_rows, const unsigned* survivors,
                            bool copy_values = true, bool copy_moments = true) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row >= new_rows)
        return;
    const auto old = survivors[row];
    if (old >= old_rows) {
        if (target.activity)
            target.activity[row] = {0.f,target.iteration};
        return;
    }
    if constexpr (remap_population) {
        if (copy_values) {
            const int fields = source.bf16_sh ? int(sh_dc) : source.fields;
            for (int parameter = 0; parameter < fields; ++parameter)
                target.value[std::size_t(parameter)*new_rows+row] = source.value[std::size_t(parameter)*old_rows+old];
            if (source.bf16_sh)
                for (int parameter = 0; parameter < source.fields-sh_dc; ++parameter)
                    target.bf16_sh[std::size_t(parameter)*new_rows+row] = source.bf16_sh[std::size_t(parameter)*old_rows+old];
        }
        if (target.online_sensitivity && new_rows <= old_rows)
            target.online_sensitivity[row] = source.online_sensitivity[old];
    }
    target.observations[row] = source.observations[old];
    if (target.activity)
        target.activity[row] = source.activity[old];
    if (target.scale_observations)
        target.scale_observations[row] = source.scale_observations[old];
    if (target.sh_observations)
        target.sh_observations[row] = source.sh_observations[old];
    if (copy_moments) {
        for (int parameter = 0; parameter < source.fields; ++parameter) {
            const auto from = std::size_t(parameter)*old_rows+old;
            const auto to = std::size_t(parameter)*new_rows+row;
            if (target.packed_moments)
                target.packed_moments[to] = source.packed_moments[from];
            else {
                target.first[to] = source.first[from];
                target.second[to] = source.second[from];
            }
        }
    }
}

__global__ void initialize_activity(ObservationActivity* activity, std::size_t count, unsigned iteration) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row < count)
        activity[row] = {0.f, iteration};
}

__global__ void gather_auxiliary(const float* source_floors, float* target_floors,
                                 const ScreenGradient* source_screen, ScreenGradient* target_screen,
                                 const float* source_gradient, float* target_gradient,
                                 std::size_t rows, const unsigned* mapping) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row >= rows)
        return;
    const auto old = mapping[row];
    if (source_floors)
        target_floors[row] = source_floors[old];
    if (source_screen)
        target_screen[row] = source_screen[old];
    if (source_gradient)
        for (int axis = 0; axis < 3; ++axis)
            target_gradient[axis*rows+row] = source_gradient[axis*rows+old];
}

__device__ void reset_row(AdamState state, std::size_t count, unsigned row) {
    state.observations[row] = 0;
    if (state.activity)
        state.activity[row] = {0.f, state.iteration};
    if (state.scale_observations)
        state.scale_observations[row] = 0;
    if (state.sh_observations)
        state.sh_observations[row] = 0;
    if (state.screen_gradients)
        state.screen_gradients[row] = {};
    if (state.online_sensitivity)
        state.online_sensitivity[row] = {};
    for (int parameter = 0; parameter < state.fields; ++parameter) {
        const auto i = std::size_t(parameter)*count+row;
        if (state.packed_moments)
            state.packed_moments[i] = 0;
        else
            state.first[i] = state.second[i] = 0;
    }
}

__global__ void reset_recycled(AdamState state, std::size_t count, const unsigned* recycled,
                               std::size_t recycled_count) {
    const auto index = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index < recycled_count && recycled[index] < count)
        reset_row(state,count,recycled[index]);
}

__global__ void split_rows(AdamState state, std::size_t rows, const GaussianSplit* splits,
                               std::size_t count) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    const auto [from,to] = splits[i];
    Gaussian parent{};
    const int fields = state.bf16_sh ? int(sh_dc) : state.fields;
    for (int p = 0; p < fields; ++p)
        parent.values[p] = state.value[std::size_t(p)*rows+from];
    const auto child = split_major_axis(parent,int(state.iteration));
    for (int p = 0; p < fields; ++p) {
        state.value[std::size_t(p)*rows+from] = parent.values[p];
        state.value[std::size_t(p)*rows+to] = child.values[p];
    }
    if (state.bf16_sh)
        for (int p = 0; p < state.fields-sh_dc; ++p)
            state.bf16_sh[std::size_t(p)*rows+to] = state.bf16_sh[std::size_t(p)*rows+from];
    reset_row(state,rows,from);
    reset_row(state,rows,to);
}
}

cudaError_t set_adam_rates(float* destination, const std::array<float,max_parameter_count>& values, int fields, cudaStream_t stream) {
    if (fields < parameter_count || fields > max_parameter_count)
        return cudaErrorInvalidValue;
    RateValues arguments{};
    for (int i = 0; i < fields; ++i)
        arguments.data[i] = values[i];
    write_rates<<<1,fields,0,stream>>>(destination,arguments);
    return cudaPeekAtLastError();
}

cudaError_t adam_step(AdamState state, const unsigned char* visible,
                      const float* rates, std::size_t rows, cudaStream_t stream) {
    if (!rows)
        return cudaSuccess;
    if (!state.value || !state.gradient || !state.first || !state.second ||
        !state.observations || !rates)
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    adam<<<unsigned((rows + block - 1) / block), block, 0, stream>>>(state, visible, rates, rows);
    return cudaGetLastError();
}

cudaError_t grow_adam_state(AdamState source, std::size_t old_rows, AdamState target,
                           std::size_t new_rows, const unsigned* recycled, std::size_t recycled_count,
                           cudaStream_t stream) {
    if (old_rows > new_rows || source.fields != target.fields || (recycled_count && !recycled) || !source.observations ||
        !target.observations || bool(source.packed_moments) != bool(target.packed_moments) ||
        bool(source.scale_observations) != bool(target.scale_observations) ||
        bool(source.activity) != bool(target.activity) ||
        bool(source.sh_observations) != bool(target.sh_observations) ||
        (!source.packed_moments && (!source.first || !source.second || !target.first || !target.second)))
        return cudaErrorInvalidValue;
    auto status = cudaMemcpyAsync(target.observations,source.observations,old_rows*sizeof(unsigned),
                                  cudaMemcpyDeviceToDevice,stream);
    if (status != cudaSuccess)
        return status;
    if (source.scale_observations) {
        status = cudaMemcpyAsync(target.scale_observations,source.scale_observations,old_rows*sizeof(unsigned),
                                 cudaMemcpyDeviceToDevice,stream);
        if (status != cudaSuccess)
            return status;
    }
    if (source.online_sensitivity && old_rows == new_rows) {
        status = cudaMemcpyAsync(target.online_sensitivity,source.online_sensitivity,
                                 old_rows*sizeof(OnlineSensitivity),cudaMemcpyDeviceToDevice,stream);
        if (status != cudaSuccess)
            return status;
    }
    if (source.sh_observations) {
        status = cudaMemcpyAsync(target.sh_observations,source.sh_observations,old_rows*sizeof(unsigned),
                                 cudaMemcpyDeviceToDevice,stream);
        if (status != cudaSuccess)
            return status;
    }
    constexpr unsigned block = 128;
    if (source.activity) {
        status = cudaMemcpyAsync(target.activity,source.activity,old_rows*sizeof(ObservationActivity),
                                 cudaMemcpyDeviceToDevice,stream);
        if (status != cudaSuccess)
            return status;
        const auto appended = new_rows-old_rows;
        if (appended) {
            initialize_activity<<<unsigned((appended+block-1)/block),block,0,stream>>>(
                target.activity+old_rows,appended,target.iteration);
            if (const auto error = cudaGetLastError(); error != cudaSuccess)
                return error;
        }
    }
    auto copy = [&](auto* from, auto* to) {
        const auto width = old_rows*sizeof(*from);
        const auto memory = source.host_moments || target.host_moments ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice;
        return cudaMemcpy2DAsync(to,new_rows*sizeof(*to),from,width,width,source.fields,memory,stream);
    };
    if (source.packed_moments) {
        status = copy(source.packed_moments,target.packed_moments);
    } else {
        status = copy(source.first,target.first);
        if (status == cudaSuccess)
            status = copy(source.second,target.second);
    }
    if (status != cudaSuccess || !recycled_count)
        return status;
    reset_recycled<<<unsigned((recycled_count+block-1)/block),block,0,stream>>>(target,new_rows,recycled,recycled_count);
    return cudaPeekAtLastError();
}

cudaError_t compact_adam_state(AdamState source, std::size_t old_rows, AdamState target,
                               std::size_t new_rows, const unsigned* survivors, cudaStream_t stream) {
    if (!new_rows || new_rows > old_rows || source.fields != target.fields || !survivors)
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    gather_adam<false><<<unsigned((new_rows+block-1)/block),block,0,stream>>>(
        source,old_rows,target,new_rows,survivors);
    return cudaGetLastError();
}

cudaError_t remap_population(AdamState source, std::size_t old_rows, AdamState target,
                             std::size_t new_rows, const unsigned* mapping, cudaStream_t stream,
                             bool copy_values, bool copy_moments) {
    if (!old_rows || !new_rows || source.fields != target.fields || !mapping)
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    gather_adam<true><<<unsigned((new_rows+block-1)/block),block,0,stream>>>(
        source,old_rows,target,new_rows,mapping,copy_values,copy_moments);
    return cudaGetLastError();
}

cudaError_t remap_population_auxiliary(const float* source_floors, float* target_floors,
                                      const ScreenGradient* source_screen, ScreenGradient* target_screen,
                                      const float* source_gradient, float* target_gradient,
                                      std::size_t rows, const unsigned* mapping, cudaStream_t stream) {
    if (!rows || !mapping || bool(source_floors) != bool(target_floors) ||
        bool(source_screen) != bool(target_screen) || bool(source_gradient) != bool(target_gradient))
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    gather_auxiliary<<<unsigned((rows+block-1)/block),block,0,stream>>>(
        source_floors,target_floors,source_screen,target_screen,source_gradient,target_gradient,rows,mapping);
    return cudaGetLastError();
}

cudaError_t split_population_rows(AdamState state, std::size_t rows, const GaussianSplit* splits,
                               std::size_t count, cudaStream_t stream) {
    if (!count)
        return cudaSuccess;
    if (!rows || !splits)
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    split_rows<<<unsigned((count+block-1)/block),block,0,stream>>>(state,rows,splits,count);
    return cudaGetLastError();
}
}
