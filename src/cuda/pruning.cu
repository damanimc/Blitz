#include "cuda/pruning.hpp"
#include "cuda/optimizer.hpp"
#include "cuda/raster.hpp"
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>
#include "core/camera.hpp"
#include "core/gaussians.hpp"

namespace blitz {
namespace {
__device__ bool has_depth_support(const float* p, std::size_t count, std::size_t row, DepthGeometryGuard guard) {
    constexpr int bias = 1<<20;
    int q[3];
    for (int axis = 0; axis < 3; ++axis) {
        const auto cell = floorf(p[(x+axis)*count+row]/guard.cell_size);
        if (!(cell > -bias && cell < bias-1))
            return false;
        q[axis] = int(cell)+bias;
    }
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto key = (std::uint64_t(q[0]+dx)<<42) |
                                 (std::uint64_t(q[1]+dy)<<21) | std::uint64_t(q[2]+dz);
                std::size_t first = 0, last = guard.cell_count;
                while (first < last) {
                    const auto mid = first+(last-first)/2;
                    if (guard.sorted_cells[mid] < key)
                        first = mid+1;
                    else
                        last = mid;
                }
                if (first < guard.cell_count && guard.sorted_cells[first] == key)
                    return true;
            }
    return false;
}

__global__ void mark_geometry_support(const float* p, std::size_t count, DepthGeometryGuard guard,
                                      unsigned char* supported) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row < count)
        supported[row] = has_depth_support(p,count,row,guard);
}

__global__ void clamp_scales(float* p, std::size_t count, float maximum) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row < count)
        for (int axis = 0; axis < 3; ++axis) {
            auto& scale = p[(log_scale_x+axis)*count+row];
            if (scale > maximum)
                scale = maximum;
        }
}

__device__ bool degenerate(const float* p, std::size_t count, std::size_t i,
                           float sx, float sy, float sz, float max_scale) {
    const float a = p[qw*count+i], b = p[qx*count+i], c = p[qy*count+i], d = p[qz*count+i];
    return !isfinite(sx) || !isfinite(sy) || !isfinite(sz) ||
           max_scale < -23.02585f || !(a*a+b*b+c*c+d*d >= 1e-8f);
}

__global__ void classify(const float* p, std::size_t count, float opacity_cutoff,
                         const TrainingCameraPosition* cameras, std::size_t camera_count,
                         unsigned char* reasons, const ObservationActivity* activity, unsigned iteration,
                         DepthGeometryGuard geometry) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count)
        return;

    const float opacity = p[opacity_logit*count+i];
    const float sx = p[log_scale_x*count+i], sy = p[log_scale_y*count+i], sz = p[log_scale_z*count+i];
    const float max_scale = fmaxf(sx, fmaxf(sy, sz));
    if (opacity < opacity_cutoff || !isfinite(opacity) || degenerate(p,count,i,sx,sy,sz,max_scale)) {
        reasons[i] = faint_or_degenerate;
        return;
    }

    if (geometry.sorted_cells &&
        (max_scale > geometry.maximum_log_scale ||
         (max_scale > geometry.candidate_log_scale &&
          (max_scale > geometry.unsupported_log_scale || max_scale-fminf(sx,fminf(sy,sz)) > 3.218875825f) &&
          !has_depth_support(p,count,i,geometry)))) {
        reasons[i] = oversized;
        return;
    }

    constexpr unsigned inactive_iterations = 200;
    const auto fallback = activity && iteration >= activity[i].last_iteration &&
        iteration-activity[i].last_iteration >= inactive_iterations ? stale_observation : keep_row;
    if (!camera_count) {
        reasons[i] = fallback;
        return;
    }

    // At the rasterizer's alpha threshold, time and world-space distance
    // share the same squared Gaussian support budget.
    const float support = 2.f*logf(255.f/(1.f+expf(-opacity)));
    if (!(support > 0.f)) {
        reasons[i] = fallback;
        return;
    }
    const float t = p[time*count+i];
    const float width = expf(fminf(8.f, fmaxf(-16.f, p[log_width*count+i])));
    const float axis = expf(fminf(8.f, fmaxf(-16.f, max_scale)));
    const float duration = width*sqrtf(support);
    const float px = p[x*count+i], py = p[y*count+i], pz = p[z*count+i];
    const float dx = p[vx*count+i], dy = p[vy*count+i], dz = p[vz*count+i];
    const float speed_squared = dx*dx+dy*dy+dz*dz;

    for (std::size_t j = 0; j < camera_count; ++j) {
        const auto cam = cameras[j];
        const float first = fmaxf(cam.first_time-t, -duration);
        const float last = fminf(cam.last_time-t, duration);
        if (first > last)
            continue;
        const float x0 = px-cam.x, y0 = py-cam.y, z0 = pz-cam.z;
        // Minimize the bounding Gaussian's 4D distance along the center
        // trajectory, including the temporal falloff.
        const float axis_over_width = axis/width;
        const float nearest = -(x0*dx+y0*dy+z0*dz)/(speed_squared+axis_over_width*axis_over_width);
        const float dt = fminf(last, fmaxf(first, nearest));
        const float x1 = x0+dx*dt, y1 = y0+dy*dt, z1 = z0+dz*dt;
        const float distance = fmaxf(0.f, sqrtf(x1*x1+y1*y1+z1*z1)-cam.clearance)/axis;
        const float temporal = dt/width;
        if (distance*distance+temporal*temporal <= support) {
            reasons[i] = near_camera;
            return;
        }
    }
    reasons[i] = fallback;
}

// Studio parks small sets of dead rows after densification and compacts
// only after their combined size reaches its configured threshold.
__global__ void retire_post_growth(float* p, std::size_t count, float cutoff, unsigned* counters) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    bool parked = false, newly_retired = false;
    if (i < count) {
        auto& opacity = p[opacity_logit*count+i];
        parked = opacity <= retired_opacity_logit;
        if (!parked) {
            const float sx = p[log_scale_x*count+i], sy = p[log_scale_y*count+i], sz = p[log_scale_z*count+i];
            newly_retired = opacity < cutoff || !isfinite(opacity) ||
                            degenerate(p,count,i,sx,sy,sz,fmaxf(sx,fmaxf(sy,sz)));
            if (newly_retired)
                opacity = retired_opacity_logit;
        }
    }
    using Reduce = cub::BlockReduce<unsigned long long,128>;
    __shared__ Reduce::TempStorage scratch;
    const auto flags = (static_cast<unsigned long long>(parked || newly_retired)<<32) | unsigned(newly_retired);
    const auto sums = Reduce(scratch).Sum(flags);
    if (!threadIdx.x && sums) {
        if (const auto added = unsigned(sums))
            atomicAdd(counters,added);
        atomicAdd(counters+1,unsigned(sums>>32));
    }
}

__global__ void retire(AdamState state, std::size_t rows, const unsigned* retired, std::size_t count) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    const auto index = opacity_logit*rows+retired[i];
    state.value[index] = retired_opacity_logit;
    if (state.packed_moments)
        state.packed_moments[index] = 0;
    else {
        state.first[index] = 0.f;
        state.second[index] = 0.f;
    }
}

template<bool masked>
__global__ void pruning_error(const float* rgb, const unsigned char* target, int channels,
                               const unsigned char* validity, float* loss) {
    const int first = blockIdx.x*blockDim.x+threadIdx.x;
    const int stride = gridDim.x*blockDim.x;
    float error = 0.f;
    for (int channel = first; channel < channels; channel += stride) {
        if constexpr (masked)
            if (!(validity[channel/3] & valid_rgb))
                continue;
        const float pixel = rgb[channel];
        if (!isfinite(pixel)) {
            error = CUDART_INF_F;
            break;
        }
        const float delta = fminf(1.f,fmaxf(0.f,pixel))-target[channel]/255.f;
        error = fmaf(delta,delta,error);
    }
    using Reduce = cub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage scratch;
    const float sum = Reduce(scratch).Sum(error);
    if (!threadIdx.x)
        atomicAdd(loss,sum);
}
}

cudaError_t classify_geometry_support(const float* parameters, std::size_t count, DepthGeometryGuard geometry,
                                     unsigned char* supported) {
    if (!count)
        return cudaSuccess;
    if (!parameters || !supported || !geometry.sorted_cells)
        return cudaErrorInvalidValue;
    mark_geometry_support<<<(count+255)/256,256>>>(parameters,count,geometry,supported);
    return cudaGetLastError();
}

cudaError_t retire_after_growth(float* parameters, std::size_t count, float cutoff, unsigned* counters) {
    if (!counters || (count && !parameters))
        return cudaErrorInvalidValue;
    const auto status = cudaMemsetAsync(counters,0,2*sizeof(unsigned),nullptr);
    if (status != cudaSuccess || !count)
        return status;
    constexpr unsigned block = 128;
    retire_post_growth<<<unsigned((count+block-1)/block),block>>>(parameters,count,cutoff,counters);
    return cudaGetLastError();
}

cudaError_t classify_pruning(const float* parameters, std::size_t count, float opacity_logit_cutoff,
                            const TrainingCameraPosition* cameras, std::size_t camera_count,
                            unsigned char* reasons, cudaStream_t stream,
                            const ObservationActivity* activity, unsigned iteration, DepthGeometryGuard geometry) {
    if (!count)
        return cudaSuccess;
    if (!parameters || !reasons || (camera_count && !cameras))
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    classify<<<unsigned((count+block-1)/block),block,0,stream>>>(
        parameters,count,opacity_logit_cutoff,cameras,camera_count,reasons,activity,iteration,geometry);
    return cudaGetLastError();
}

cudaError_t clamp_geometry_scales(float* parameters, std::size_t count, DepthGeometryGuard geometry,
                                  cudaStream_t stream) {
    if (!count || !geometry.sorted_cells)
        return cudaSuccess;
    clamp_scales<<<(count+127)/128,128,0,stream>>>(parameters,count,geometry.maximum_log_scale);
    return cudaGetLastError();
}

cudaError_t retire_pruned_rows(AdamState state, std::size_t rows,
                               const unsigned* retired, std::size_t count) {
    if (!count)
        return cudaSuccess;
    retire<<<unsigned((count+127)/128),128>>>(state,rows,retired,count);
    return cudaGetLastError();
}

cudaError_t score_pruning_view(const float* rgb, const unsigned char* target, int channels,
                               const RgbValidity& validity, float* squared_error) {
    const auto status = cudaMemsetAsync(squared_error,0,sizeof(float),nullptr);
    if (status != cudaSuccess)
        return status;
    const auto blocks = (channels+1023)/1024;
    if (validity.pixels)
        pruning_error<true><<<blocks,256>>>(rgb,target,channels,validity.pixels,squared_error);
    else
        pruning_error<false><<<blocks,256>>>(rgb,target,channels,nullptr,squared_error);
    return cudaGetLastError();
}
}
