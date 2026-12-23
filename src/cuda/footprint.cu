#include "cuda/footprint.hpp"
#include "core/gaussians.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace blitz {
namespace {
__device__ float dot(const float* row, float3 vector) {
    return row[0]*vector.x+row[1]*vector.y+row[2]*vector.z;
}

// Intersect a time interval with a linear half-space along the trajectory.
__device__ bool clip(float intercept, float slope, float& first, float& last) {
    const float first_value = fmaf(slope,first,intercept);
    const float last_value = fmaf(slope,last,intercept);
    if (first_value >= 0.f && last_value >= 0.f)
        return true;
    if (first_value < 0.f && last_value < 0.f)
        return false;
    const float crossing = -intercept/slope;
    if (first_value < 0.f)
        first = fmaxf(first,crossing);
    else
        last = fminf(last,crossing);
    return first <= last;
}

__device__ float world_pixel(const FootprintCamera& group, const float* timestamps, float3 point,
                             float3 velocity, float mean, float duration) {
    const float* times = timestamps+group.timestamp_offset;
    const int count = int(group.timestamp_count);
    float first = fmaxf(-duration,times[0]-mean), last = fminf(duration,times[count-1]-mean);
    if (first > last)
        return CUDART_INF_F;
    const auto& c = group.camera;
    const auto* r = c.world_to_camera;
    const float z = dot(r+8,point)+r[11], vz = dot(r+8,velocity);
    const float near = c.clamped_projection ? clamped_near_depth : gaussian_near_depth;
    if (!clip(z-near,vz,first,last))
        return CUDART_INF_F;
    const float u = c.fx*(dot(r,point)+r[3]), du = c.fx*dot(r,velocity);
    const float v = c.fy*(dot(r+4,point)+r[7]), dv = c.fy*dot(r+4,velocity);
    const float right = c.width-c.cx, bottom = c.height-c.cy;
    if (!clip(u+c.cx*z,du+c.cx*vz,first,last) || !clip(right*z-u,right*vz-du,first,last) ||
        !clip(v+c.cy*z,dv+c.cy*vz,first,last) || !clip(bottom*z-v,bottom*vz-dv,first,last))
        return CUDART_INF_F;
    // Depth is linear within a fixed camera. Select the actual frame
    // closest to the end of the valid interval with the smallest depth.
    int low = 0, high = count;
    while (low < high) {
        const int middle = low+(high-low)/2;
        const float dt = times[middle]-mean;
        if (vz < 0.f ? dt <= last : dt < first)
            low = middle+1;
        else
            high = middle;
    }
    const int index = vz < 0.f ? low-1 : low;
    if (index < 0 || index >= count)
        return CUDART_INF_F;
    const float dt = times[index]-mean;
    if (dt < first || dt > last)
        return CUDART_INF_F;
    return fmaf(vz,dt,z)/fmaxf(c.fx,c.fy);
}

__global__ void refresh(float* p, std::size_t count, const FootprintCamera* cameras,
                        std::size_t camera_count, const float* timestamps, float* log_floor,
                        float scale) {
    const auto row = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (row >= count)
        return;
    const float opacity = 1.f/(1.f+expf(-p[opacity_logit*count+row]));
    const float temporal_support = 2.f*logf(255.f*opacity);
    float best = CUDART_INF_F;
    if (temporal_support > 0.f) {
        const float width = expf(fminf(8.f,fmaxf(-16.f,p[log_width*count+row])));
        const float duration = width*sqrtf(temporal_support);
        const float mean = p[time*count+row];
        const float3 point{p[x*count+row],p[y*count+row],p[z*count+row]};
        const float3 velocity{p[vx*count+row],p[vy*count+row],p[vz*count+row]};
        for (std::size_t j = 0; j < camera_count; ++j)
            best = fminf(best,world_pixel(cameras[j],timestamps,point,velocity,mean,duration));
    }
    if (!isfinite(best)) {
        log_floor[row] = -CUDART_INF_F;
        return;
    }
    // `scale` pixels per semi-axis at the unit-opacity 1/255 iso-contour.
    const float floor = fmaxf(-16.f,logf(best*scale/sqrtf(2.f*logf(255.f))));
    const float stored_floor = __half2float(__float2half_ru(floor));
    log_floor[row] = stored_floor;
    for (int axis = log_scale_x; axis <= log_scale_z; ++axis) {
        auto& value = p[axis*count+row];
        if (value < stored_floor)
            value = stored_floor;
    }
}
}

cudaError_t refresh_spatial_floor(float* parameters, std::size_t count,
                                 const FootprintCamera* cameras, std::size_t camera_count,
                                 const float* timestamps, float* log_floor,
                                 float scale, cudaStream_t stream) {
    if (!count)
        return cudaSuccess;
    if (!parameters || !cameras || !camera_count || !timestamps || !log_floor || !(scale > 0.f))
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    refresh<<<unsigned((count+block-1)/block),block,0,stream>>>(
        parameters,count,cameras,camera_count,timestamps,log_floor,scale);
    return cudaGetLastError();
}
}
