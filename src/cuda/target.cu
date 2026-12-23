#include "cuda/target.hpp"
#include "cuda/raster.hpp"
#include <cstddef>
#include <cuda_runtime.h>

namespace blitz {
namespace {
__device__ void area_rgb(const unsigned char* input, int width, int height,
                         int out_width, int out_height, int x, int y, float* result) {
    int left = x*width/out_width;
    int right = (x+1)*width/out_width;
    if (right <= left) {
        left = min(width-1, ((2*x + 1)*width) / (2*out_width));
        right = left + 1;
    }
    int top = y*height/out_height;
    int bottom = (y+1)*height/out_height;
    if (bottom <= top) {
        top = min(height-1, ((2*y + 1)*height) / (2*out_height));
        bottom = top + 1;
    }
    unsigned sum[3]{};
    for (int py = top; py < bottom; ++py)
        for (int px = left; px < right; ++px)
            for (int c = 0; c < 3; ++c)
                sum[c] += input[3*(std::size_t(py)*width+px)+c];
    const float factor = 1.f / (255.f*(right-left)*(bottom-top));
    for (int c = 0; c < 3; ++c)
        result[c] = sum[c]*factor;
}

struct TriangleFilter {
    float center, inverse_scale;
    int first, last;

    __device__ float weight(int x) const {
        return fmaxf(0.f,1.f-fabsf((x+.5f-center)*inverse_scale));
    }
};

__device__ TriangleFilter triangle_filter(int pixel, int input, int output) {
    const float scale = float(input)/output;
    const float center = scale*(pixel+.5f);
    return {center,1.f/scale,max(0,int(center-scale+.5f)),min(input,int(center+scale+.5f))};
}

__device__ void antialiased_rgb(const unsigned char* input, int width, int height,
                                int out_width, int out_height, int x, int y, float* result) {
    if (width == out_width && height == out_height) {
        const auto* pixel = input + 3 * (std::size_t(y) * width + x);
        for (int c = 0; c < 3; ++c)
            result[c] = float(pixel[c]) / 255.f;
        return;
    }
    const auto horizontal = triangle_filter(x,width,out_width), vertical = triangle_filter(y,height,out_height);
    float sums[3]{}, norm_y = 0.f;
    for (int py = vertical.first; py < vertical.last; ++py) {
        float row[3]{}, norm_x = 0.f;
        for (int px = horizontal.first; px < horizontal.last; ++px) {
            const float weight = horizontal.weight(px);
            const auto* pixel = input+3*(std::size_t(py)*width+px);
            for (int c = 0; c < 3; ++c)
                row[c] += weight*pixel[c];
            norm_x += weight;
        }
        const float weight = vertical.weight(py);
        for (int c = 0; c < 3; ++c)
            sums[c] += weight*row[c]/norm_x;
        norm_y += weight;
    }
    for (int c = 0; c < 3; ++c)
        result[c] = sums[c]/(255.f*norm_y);
}

__device__ void read_target_rgb(const float* target, const unsigned char* target_bytes,
                                std::size_t base, bool antialias, float out[3]) {
    if (target) {
        for (int c = 0; c < 3; ++c)
            out[c] = target[base + c];
    } else if (antialias) {
        for (int c = 0; c < 3; ++c)
            out[c] = float(target_bytes[base + c]) / 255.f;
    } else {
        constexpr float factor = 1.f / 255.f;
        for (int c = 0; c < 3; ++c)
            out[c] = float(target_bytes[base + c]) * factor;
    }
}

template<bool antialias>
__global__ void resize(const unsigned char* input, int width, int height,
                       float* output, int out_width, int out_height) {
    const int x = blockIdx.x*blockDim.x + threadIdx.x;
    const int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x < out_width && y < out_height) {
        auto* pixel = output+3*(std::size_t(y)*out_width+x);
        if constexpr (antialias)
            antialiased_rgb(input,width,height,out_width,out_height,x,y,pixel);
        else
            area_rgb(input,width,height,out_width,out_height,x,y,pixel);
    }
}

__device__ float rgb_change(const unsigned char* neighbor, Camera input, Camera resized, int x, int y,
                            const float* truth, bool antialias, bool motion_normalized) {
    if (!neighbor)
        return 0.f;
    float adjacent[3];
    if (antialias)
        antialiased_rgb(neighbor,input.width,input.height,resized.width,resized.height,x,y,adjacent);
    else
        area_rgb(neighbor,input.width,input.height,resized.width,resized.height,x,y,adjacent);
    float distance = 0.f;
    for (int c = 0; c < 3; ++c) {
        const float difference = adjacent[c]-truth[c];
        distance += motion_normalized ? difference*difference : fabsf(difference);
    }
    return motion_normalized ? sqrtf(distance/3.f) : distance;
}

__global__ void observe(const MatchPixel* matches, std::size_t count, Camera input, Camera resized,
                        NeighborTargets neighbors, const float* target, const unsigned char* target_bytes,
                        const float* rgb, float* scores, const unsigned char* validity,
                        bool antialias, bool motion_normalized) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    const auto match = matches[i];
    if (scores[match.score_index] == used_match_score)
        return;
    const int x = min(resized.width-1,int(match.x*resized.width/input.width));
    const int y = min(resized.height-1,int(match.y*resized.height/input.height));
    const auto pixel = std::size_t(y)*resized.width+x;
    if (validity && !(validity[pixel] & valid_rgb))
        return;
    const auto base = 3*pixel;
    float truth[3];
    read_target_rgb(target, target_bytes, base, antialias, truth);
    float residual = 0.f;
    for (int c = 0; c < 3; ++c)
        residual += fabsf(rgb[base+c]-truth[c]);
    // Zero denotes unsampled evidence. Negative denotes an observed
    // match that did not meet both motion and reconstruction thresholds.
    if (!(residual > .15f) || !isfinite(residual)) {
        scores[match.score_index] = -1.f;
        return;
    }
    float motion = rgb_change(neighbors.previous,input,resized,x,y,truth,antialias,motion_normalized);
    if (motion_normalized)
        motion += rgb_change(neighbors.following,input,resized,x,y,truth,antialias,true);
    scores[match.score_index] = motion > (motion_normalized ? 20.f/255.f : .12f)
        ? residual/3.f : -1.f;
}

__device__ float grid_cell_error(Camera input, Camera resized, NeighborTargets neighbors,
                                 const float* target, const unsigned char* target_bytes,
                                 const float* rgb, const unsigned char* validity,
                                 int width, int height, int x, int y, bool antialias, bool motion_normalized,
                                 bool strict_thresholds = true) {
    const int rcx = min(resized.width - 1, ((2*x + 1)*resized.width) / (2*width));
    const int rcy = min(resized.height - 1, ((2*y + 1)*resized.height) / (2*height));
    const auto center_pixel = std::size_t(rcy)*resized.width + rcx;
    if (validity && !(validity[center_pixel] & valid_rgb))
        return 0.f;
    int rx0 = (x*resized.width) / width;
    int rx1 = ((x + 1)*resized.width) / width;
    if (rx1 <= rx0) { rx0 = rcx; rx1 = rcx + 1; }
    int ry0 = (y*resized.height) / height;
    int ry1 = ((y + 1)*resized.height) / height;
    if (ry1 <= ry0) { ry0 = rcy; ry1 = rcy + 1; }
    float truth_g[3]{}, pred_g[3]{};
    int valid_cnt = 0;
    for (int py = ry0; py < ry1; ++py) {
        for (int px = rx0; px < rx1; ++px) {
            const auto rp = std::size_t(py)*resized.width + px;
            if (validity && !(validity[rp] & valid_rgb))
                continue;
            const auto base = 3*rp;
            float truth_px[3];
            read_target_rgb(target, target_bytes, base, antialias, truth_px);
            for (int c = 0; c < 3; ++c) {
                truth_g[c] += truth_px[c];
                pred_g[c] += rgb[base + c];
            }
            ++valid_cnt;
        }
    }
    if (!valid_cnt)
        return 0.f;
    const float inv_cnt = 1.f / float(valid_cnt);
    float error = 0.f;
    for (int c = 0; c < 3; ++c) {
        truth_g[c] *= inv_cnt;
        pred_g[c] *= inv_cnt;
        error += fabsf(pred_g[c] - truth_g[c]);
    }
    if (!(error > (strict_thresholds ? .15f : .01f)) || !isfinite(error))
        return 0.f;
    Camera grid_cam = resized;
    grid_cam.width = width;
    grid_cam.height = height;
    float motion = rgb_change(neighbors.previous, input, grid_cam, x, y, truth_g, antialias, motion_normalized);
    if (motion_normalized)
        motion += rgb_change(neighbors.following, input, grid_cam, x, y, truth_g, antialias, true);
    const float motion_gate = motion_normalized ? 20.f/255.f : .12f;
    if (strict_thresholds)
        return motion > motion_gate ? error : 0.f;
    return (error > .15f && motion > motion_gate) ? error : error * 0.1f;
}

__global__ void timed_errors(Camera input, Camera resized, NeighborTargets neighbors,
                            const float* target, const float* rgb, const unsigned char* validity,
                            int width, int height, float* scores) {
    const int x = blockIdx.x * 16 + threadIdx.x;
    const int y = blockIdx.y * 16 + threadIdx.y;
    if (x >= width || y >= height)
        return;
    scores[std::size_t(y)*width + x] = grid_cell_error(
        input, resized, neighbors, target, nullptr, rgb, validity, width, height, x, y, false, true);
}

__global__ void observe_grid_kernel(Camera input, Camera resized, NeighborTargets neighbors,
                                    const float* target, const unsigned char* target_bytes,
                                    const float* rgb, const unsigned char* validity,
                                    int width, int height, GridPixelScore* out_scores,
                                    unsigned int* count, unsigned int max_scores,
                                    bool antialias, bool motion_normalized, bool strict_thresholds) {
    const int x = blockIdx.x * 16 + threadIdx.x;
    const int y = blockIdx.y * 16 + threadIdx.y;
    float score = 0.f;
    if (x < width && y < height) {
        score = grid_cell_error(input, resized, neighbors, target, target_bytes, rgb, validity,
                                width, height, x, y, antialias, motion_normalized, strict_thresholds);
    }
    const unsigned int lane = (threadIdx.y * 16 + threadIdx.x) & 31u;
    const unsigned int mask = __ballot_sync(0xffffffffu, score > 0.f);
    if (!mask)
        return;
    unsigned int base_idx = 0;
    if (lane == __ffs(mask) - 1)
        base_idx = atomicAdd(count, __popc(mask));
    base_idx = __shfl_sync(0xffffffffu, base_idx, __ffs(mask) - 1);
    if (score > 0.f) {
        const unsigned int slot = base_idx + __popc(mask & ((1u << lane) - 1u));
        if (slot < max_scores)
            out_scores[slot] = {static_cast<std::uint32_t>(std::size_t(y) * width + x), score};
    }
}

__global__ void observe_pixels(Camera input, Camera resized, NeighborTargets neighbors,
                               const float* target, const unsigned char* target_bytes,
                               const float* rgb, DepthCandidate* candidates,
                               unsigned int* count, unsigned int max_candidates,
                               const unsigned char* validity, bool antialias, bool motion_normalized) {
    const int x = blockIdx.x * 16 + threadIdx.x;
    const int y = blockIdx.y * 16 + threadIdx.y;
    float score = 0.f;
    if (x < resized.width && y < resized.height) {
        const auto pixel = std::size_t(y) * resized.width + x;
        if (!validity || (validity[pixel] & valid_rgb)) {
            const auto base = 3 * pixel;
            float truth[3];
            read_target_rgb(target, target_bytes, base, antialias, truth);
            float residual = 0.f;
            for (int c = 0; c < 3; ++c)
                residual += fabsf(rgb[base + c] - truth[c]);
            if (residual > .15f && isfinite(residual)) {
                float motion = rgb_change(neighbors.previous, input, resized, x, y, truth, antialias, motion_normalized);
                if (motion_normalized)
                    motion += rgb_change(neighbors.following, input, resized, x, y, truth, antialias, true);
                if (motion > (motion_normalized ? 20.f / 255.f : .12f))
                    score = residual / 3.f;
            }
        }
    }
    const unsigned int lane = (threadIdx.y * 16 + threadIdx.x) & 31u;
    const unsigned int mask = __ballot_sync(0xffffffffu, score > 0.f);
    if (!mask)
        return;
    unsigned int base_idx = 0;
    if (lane == __ffs(mask) - 1)
        base_idx = atomicAdd(count, __popc(mask));
    base_idx = __shfl_sync(0xffffffffu, base_idx, __ffs(mask) - 1);
    if (score > 0.f) {
        const unsigned int slot = base_idx + __popc(mask & ((1u << lane) - 1u));
        if (slot < max_candidates)
            candidates[slot] = {(x + 0.5f) / float(resized.width), (y + 0.5f) / float(resized.height), score};
    }
}
}

cudaError_t freeze_timed_errors(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                               const float* target, const float* rgb, const unsigned char* validity,
                               int width, int height, float* scores) {
    if (width <= 0 || height <= 0 || !scores || !target || !rgb)
        return cudaErrorInvalidValue;
    timed_errors<<<dim3((width+15)/16, (height+15)/16), dim3(16, 16)>>>(
        input, resized, neighbors, target, rgb, validity, width, height, scores);
    return cudaGetLastError();
}

cudaError_t observe_grid_scores(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                                const float* target, const float* rgb, const unsigned char* validity,
                                int width, int height, GridPixelScore* out_scores,
                                unsigned int* count, unsigned int max_scores,
                                cudaStream_t stream, bool antialias, bool motion_normalized,
                                const unsigned char* target_bytes, bool strict_thresholds) {
    if (width <= 0 || height <= 0 || !out_scores || !count || !max_scores ||
        (!neighbors.previous && !neighbors.following) || (!target && !target_bytes) || !rgb ||
        (!target && (resized.width != input.width || resized.height != input.height)) ||
        resized.width < 1 || resized.height < 1 ||
        resized.width > input.width || resized.height > input.height)
        return cudaErrorInvalidValue;
    const cudaError_t zero = cudaMemsetAsync(count, 0, sizeof(unsigned int), stream);
    if (zero != cudaSuccess)
        return zero;
    const dim3 block(16, 16);
    const dim3 grid((width + 15) / 16, (height + 15) / 16);
    observe_grid_kernel<<<grid, block, 0, stream>>>(
        input, resized, neighbors, target, target_bytes, rgb, validity, width, height,
        out_scores, count, max_scores, antialias, motion_normalized, strict_thresholds);
    return cudaGetLastError();
}

cudaError_t observe_depth_pixels(const Camera& input, const Camera& resized, NeighborTargets neighbors,
                                 const float* target, const float* rgb, DepthCandidate* candidates,
                                 unsigned int* count, unsigned int max_candidates,
                                 cudaStream_t stream, const unsigned char* validity,
                                 bool antialias, bool motion_normalized,
                                 const unsigned char* target_bytes) {
    if (!candidates || !count || !max_candidates || (!neighbors.previous && !neighbors.following) ||
        (!target && !target_bytes) || !rgb ||
        (!target && (resized.width != input.width || resized.height != input.height)) ||
        resized.width < 1 || resized.height < 1 ||
        resized.width > input.width || resized.height > input.height)
        return cudaErrorInvalidValue;
    const cudaError_t zero = cudaMemsetAsync(count, 0, sizeof(unsigned int), stream);
    if (zero != cudaSuccess)
        return zero;
    const dim3 block(16, 16);
    const dim3 grid((resized.width + 15) / 16, (resized.height + 15) / 16);
    observe_pixels<<<grid, block, 0, stream>>>(input, resized, neighbors, target, target_bytes, rgb, candidates,
                                               count, max_candidates, validity, antialias, motion_normalized);
    return cudaGetLastError();
}

cudaError_t observe_match_pixels(const MatchPixel* pixels, std::size_t count, const Camera& input,
                                 const Camera& resized, NeighborTargets neighbors,
                                 const float* target, const float* rgb, float* scores, cudaStream_t stream,
                                 const unsigned char* validity, bool antialias, bool motion_normalized,
                                 const unsigned char* target_bytes) {
    if (!count)
        return cudaSuccess;
    if (!pixels || (!neighbors.previous && !neighbors.following) || (!target && !target_bytes) || !rgb || !scores ||
        (!target && (resized.width != input.width || resized.height != input.height)) ||
        resized.width < 1 || resized.height < 1 ||
        resized.width > input.width || resized.height > input.height)
        return cudaErrorInvalidValue;
    constexpr unsigned block = 128;
    observe<<<unsigned((count+block-1)/block),block,0,stream>>>(pixels,count,input,resized,neighbors,target,target_bytes,rgb,scores,validity,
                                                         antialias,motion_normalized);
    return cudaGetLastError();
}

cudaError_t rgb_target(const unsigned char* bytes, const Camera& input, float* output,
                       const Camera& resized, cudaStream_t stream, bool antialias) {
    if (!bytes || !output || resized.width < 1 || resized.height < 1 ||
        resized.width > input.width || resized.height > input.height)
        return cudaErrorInvalidValue;
    const dim3 block(16, 16);
    const dim3 grid((resized.width+15)/16, (resized.height+15)/16);
    if (antialias)
        resize<true><<<grid, block, 0, stream>>>(bytes,input.width,input.height,output,resized.width,resized.height);
    else
        resize<false><<<grid, block, 0, stream>>>(bytes,input.width,input.height,output,resized.width,resized.height);
    return cudaGetLastError();
}
}
