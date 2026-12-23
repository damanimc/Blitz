#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int camera_parameters = 17;
constexpr int threads = 256;

struct Point {
    float x, y, z;
};

__device__ __forceinline__ Point at_exposure_reg(float x, float y, float z, float vx, float vy, float vz, const float* camera) {
    const float t = camera[16];
    const float wx = x + t * vx;
    const float wy = y + t * vy;
    const float wz = z + t * vz;
    return {
        wx * camera[0] + wy * camera[1] + wz * camera[2] + camera[3],
        wx * camera[4] + wy * camera[5] + wz * camera[6] + camera[7],
        wx * camera[8] + wy * camera[9] + wz * camera[10] + camera[11]
    };
}

__device__ __forceinline__ float at_exposure_z(float x, float y, float z, float vx, float vy, float vz, const float* camera) {
    const float t = camera[16];
    const float wx = x + t * vx;
    const float wy = y + t * vy;
    const float wz = z + t * vz;
    return wx * camera[8] + wy * camera[9] + wz * camera[10] + camera[11];
}

__device__ __forceinline__ bool inside(float x, float y, int width, int height) {
    return x >= 0.f && x < width && y >= 0.f && y < height;
}

__global__ void raster_measured(const float* __restrict__ xyz, const float* __restrict__ velocity,
                                const float* __restrict__ uv, const float* __restrict__ cameras,
                                const std::uint8_t* __restrict__ masks, int views,
                                std::int64_t count, int width, int height, int gw, int gh,
                                unsigned* __restrict__ raster) {
    __shared__ float s_cam[8 * camera_parameters];
    const int total_cam = views * camera_parameters;
    if (threadIdx.x < total_cam)
        s_cam[threadIdx.x] = cameras[threadIdx.x];
    __syncthreads();

    const auto row = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;

    const float px = __ldg(xyz + 3 * row + 0);
    const float py = __ldg(xyz + 3 * row + 1);
    const float pz = __ldg(xyz + 3 * row + 2);
    const float vx = __ldg(velocity + 3 * row + 0);
    const float vy = __ldg(velocity + 3 * row + 1);
    const float vz = __ldg(velocity + 3 * row + 2);
    const float sx = float(gw) / width;
    const float sy = float(gh) / height;
    const float* uv_row = uv + 2 * row * views;
    const std::size_t pixels = std::size_t(width) * height;
    const std::size_t cells = std::size_t(gw) * gh;

    for (int camera = 0; camera < views; ++camera) {
        const float u = __ldg(uv_row + 2 * camera);
        const float v = __ldg(uv_row + 2 * camera + 1);
        if (!inside(u, v, width, height))
            continue;
        if (masks && !__ldg(masks + std::size_t(camera) * pixels + std::size_t(int(v)) * width + int(u)))
            continue;
        const float x = u * sx, y = v * sy;
        if (!inside(x, y, gw, gh))
            continue;
        const float z = at_exposure_z(px, py, pz, vx, vy, vz, s_cam + camera * camera_parameters);
        // Unsigned IEEE-754 bit patterns have depth order for finite positive values.
        if (z > 0.f && isfinite(z)) {
            const unsigned z_bits = __float_as_uint(z);
            unsigned* cell = raster + std::size_t(camera) * cells + std::size_t(int(y)) * gw + int(x);
            if (z_bits < *cell)
                atomicMin(cell, z_bits);
        }
    }
}

__global__ void stable_depth(const unsigned* __restrict__ raster, float* __restrict__ depth, int width, int height) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw = width * height;
    if (pixel >= hw)
        return;
    const int y = pixel / width;
    const int x = pixel - y * width;
    const auto index = std::size_t(blockIdx.y) * hw + pixel;
    float value = 0.f;
    if (x && x + 1 < width && y && y + 1 < height) {
        const float center = __uint_as_float(__ldg(raster + index));
        if (isfinite(center)) {
            float low = center, high = center;
            #pragma unroll
            for (int row = -1; row <= 1; ++row)
                #pragma unroll
                for (int col = -1; col <= 1; ++col) {
                    // The empty-cell bit pattern is NaN. An incomplete stencil cannot vote.
                    const float neighbor = __uint_as_float(__ldg(raster + index + row * width + col));
                    low = fminf(low, neighbor);
                    high = fmaxf(high, isfinite(neighbor) ? neighbor : CUDART_INF_F);
                }
            if (high - low < .05f * center)
                value = center;
        }
    }
    depth[index] = value;
}

__global__ void vote(const float* __restrict__ xyz, const float* __restrict__ velocity,
                     const float* __restrict__ cameras, const float* __restrict__ depth,
                     std::int64_t count, int views, int width, int height, int gw, int gh,
                     std::uint8_t* __restrict__ votes) {
    __shared__ float s_cam[8 * camera_parameters];
    const int total_cam = views * camera_parameters;
    if (threadIdx.x < total_cam)
        s_cam[threadIdx.x] = cameras[threadIdx.x];
    __syncthreads();

    const auto row = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const float px = __ldg(xyz + 3 * row + 0);
    const float py = __ldg(xyz + 3 * row + 1);
    const float pz = __ldg(xyz + 3 * row + 2);
    const float vx = __ldg(velocity + 3 * row + 0);
    const float vy = __ldg(velocity + 3 * row + 1);
    const float vz = __ldg(velocity + 3 * row + 2);
    const float sx = float(gw) / width;
    const float sy = float(gh) / height;
    const std::size_t cells = std::size_t(gw) * gh;

    unsigned bits = 0;
    for (int view = 0; view < views; ++view) {
        const float* camera = s_cam + view * camera_parameters;
        const float t = camera[16];
        const float wx = px + t * vx;
        const float wy = py + t * vy;
        const float wz = pz + t * vz;
        const float cz = wx * camera[8] + wy * camera[9] + wz * camera[10] + camera[11];
        if (!(cz > 0.f && isfinite(cz)))
            continue;
        const float cx = wx * camera[0] + wy * camera[1] + wz * camera[2] + camera[3];
        const float cy = wx * camera[4] + wy * camera[5] + wz * camera[6] + camera[7];
        const float x = (cx / cz * camera[12] + camera[14]) * sx;
        const float y = (cy / cz * camera[13] + camera[15]) * sy;
        if (!inside(x, y, gw, gh))
            continue;
        const float target = __ldg(depth + std::size_t(view) * cells + std::size_t(int(y)) * gw + int(x));
        if (target - cz > .02f * target)
            bits |= 1u << view;
    }
    votes[row] = static_cast<std::uint8_t>(bits);
}

}

extern "C" __declspec(dllexport) int blitz_cross_view_votes(
    const float* xyz, const float* velocity, const float* uv, const float* cameras,
    const std::uint8_t* masks, std::int64_t count, int views, int width, int height, int gw, int gh,
    unsigned* raster, float* depth, std::uint8_t* votes, cudaStream_t stream) {
    if (count < 0 || views < 3 || views > 8 || gw < 1 || gh < 1 || gw > width || gh > height)
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    const auto status = cudaMemsetAsync(raster,255,std::size_t(views)*gw*gh*sizeof(unsigned),stream);
    if (status != cudaSuccess)
        return status;
    const unsigned blocks = static_cast<unsigned>((count+threads-1)/threads);
    raster_measured<<<blocks,threads,0,stream>>>(
        xyz,velocity,uv,cameras,masks,views,count,width,height,gw,gh,raster);
    stable_depth<<<dim3((gw*gh+threads-1)/threads,views),threads,0,stream>>>(raster,depth,gw,gh);
    vote<<<blocks,threads,0,stream>>>(xyz,velocity,cameras,depth,count,views,width,height,gw,gh,votes);
    return cudaGetLastError();
}


namespace {

template <bool HAS_VOTES>
__device__ __forceinline__ int project_owner(const float* __restrict__ xyz, const float* __restrict__ velocity,
                                             const float* __restrict__ measured, const float* camera,
                                             const std::uint8_t* __restrict__ mask, const std::uint8_t* __restrict__ votes,
                                             int width, int height, int view, unsigned& depth, bool& rejected) {
    const float t = camera[16];
    const float wx = __ldg(xyz + 0) + t * __ldg(velocity + 0);
    const float wy = __ldg(xyz + 1) + t * __ldg(velocity + 1);
    const float wz = __ldg(xyz + 2) + t * __ldg(velocity + 2);
    const float cz = wx * camera[8] + wy * camera[9] + wz * camera[10] + camera[11];
    if (!(cz > 0.f && isfinite(cz)))
        return -1;
    const float cx = wx * camera[0] + wy * camera[1] + wz * camera[2] + camera[3];
    const float cy = wx * camera[4] + wy * camera[5] + wz * camera[6] + camera[7];
    const float u = cx / cz * camera[12] + camera[14];
    const float v = cy / cz * camera[13] + camera[15];
    if (!inside(u, v, width, height))
        return -1;
    const int pixel = int(v) * width + int(u);
    if (mask && !__ldg(mask + pixel))
        return -1;
    if constexpr (HAS_VOTES) {
        const unsigned vbits = unsigned(__ldg(votes));
        const unsigned pop = __popc(vbits);
        if (pop >= 3) {
            rejected = true;
            return -1;
        }
        if (pop == 2) {
            if (!(vbits & (1u << view))) {
                rejected = true;
                return -1;
            }
            const float2 m = __ldg(reinterpret_cast<const float2*>(measured));
            const bool has_measurement = inside(m.x, m.y, width, height) && (!mask || __ldg(mask + int(m.y) * width + int(m.x)));
            if (!has_measurement) {
                rejected = true;
                return -1;
            }
        }
    }
    depth = __float_as_uint(cz);
    return pixel;
}

template <bool HAS_VOTES>
__global__ void raster_projected(const float* __restrict__ xyz, const float* __restrict__ velocity,
                                 const float* __restrict__ uv, const float* __restrict__ camera,
                                 const std::uint8_t* __restrict__ mask, const std::uint8_t* __restrict__ votes,
                                 int count, int width, int height, int view, int views,
                                 unsigned long long* __restrict__ raster, unsigned* __restrict__ rejected_count) {
    __shared__ float s_cam[camera_parameters];
    if (threadIdx.x < camera_parameters)
        s_cam[threadIdx.x] = camera[threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool rejected = false;
    if (row < count) {
        unsigned depth = 0;
        const int pixel = project_owner<HAS_VOTES>(xyz + 3 * std::size_t(row), velocity + 3 * std::size_t(row),
                                                   uv + 2 * (std::size_t(row) * views + view),
                                                   s_cam, mask, HAS_VOTES ? votes + row : nullptr,
                                                   width, height, view, depth, rejected);
        if (pixel >= 0) {
            const unsigned long long key = (static_cast<unsigned long long>(depth) << 32) | unsigned(row);
            unsigned long long* cell = raster + pixel;
            if (key < *cell)
                atomicMin(cell, key);
        }
    }
    if constexpr (HAS_VOTES) {
        const int dropped = __syncthreads_count(rejected);
        if (!threadIdx.x && dropped)
            atomicAdd(rejected_count, dropped);
    }
}

template <bool HAS_EXPOSURE, bool RESET_RASTER>
__global__ void gather_owners(unsigned long long* __restrict__ raster, const float* __restrict__ uv,
                              const std::uint8_t* __restrict__ rgb, const std::uint8_t* __restrict__ mask,
                              int width, int height, int view, int views, double phase,
                              int* __restrict__ observations, float* __restrict__ color,
                              int* __restrict__ color_count, double* __restrict__ exposure) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= width * height)
        return;
    const unsigned long long entry = raster[pixel];
    if (entry == ~0ull)
        return;
    if constexpr (RESET_RASTER)
        raster[pixel] = ~0ull;
    // Each track projects to one pixel per camera. Cameras run sequentially
    // on the same stream, so each row has a single writer in this launch.
    const unsigned row = unsigned(entry);
    ++observations[row];
    if constexpr (HAS_EXPOSURE)
        exposure[row] += phase;
    const float2 m = __ldg(reinterpret_cast<const float2*>(uv + 2 * (std::size_t(row) * views + view)));
    if (inside(m.x, m.y, width, height)) {
        const int index = int(m.y) * width + int(m.x);
        if (!mask || __ldg(mask + index)) {
            const std::size_t base = 3 * std::size_t(index);
            const std::size_t out_base = 3 * std::size_t(row);
            color[out_base + 0] += __ldg(rgb + base + 0) / 255.f;
            color[out_base + 1] += __ldg(rgb + base + 1) / 255.f;
            color[out_base + 2] += __ldg(rgb + base + 2) / 255.f;
            ++color_count[row];
        }
    }
}

}

extern "C" __declspec(dllexport) int blitz_projected_owners(
    const float* xyz, const float* velocity, const float* uv, const float* cameras, const double* phase,
    const std::uint8_t* images, const std::uint8_t* masks, const std::uint8_t* votes,
    int count, int views, int width, int height, unsigned long long* raster,
    int* observations, float* color, int* color_count, double* exposure, unsigned* rejected,
    cudaStream_t stream) {
    if (count < 0 || views < 2 || views > 8 || width < 1 || height < 1)
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    const auto pixels = std::size_t(width)*height;
    const auto status = cudaMemsetAsync(raster,255,pixels*sizeof(unsigned long long),stream);
    if (status != cudaSuccess)
        return status;
    const unsigned track_blocks = static_cast<unsigned>((count+threads-1)/threads);
    const unsigned pixel_blocks = static_cast<unsigned>((pixels+threads-1)/threads);
    for (int view = 0; view < views; ++view) {
        const auto* mask = masks ? masks+view*pixels : nullptr;
        if (votes) {
            raster_projected<true><<<track_blocks,threads,0,stream>>>(
                xyz,velocity,uv,cameras+view*camera_parameters,mask,votes,count,width,height,view,views,raster,rejected);
        } else {
            raster_projected<false><<<track_blocks,threads,0,stream>>>(
                xyz,velocity,uv,cameras+view*camera_parameters,mask,nullptr,count,width,height,view,views,raster,rejected);
        }
        const bool reset_next = (view + 1 < views);
        if (exposure) {
            if (reset_next) {
                gather_owners<true, true><<<pixel_blocks,threads,0,stream>>>(
                    raster,uv,images+3*view*pixels,mask,width,height,view,views,phase[view],
                    observations,color,color_count,exposure);
            } else {
                gather_owners<true, false><<<pixel_blocks,threads,0,stream>>>(
                    raster,uv,images+3*view*pixels,mask,width,height,view,views,phase[view],
                    observations,color,color_count,exposure);
            }
        } else {
            if (reset_next) {
                gather_owners<false, true><<<pixel_blocks,threads,0,stream>>>(
                    raster,uv,images+3*view*pixels,mask,width,height,view,views,phase[view],
                    observations,color,color_count,nullptr);
            } else {
                gather_owners<false, false><<<pixel_blocks,threads,0,stream>>>(
                    raster,uv,images+3*view*pixels,mask,width,height,view,views,phase[view],
                    observations,color,color_count,nullptr);
            }
        }
    }
    return cudaGetLastError();
}


namespace {

struct Evidence {
    Point recovered;
    float u, v;
    uchar3 color;
    bool has_depth;
};

__device__ __forceinline__ Point in_world(const float* camera, Point local) {
    local.x -= camera[3];
    local.y -= camera[7];
    local.z -= camera[11];
    return {local.x*camera[0]+local.y*camera[4]+local.z*camera[8],
            local.x*camera[1]+local.y*camera[5]+local.z*camera[9],
            local.x*camera[2]+local.y*camera[6]+local.z*camera[10]};
}

__device__ __forceinline__ bool round_trip(Point world, float vx, float vy, float vz, float source_time,
                                           const float* camera, const Evidence& reference, float scale_x, float scale_y) {
    // Transport the observed surface back to the other camera's exposure.
    const float phase = camera[16] - source_time;
    const float wx = world.x + phase * vx;
    const float wy = world.y + phase * vy;
    const float wz = world.z + phase * vz;
    const float pz = wx * camera[8] + wy * camera[9] + wz * camera[10] + camera[11];
    if (!(pz > 0.f))
        return false;
    const float px = wx * camera[0] + wy * camera[1] + wz * camera[2] + camera[3];
    const float py = wx * camera[4] + wy * camera[5] + wz * camera[6] + camera[7];
    const float dx = ((px / pz * camera[12] + camera[14]) - reference.u) * scale_x;
    const float dy = ((py / pz * camera[13] + camera[15]) - reference.v) * scale_y;
    return dx * dx + dy * dy <= 2.25f;
}

__device__ __forceinline__ Point camera_ray(const float* camera, const Evidence& observation) {
    const float u = (observation.u - camera[14]) / camera[12];
    const float v = (observation.v - camera[15]) / camera[13];
    return {u*camera[0]+v*camera[4]+camera[8],
            u*camera[1]+v*camera[5]+camera[9],
            u*camera[2]+v*camera[6]+camera[10]};
}

__device__ __forceinline__ float dot(Point a, Point b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}

__device__ __forceinline__ float luminance(uchar3 rgb) {
    return .299f*rgb.x+.587f*rgb.y+.114f*rgb.z;
}

__device__ bool patch_agreement(const Evidence& a, const Evidence& b, const uchar3* __restrict__ image_a,
                                 const uchar3* __restrict__ image_b, const std::uint8_t* __restrict__ mask_a,
                                 const std::uint8_t* __restrict__ mask_b,
                                 int width, int height, float inv_sx, float inv_sy) {
    float sum_a = 0.f, sum_b = 0.f, square_a = 0.f, square_b = 0.f, product = 0.f;
    for (int row = -2; row <= 2; ++row) {
        const float dy = row * inv_sy;
        const float ay = a.v + dy, by = b.v + dy;
        if (!(ay >= 0.f && ay < height && by >= 0.f && by < height))
            return false;
        const int row_a = int(ay) * width, row_b = int(by) * width;
        for (int col = -2; col <= 2; ++col) {
            const float dx = col * inv_sx;
            const float ax = a.u + dx, bx = b.u + dx;
            if (!(ax >= 0.f && ax < width && bx >= 0.f && bx < width))
                return false;
            const int ia = row_a + int(ax), ib = row_b + int(bx);
            if ((mask_a && !__ldg(mask_a + ia)) || (mask_b && !__ldg(mask_b + ib)))
                return false;
            const float va = luminance(image_a[ia]), vb = luminance(image_b[ib]);
            sum_a += va;
            sum_b += vb;
            square_a += va*va;
            square_b += vb*vb;
            product += va*vb;
        }
    }
    constexpr float minimum_variance = 25.f*(.015f*255.f)*(.015f*255.f);
    const float var_a = square_a-sum_a*sum_a/25.f, var_b = square_b-sum_b*sum_b/25.f;
    return var_a >= minimum_variance && var_b >= minimum_variance &&
           product-sum_a*sum_b/25.f >= .65f*sqrtf(var_a*var_b);
}

__device__ __forceinline__ bool depth_evidence(float px, float py, float pz, float vx, float vy, float vz,
                                               const float* __restrict__ measured, const float* camera,
                                               const unsigned* __restrict__ depth, const uchar3* __restrict__ rgb,
                                               const std::uint8_t* __restrict__ mask, int width, int height,
                                               int gw, int gh, float sx, float sy, float inv_sx, float inv_sy,
                                               bool recover_gaps, Evidence& result) {
    const float2 m = __ldg(reinterpret_cast<const float2*>(measured));
    const float u = m.x, v = m.y;
    if (!inside(u, v, width, height))
        return false;
    const int uv_pix = int(v) * width + int(u);
    if (mask && !__ldg(mask + uv_pix))
        return false;
    const auto point = at_exposure_reg(px, py, pz, vx, vy, vz, camera);
    if (!(point.z > 0.f))
        return false;
    const float x = (point.x / point.z * camera[12] + camera[14]) * sx;
    const float y = (point.y / point.z * camera[13] + camera[15]) * sy;
    if (!inside(x, y, gw, gh))
        return false;
    const float measured_z = __uint_as_float(__ldg(depth + int(y) * gw + int(x)));
    const bool has_depth = isfinite(measured_z);
    if (has_depth) {
        if (fabsf(measured_z - point.z) > .02f * fmaxf(measured_z, point.z))
            return false;
    } else {
        const float dx = x - u * sx, dy = y - v * sy;
        if (!recover_gaps || dx * dx + dy * dy > 2.25f)
            return false;
    }
    const float z = has_depth ? measured_z : point.z;
    const float rx = has_depth ? (int(x) + .5f) / sx : u;
    const float ry = has_depth ? (int(y) + .5f) / sy : v;
    result = {in_world(camera, {(rx - camera[14]) / camera[12] * z, (ry - camera[15]) / camera[13] * z, z}),
              u, v, rgb[uv_pix], has_depth};
    return true;
}

template <bool RECOVER_GAPS>
__global__ void __launch_bounds__(256, 4) verify_tracks(
                              const float* __restrict__ xyz, const float* __restrict__ velocity,
                              const float* __restrict__ uv, const float* __restrict__ cameras,
                              const uchar3* __restrict__ images, const std::uint8_t* __restrict__ masks,
                              const unsigned* __restrict__ depth,
                              std::int64_t count, int views, int width, int height, int gw, int gh,
                              bool compare_color,
                              std::int16_t* __restrict__ evidence, uchar3* __restrict__ verified_colors) {
    __shared__ float s_cam[8 * camera_parameters];
    const int total_cam = views * camera_parameters;
    if (threadIdx.x < total_cam)
        s_cam[threadIdx.x] = cameras[threadIdx.x];
    __syncthreads();

    const auto row = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto pixels = std::size_t(width) * height, cells = std::size_t(gw) * gh;
    const float px = __ldg(xyz + 3 * row + 0);
    const float py = __ldg(xyz + 3 * row + 1);
    const float pz = __ldg(xyz + 3 * row + 2);
    const float vx = __ldg(velocity + 3 * row + 0);
    const float vy = __ldg(velocity + 3 * row + 1);
    const float vz = __ldg(velocity + 3 * row + 2);
    const float sx = float(gw) / width, sy = float(gh) / height;
    const float inv_sx = float(width) / gw, inv_sy = float(height) / gh;
    const float* uv_row = uv + 2 * row * views;

    unsigned supported = 0, verified = 0;
    [[maybe_unused]] bool verified_depth = false;
    Evidence observations[8];
    for (int j = 0; j < views; ++j) {
        const auto* camera = s_cam + j * camera_parameters;
        Evidence b;
        if (!depth_evidence(px, py, pz, vx, vy, vz, uv_row + 2 * j, camera, depth + j * cells, images + j * pixels,
                            masks ? masks + j * pixels : nullptr, width, height, gw, gh, sx, sy, inv_sx, inv_sy,
                            RECOVER_GAPS, b))
            continue;
        observations[j] = b;
        for (int i = 0; i < j; ++i) {
            if (!(supported & (1u << i)))
                continue;
            const auto* other = s_cam + i * camera_parameters;
            const auto& a = observations[i];
            if (!round_trip(a.recovered, vx, vy, vz, other[16], camera, b, sx, sy) ||
                !round_trip(b.recovered, vx, vy, vz, camera[16], other, a, sx, sy))
                continue;
            if constexpr (RECOVER_GAPS) {
                const bool uses_gap = !a.has_depth || !b.has_depth;
                if (uses_gap) {
                    const auto ray_a = camera_ray(other, a), ray_b = camera_ray(camera, b);
                    if (fabsf(dot(ray_a, ray_b)) > .9998477f * sqrtf(dot(ray_a, ray_a) * dot(ray_b, ray_b)))
                        continue;
                }
                verified |= 256u;
                const int color_error = abs(int(a.color.x) - b.color.x) + abs(int(a.color.y) - b.color.y) + abs(int(a.color.z) - b.color.z);
                if (compare_color && color_error > 91) // Mean normalized RGB distance <= 0.12.
                    continue;
                if (uses_gap && !patch_agreement(a, b, images + i * pixels, images + j * pixels,
                                                masks ? masks + i * pixels : nullptr, masks ? masks + j * pixels : nullptr,
                                                width, height, inv_sx, inv_sy))
                    continue;
                verified_depth |= !uses_gap;
            } else {
                verified |= 256u;
                const int color_error = abs(int(a.color.x) - b.color.x) + abs(int(a.color.y) - b.color.y) + abs(int(a.color.z) - b.color.z);
                if (compare_color && color_error > 91) // Mean normalized RGB distance <= 0.12.
                    continue;
                verified_depth = true;
            }
            verified |= (1u << i) | (1u << j);
        }
        supported |= 1u << j;
    }
    if constexpr (RECOVER_GAPS) {
        if ((verified & 255u) && !verified_depth)
            verified |= 512u;
    }
    evidence[row] = static_cast<std::int16_t>(verified);
    if (const int n = __popc(verified & 255u)) {
        unsigned r = 0, g = 0, b = 0;
        for (int j = 0; j < views; ++j)
            if (verified & (1u << j)) {
                r += observations[j].color.x;
                g += observations[j].color.y;
                b += observations[j].color.z;
            }
        verified_colors[row] = make_uchar3((r + n / 2) / n, (g + n / 2) / n, (b + n / 2) / n);
    }
}

}

extern "C" __declspec(dllexport) int blitz_verify_track_views(
    const float* xyz, const float* velocity, const float* uv, const float* cameras,
    const std::uint8_t* images, const std::uint8_t* masks, std::int64_t count,
    int views, int width, int height, int gw, int gh, int recover_gaps, int compare_color, unsigned* depth, std::int16_t* evidence,
    std::uint8_t* verified_colors, cudaStream_t stream) {
    if (count < 0 || views < 2 || views > 8 || gw < 1 || gh < 1 || gw > width || gh > height)
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    const auto status = cudaMemsetAsync(depth,255,std::size_t(views)*gw*gh*sizeof(unsigned),stream);
    if (status != cudaSuccess)
        return status;
    const unsigned blocks = static_cast<unsigned>((count+threads-1)/threads);
    raster_measured<<<blocks,threads,0,stream>>>(
        xyz,velocity,uv,cameras,masks,views,count,width,height,gw,gh,depth);
    if (recover_gaps != 0) {
        verify_tracks<true><<<blocks,threads,0,stream>>>(xyz,velocity,uv,cameras,reinterpret_cast<const uchar3*>(images),
            masks,depth,count,views,width,height,gw,gh,compare_color != 0,
            evidence,reinterpret_cast<uchar3*>(verified_colors));
    } else {
        verify_tracks<false><<<blocks,threads,0,stream>>>(xyz,velocity,uv,cameras,reinterpret_cast<const uchar3*>(images),
            masks,depth,count,views,width,height,gw,gh,compare_color != 0,
            evidence,reinterpret_cast<uchar3*>(verified_colors));
    }
    return cudaGetLastError();
}
