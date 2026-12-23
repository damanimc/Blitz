#include "cuda/raster.hpp"
#include "core/spherical_harmonics.hpp"
#include "cuda/tile_culling.cuh"
#include "cuda/wide_tiles.cuh"
#include "cuda/adam_update.cuh"
#include "cuda/shape_regularization.cuh"
#include "core/gaussians.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

namespace blitz {
namespace {
using namespace raster_detail;

constexpr int paired_warps_per_block = 4;
static_assert(bin_tile == 2*tile && paired_warps_per_block == 4, "Each bin is four warp tiles");
static_assert(tile*tile == 2*32, "Each paired tile must be two pixels per warp lane");
constexpr float low_alpha = 1.f / 255;
constexpr float high_alpha = .99f;
constexpr float pixel_filter_variance = .3f;
constexpr float ln_2 = .69314718056f;
constexpr float basis_dc = .2820947918f;
constexpr float basis_linear = .4886025119f;

struct Vec {
    float x, y, z;
    __device__ Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    __device__ Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    __device__ Vec operator*(float k) const { return {x*k, y*k, z*k}; }
    __device__ float dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    __device__ Vec cross(Vec b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
};

struct RasterSplat {
    float4 center_and_conic;
    float4 color_and_opacity;
    float inverse_yy;
};

__device__ RasterSplat read_raster_splat(const Projection* projected) {
    return {__ldg(&projected->center_and_conic),__ldg(&projected->color_and_opacity),__ldg(&projected->inverse_yy)};
}

enum GradientField { red, green, blue, moment_x, moment_y, moment_xx, moment_xy,
                     moment_yy, log_alpha, gradient_fields };
struct ProjectionGradient { float field[gradient_fields]; };

struct PixelMoments {
    float depth_sum = 0.f, weighted_square = 0.f, metric_depth = 0.f;
};

struct NormalMoments {
    Vec sum{};
    float vote = 0.f;
};

#include "cuda/depth_loss.cuh"

struct Shape {
    Vec camera_position, camera_rows[3], axes[3], jacobian_x, jacobian_y, ray;
    float q0, inverse_quaternion_norm, inverse_distance, dt, alpha, window;
    Vec quaternion;
    bool clamp_x, clamp_y;
};

constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t default_cache_bytes = 256 * mib;
constexpr std::size_t minimum_vram_headroom = 512 * mib;

template<class T>
class DeviceBuffer {
public:
    T* ptr = nullptr;
    std::size_t capacity = 0;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    cudaError_t reserve(std::size_t n) {
        if (n <= capacity)
            return cudaSuccess;
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            return cudaErrorInvalidValue;

        if (ptr) {
            auto status = cudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
            if (status != cudaSuccess)
                return status;
        }
        const auto status = cudaMalloc(reinterpret_cast<void**>(&ptr), n*sizeof(T));
        if (status == cudaSuccess)
            capacity = n;
        return status;
    }
};

struct RasterTiming {
    enum Stage { begin, projection, ordering, forward, image_loss, backward, pullback, size };
    cudaEvent_t events[size]{};
    bool active = false;

    RasterTiming(bool enabled) {
        if (!enabled)
            return;
        for (auto& event : events)
            if (cudaEventCreate(&event) != cudaSuccess)
                return;
        active = true;
    }
    ~RasterTiming() {
        for (auto& event : events)
            if (event) cudaEventDestroy(event);
    }
    void record(Stage stage, cudaStream_t stream) const {
        if (active)
            cudaEventRecord(events[stage], stream);
    }
    void report(std::size_t rows, int width, int height, std::size_t intersections,
                std::size_t cached, std::size_t spill, std::size_t wide_slots) const {
        if (!active)
            return;
        float timing[size-1]{};
        for (int i = 0; i < size-1; ++i)
            if (cudaEventElapsedTime(timing+i, events[i], events[i+1]) != cudaSuccess)
                return;
        std::fprintf(stderr,
            "Raster %dx%d rows=%zu intersections=%zu cached=%zu spill=%zu "
            "projection=%.3f order=%.3f forward=%.3f loss=%.3f backward=%.3f pullback=%.3f ms wide_slots=%zu\n",
            width,height,rows,intersections,cached,spill,timing[0],timing[1],timing[2],
            timing[3],timing[4],timing[5],wide_slots);
    }
};

struct OrderingInfo {
    unsigned minimum, maximum;
    unsigned long long intersections, wide_intersections;
    unsigned visible, visible_cursor;
};
constexpr unsigned maximum_bounded_intersections = 8'000'000;

__device__ int depth_shift_for(const OrderingInfo& ordering, int depth_bits) {
    return max(0,32-__clz(ordering.maximum-ordering.minimum)-depth_bits);
}

__device__ bool invalid_bounded_order(const OrderingInfo& ordering, int capacity, int depth_bits) {
    return ordering.intersections > unsigned(capacity) ||
           (depth_bits && ordering.intersections && depth_shift_for(ordering,depth_bits) > 8);
}

__global__ void pad_order(const OrderingInfo* ordering, int capacity, int depth_bits,
                          unsigned* keys, unsigned* ids) {
    const auto i = unsigned(blockIdx.x*blockDim.x+threadIdx.x);
    const bool invalid = invalid_bounded_order(*ordering,capacity,depth_bits);
    if (i < unsigned(capacity) && (invalid || i >= ordering->intersections)) {
        keys[i] = ~0u;
        ids[i] = 0;
    }
}

// In the depth-first path the tile sentinel reserves one extra bin. The
// stable bin sort preserves the exact depth and row order of valid entries.
template<class Key>
__global__ void pad_tile_order(const OrderingInfo* ordering, unsigned capacity, unsigned sentinel,
                               Key* keys, unsigned* ids) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < capacity && (ordering->intersections > capacity || i >= ordering->intersections)) {
        keys[i] = Key(sentinel);
        ids[i] = 0;
    }
}

__global__ void count_intersections(const unsigned long long* offsets, int rows, OrderingInfo* ordering) {
    ordering->intersections = offsets[rows];
}

struct RasterScratch {
    DeviceBuffer<Projection> projected;
    DeviceBuffer<ProjectionGradient> projected_grad;
    DeviceBuffer<AdamCorrection> adam_biases;
    bool adam_bias_ready = false;
    DeviceBuffer<unsigned long long> sizes, offsets;
    DeviceBuffer<std::uint64_t> keys[2];
    DeviceBuffer<std::uint32_t> short_keys[2];
    DeviceBuffer<OrderingInfo> depth_bounds;
    OrderingInfo* host_ordering = nullptr;
    unsigned ordering_capacity = 0;
    int ordering_width = 0, ordering_height = 0;
    DeviceBuffer<unsigned> ids[2];
    DeviceBuffer<uint2> ranges, wide_ranges;
    DeviceBuffer<unsigned> fine_counts, quadrant_masks;
    DeviceBuffer<std::byte> temp, coefficients;
    DeviceBuffer<float> image_gradient, transmission, photo_rgb, depth_gradient;
    DeviceBuffer<float4> geometry_adjoints;
    DeviceBuffer<GeometryTotals> geometry_totals;
    DeviceBuffer<PixelMoments> image_moments;
    DeviceBuffer<NormalMoments> normal_moments;
    DeviceBuffer<float4> normals;
    DeviceBuffer<Vec> normal_gradient, normal_adjoints;
    DeviceBuffer<unsigned> pixel_stops, contribution_masks;
    int device = -1;
    std::size_t budget = default_cache_bytes;
    std::size_t retained = 0;
    std::size_t spilled = 0;

    // Cache up to a fixed total per worker. Oversize jobs use call-owned scratch.
    template<class T>
    cudaError_t acquire(DeviceBuffer<T>& buffer, DeviceBuffer<T>& temporary,
                        std::size_t count, T*& output) {
        if (buffer.capacity >= count) {
            output = buffer.ptr;
            return cudaSuccess;
        }
        const auto capacity = count + count/8;
        const auto previous = buffer.capacity*sizeof(T);
        const auto capacity_bytes = capacity*sizeof(T);
        if (&buffer != &temporary && capacity_bytes > budget - retained + previous) {
            // Re-query free VRAM dynamically so the cache adapts across 8 GB to 80 GB GPUs.
            std::size_t free_bytes{}, total_bytes{};
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                const std::size_t usable = free_bytes > minimum_vram_headroom
                    ? std::min(free_bytes - minimum_vram_headroom, (free_bytes * 2) / 3) : 0;
                budget = std::max(budget, retained + usable);
            }
        }
        if (&buffer == &temporary || capacity_bytes > budget - retained + previous) {
            spilled += count*sizeof(T);
            const auto status = temporary.reserve(count);
            output = temporary.ptr;
            return status;
        }
        const auto status = buffer.reserve(capacity);
        retained = retained - previous + buffer.capacity*sizeof(T);
        output = buffer.ptr;
        return status;
    }

    void release_all() {
        auto release = [](auto& buffer) {
            if (buffer.ptr)
                cudaFree(buffer.ptr);
            buffer.ptr = nullptr;
            buffer.capacity = 0;
        };
        release(projected);
        release(projected_grad);
        release(adam_biases);
        adam_bias_ready = false;
        release(sizes);
        release(offsets);
        release(keys[0]);
        release(keys[1]);
        release(short_keys[0]);
        release(short_keys[1]);
        release(depth_bounds);
        release(ids[0]);
        release(ids[1]);
        release(ranges);
        release(wide_ranges);
        release(fine_counts);
        release(quadrant_masks);
        release(temp);
        release(image_gradient);
        release(coefficients);
        release(pixel_stops);
        release(contribution_masks);
        release(transmission);
        release(photo_rgb);
        release(depth_gradient);
        release(geometry_adjoints);
        release(geometry_totals);
        release(image_moments);
        release(normal_moments);
        release(normals);
        release(normal_gradient);
        release(normal_adjoints);
        retained = 0;
    }

    ~RasterScratch() {
        if (host_ordering)
            cudaFreeHost(host_ordering);
        // All cached allocations belong to the thread's first CUDA device.
        // Skip switching devices when no cached memory was allocated.
        if (retained == 0)
            return;
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current == device)
            return;
        if (cudaSetDevice(device) != cudaSuccess)
            return;
        release_all();
        cudaSetDevice(current);
    }
};

RasterScratch& training_raster_scratch() {
    thread_local RasterScratch cached;
    return cached;
}

struct GaussianPageAccess {
    const float* values = nullptr;
    const unsigned short* appearance = nullptr;
    const int* mapping = nullptr;
    int stride = 0;
    const float* temporal_metadata = nullptr;
    const int* row_order = nullptr;
};

__device__ int cached_row(GaussianPageAccess access, int row) {
    return access.mapping ? access.mapping[row] : -1;
}

__device__ float value(const float* p, int count, int i, int property, GaussianPageAccess access = {}) {
    const int cached = cached_row(access,i);
    if (cached < 0 && access.temporal_metadata) {
        if (property == time)
            return access.temporal_metadata[i];
        if (property == log_width)
            return access.temporal_metadata[count+i];
        if (property == opacity_logit)
            return access.temporal_metadata[2*count+i];
    }
    return cached < 0 ? p[std::size_t(property)*count+i]
                      : access.values[std::size_t(property)*access.stride+cached];
}

__device__ Vec read_vec(const float* p, int count, int i, int property, GaussianPageAccess access = {}) {
    return {value(p, count, i, property,access), value(p, count, i, property+1,access),
            value(p, count, i, property+2,access)};
}

__device__ void store(float* p, int count, int i, int property, float v) {
    p[std::size_t(property)*count+i] = v;
}


__device__ Vec unit_axis(int axis) {
    return {float(axis==0), float(axis==1), float(axis==2)};
}

__device__ float scale_for(float x) { return expf(fminf(8.f, fmaxf(-16.f, x))); }

template<bool check_visibility = true>
__device__ bool shape_at(const float* p, int count, int id, const Camera& camera,
                        float at, Shape& s, float opacity_scale = 1.f, GaussianPageAccess access = {}) {
    s.dt = at - value(p,count,id,time,access);
    if constexpr (check_visibility) {
        if (access.temporal_metadata) {
            const float sigma = scale_for(value(p,count,id,log_width,access));
            const float dt_sigma = s.dt / sigma;
            s.window = expf(-.5f*dt_sigma*dt_sigma);
            s.alpha = 1.f/(1.f+expf(-value(p,count,id,opacity_logit,access)));
            if (!(s.alpha*s.window*opacity_scale > low_alpha))
                return false;
        }
    }
    const Vec center = read_vec(p,count,id,x,access) + read_vec(p,count,id,vx,access)*s.dt;
    const float* m = camera.world_to_camera;
    for (int k = 0; k < 3; ++k)
        s.camera_rows[k] = {m[4*k],m[4*k+1],m[4*k+2]};
    s.camera_position = {s.camera_rows[0].dot(center)+m[3],
                         s.camera_rows[1].dot(center)+m[7],
                         s.camera_rows[2].dot(center)+m[11]};
    const auto c = s.camera_position;
    if constexpr (check_visibility) {
        const float near = camera.clamped_projection ? clamped_near_depth : gaussian_near_depth;
        if (!isfinite(c.x) || !isfinite(c.y) || !(c.z > near) || !isfinite(c.z))
            return false;
        if (!access.temporal_metadata) {
            const float sigma = scale_for(value(p,count,id,log_width,access));
            const float dt_sigma = s.dt / sigma;
            s.window = expf(-.5f * dt_sigma * dt_sigma);
            s.alpha = 1.f / (1.f+expf(-value(p,count,id,opacity_logit,access)));
            if (!(s.alpha*s.window*opacity_scale > low_alpha))
                return false;
        }
    }

    s.q0 = value(p,count,id,qw,access);
    s.quaternion = read_vec(p,count,id,qx,access);
    const float norm = s.q0*s.q0 + s.quaternion.dot(s.quaternion);
    s.inverse_quaternion_norm = norm > 1e-12f ? rsqrtf(norm) : 0;
    s.q0 = norm > 1e-12f ? s.q0*s.inverse_quaternion_norm : 1.f;
    s.quaternion = s.quaternion*s.inverse_quaternion_norm;

    for (int k = 0; k < 3; ++k) {
        const auto axis = unit_axis(k);
        s.axes[k] = axis + s.quaternion.cross(s.quaternion.cross(axis)+axis*s.q0)*2.f;
    }
    const float inverse_z = 1.f/c.z;
    float x_over_z = c.x*inverse_z, y_over_z = c.y*inverse_z;
    s.clamp_x = s.clamp_y = false;
    if (camera.clamped_projection) {
        // Match the Studio covariance projection. The center keeps its original ray.
        const float limit_x = .65f*camera.width/camera.fx;
        const float limit_y = .65f*camera.height/camera.fy;
        const float qx = fminf(limit_x,fmaxf(-limit_x,x_over_z));
        const float qy = fminf(limit_y,fmaxf(-limit_y,y_over_z));
        s.clamp_x = qx != x_over_z;
        s.clamp_y = qy != y_over_z;
        x_over_z = qx;
        y_over_z = qy;
    }
    s.jacobian_x = (s.camera_rows[0] - s.camera_rows[2]*x_over_z)*(camera.fx*inverse_z);
    s.jacobian_y = (s.camera_rows[1] - s.camera_rows[2]*y_over_z)*(camera.fy*inverse_z);
    const Vec ray = s.camera_rows[0]*c.x + s.camera_rows[1]*c.y + s.camera_rows[2]*c.z;
    s.inverse_distance = rsqrtf(fmaxf(1e-16f, ray.dot(ray)));
    s.ray = ray*s.inverse_distance;
    return true;
}

// Use an independent counter for each row, training step, and dropout type.
__device__ bool drop_row(unsigned id, unsigned step, unsigned salt, unsigned threshold) {
    if (!threshold)
        return false;
    unsigned bits = id ^ (step*0x9e3779b9u) ^ salt;
    bits ^= bits >> 16;
    bits *= 0x7feb352du;
    bits ^= bits >> 15;
    bits *= 0x846ca68bu;
    return (bits ^ (bits >> 16)) < threshold;
}

constexpr unsigned gaussian_dropout_salt = 0x3b43ef41u, sh_dropout_salt = 0xafd3c621u;

__device__ Vec color_basis(Vec ray) {
    return {-basis_linear*ray.y,basis_linear*ray.z,-basis_linear*ray.x};
}

__device__ float appearance(const float* p, const unsigned short* bf16, int count, int id, int parameter,
                            GaussianPageAccess access = {}) {
    const int cached = cached_row(access,id);
    if (bf16) {
        const auto bits = cached < 0 ? bf16[std::size_t(parameter-sh_dc)*count+id]
                                     : access.appearance[std::size_t(parameter-sh_dc)*access.stride+cached];
        return __uint_as_float(unsigned(bits)<<16);
    }
    return value(p,count,id,parameter,access);
}

__device__ float radiance(const float* p, const unsigned short* bf16, int count, int id, int channel,
                            Vec basis, bool directional, GaussianPageAccess access = {}) {
    const float dc = .5f+basis_dc*appearance(p,bf16,count,id,sh_dc+channel,access);
    if (!directional)
        return dc;
    return dc + basis.x*appearance(p,bf16,count,id,sh_dc+3+channel,access)
               + basis.y*appearance(p,bf16,count,id,sh_dc+6+channel,access)
               + basis.z*appearance(p,bf16,count,id,sh_dc+9+channel,access);
}

__global__ void build_cluster_bounds_kernel(const float* p, int count, ClusterBounds* bounds,
                                            float spatial_margin, float temporal_margin,
                                            const int* row_order = nullptr) {
    const int cluster = blockIdx.x;
    const int ordinal = cluster * cluster_size + threadIdx.x;
    const int id = (ordinal < count && row_order) ? row_order[ordinal] : ordinal;
    float min_x = CUDART_INF_F, min_y = CUDART_INF_F, min_z = CUDART_INF_F, t_min = CUDART_INF_F;
    float max_x = -CUDART_INF_F, max_y = -CUDART_INF_F, max_z = -CUDART_INF_F, t_max = -CUDART_INF_F;
    if (ordinal < count && id >= 0 && id < count) {
        const float px = p[std::size_t(x)*count + id];
        const float py = p[std::size_t(y)*count + id];
        const float pz = p[std::size_t(z)*count + id];
        const float v_x = p[std::size_t(vx)*count + id];
        const float v_y = p[std::size_t(vy)*count + id];
        const float v_z = p[std::size_t(vz)*count + id];
        const float pt = p[std::size_t(time)*count + id];
        const float sigma_t = expf(fminf(fmaxf(p[std::size_t(log_width)*count + id], -16.f), 8.f));
        const float dt = 3.5f * sigma_t + temporal_margin;
        const float s0 = scale_for(p[std::size_t(log_scale_x)*count + id]);
        const float s1 = scale_for(p[std::size_t(log_scale_y)*count + id]);
        const float s2 = scale_for(p[std::size_t(log_scale_z)*count + id]);
        const float dr = 3.5f * fmaxf(s0, fmaxf(s1, s2)) + spatial_margin;
        const float dx = fabsf(v_x) * dt + dr;
        const float dy = fabsf(v_y) * dt + dr;
        const float dz = fabsf(v_z) * dt + dr;
        min_x = px - dx; max_x = px + dx;
        min_y = py - dy; max_y = py + dy;
        min_z = pz - dz; max_z = pz + dz;
        t_min = pt - dt; t_max = pt + dt;
    }
    constexpr unsigned full = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        min_x = fminf(min_x, __shfl_down_sync(full, min_x, offset));
        min_y = fminf(min_y, __shfl_down_sync(full, min_y, offset));
        min_z = fminf(min_z, __shfl_down_sync(full, min_z, offset));
        t_min = fminf(t_min, __shfl_down_sync(full, t_min, offset));
        max_x = fmaxf(max_x, __shfl_down_sync(full, max_x, offset));
        max_y = fmaxf(max_y, __shfl_down_sync(full, max_y, offset));
        max_z = fmaxf(max_z, __shfl_down_sync(full, max_z, offset));
        t_max = fmaxf(t_max, __shfl_down_sync(full, t_max, offset));
    }
    __shared__ ClusterBounds warp_bounds[4];
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0)
        warp_bounds[warp] = {min_x, min_y, min_z, t_min, max_x, max_y, max_z, t_max};
    __syncthreads();
    if (threadIdx.x == 0) {
        ClusterBounds b = warp_bounds[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            b.min_x = fminf(b.min_x, warp_bounds[w].min_x);
            b.min_y = fminf(b.min_y, warp_bounds[w].min_y);
            b.min_z = fminf(b.min_z, warp_bounds[w].min_z);
            b.t_min = fminf(b.t_min, warp_bounds[w].t_min);
            b.max_x = fmaxf(b.max_x, warp_bounds[w].max_x);
            b.max_y = fmaxf(b.max_y, warp_bounds[w].max_y);
            b.max_z = fmaxf(b.max_z, warp_bounds[w].max_z);
            b.t_max = fmaxf(b.t_max, warp_bounds[w].t_max);
        }
        bounds[cluster] = b;
    }
}

__device__ __forceinline__ bool cluster_is_culled(const ClusterBounds& b, const Camera& camera, float timestamp,
                                                  float inv_focus = 0.f, float aperture_radius = 0.f) {
    if (timestamp < b.t_min || timestamp > b.t_max)
        return true;
    const float* m = camera.world_to_camera;
    const float near_z = camera.clamped_projection ? clamped_near_depth : gaussian_near_depth;
    const float left_k = -camera.cx / camera.fx;
    const float right_k = (float(camera.width) - camera.cx) / camera.fx;
    const float top_k = -camera.cy / camera.fy;
    const float bot_k = (float(camera.height) - camera.cy) / camera.fy;
    int all_near = 1, all_pos = 1, all_left = 1, all_right = 1, all_top = 1, all_bot = 1;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float wx = (c & 1) ? b.max_x : b.min_x;
        const float wy = (c & 2) ? b.max_y : b.min_y;
        const float wz = (c & 4) ? b.max_z : b.min_z;
        const float cx = m[0]*wx + m[1]*wy + m[2]*wz + m[3];
        const float cy = m[4]*wx + m[5]*wy + m[6]*wz + m[7];
        const float cz = m[8]*wx + m[9]*wy + m[10]*wz + m[11];
        if (cz > near_z) all_near = 0;
        if (cz <= 0.f) {
            all_pos = 0;
        } else {
            const float pad = aperture_radius > 0.f ? aperture_radius * (1.f + cz * inv_focus) : 0.f;
            if (cx + pad >= left_k * cz) all_left = 0;
            if (cx - pad <= right_k * cz) all_right = 0;
            if (cy + pad >= top_k * cz) all_top = 0;
            if (cy - pad <= bot_k * cz) all_bot = 0;
        }
    }
    return all_near || (all_pos && (all_left || all_right || all_top || all_bot));
}

template<bool compact_sh, bool normal, bool regularized>
__global__ void project(const float* p, const unsigned short* bf16, int count, Camera camera, float timestamp, int tiles_x,
                        Projection* output, unsigned long long* sizes, bool spatial_antialiasing,
                        float4* normals, SparseDropout dropout, bool directional_sh, int sh_degree,
                        GaussianPageAccess access, ProjectionGradient* projected_grad = nullptr,
                        float* depth_gradient = nullptr, const ClusterBounds* clusters = nullptr,
                        float inv_focus = 0.f, float aperture_radius = 0.f) {
    __shared__ bool cluster_culled;
    if (threadIdx.x == 0)
        cluster_culled = clusters && cluster_is_culled(clusters[blockIdx.x], camera, timestamp, inv_focus, aperture_radius);
    __syncthreads();
    const int ordinal = blockIdx.x*blockDim.x+threadIdx.x;
    if (ordinal >= count)
        return;
    const int id = access.row_order ? access.row_order[ordinal] : ordinal;
    sizes[id] = 0;
    if (cluster_culled)
        return;
    if constexpr (regularized)
        if (drop_row(id,dropout.step,gaussian_dropout_salt,dropout.gaussian_threshold))
            return;
    const float opacity_scale = regularized ? dropout.opacity_scale : 1.f;
    Shape shape;
    if (!shape_at(p,count,id,camera,timestamp,shape,opacity_scale,access))
        return;
    const auto c = shape.camera_position;
    const float center_x = camera.fx*c.x/c.z + camera.cx;
    const float center_y = camera.fy*c.y/c.z + camera.cy;
    float xx = pixel_filter_variance, xy = 0.f, yy = pixel_filter_variance;
    for (int axis = 0; axis < 3; ++axis) {
        const Vec basis = shape.axes[axis]*scale_for(value(p,count,id,log_scale_x+axis,access));
        const float a = shape.jacobian_x.dot(basis), b = shape.jacobian_y.dot(basis);
        xx = fmaf(a,a,xx);
        xy = fmaf(a,b,xy);
        yy = fmaf(b,b,yy);
    }
    const float determinant = xx*yy-xy*xy;
    if (!(determinant > 0.f) || !isfinite(determinant) ||
        !isfinite(center_x) || !isfinite(center_y))
        return;
    float opacity = shape.alpha*shape.window*opacity_scale;
    float determinant_ratio = 1.f;
    if (spatial_antialiasing) {
        const float unfiltered = fmaf(xx-pixel_filter_variance,yy-pixel_filter_variance,-xy*xy);
        determinant_ratio = fminf(1.f, fmaxf(0.f,unfiltered/determinant));
        // Unit-integral screen-space filtering preserves the Gaussian's area integral.
        opacity *= sqrtf(determinant_ratio);
        if (!(opacity > low_alpha))
            return;
    }
    if (aperture_radius > 0.f) {
        // Exact single-pass analytic thin-lens Circle of Confusion convolution:
        // uniform circular aperture disk of radius R has variance R^2/4 -> Gaussian sigma = R/2.
        const float coc_r = fabsf(inv_focus - 1.f / c.z) * aperture_radius;
        const float sx = camera.fx * coc_r * 0.5f;
        const float sy = camera.fy * coc_r * 0.5f;
        const float det_before = xx*yy - xy*xy;
        xx += sx*sx;
        yy += sy*sy;
        const float det_after = xx*yy - xy*xy;
        if (!(det_after > 0.f) || !isfinite(det_after))
            return;
        opacity *= sqrtf(fminf(1.f, fmaxf(0.f, det_before / det_after)));
        if (!(opacity > low_alpha))
            return;
    }
    const float final_det = xx*yy - xy*xy;
    const float extent = sqrtf(2.f*logf(opacity/low_alpha));
    const float rx = extent*sqrtf(xx), ry = extent*sqrtf(yy);
    const int tiles_y = (camera.height+bin_tile-1)/bin_tile;
    const int xmin = int(fminf(float(tiles_x), fmaxf(0.f, floorf((center_x-rx)/bin_tile))));
    const int xmax = int(fminf(float(tiles_x), fmaxf(0.f, floorf((center_x+rx)/bin_tile)+1)));
    const int ymin = int(fminf(float(tiles_y), fmaxf(0.f, floorf((center_y-ry)/bin_tile))));
    const int ymax = int(fminf(float(tiles_y), fmaxf(0.f, floorf((center_y+ry)/bin_tile)+1)));
    if (xmin >= xmax || ymin >= ymax)
        return;
    Projection result{{center_x,center_y,log2_e*yy/final_det,-log2_e*xy/final_det},
                      {0,0,0,log2f(opacity)},log2_e*xx/final_det,c.z,xmin,xmax,ymin,ymax,determinant_ratio};
    unsigned long long intersections = 0;
    visit_macro_spans(result,false,[&](int, int first, int last) { intersections += last-first; });
    if (!intersections)
        return;
    const bool directional = directional_sh && (!regularized ||
        !drop_row(id,dropout.step,sh_dropout_salt,dropout.sh_threshold));
    const auto basis = directional ? color_basis(shape.ray) : Vec{};
    const auto* compact = compact_sh ? bf16 : nullptr;
    Vec color{radiance(p,compact,count,id,0,basis,directional,access),
              radiance(p,compact,count,id,1,basis,directional,access),
              radiance(p,compact,count,id,2,basis,directional,access)};
    if (directional && sh_degree > 1)
        higher_sh(sh_degree,shape.ray.x,shape.ray.y,shape.ray.z,
            [&](int i, float value, float, float, float) {
                const int parameter = sh_dc+3*i;
                color.x += value*appearance(p,compact,count,id,parameter,access);
                color.y += value*appearance(p,compact,count,id,parameter+1,access);
                color.z += value*appearance(p,compact,count,id,parameter+2,access);
            });
    result.color_and_opacity.x = fmaxf(0.f,color.x);
    result.color_and_opacity.y = fmaxf(0.f,color.y);
    result.color_and_opacity.z = fmaxf(0.f,color.z);
    if constexpr (normal) {
        const float sizes[3] = {scale_for(value(p,count,id,log_scale_x,access)),scale_for(value(p,count,id,log_scale_y,access)),
                                scale_for(value(p,count,id,log_scale_z,access))};
        const int axis = sizes[0] <= sizes[1] && sizes[0] <= sizes[2] ? 0 : sizes[1] <= sizes[2] ? 1 : 2;
        const float smallest = sizes[axis];
        const float a = sizes[(axis+1)%3], b = sizes[(axis+2)%3];
        const float middle = fminf(a,b), largest = fmaxf(a,b);
        if (middle*middle-smallest*smallest > .001f*fmaxf(largest*largest,1.e-12f)) {
            const float sign = shape.ray.dot(shape.axes[axis]) > 0.f ? -1.f : 1.f;
            const auto normal = shape.axes[axis]*sign;
            normals[id] = make_float4(normal.x,normal.y,normal.z,sign*(axis+1));
        } else {
            normals[id] = make_float4(0,0,0,0);
        }
    }
    if (projected_grad)
        projected_grad[id] = {};
    if (depth_gradient)
        depth_gradient[id] = 0.f;
    output[id] = result;
    sizes[id] = intersections;
}

struct DepthExtrema {
    unsigned low, high, visible;
};

struct TileExtrema {
    unsigned low, high, visible;
    unsigned long long wide;
};

struct MergeDepth {
    __device__ DepthExtrema operator()(DepthExtrema a, DepthExtrema b) const {
        return {min(a.low,b.low),max(a.high,b.high),a.visible+b.visible};
    }
    __device__ TileExtrema operator()(TileExtrema a, TileExtrema b) const {
        return {min(a.low,b.low),max(a.high,b.high),a.visible+b.visible,a.wide+b.wide};
    }
};

template<bool wide>
__global__ void depth_range(int count, const Projection* projected,
                            unsigned long long* sizes, const unsigned long long* offsets,
                            OrderingInfo* bounds) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    const bool visible = row < count && sizes[row];
    const unsigned depth = visible ? __float_as_uint(projected[row].depth) : 0;
    using Extrema = std::conditional_t<wide,TileExtrema,DepthExtrema>;
    using Reduce = cub::BlockReduce<Extrema,256>;
    __shared__ typename Reduce::TempStorage scratch;
    Extrema item{visible ? depth : ~0u,depth,visible ? 1u : 0u};
    if constexpr (wide) {
        item.wide = visible ? wide_bin_count(projected[row]) : 0;
        // The original 16-pixel counts have already been scanned into offsets.
        if (row < count)
            sizes[row] = item.wide;
    }
    const auto extrema = Reduce(scratch).Reduce(item,MergeDepth{});
    if (!threadIdx.x && extrema.high) {
        atomicMin(&bounds->minimum,extrema.low);
        atomicMax(&bounds->maximum,extrema.high);
        atomicAdd(&bounds->visible,extrema.visible);
        if constexpr (wide)
            atomicAdd(&bounds->wide_intersections,extrema.wide);
    }
    if (!blockIdx.x && !threadIdx.x)
        bounds->intersections = offsets[count];
}

__global__ void compact_visible_depth_keys(int count, const Projection* projected, const unsigned long long* offsets,
                                           unsigned base, unsigned* keys, unsigned* rows, OrderingInfo* bounds) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    const bool vis = row < count && offsets[row] < offsets[row+1];
    const unsigned mask = __ballot_sync(0xffffffffu, vis);
    if (!mask)
        return;
    const int lane = threadIdx.x & 31;
    unsigned warp_offset = 0;
    if (lane == __ffs(mask) - 1)
        warp_offset = atomicAdd(&bounds->visible_cursor, __popc(mask));
    warp_offset = __shfl_sync(mask, warp_offset, __ffs(mask) - 1);
    if (vis) {
        const unsigned dst = warp_offset + __popc(mask & ((1u << lane) - 1u));
        keys[dst] = __float_as_uint(projected[row].depth) - base;
        rows[dst] = unsigned(row);
    }
}

__global__ void depth_order_keys(int count, const Projection* projected, const unsigned long long* offsets,
                                 unsigned base, unsigned* keys, unsigned* rows) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row < count) {
        keys[row] = offsets[row] == offsets[row+1] ? ~0u : __float_as_uint(projected[row].depth)-base;
        rows[row] = row;
    }
}

__global__ void depth_order_sizes(int count, const unsigned* rows, const unsigned long long* offsets,
                                  unsigned long long* sizes) {
    const int rank = blockIdx.x*blockDim.x+threadIdx.x;
    if (rank < count) {
        const unsigned row = rows[rank];
        sizes[rank] = offsets[row+1]-offsets[row];
    } else if (rank == count) {
        sizes[rank] = 0;
    }
}

template<class Key, bool depth_first = false>
__global__ void intersections(int count, int tiles_x, const Projection* p,
                              const unsigned long long* offsets, Key* keys,
                              unsigned* primitives, unsigned base, int depth_bits, int depth_shift,
                              const OrderingInfo* bounded, int capacity, const unsigned* row_order = nullptr) {
    if (bounded) {
        if (invalid_bounded_order(*bounded,capacity,depth_bits))
            return;
        if constexpr (!depth_first) {
            base = bounded->minimum;
            depth_shift = depth_shift_for(*bounded,depth_bits);
        }
    }
    const int rank = blockIdx.x*blockDim.x+threadIdx.x;
    if (rank >= count || offsets[rank] == offsets[rank+1])
        return;
    const auto i = depth_first ? row_order[rank] : unsigned(rank);
    const auto s = p[i];
    auto index = offsets[rank];
    const auto rectangle_tiles = static_cast<unsigned long long>(s.xmax-s.xmin)*(s.ymax-s.ymin);
    const bool all_overlap = offsets[rank+1]-index == rectangle_tiles;
    const TileSlopes slopes(s);
    visit_macro_spans(s,all_overlap,[&](int ty, int first, int last) {
        for (int tx = first; tx < last; ++tx) {
            const auto bin = Key(ty)*tiles_x+tx;
            if constexpr (depth_first)
                keys[index] = bin;
            else
                keys[index] = (bin << depth_bits) | Key((__float_as_uint(s.depth)-base) >> depth_shift);
            unsigned mask = 0;
            if constexpr (!depth_first) {
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    mask |= unsigned(tile_overlaps<tile>(s,slopes,2*tx+(q&1),2*ty+(q>>1))) << q;
            }
            primitives[index++] = (mask << mask_shift) | i;
        }
    });
}

template<class Key>
__global__ void find_ranges(unsigned count, const Key* keys, uint2* ranges, int depth_bits,
                            const OrderingInfo* bounded = nullptr) {
    if (bounded) {
        if (bounded->intersections > count)
            return;
        count = unsigned(bounded->intersections);
    }
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    const unsigned bin = keys[i] >> depth_bits;
    if (!i || (keys[i-1] >> depth_bits) != bin)
        ranges[bin].x = i;
    if (i+1 == count || (keys[i+1] >> depth_bits) != bin)
        ranges[bin].y = i+1;
}

// Parallelize fine-tile culling across a sorted macro-tile list. Large
// splats no longer serialize four fine overlap checks per emitted entry.
__global__ void mask_fine_tiles(const Projection* projected, unsigned* ids, const uint2* ranges) {
    const auto range = ranges[blockIdx.y*gridDim.x+blockIdx.x];
    const int tile_x = 2*blockIdx.x, tile_y = 2*blockIdx.y;
    for (unsigned index = range.x+threadIdx.x; index < range.y; index += blockDim.x) {
        const unsigned row = ids[index];
        const auto splat = projected[row];
        const TileSlopes slopes(splat);
        unsigned mask = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            mask |= unsigned(tile_overlaps<tile>(splat,slopes,tile_x+(q&1),tile_y+(q>>1))) << q;
        ids[index] = (mask << mask_shift) | row;
    }
}

// Refine equal packed keys in place. The Gaussian row breaks exact-depth ties
// in the same order as the stable sort of the original intersection stream.
__device__ bool behind(unsigned a, unsigned b, const Projection* projected) {
    const auto ia = a & id_mask, ib = b & id_mask;
    const float da = projected[ia].depth, db = projected[ib].depth;
    return da > db || (da == db && ia > ib);
}

__device__ void sift_depth(unsigned* ids, int root, int count, const Projection* projected) {
    const unsigned entry = ids[root];
    while (root < count/2) {
        int child = 2*root+1;
        if (child+1 < count && behind(ids[child+1],ids[child],projected))
            ++child;
        if (!behind(ids[child],entry,projected))
            break;
        ids[root] = ids[child];
        root = child;
    }
    ids[root] = entry;
}

__global__ void refine_depth_and_find_ranges(int count, const unsigned* keys,
                                             unsigned* ids, const Projection* projected,
                                             uint2* ranges, int depth_bits, const OrderingInfo* bounded) {
    if (bounded) {
        if (invalid_bounded_order(*bounded,count,depth_bits))
            return;
        count = int(bounded->intersections);
    }
    const int begin = blockIdx.x*blockDim.x+threadIdx.x;
    if (begin >= count)
        return;
    const auto key = keys[begin];
    const auto bin = key >> depth_bits;
    const auto previous = begin ? keys[begin-1] : ~0u;
    const auto next = begin+1 < count ? keys[begin+1] : ~0u;
    if (!begin || (previous >> depth_bits) != bin)
        ranges[bin].x = begin;
    if (begin+1 == count || (next >> depth_bits) != bin)
        ranges[bin].y = begin+1;
    if (begin+1 == count || key != next || (begin && key == previous))
        return;
    int end = begin+2;
    while (end < count && end-begin < 16 && keys[end] == key)
        ++end;
    if (end < count && keys[end] == key) {
        int high = count;
        while (end < high) {
            const int mid = end+(high-end)/2;
            if (keys[mid] <= key)
                end = mid+1;
            else
                high = mid;
        }
    }
    ids += begin;
    const int length = end-begin;
    if (length < 16) {
        for (int i = 1; i < length; ++i) {
            const unsigned entry = ids[i];
            int pos = i;
            while (pos > 0 && behind(ids[pos-1],entry,projected)) {
                ids[pos] = ids[pos-1];
                --pos;
            }
            ids[pos] = entry;
        }
        return;
    }
    int sorted = 1;
    while (sorted < length && !behind(ids[sorted-1],ids[sorted],projected))
        ++sorted;
    if (sorted == length)
        return;
    for (int i = length/2; i > 0; --i)
        sift_depth(ids,i-1,length,projected);
    for (int i = length-1; i > 0; --i) {
        const unsigned furthest = ids[0];
        ids[0] = ids[i];
        ids[i] = furthest;
        sift_depth(ids,0,i,projected);
    }
}

__device__ float opacity_exp2(float exponent) {
    float value;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(exponent));
    return value;
}

__device__ float pixel_alpha(const Projection& s, float dx, float dy) {
    const float exponent = -.5f*(s.center_and_conic.z*dx*dx+2.f*s.center_and_conic.w*dx*dy+s.inverse_yy*dy*dy);
    const float log_alpha = s.color_and_opacity.w+fminf(0.f,exponent);
    return opacity_exp2(log_alpha);
}

// Separable 11-tap Gaussian window (standard deviation 1.5, zero padding).
__constant__ float window[] = {
    .26601172f,.21300554f,.10936069f,.03599435f,.00759876f,.00102838f
};
constexpr int window_radius = 5;

template<int threads>
__device__ void sum_loss(float value, unsigned tid, float* loss) {
    constexpr int warps = threads / 32;
    __shared__ float sums[warps];
    const auto lane = tid % 32;
    for (int distance = 16; distance; distance /= 2)
        value += __shfl_down_sync(0xffffffff,value,distance);
    if (!lane)
        sums[tid / 32] = value;
    __syncthreads();
    if (tid < 32) {
        value = tid < warps ? sums[tid] : 0;
        for (int distance = warps/2; distance; distance /= 2)
            value += __shfl_down_sync(0xffffffff,value,distance);
        if (!tid)
            atomicAdd(loss,value);
    }
}

// Per-channel 32x16 pixel tile (gridDim.z = 3 for R, G, B).
// Cuts halo traffic from 3.30x to 2.13x, eliminates /3 and %94 divisions,
// uses only 2 __syncthreads() per block, and pads shared memory for zero bank conflicts.
constexpr int loss_w = 32, loss_h = 16, loss_threads = 256;
constexpr int load_w = loss_w + 2*window_radius, load_h = loss_h + 2*window_radius;
constexpr int load_w_pad = 44; // >= 42, avoids 32-bank conflicts

template<class Target>
__device__ float target_channel(const Target* target, int index) {
    if constexpr (std::is_same_v<Target,unsigned char>)
        return float(target[index])*(1.f/255.f);
    else
        return target[index];
}

__device__ void put_ssim(float& output, float value) { output = value; }
__device__ void put_ssim(__half& output, float value) { output = __float2half_rn(fminf(65504.f,fmaxf(-65504.f,value))); }

template<bool masked, class Target, class Coefficient>
__global__ void __launch_bounds__(loss_threads, 3)
similarity_tiles(int stride, int height, const float* __restrict__ image, const Target* __restrict__ target,
                 float mix, Coefficient* __restrict__ coefficients, float* loss, RgbValidity validity) {
    __shared__ float src[2][load_h][load_w_pad];
    __shared__ float filtered[5][load_h][loss_w + 1];
    const int width = stride / 3;
    const int c = blockIdx.z;
    const int origin_px = blockIdx.x * loss_w;
    const int origin_y = blockIdx.y * loss_h;
    const int tid = threadIdx.x;

    for (int n = tid; n < load_w * load_h; n += loss_threads) {
        const int y = n / load_w;
        const int x = n - y * load_w;
        const int px = origin_px + x - window_radius;
        const int v = origin_y + y - window_radius;
        const bool valid = px >= 0 && px < width && v >= 0 && v < height;
        const int pid = v * width + px;
        const int id = 3 * pid + c;
        const float b = valid ? target_channel(target, id) : 0.f;
        src[1][y][x] = b;
        const bool observed = valid && (!masked || (validity.pixels[pid] & valid_rgb));
        src[0][y][x] = observed ? image[id] : b;
    }
    __syncthreads();

    for (int n = tid; n < loss_w * load_h; n += loss_threads) {
        const int x = n & (loss_w - 1);
        const int y = n >> 5;
        float ma = 0, mb = 0, aa = 0, bb = 0, ab = 0;
        #pragma unroll
        for (int d = -window_radius; d <= window_radius; ++d) {
            const int offset = x + window_radius + d;
            const float a = src[0][y][offset], b = src[1][y][offset], w = window[abs(d)];
            ma = fmaf(w, a, ma);
            mb = fmaf(w, b, mb);
            aa = fmaf(w, a*a, aa);
            bb = fmaf(w, b*b, bb);
            ab = fmaf(w, a*b, ab);
        }
        filtered[0][y][x] = ma;
        filtered[1][y][x] = mb;
        filtered[2][y][x] = aa;
        filtered[3][y][x] = bb;
        filtered[4][y][x] = ab;
    }
    __syncthreads();

    const int count = stride * height;
    float error = 0;
    for (int n = tid; n < loss_w * loss_h; n += loss_threads) {
        const int x = n & (loss_w - 1);
        const int y = n >> 5;
        const int px = origin_px + x, v = origin_y + y;
        if (px >= width || v >= height)
            continue;
        const int pid = v * width + px;
        const int id = 3 * pid + c;
        if constexpr (masked) {
            const auto bits = validity.pixels[pid];
            if (loss && (bits & valid_rgb))
                error += (1-mix)*fabsf(image[id]-target_channel(target,id))*validity.inverse_rgb;
            if (!(bits & valid_ssim)) {
                put_ssim(coefficients[id], 0.f);
                put_ssim(coefficients[id + std::size_t(count)], 0.f);
                put_ssim(coefficients[id + 2*std::size_t(count)], 0.f);
                continue;
            }
        }
        float stats[5]{};
        #pragma unroll
        for (int d = -window_radius; d <= window_radius; ++d) {
            const float w = window[abs(d)];
            #pragma unroll
            for (int i = 0; i < 5; ++i)
                stats[i] = fmaf(w, filtered[i][y + window_radius + d][x], stats[i]);
        }
        const float a = stats[0], b = stats[1];
        const float cross_mean = 2*a*b + .0001f;
        const float variance_cross = 2*(stats[4]-a*b) + .0009f;
        const float mean_energy = a*a+b*b+.0001f;
        const float variance_energy = stats[2]+stats[3]-a*a-b*b+.0009f;
        const float inv_mean = __frcp_rn(mean_energy);
        const float inv_variance = __frcp_rn(variance_energy);
        const float inv_denom = inv_mean*inv_variance;
        const float score = (cross_mean*variance_cross)*inv_denom;
        const float weight = masked ? -mix*validity.inverse_ssim : -mix/count;
        if (loss)
            error += masked ? -weight*(1-score) : ((1-mix)*fabsf(image[id]-target_channel(target,id))+mix*(1-score))/count;
        const float stored_weight = std::is_same_v<Coefficient,__half> ? 1.f : weight;
        put_ssim(coefficients[id], stored_weight*(2*b*(variance_cross-cross_mean)*inv_denom -
                                                  2*a*score*(inv_mean-inv_variance)));
        put_ssim(coefficients[id + std::size_t(count)], -stored_weight*score*inv_variance);
        put_ssim(coefficients[id + 2*std::size_t(count)], stored_weight*2*cross_mean*inv_denom);
    }
    if (loss)
        sum_loss<loss_threads>(error, tid, loss);
}

template<bool masked, class Target, class Coefficient>
__global__ void __launch_bounds__(loss_threads, 4)
similarity_adjoint_tiles(int stride, int height, const float* __restrict__ image,
                         const Target* __restrict__ target, const Coefficient* __restrict__ coefficients,
                         float mix, float* __restrict__ gradient, RgbValidity validity) {
    __shared__ float src[3][load_h][load_w_pad];
    __shared__ float filtered[3][loss_h][load_w_pad];
    const int width = stride / 3;
    const int c = blockIdx.z;
    const auto count = std::size_t(stride) * height;
    const float coefficient_weight = std::is_same_v<Coefficient,__half>
        ? (masked ? -mix*validity.inverse_ssim : -mix/count) : 1.f;
    const int origin_px = blockIdx.x * loss_w;
    const int origin_y = blockIdx.y * loss_h;
    const int tid = threadIdx.x;

    for (int n = tid; n < load_w * load_h; n += loss_threads) {
        const int y = n / load_w;
        const int x = n - y * load_w;
        const int px = origin_px + x - window_radius;
        const int v = origin_y + y - window_radius;
        const bool valid = px >= 0 && px < width && v >= 0 && v < height;
        const auto base = std::size_t(3)*(std::size_t(v)*width + px) + c;
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            src[i][y][x] = valid ? float(coefficients[i*count + base])*coefficient_weight : 0.f;
    }
    __syncthreads();

    for (int n = tid; n < load_w * loss_h; n += loss_threads) {
        const int y = n / load_w;
        const int x = n - y * load_w;
        float stats[3]{};
        #pragma unroll
        for (int d = -window_radius; d <= window_radius; ++d) {
            const float w = window[abs(d)];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                stats[i] = fmaf(w, src[i][y + window_radius + d][x], stats[i]);
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            filtered[i][y][x] = stats[i];
    }
    __syncthreads();

    for (int n = tid; n < loss_w * loss_h; n += loss_threads) {
        const int x = n & (loss_w - 1);
        const int y = n >> 5;
        const int px = origin_px + x, v = origin_y + y;
        if (px >= width || v >= height)
            continue;
        const int pid = v * width + px;
        const int id = 3 * pid + c;
        if constexpr (masked) {
            if (!(validity.pixels[pid] & valid_rgb)) {
                gradient[id] = 0.f;
                continue;
            }
        }
        float adjoint[3]{};
        #pragma unroll
        for (int d = -window_radius; d <= window_radius; ++d) {
            const float w = window[abs(d)];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                adjoint[i] = fmaf(w, filtered[i][y][x + window_radius + d], adjoint[i]);
        }
        const float a = image[id], b = target_channel(target, id);
        const float sign = float((a>b)-(a<b));
        const float l1 = masked ? sign*(1-mix)*validity.inverse_rgb : sign*(1-mix)/(stride*height);
        gradient[id] = adjoint[0]+2*a*adjoint[1]+b*adjoint[2]+l1;
    }
}

// All participants are contributing to the same tile-list element.
__device__ void accumulate(ProjectionGradient& destination, unsigned participants, int lane,
                           const float (&delta)[9]) {
#if __CUDA_ARCH__ >= 800
    if (__popc(participants) >= 4) {
        unsigned largest = 0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const auto magnitude = __float_as_uint(delta[i]) & 0x7fffffffu;
            largest = magnitude > largest ? magnitude : largest;
        }
        const unsigned exponent = __reduce_max_sync(participants, largest) >> 23;
        // A power-of-two scale keeps 24 bits of the largest individual contribution.
        // Leave headroom for all 32 lanes in the signed integer reduction.
        if (exponent >= 25 && exponent < 255) {
            constexpr unsigned bias = 127, mantissa_bits = 23, sum_bits = 24;
            const float scale = __uint_as_float((2*bias+sum_bits-exponent) << mantissa_bits);
            const float unscale = __uint_as_float((exponent-sum_bits) << mantissa_bits);
            const auto rank = __popc(participants & ((1u << lane)-1u));
            if (__popc(participants) >= gradient_fields) {
                int contribution = 0;
                #pragma unroll
                for (int field = 0; field < gradient_fields; ++field) {
                    const int sum = __reduce_add_sync(participants, __float2int_rn(delta[field]*scale));
                    contribution = field == rank ? sum : contribution;
                }
                if (rank < gradient_fields && contribution)
                    atomicAdd(destination.field+rank, contribution*unscale);
            } else {
                #pragma unroll
                for (int field = 0; field < gradient_fields; ++field) {
                    const int sum = __reduce_add_sync(participants, __float2int_rn(delta[field]*scale));
                    if (!rank && sum)
                        atomicAdd(destination.field+field, sum*unscale);
                }
            }
            return;
        }
    }
#endif
    #pragma unroll
    for (int i = 0; i < 9; ++i)
        if (delta[i] != 0)
            atomicAdd(destination.field+i, delta[i]);
}

struct ConicColumn {
    float constant, linear, quadratic;
    __device__ float alpha(float dy) const {
        const float log_alpha = fmaf(fmaf(quadratic,dy,linear),dy,constant);
        return opacity_exp2(log_alpha);
    }
};

__device__ ConicColumn conic_column(const RasterSplat& splat, float dx) {
    return {fmaf(-.5f*splat.center_and_conic.z,dx*dx,splat.color_and_opacity.w),
            -splat.center_and_conic.w*dx, -.5f*splat.inverse_yy};
}

// Process two rows per lane in four independent tile warps per block.
template<bool record_backward, bool distortion = false, bool normal = false, bool geometry_sup = false>
__global__ __launch_bounds__(32*paired_warps_per_block, (normal || geometry_sup) ? 4 : (distortion ? 6 : 8)) void forward_pairs(int width, int height, const Projection* splats,
                              const unsigned* ids, const uint2* ranges, float* output,
                              unsigned* stops, float* final_transmission, unsigned* contribution_masks,
                              PixelMoments* moments = nullptr, DistortionWeights weights = {}, float* loss = nullptr,
                              const float4* normals = nullptr, NormalMoments* normal_moments = nullptr,
                              bool direct_wide = false, bool measure_depth = false) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x%32;
    const int warp_base = threadIdx.x-lane;
    __shared__ RasterSplat batch[32*paired_warps_per_block];
    using ForwardFeature = std::conditional_t<geometry_sup,float3,float2>;
    [[maybe_unused]] __shared__ ForwardFeature features[distortion ? 32*paired_warps_per_block : 1];
    [[maybe_unused]] __shared__ float4 batch_normals[normal ? 32*paired_warps_per_block : 1];
    const int tiles_x = (width+tile-1)/tile, tiles_y = (height+tile-1)/tile;
    const int tile_id = blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (tile_id >= tiles_x*tiles_y)
        return;
    const int tile_x = tile_id%tiles_x, tile_y = tile_id/tiles_x;
    const int x = tile_x*tile+lane%tile;
    const int y = tile_y*tile+2*(lane/tile);
    const unsigned bin = (tile_y/2)*((tiles_x+1)/2)+tile_x/2;
    const auto range = ranges[bin];
    const unsigned quadrant = (tile_x&1)+2*(tile_y&1);
    // One padding word per bin keeps independently rounded batches disjoint.
    const unsigned mask_bin = direct_wide
        ? wide_fine_index(tile_x/2,tile_y/2,(tiles_x+1)/2) : bin;
    [[maybe_unused]] const unsigned mask_base = 4*(mask_bin+range.x/32)+quadrant;
    const unsigned active_bit = 1u << (mask_shift+quadrant);
    const bool inside0 = x < width && y < height;
    const bool inside1 = x < width && y+1 < height;
    float t0 = inside0 ? 1.f : 0.f, t1 = inside1 ? 1.f : 0.f;
    unsigned end0 = range.x, end1 = range.x;
    Vec color0{}, color1{};
    [[maybe_unused]] PixelMoments moments0{}, moments1{};
    [[maybe_unused]] NormalMoments normals0{}, normals1{};
    for (unsigned start = range.x; start < range.y &&
         __any_sync(full,t0 >= 1e-4f || t1 >= 1e-4f); start += 32) {
        const unsigned load_index = start+lane;
        const unsigned entry = load_index < range.y ? ids[load_index] : 0;
        const bool present = (entry & active_bit) != 0;
        if (present) {
            const auto* splat = splats+(entry & id_mask);
            batch[threadIdx.x] = read_raster_splat(splat);
            if constexpr (normal)
                batch_normals[threadIdx.x] = normals[entry & id_mask];
            if constexpr (distortion) {
                const float depth = weights.depth ? logf(splat->depth) : 0.f;
                const auto rgba = batch[threadIdx.x].color_and_opacity;
                const Vec color{rgba.x,rgba.y,rgba.z};
                const float sq = weights.depth*depth*depth+weights.rgb*color.dot(color);
                if constexpr (geometry_sup)
                    features[threadIdx.x] = make_float3(depth,sq,measure_depth ? splat->depth : 0.f);
                else
                    features[threadIdx.x] = make_float2(depth,sq);
            }
        }
        unsigned candidates = __ballot_sync(full,present);
        __syncwarp(full);
        [[maybe_unused]] unsigned active = 0;
        while (candidates) {
            const unsigned bit = __ffs(candidates)-1;
            candidates &= candidates-1;
            const auto& s = batch[warp_base+bit];
            const Vec color{s.color_and_opacity.x,s.color_and_opacity.y,s.color_and_opacity.z};
            const auto column = conic_column(s,x+.5f-s.center_and_conic.x);
            const float a0 = fminf(high_alpha,column.alpha(y+.5f-s.center_and_conic.y));
            const float a1 = fminf(high_alpha,column.alpha(y+1.5f-s.center_and_conic.y));
            const bool hit0 = t0 >= 1e-4f && a0 >= low_alpha, hit1 = t1 >= 1e-4f && a1 >= low_alpha;
            const float alpha0 = hit0 ? a0 : 0.f;
            const float alpha1 = hit1 ? a1 : 0.f;
            const float weight0 = t0*alpha0, weight1 = t1*alpha1;
            color0 = color0 + color*weight0;
            color1 = color1 + color*weight1;
            if constexpr (distortion) {
                const auto feature = features[warp_base+bit];
                moments0.depth_sum = fmaf(weight0,feature.x,moments0.depth_sum);
                moments1.depth_sum = fmaf(weight1,feature.x,moments1.depth_sum);
                moments0.weighted_square = fmaf(weight0,feature.y,moments0.weighted_square);
                moments1.weighted_square = fmaf(weight1,feature.y,moments1.weighted_square);
                if constexpr (geometry_sup) {
                    if (measure_depth) {
                        moments0.metric_depth = fmaf(weight0,feature.z,moments0.metric_depth);
                        moments1.metric_depth = fmaf(weight1,feature.z,moments1.metric_depth);
                    }
                }
            }
            if constexpr (normal) {
                const auto n = batch_normals[warp_base+bit];
                if (n.w != 0) {
                    const Vec axis{n.x,n.y,n.z};
                    normals0.sum = normals0.sum+axis*weight0;
                    normals1.sum = normals1.sum+axis*weight1;
                    normals0.vote += weight0;
                    normals1.vote += weight1;
                }
            }
            t0 *= 1.f-alpha0;
            t1 *= 1.f-alpha1;
            if constexpr (record_backward) {
                const unsigned end = start+bit+1;
                end0 = hit0 ? end : end0;
                end1 = hit1 ? end : end1;
                if (__any_sync(full,hit0 || hit1))
                    active |= 1u << bit;
            }
        }
        __syncwarp(full);
        if constexpr (record_backward) {
            if (!lane)
                contribution_masks[mask_base+4*((start-range.x)/32)] = active;
        }
    }
    const auto save = [&](int row, Vec color, unsigned end, float transmission, PixelMoments pixel_moments,
                          NormalMoments surface_normal) {
        const auto pixel = std::size_t(row)*width+x;
        output[3*pixel] = color.x;
        output[3*pixel+1] = color.y;
        output[3*pixel+2] = color.z;
        if constexpr (record_backward) {
            stops[pixel] = end;
            final_transmission[pixel] = transmission;
        }
        if constexpr (distortion)
            moments[pixel] = pixel_moments;
        if constexpr (normal)
            normal_moments[pixel] = surface_normal;
    };
    if (inside0) save(y,color0,end0,t0,moments0,normals0);
    if (inside1) save(y+1,color1,end1,t1,moments1,normals1);
    if constexpr (distortion || normal) {
        if (loss) {
            [[maybe_unused]] const auto variance = [&](PixelMoments stats, Vec color, float remaining) {
                return (1.f-remaining)*stats.weighted_square-
                    weights.depth*stats.depth_sum*stats.depth_sum-weights.rgb*color.dot(color);
            };
            float value = 0.f;
            if constexpr (distortion)
                value = (inside0 ? variance(moments0,color0,t0) : 0.f) +
                        (inside1 ? variance(moments1,color1,t1) : 0.f);
            if constexpr (normal) {
                const auto consistency = [&](NormalMoments m) {
                    return weights.normal*(m.vote*m.vote-m.sum.dot(m.sum));
                };
                value += (inside0 ? consistency(normals0) : 0.f) + (inside1 ? consistency(normals1) : 0.f);
            }
            for (int distance = 16; distance; distance >>= 1)
                value += __shfl_down_sync(full,value,distance);
            if (!lane && value)
                atomicAdd(loss,value);
        }
    }
}

struct SuffixPixel {
    Vec gradient{};
    float transmission = 1.f;
    float suffix = 0.f;
    unsigned end = 0;
};

struct DistortionOnlyPixel : SuffixPixel {
    float weighted_depth = 0.f, weighted_square = 0.f;
    float weight_sum = 0.f;
};

struct DistortionPixel : DistortionOnlyPixel {
    float metric_depth = 0.f, metric_alpha = 0.f;
};

struct NormalPixel : DistortionPixel {
    Vec weighted_normal{};
    float weighted_vote = 0.f;
};

struct FragmentDerivative {
    float mix, power;
};

__device__ FragmentDerivative update_suffix(SuffixPixel& state, float raw, float weight_adjoint) {
    const float alpha = fminf(high_alpha,raw);
    // The alpha clamp keeps the reciprocal input in [1 - high_alpha, 1].
    float inverse;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(1.f-alpha));
    state.transmission *= inverse;
    const float difference = weight_adjoint-state.suffix;
    state.suffix = fmaf(alpha,difference,state.suffix);
    return {alpha*state.transmission, raw < high_alpha ? raw*state.transmission*difference : 0.f};
}

// Recursively reduce the field groups assigned to each half of the lanes.
template<int stride>
__device__ void fold_gradient_fields(float (&fields)[9], int lane) {
    const bool upper = (lane & stride) != 0;
    #pragma unroll
    for (int field = 0; field < stride; ++field) {
        const float send = upper ? fields[field] : fields[field+stride];
        const float keep = upper ? fields[field+stride] : fields[field];
        fields[field] = keep+__shfl_xor_sync(0xffffffffu,send,stride);
    }
}

template<bool has_depth = false>
__device__ void scatter_pair(ProjectionGradient* gradients, unsigned far_id, unsigned near_id,
                             int lane, const float (&far_delta)[9], const float (&near_delta)[9],
                             float far_depth = 0.f, float near_depth = 0.f, float* depth_gradient = nullptr) {
    constexpr unsigned full = 0xffffffffu;
    const bool near = lane >= 16;
    float fields[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const float send = near ? far_delta[i] : near_delta[i];
        const float local = near ? near_delta[i] : far_delta[i];
        fields[i] = local + __shfl_xor_sync(full,send,16);
    }
    fold_gradient_fields<4>(fields,lane);
    fold_gradient_fields<2>(fields,lane);
    fold_gradient_fields<1>(fields,lane);
    const float value = fields[0]+__shfl_xor_sync(full,fields[0],8);
    float opacity = fields[8];
    #pragma unroll
    for (int offset = 8; offset; offset >>= 1)
        opacity += __shfl_xor_sync(full,opacity,offset);
    [[maybe_unused]] float depth_sum = 0.f;
    if constexpr (has_depth) {
        if (depth_gradient) {
            depth_sum = (near ? near_depth : far_depth) +
                __shfl_xor_sync(full,near ? far_depth : near_depth,16);
            #pragma unroll
            for (int offset = 8; offset; offset >>= 1)
                depth_sum += __shfl_xor_sync(full,depth_sum,offset);
        }
    }
    const unsigned target_id = near ? near_id : far_id;
    auto& gradient = gradients[target_id];
    const int local_lane = lane & 15;
    if (local_lane < 8 && value)
        atomicAdd(gradient.field+local_lane,value);
    if (local_lane == 8 && opacity)
        atomicAdd(gradient.field+8,opacity);
    if constexpr (has_depth) {
        if (local_lane == 9 && depth_gradient && depth_sum)
            atomicAdd(depth_gradient+target_id,depth_sum);
    }
}

template<bool distortion, bool normal, bool geometry_sup, class Pixel, class Feature>
__device__ bool fragment_pair(const RasterSplat& s, unsigned index, int x, int y,
                              Pixel& first, Pixel& second, float (&delta)[9], float& depth_delta,
                              Feature feature, DistortionWeights weights, float4 orientation, Vec& normal_delta) {
    const float dx = x+.5f-s.center_and_conic.x, dy = y+.5f-s.center_and_conic.y;
    const auto column = conic_column(s,dx);
    const float raw_first = index < first.end ? column.alpha(dy) : 0.f;
    const float raw_second = index < second.end ? column.alpha(y+1.5f-s.center_and_conic.y) : 0.f;
    const bool hit_first = raw_first >= low_alpha, hit_second = raw_second >= low_alpha;
    const Vec color{s.color_and_opacity.x,s.color_and_opacity.y,s.color_and_opacity.z};
    const auto adjoint = [&](const Pixel& state) {
        float adj = state.gradient.dot(color);
        if constexpr (distortion) {
            // Derivative with respect to a compositing weight in W*Q - |S|^2.
            // state.gradient already has 2*weights.rgb*rgb folded in at load time.
            adj += state.weighted_square+state.weight_sum*feature.z-state.weighted_depth*feature.x;
            if constexpr (geometry_sup)
                adj += state.metric_depth*feature.w+state.metric_alpha;
        }
        if constexpr (normal)
            if (orientation.w != 0)
                adj += state.weighted_vote-state.weighted_normal.dot({orientation.x,orientation.y,orientation.z});
        return adj;
    };
    const auto a = update_suffix(first,hit_first ? raw_first : 0.f,adjoint(first));
    const auto b = update_suffix(second,hit_second ? raw_second : 0.f,adjoint(second));
    auto rgb = first.gradient*a.mix+second.gradient*b.mix;
    if constexpr (distortion) {
        const float weight = first.weight_sum*a.mix+second.weight_sum*b.mix;
        rgb = rgb+color*(2.f*weights.rgb*weight);
        depth_delta = feature.y*
            (2.f*weights.depth*feature.x*weight-first.weighted_depth*a.mix-second.weighted_depth*b.mix);
        if constexpr (geometry_sup)
            depth_delta += first.metric_depth*a.mix+second.metric_depth*b.mix;
    }
    if constexpr (normal)
        if (orientation.w != 0)
            normal_delta = first.weighted_normal*(-a.mix)+second.weighted_normal*(-b.mix);
    const float mass = a.power+b.power;
    const float mx = mass*dx;
    const float my = fmaf(mass,dy,b.power);
    delta[0] = rgb.x;
    delta[1] = rgb.y;
    delta[2] = rgb.z;
    delta[3] = mx;
    delta[4] = my;
    delta[5] = mx*dx;
    delta[6] = my*dx;
    delta[7] = fmaf(dy,my,b.power*(dy+1.f));
    delta[8] = mass;
    return hit_first || hit_second;
}

// A warp processes adjacent pixel pairs in a tile, sharing the Gaussian
// lookup and collecting both rows before issuing one set of gradients.
template<bool distortion = false, bool normal = false, bool geometry_sup = false>
__global__ __launch_bounds__(32*paired_warps_per_block, (normal || geometry_sup) ? 4 : 6) void backward_suffix(int width, int height, const Projection* splats,
                                const unsigned* ids, const uint2* ranges,
                                const float* image_gradient, const unsigned* stops,
                                const float* final_transmission, const unsigned* contribution_masks, ProjectionGradient* gradients,
                                const float* rgb = nullptr, const PixelMoments* moments = nullptr,
                                float* depth_gradient = nullptr, DistortionWeights weights = {},
                                const float4* normals = nullptr, const NormalMoments* normal_moments = nullptr,
                                Vec* normal_gradient = nullptr, bool direct_wide = false,
                                const float4* geometry_adjoints = nullptr, const GeometryTotals* totals = nullptr,
                                DepthSupervision geometry = {}, const Vec* normal_adjoints = nullptr) {
    using Pixel = std::conditional_t<normal,NormalPixel,
                  std::conditional_t<distortion,std::conditional_t<geometry_sup,DistortionPixel,DistortionOnlyPixel>,SuffixPixel>>;
    using Feature = std::conditional_t<geometry_sup,float4,float3>;
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x%32, warp = threadIdx.x/32;
    __shared__ RasterSplat batch_splats[32*paired_warps_per_block];
    __shared__ unsigned batch_ids[32*paired_warps_per_block];
    [[maybe_unused]] __shared__ Feature features[distortion ? 32*paired_warps_per_block : 1];
    [[maybe_unused]] __shared__ float4 batch_normals[normal ? 32*paired_warps_per_block : 1];
    __shared__ unsigned quadrant_count[4], quadrant_end[4];
    __shared__ unsigned char active_pairs[128];
    const int warp_base = threadIdx.x-lane;
    const int tile_x0 = blockIdx.x*bin_tile, tile_y0 = blockIdx.y*bin_tile;
    int px = tile*(warp&1)+lane%tile;
    int py = tile*(warp>>1)+2*(lane/tile);
    const unsigned bin = blockIdx.y*gridDim.x+blockIdx.x;
    const auto range = ranges[bin];
    const unsigned mask_bin = direct_wide ? wide_fine_index(blockIdx.x,blockIdx.y,gridDim.x) : bin;
    const unsigned mask_base = 4*(mask_bin+range.x/32);
    const auto load = [&](int col, int row) {
        Pixel state{};
        state.end = range.x;
        if (col < width && row < height) {
            const auto index = std::size_t(row)*width+col;
            state.gradient = {image_gradient[3*index],image_gradient[3*index+1],image_gradient[3*index+2]};
            if (distortion || normal || state.gradient.x != 0.f || state.gradient.y != 0.f || state.gradient.z != 0.f) {
                state.end = stops[index];
                state.transmission = final_transmission[index];
            }
            if constexpr (distortion) {
                if (state.end > range.x) {
                    const auto stats = moments[index];
                    state.weight_sum = 1.f-state.transmission;
                    state.weighted_depth = 2.f*weights.depth*stats.depth_sum;
                    state.weighted_square = stats.weighted_square;
                    state.gradient = state.gradient - Vec{rgb[3*index],rgb[3*index+1],rgb[3*index+2]}*(2.f*weights.rgb);
                    if constexpr (geometry_sup) {
                        if (geometry_adjoints) {
                            const auto derivative = geometry_adjoints[index];
                            const float depth_rate = geometry.depth_weight/max(1u,totals->predicted);
                            const float visibility_rate = geometry.visibility_weight/max(1u,totals->observed);
                            state.metric_depth = derivative.x*depth_rate;
                            state.metric_alpha = derivative.y*depth_rate+derivative.z*visibility_rate;
                            if (derivative.w != 0.f) {
                                // Only pixels with alpha >= .5 receive a normal adjoint.
                                const float inverse_alpha = 1.f/state.weight_sum;
                                const float rate = geometry.normal_weight/max(1u,totals->normals);
                                const float normalized = derivative.w*rate*inverse_alpha;
                                state.metric_depth += normalized;
                                state.metric_alpha -= normalized*stats.metric_depth*inverse_alpha;
                            }
                        }
                    }
                }
            }
            if constexpr (normal) {
                const auto stats = normal_moments[index];
                state.weighted_normal = stats.sum*(2.f*weights.normal);
                if (normal_adjoints)
                    state.weighted_normal = state.weighted_normal -
                        normal_adjoints[index]*(geometry.normal_weight/max(1u,totals->normals));
                state.weighted_vote = 2.f*weights.normal*stats.vote;
            }
        }
        return state;
    };
    const auto max_end = [](unsigned end) {
#if __CUDA_ARCH__ >= 800
        return __reduce_max_sync(full,end);
#else
        for (int i = 16; i; i >>= 1)
            end = max(end,__shfl_xor_sync(full,end,i));
        return end;
#endif
    };
    auto first = load(tile_x0+px,tile_y0+py), second = load(tile_x0+px,tile_y0+py+1);
    const unsigned first_end = max(first.end,second.end);
    const unsigned active = __ballot_sync(full,first_end > range.x);
    unsigned cursor = max_end(first_end);
    if (lane == 0) {
        quadrant_count[warp] = __popc(active);
        quadrant_end[warp] = cursor;
    }
    __syncthreads();
    const unsigned total = quadrant_count[0]+quadrant_count[1]+quadrant_count[2]+quadrant_count[3];
    unsigned quadrants = 1u << warp;
    if (total <= 96) {
        unsigned prefix = 0;
        for (int q = 0; q < warp; ++q)
            prefix += quadrant_count[q];
        if (active & (1u << lane))
            active_pairs[prefix+__popc(active & ((1u << lane)-1u))] = (py << 4) | px;
        __syncthreads();
        if (warp_base >= total)
            return;
        const bool valid = threadIdx.x < total;
        if (valid) {
            const unsigned packed = active_pairs[threadIdx.x];
            px = packed & 15;
            py = packed >> 4;
            first = load(tile_x0+px,tile_y0+py);
            second = load(tile_x0+px,tile_y0+py+1);
        } else {
            first = {};
            second = {};
            first.end = second.end = range.x;
        }
        quadrants = valid ? 1u << ((px/tile)+2*(py/tile)) : 0;
#if __CUDA_ARCH__ >= 800
        quadrants = __reduce_or_sync(full,quadrants);
#else
        for (int i = 16; i; i >>= 1)
            quadrants |= __shfl_xor_sync(full,quadrants,i);
#endif
        cursor = max_end(max(first.end,second.end));
    }
    const int x = tile_x0+px, y = tile_y0+py;
    while (cursor > range.x) {
        const unsigned batch = (cursor-range.x-1)/32;
        const unsigned start = range.x+32*batch;
        unsigned active = 0;
        unsigned remaining_quadrants = quadrants;
        while (remaining_quadrants) {
            const unsigned q = __ffs(remaining_quadrants)-1;
            remaining_quadrants &= remaining_quadrants-1;
            if (start < quadrant_end[q])
                active |= contribution_masks[mask_base+4*batch+q];
        }
        active &= full >> (32-(cursor-start));
        cursor = start;
        if (!active)
            continue;
        if (active & (1u << lane)) {
            const unsigned id = ids[start+lane] & id_mask;
            batch_ids[threadIdx.x] = id;
            batch_splats[threadIdx.x] = read_raster_splat(splats+id);
            if constexpr (normal)
                batch_normals[threadIdx.x] = normals[id];
            if constexpr (distortion) {
                const float z = splats[id].depth;
                const float log_z = weights.depth ? logf(z) : 0.f;
                const auto rgba = batch_splats[threadIdx.x].color_and_opacity;
                const Vec color{rgba.x,rgba.y,rgba.z};
                const float sq = weights.depth*log_z*log_z+weights.rgb*color.dot(color);
                if constexpr (geometry_sup)
                    features[threadIdx.x] = make_float4(log_z,weights.depth ? 1.f/z : 0.f,sq,z);
                else
                    features[threadIdx.x] = make_float3(log_z,weights.depth ? 1.f/z : 0.f,sq);
            }
        }
        __syncwarp(full);
        while (active) {
            const unsigned far_bit = 31-__clz(active);
            active ^= 1u << far_bit;
            const auto far_id = batch_ids[warp_base+far_bit];
            const auto load_feature = [&](unsigned bit) -> Feature {
                if constexpr (distortion)
                    return features[warp_base+bit];
                return Feature{};
            };
            const auto load_normal = [&](unsigned bit) {
                if constexpr (normal)
                    return batch_normals[warp_base+bit];
                return make_float4(0,0,0,0);
            };
            [[maybe_unused]] const auto sum_normal = [&](Vec value, int width) {
                for (int distance = width/2; distance; distance >>= 1) {
                    value.x += __shfl_down_sync(full,value.x,distance,width);
                    value.y += __shfl_down_sync(full,value.y,distance,width);
                    value.z += __shfl_down_sync(full,value.z,distance,width);
                }
                return value;
            };
            [[maybe_unused]] const auto write_normal = [&](unsigned id, Vec value) {
                if (value.x) atomicAdd(&normal_gradient[id].x,value.x);
                if (value.y) atomicAdd(&normal_gradient[id].y,value.y);
                if (value.z) atomicAdd(&normal_gradient[id].z,value.z);
            };
            float far_delta[9], far_depth = 0.f;
            Vec far_normal{};
            const bool hit = fragment_pair<distortion,normal,geometry_sup>(batch_splats[warp_base+far_bit],start+far_bit,x,y,first,
                second,far_delta,far_depth,load_feature(far_bit),weights,load_normal(far_bit),far_normal);
            if (active) {
                const unsigned near_bit = 31-__clz(active);
                active ^= 1u << near_bit;
                const auto near_id = batch_ids[warp_base+near_bit];
                float near_delta[9], near_depth = 0.f;
                Vec near_normal{};
                fragment_pair<distortion,normal,geometry_sup>(batch_splats[warp_base+near_bit],start+near_bit,x,y,first,second,near_delta,
                    near_depth,load_feature(near_bit),weights,load_normal(near_bit),near_normal);
                if constexpr (normal) {
                    const bool near = lane >= 16;
                    const Vec send = near ? far_normal : near_normal;
                    const Vec received{__shfl_xor_sync(full,send.x,16),__shfl_xor_sync(full,send.y,16),
                                       __shfl_xor_sync(full,send.z,16)};
                    const auto sum = sum_normal((near ? near_normal : far_normal)+received,16);
                    if (!(lane&15))
                        write_normal(near ? near_id : far_id,sum);
                }
                scatter_pair<distortion>(gradients,far_id,near_id,lane,far_delta,near_delta,far_depth,near_depth,depth_gradient);
            } else {
                if constexpr (normal) {
                    const auto sum = sum_normal(far_normal,32);
                    if (!lane)
                        write_normal(far_id,sum);
                }
                if constexpr (distortion) {
                    if (depth_gradient) {
                        for (int distance = 16; distance; distance >>= 1)
                            far_depth += __shfl_down_sync(full,far_depth,distance);
                        if (!lane && far_depth)
                            atomicAdd(depth_gradient+far_id,far_depth);
                    }
                }
                const auto participants = __ballot_sync(full,hit);
#if __CUDA_ARCH__ >= 800
                if (__popc(participants) >= 4) {
                    accumulate(gradients[far_id],full,lane,far_delta);
                    continue;
                }
#endif
                if (hit)
                    accumulate(gradients[far_id],participants,lane,far_delta);
            }
        }
        __syncwarp(full);
    }
}

template<bool training, bool masked = false>
__global__ void blend(int width, int height, const Projection* splats, const unsigned* ids,
                      const uint2* range, float* output, const float* target,
                      ProjectionGradient* gradients, float* loss, RgbValidity validity = {}) {
    const int u = blockIdx.x*tile+threadIdx.x, v = blockIdx.y*tile+threadIdx.y;
    const int tid = threadIdx.y*tile+threadIdx.x;
    const auto tile_range = range[(blockIdx.y/2)*((gridDim.x+1)/2)+blockIdx.x/2];
    const unsigned active_bit = 1u << (mask_shift+(blockIdx.x&1)+2*(blockIdx.y&1));
    float error = 0;
    if (u < width && v < height) {
        const auto pixel = (std::size_t(v)*width+u)*3;
        const float px = u+.5f, py = v+.5f;
        Vec color{};
        float t = 1.f;
        unsigned end = tile_range.x;
        for (; end < tile_range.y && t >= 1e-4f; ++end) {
            const unsigned entry = ids[end];
            if (!(entry & active_bit))
                continue;
            const auto s = splats[entry & id_mask];
            const float a = fminf(high_alpha,pixel_alpha(s,px-s.center_and_conic.x,py-s.center_and_conic.y));
            if (a < low_alpha)
                continue;
            color = color + Vec{s.color_and_opacity.x,s.color_and_opacity.y,s.color_and_opacity.z}*(t*a);
            t *= 1.f-a;
        }
        output[pixel] = color.x;
        output[pixel+1] = color.y;
        output[pixel+2] = color.z;
        if (training && (!masked || (validity.pixels[pixel/3] & valid_rgb))) {
            const Vec diff = color - Vec{target[pixel],target[pixel+1],target[pixel+2]};
            const float weight = masked ? validity.inverse_rgb : 1.f/(3.f*width*height);
            if (loss)
                error = (fabsf(diff.x)+fabsf(diff.y)+fabsf(diff.z))*weight;
            const Vec rgb_grad{float((diff.x>0)-(diff.x<0))*weight,
                               float((diff.y>0)-(diff.y<0))*weight,
                               float((diff.z>0)-(diff.z<0))*weight};
            Vec remaining = color;
            t = 1.f;
            const unsigned warp = __activemask();
            const int lane = tid%32;
#if __CUDA_ARCH__ >= 800
            const unsigned last = __reduce_max_sync(warp, end);
            for (unsigned i = tile_range.x; i < last; ++i) {
#else
            for (unsigned i = tile_range.x; __any_sync(warp, i < end); ++i) {
#endif
                const unsigned entry = ids[i];
                if (!(entry & active_bit))
                    continue;
                const unsigned id = entry & id_mask;
                const auto s = splats[id];
                const float dx = px-s.center_and_conic.x, dy = py-s.center_and_conic.y;
                const float raw = i < end ? pixel_alpha(s,dx,dy) : 0.f;
                const float a = fminf(high_alpha,raw);
                const auto participants = __ballot_sync(warp, a >= low_alpha);
                if (a >= low_alpha) {
                    const float mix = t*a;
                    const Vec c{s.color_and_opacity.x,s.color_and_opacity.y,s.color_and_opacity.z};
                    remaining = remaining - c*mix;
                    float delta[9]{rgb_grad.x*mix,rgb_grad.y*mix,rgb_grad.z*mix};
                    if (raw < high_alpha) {
                        const float da = rgb_grad.dot(c*t-remaining*__frcp_rn(1.f-a));
                        const float power_grad = da*raw;
                        delta[3] = power_grad*dx;
                        delta[4] = power_grad*dy;
                        delta[5] = delta[3]*dx;
                        delta[6] = delta[3]*dy;
                        delta[7] = delta[4]*dy;
                        delta[8] = power_grad;
                    }
                    accumulate(gradients[id], participants, lane, delta);
                    t *= 1.f-a;
                }
            }
        }
    }
    if (training && loss)
        sum_loss<tile*tile>(error,tid,loss);
}

__global__ void blend_median_depth(int width, int height, const Projection* splats, const unsigned* ids,
                                   const uint2* range, float* depth_out) {
    const int u = blockIdx.x*tile+threadIdx.x, v = blockIdx.y*tile+threadIdx.y;
    if (u >= width || v >= height)
        return;
    const auto tile_range = range[(blockIdx.y/2)*((gridDim.x+1)/2)+blockIdx.x/2];
    const unsigned active_bit = 1u << (mask_shift+(blockIdx.x&1)+2*(blockIdx.y&1));
    const float px = u+.5f, py = v+.5f;
    float t = 1.f;
    float median_z = 1e9f;
    for (unsigned end = tile_range.x; end < tile_range.y && t >= 1e-3f; ++end) {
        const unsigned entry = ids[end];
        if (!(entry & active_bit))
            continue;
        const auto s = splats[entry & id_mask];
        const float a = fminf(high_alpha, pixel_alpha(s, px-s.center_and_conic.x, py-s.center_and_conic.y));
        if (a < low_alpha)
            continue;
        const float next_t = t * (1.f - a);
        if (next_t <= 0.5f) {
            median_z = s.depth;
            break;
        }
        t = next_t;
    }
    depth_out[std::size_t(v)*width + u] = median_z;
}

__global__ void unit_rgb_adjoint(float* adjoint, int channels, const unsigned char* validity) {
    const int index = blockIdx.x*blockDim.x+threadIdx.x;
    if (index < channels)
        adjoint[index] = !validity || (validity[index/3]&valid_rgb) ? 1.f : 0.f;
}

__global__ void accumulate_sensitivity(const float* parameters, int count, const Projection* projected,
                                       const ProjectionGradient* gradients, PruningSensitivity* scores) {
    const int id = blockIdx.x*blockDim.x+threadIdx.x;
    if (id >= count)
        return;
    const auto& g = gradients[id].field;
    if (!(g[red] || g[green] || g[blue] || g[log_alpha]))
        return;
    const auto rgba = projected[id].color_and_opacity;
    const float r = rgba.x > 0.f ? g[red] : 0.f;
    const float b = rgba.z > 0.f ? g[blue] : 0.f;
    const float green_gradient = rgba.y > 0.f ? g[green] : 0.f;
    const float opacity = value(parameters,count,id,opacity_logit);
    const float a = g[log_alpha]/(1.f+expf(opacity));
    const float strength = fmaxf(fmaxf(fabsf(r),fabsf(green_gradient)),fmaxf(fabsf(b),fabsf(a)));
    const float squared = r*r+green_gradient*green_gradient+b*b+a*a;
    auto& score = scores[id];
    score.contribution += strength;
    score.squared += squared;
    ++score.views;
}

__global__ void populate_adam_biases(AdamCorrection* bias) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < adam_bias_count)
        bias[i] = adam_bias(i+1);
}

template<bool optimize, bool record_gradient, bool packed = false, bool paged = false,
         bool regularize = false, bool normals_enabled = false, bool motion_normalized = false, bool guarded = false>
__global__ void pullback(const float* p, int count, Camera camera, float at,
                         const unsigned long long* offsets, const Projection* projected, const ProjectionGradient* grad,
                         float* output, unsigned char* visible, AdamState adam, const float* rates,
                         const AdamCorrection* bias, int gradient_fields, const float* depth_gradient = nullptr,
                         const float4* normals = nullptr, const Vec* normal_gradient = nullptr,
                         const OrderingInfo* ordering = nullptr, int capacity = 0, int depth_bits = 0) {
    const int ordinal = blockIdx.x*blockDim.x+threadIdx.x;
    if (ordinal >= count)
        return;
    const int id = adam.gaussian_row_order ? adam.gaussian_row_order[ordinal] : ordinal;
    const GaussianPageAccess access{adam.cached_values,adam.cached_appearance,adam.value_pages,
                                    adam.value_stride,adam.temporal_metadata,adam.gaussian_row_order};
    if constexpr (guarded)
        if (invalid_bounded_order(*ordering,capacity,depth_bits))
            return;
    const bool projected_here = offsets[id] != offsets[id+1];
    if (projected_here && adam.screen_gradients)
        ++adam.screen_gradients[id].views;
    ProjectionGradient g{};
    float depth = 0.f;
    [[maybe_unused]] Vec normal{};
    bool has_normal_grad = false;
    bool rendered = false;
    if (projected_here) {
        g = grad[id];
        depth = depth_gradient ? depth_gradient[id] : 0.f;
        if constexpr (normals_enabled)
            normal = normal_gradient[id];
        has_normal_grad = normal.x || normal.y || normal.z;
        rendered = depth || has_normal_grad || g.field[red] || g.field[green] || g.field[blue] || g.field[log_alpha] ||
                   g.field[moment_x] || g.field[moment_y] || g.field[moment_xx] || g.field[moment_xy] || g.field[moment_yy];
    }
    [[maybe_unused]] float shape[3]{};
    bool regularized = false;
    if constexpr (regularize) {
        if ((adam.anisotropy > 0 || adam.effective_rank > 0) && ((id >> 10)&7) == adam.shape_phase) {
            const float scales[] = {value(p,count,id,log_scale_x,access),value(p,count,id,log_scale_y,access),
                                    value(p,count,id,log_scale_z,access)};
            regularized = shape_gradient(scales,adam.anisotropy,adam.effective_rank,shape);
        }
    }
    if (!rendered && !regularized) {
        if constexpr (motion_normalized) {
            if (((id >> 10)&7) == adam.shape_phase) {
                const float ms = motion_normalized_scale(adam,count,id);
                const float sg = motion_normalized_sigma(value(p,count,id,log_width,access));
                const float mf = velocity_constraints_factor(adam.velocity_constraints,sg,ms);
                constrain_velocity_constraints(adam,rates,count,id,ms,mf,8.f);
            }
        }
        return;
    }
    [[maybe_unused]] float motion_scale = 0.f;
    [[maybe_unused]] float motion_factor = 1.f;
    if constexpr (motion_normalized) {
        motion_scale = motion_normalized_scale(adam,count,id);
        const float sigma = motion_normalized_sigma(value(p,count,id,log_width,access));
        motion_factor = velocity_constraints_factor(adam.velocity_constraints,sigma,motion_scale);
    }
    [[maybe_unused]] AdamCorrection correction{};
    if constexpr (optimize)
        if (rendered)
            correction = increment_adam_row(adam, id, bias);
    [[maybe_unused]] float row_scale = 1.f;
    if constexpr (optimize)
        if (rendered)
            row_scale = observation_scale(adam,id);
    [[maybe_unused]] auto geometry_correction = correction;
    geometry_correction.step_scale *= row_scale;
    [[maybe_unused]] unsigned seed = 0;
    if constexpr (optimize) {
        if (packed || adam.bf16_sh)
            seed = adam_seed(id,adam.observations[id]);
    }
    [[maybe_unused]] unsigned* packed_storage = adam.packed_moments;
    [[maybe_unused]] int packed_row = id;
    [[maybe_unused]] int packed_stride = count;
    if constexpr (paged) {
        const int slot = adam.moment_pages[id/adam_page_rows];
        if (slot >= 0) {
            packed_storage = adam.cached_moments;
            packed_row = slot*adam_page_rows + id%adam_page_rows;
            packed_stride = adam.moment_stride;
        }
    }
    [[maybe_unused]] auto scale_correction = geometry_correction;
    [[maybe_unused]] auto scale_seed = seed;
    if constexpr (regularize) {
        const auto step = ++adam.scale_observations[id];
        scale_correction = cached_adam_bias(step,bias);
        scale_correction.step_scale *= row_scale;
        scale_seed = adam_seed(id,step);
    }
    const auto write_scale = [&](int axis, float derivative) {
        const int parameter = log_scale_x+axis;
        if constexpr (record_gradient)
            if (parameter < gradient_fields)
                store(output,count,id,parameter,derivative);
        if constexpr (optimize) {
            update_adam_value<packed,paged>(adam,rates,scale_correction,count,id,parameter,derivative+shape[axis],
                                             scale_seed,packed_storage,packed_row,packed_stride);
            if (adam.spatial_log_floor) {
                auto& scale = gaussian_parameter(adam,count,id,parameter);
                if (scale < adam.spatial_log_floor[id])
                    scale = adam.spatial_log_floor[id];
            }
        }
    };
    if (!rendered) {
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis)
            write_scale(axis,0.f);
        if constexpr (motion_normalized)
            constrain_velocity_constraints(adam,rates,count,id,motion_scale,motion_factor);
        return;
    }
    Shape s;
    // The projected list already validated camera depth and temporal visibility.
    shape_at<false>(p,count,id,camera,at,s,1.f,access);
    if (visible)
        visible[id] = 1;
    [[maybe_unused]] auto sh_correction = correction;
    [[maybe_unused]] unsigned sh_seed = seed;
    if constexpr (optimize) {
        if (adam.sh_observations && adam.directional_sh) {
            const auto sh_step = ++adam.sh_observations[id];
            sh_correction = cached_adam_bias(sh_step,bias);
            sh_seed = adam_seed(id,sh_step);
        }
    }
    const auto write = [&](int parameter, float derivative) {
        if constexpr (record_gradient)
            if (parameter < gradient_fields)
                store(output,count,id,parameter,derivative);
        if constexpr (motion_normalized) {
            auto update = parameter < sh_dc+3 ? geometry_correction : sh_correction;
            if (parameter >= vx && parameter <= vz)
                update.step_scale *= motion_factor;
            update_adam_value<packed,paged>(adam,rates,update,count,id,parameter,derivative,
                                             parameter < sh_dc+3 ? seed : sh_seed,packed_storage,packed_row,packed_stride);
        } else if constexpr (optimize) {
            update_adam_value<packed,paged>(adam,rates,parameter < sh_dc+3 ? geometry_correction : sh_correction,
                                             count,id,parameter,derivative,parameter < sh_dc+3 ? seed : sh_seed,
                                             packed_storage,packed_row,packed_stride);
        }
    };
    const auto write_vec = [&](int parameter, Vec derivative) {
        write(parameter, derivative.x);
        write(parameter+1, derivative.y);
        write(parameter+2, derivative.z);
    };
    if constexpr (optimize) {
        if (adam.online_sensitivity) {
            const float r = g.field[red], green_gradient = g.field[green], b = g.field[blue];
            const float a = g.field[log_alpha];
            auto& sensitivity = adam.online_sensitivity[id];
            sensitivity.squared += a*a+r*r+green_gradient*green_gradient+b*b;
            ++sensitivity.views;
        }
    }
    // Transform the summed screen-space moments once per Gaussian.
    const auto& conic = projected[id];
    const float xx = conic.center_and_conic.z*ln_2, xy = conic.center_and_conic.w*ln_2, yy = conic.inverse_yy*ln_2;
    const float mean_x = xx*g.field[moment_x]+xy*g.field[moment_y];
    const float mean_y = xy*g.field[moment_x]+yy*g.field[moment_y];
    if (adam.screen_gradients) {
        const float dx = mean_x * (.5f*camera.width), dy = mean_y * (.5f*camera.height);
        const float magnitude = sqrtf(dx*dx+dy*dy);
        if (isfinite(magnitude))
            adam.screen_gradients[id].magnitude += magnitude;
    }
    const float mxx = xx*g.field[moment_xx]+xy*g.field[moment_xy];
    const float mxy = xx*g.field[moment_xy]+xy*g.field[moment_yy];
    const float myx = xy*g.field[moment_xx]+yy*g.field[moment_xy];
    const float myy = xy*g.field[moment_xy]+yy*g.field[moment_yy];
    float cov_xx = xx*mxx+xy*mxy, cov_xy = xy*mxx+yy*mxy, cov_yy = xy*myx+yy*myy;
    const float ratio = conic.unfiltered_determinant_ratio;
    if (ratio < 1.f && g.field[log_alpha] != 0.f) {
        // d log(sqrt(det(C)/det(C+pI))) = (C^-1 - (C+pI)^-1)/2.
        // Recover the inverse numerator with the 2x2 adjugate, using the
        // determinant ratio saved by projection to avoid cancellation here.
        const float diagonal = pixel_filter_variance*fmaf(xx,yy,-xy*xy);
        const float inverse_ratio = 1.f/ratio;
        const float alpha_grad = g.field[log_alpha];
        cov_xx += alpha_grad*((xx-diagonal)*inverse_ratio-xx);
        cov_xy += alpha_grad*(xy*inverse_ratio-xy);
        cov_yy += alpha_grad*((yy-diagonal)*inverse_ratio-yy);
    }

    Vec jacobian_x_grad{}, jacobian_y_grad{}, dq{};
    float dq0 = 0.f;
    [[maybe_unused]] const float normal_axis = has_normal_grad ? normals[id].w : 0.f;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const float raw_scale = value(p,count,id,log_scale_x+axis,access);
        const float scale = scale_for(raw_scale);
        const Vec spatial_axis = s.axes[axis]*scale;
        const float a = s.jacobian_x.dot(spatial_axis), b = s.jacobian_y.dot(spatial_axis);
        const float da = cov_xx*a+cov_xy*b, db = cov_yy*b+cov_xy*a;
        jacobian_x_grad = jacobian_x_grad + spatial_axis*da;
        jacobian_y_grad = jacobian_y_grad + spatial_axis*db;
        write_scale(axis,raw_scale > -16.f && raw_scale < 8.f ? da*a+db*b : 0.f);
        auto axis_grad = (s.jacobian_x*da+s.jacobian_y*db)*(2.f*scale);
        if constexpr (normals_enabled)
            if (fabsf(normal_axis) == axis+1)
                axis_grad = axis_grad+normal*copysignf(2.f,normal_axis);
        const Vec e = unit_axis(axis);
        const Vec k = s.quaternion.cross(e)+e*s.q0;
        const Vec p_grad = axis_grad.cross(s.quaternion);
        dq0 += p_grad.dot(e);
        dq = dq + k.cross(axis_grad) + e.cross(p_grad);
    }
    const float component = dq0*s.q0+dq.dot(s.quaternion);
    write(qw,(dq0-component*s.q0)*s.inverse_quaternion_norm);
    write_vec(qx,(dq-s.quaternion*component)*s.inverse_quaternion_norm);

    const bool directional = adam.directional_sh && !drop_row(id,adam.dropout.step,sh_dropout_salt,adam.dropout.sh_threshold);
    const auto basis = directional ? color_basis(s.ray) : Vec{};
    Vec ray_grad{};
    #pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
        const auto rgba = conic.color_and_opacity;
        const float rendered = channel == 0 ? rgba.x : (channel == 1 ? rgba.y : rgba.z);
        const float dc = rendered > 0 ? g.field[red+channel] : 0;
        if (directional)
            ray_grad = ray_grad + Vec{-appearance(p,adam.bf16_sh,count,id,sh_dc+9+channel,access),
                                      -appearance(p,adam.bf16_sh,count,id,sh_dc+3+channel,access),
                                       appearance(p,adam.bf16_sh,count,id,sh_dc+6+channel,access)}*(dc*basis_linear);
        write(sh_dc+channel,dc*basis_dc);
        if (adam.directional_sh) {
            write(sh_dc+3+channel,dc*basis.x);
            write(sh_dc+6+channel,dc*basis.y);
            write(sh_dc+9+channel,dc*basis.z);
        }
    }
    if (adam.directional_sh && adam.sh_degree > 1)
        higher_sh(adam.sh_degree,s.ray.x,s.ray.y,s.ray.z,
            [&](int i, float value, float dx, float dy, float dz) {
                const int parameter = sh_dc+3*i;
                float ray_weight = 0.f;
                const float color[]{conic.color_and_opacity.x,conic.color_and_opacity.y,conic.color_and_opacity.z};
                #pragma unroll
                for (int channel = 0; channel < 3; ++channel) {
                    const float derivative = directional && color[channel] > 0 ? g.field[red+channel] : 0.f;
                    ray_weight += derivative*appearance(p,adam.bf16_sh,count,id,parameter+channel,access);
                    write(parameter+channel,derivative*value);
                }
                ray_grad = ray_grad+Vec{dx,dy,dz}*ray_weight;
            });
    const auto c = s.camera_position;
    const float inv_z = 1.f/c.z;
    const float row_x = s.clamp_x ? 0.f : jacobian_x_grad.dot(s.camera_rows[2])*camera.fx*inv_z*inv_z;
    const float row_y = s.clamp_y ? 0.f : jacobian_y_grad.dot(s.camera_rows[2])*camera.fy*inv_z*inv_z;
    const float z_grad = -inv_z*(jacobian_x_grad.dot(s.jacobian_x)+jacobian_y_grad.dot(s.jacobian_y))
                         + inv_z*(c.x*row_x+c.y*row_y);
    const auto center_x = s.clamp_x
        ? (s.camera_rows[0]-s.camera_rows[2]*(c.x*inv_z))*(camera.fx*inv_z) : s.jacobian_x;
    const auto center_y = s.clamp_y
        ? (s.camera_rows[1]-s.camera_rows[2]*(c.y*inv_z))*(camera.fy*inv_z) : s.jacobian_y;
    const Vec position_grad = center_x*mean_x+center_y*mean_y
                             -s.camera_rows[0]*row_x-s.camera_rows[1]*row_y+s.camera_rows[2]*(z_grad+depth)
                             +(ray_grad-s.ray*ray_grad.dot(s.ray))*s.inverse_distance;
    write_vec(x,position_grad);
    const Vec velocity = read_vec(p,count,id,vx,access);
    write_vec(vx,position_grad*s.dt);
    const float width = value(p,count,id,log_width,access);
    const float sigma = scale_for(width);
    const float normalized = s.dt/sigma;
    const float da = g.field[log_alpha];
    write(time,da*normalized/sigma-position_grad.dot(velocity));
    write(log_width,width > -16.f && width < 8.f ? da*normalized*normalized : 0.f);
    if constexpr (optimize) {
        auto& updated = gaussian_parameter(adam,count,id,log_width);
        if (updated < adam.minimum_log_width)
            updated = adam.minimum_log_width;
        if constexpr (motion_normalized)
            constrain_velocity_constraints(adam,rates,count,id,motion_scale,motion_factor);
    }
    const float alpha = 1.f / (1.f+expf(-value(p,count,id,opacity_logit,access)));
    write(opacity_logit,da*(1.f-alpha));
}

constexpr int max_thin_lens_samples = 256;

struct ThinLensConfig {
    float inv_focus = 0.f;
    float aperture_radius = 0.f;
};

template<bool training>
cudaError_t raster(const float* p, std::size_t rows, const Camera& c, float timestamp,
                   const float* target, float* rgb, float* gradient,
                   unsigned char* visibility, float* loss, cudaStream_t stream,
                   float ssim_weight = 0.f, AdamState adam = {}, const float* rates = nullptr,
                   bool spatial_antialiasing = false,
                   GradientOutput gradient_output = GradientOutput::full, bool allow_bounded = true,
                   const PpispStep* photo = nullptr, TrainingSubmit submit = TrainingSubmit::synchronous,
                   DistortionWeights distortion = {}, RgbValidity validity = {},
                   PruningSensitivity* sensitivity = nullptr, const unsigned char* target_bytes = nullptr,
                   DepthSupervision geometry = {}, const ThinLensConfig* thin_lens = nullptr,
                   float* out_depth = nullptr) {
    if (!(ssim_weight >= 0 && ssim_weight <= 1) || !(distortion.depth >= 0 && distortion.depth <= 1) ||
        !(distortion.rgb >= 0 && distortion.rgb <= 1) || !(distortion.normal >= 0 && distortion.normal <= 1) || (!rgb && !out_depth) || (rows && !p) || c.width < 1 || c.height < 1 || c.width > 16384 ||
        c.height > 16384 || rows > id_mask ||
        (training && !sensitivity && ((!target && !target_bytes) ||
          (!rates && (!loss || (rows && (!gradient || !visibility)))))) ||
        (target_bytes && (target || !rates || ssim_weight <= 0)) ||
        !(geometry.depth_weight >= 0.f && geometry.depth_weight <= 1.f) ||
        !(geometry.visibility_weight >= 0.f && geometry.visibility_weight <= 1.f) ||
        !(geometry.normal_weight >= 0.f && geometry.normal_weight <= 1.f) ||
        ((geometry.depth_weight || geometry.visibility_weight || geometry.normal_weight) && !geometry.pixels))
        return cudaErrorInvalidValue;
    const int count = int(rows);
    const GaussianPageAccess access{adam.cached_values,adam.cached_appearance,adam.value_pages,
                                    adam.value_stride,adam.temporal_metadata,adam.gaussian_row_order};
    const int gradient_fields = gradient_output == GradientOutput::position ? 3 : adam.fields;
    const int tiles_x = (c.width+bin_tile-1)/bin_tile, tiles_y = (c.height+bin_tile-1)/bin_tile;
    RasterScratch temporary;
    RasterScratch& cached = training_raster_scratch();
    int device = -1;
    const auto device_status = cudaGetDevice(&device);
    if (device_status != cudaSuccess)
        return device_status;
    if (cached.device == -1) {
        cached.device = device;
        std::size_t free_bytes{}, total_bytes{};
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            cached.budget = free_bytes > minimum_vram_headroom
                ? std::min(free_bytes - minimum_vram_headroom, (free_bytes * 2) / 3) : default_cache_bytes;
    }
    RasterScratch& scratch = cached.device == device ? cached : temporary;
    temporary.device = device;
    scratch.spilled = 0;
    static const bool profile = std::getenv("BLITZ_RASTER_TIMING") != nullptr;
    static const int bounded_mode = [] {
        const auto* setting = std::getenv("BLITZ_BOUNDED_ORDER");
        return setting && (setting[0] == '1' || setting[0] == '2') && setting[1] == '\0'
            ? setting[0]-'0' : 0;
    }();
    const bool bounded_enabled = bounded_mode != 0;
    // A second stable sort over rows pays off when the tile list is much larger.
    // Allow either ordering path to be forced when profiling or testing.
    static const int depth_first_override = [] {
        const auto* setting = std::getenv("BLITZ_DEPTH_FIRST");
        return setting && (setting[0] == '0' || setting[0] == '1') && setting[1] == '\0'
            ? setting[0]-'0' : -1;
    }();
    static const int wide_tile_override = [] {
        const auto* setting = std::getenv("BLITZ_WIDE_TILES");
        return setting && (setting[0] == '0' || setting[0] == '1') && setting[1] == '\0'
            ? setting[0]-'0' : -1;
    }();
    const bool consider_wide = (tiles_x > 1 || tiles_y > 1) && (wide_tile_override == 1 ||
        (wide_tile_override < 0 && depth_first_override < 0 && !bounded_enabled));
    if (scratch.ordering_width != c.width || scratch.ordering_height != c.height) {
        scratch.ordering_width = c.width;
        scratch.ordering_height = c.height;
        scratch.ordering_capacity = 0;
    }
    const auto capacity = scratch.ordering_capacity;
    const bool geometry_loss = geometry.pixels && (geometry.depth_weight || geometry.visibility_weight || geometry.normal_weight);
    const bool bounded = count && rates && !gradient && !photo && !adam.screen_gradients &&
                         !adam.scale_observations && distortion.depth == 0 && distortion.rgb == 0 &&
                         distortion.normal == 0 && !geometry_loss && bounded_enabled && allow_bounded && capacity &&
                         capacity <= maximum_bounded_intersections;
    const bool bounded_depth_order = bounded && bounded_mode == 2;
    OrderingInfo* depth_bounds = nullptr;
    int bounded_depth_bits = 0;
    RasterTiming timing(profile && training && ssim_weight > 0);
    std::size_t intersection_count{}, wide_slots{};
    timing.record(RasterTiming::begin, stream);
    const bool depth_rgb_loss = distortion.depth > 0 || distortion.rgb > 0 || geometry_loss;
    const bool orientation_supervision = geometry_loss && geometry.normal_weight && geometry.gaussian_normals;
    const bool normal_loss = distortion.normal > 0 || orientation_supervision;
    [[maybe_unused]] const bool surface_loss = depth_rgb_loss || normal_loss;
    float4* normals = nullptr;
    Vec* normal_gradient = nullptr;
    Projection* projected = nullptr;
    ProjectionGradient* projected_grad = nullptr;
    unsigned long long *sizes = nullptr, *offsets = nullptr;
    unsigned* ids[2]{};
    const unsigned* sorted_ids = nullptr;
    uint2* ranges = nullptr;
    std::byte* scan = nullptr;
    std::byte* sort = nullptr;
    DeviceBuffer<std::byte> scan_temporary;

    const auto clear = [&](void* address, std::size_t bytes) {
        return bytes ? cudaMemsetAsync(address,0,bytes,stream) : cudaSuccess;
    };

#define BLITZ_CUDA(call) do {                                   \
    const auto status = (call);                                \
    if (status != cudaSuccess) {                               \
        cudaStreamSynchronize(stream);                        \
        return status;                                         \
    }                                                         \
} while (false)
    BLITZ_CUDA(scratch.acquire(scratch.ranges,temporary.ranges,std::size_t(tiles_x)*tiles_y,ranges));
    BLITZ_CUDA(clear(ranges,std::size_t(tiles_x)*tiles_y*sizeof(uint2)));
    float* depth_gradient = nullptr;
    const bool need_depth_grad = training && depth_rgb_loss &&
        (distortion.depth > 0 || geometry.depth_weight > 0 ||
         (geometry.normal_weight > 0 && !geometry.gaussian_normals));
    if (training) {
        if (gradient)
            BLITZ_CUDA(clear(gradient,rows*gradient_fields*sizeof(float)));
        if (visibility)
            BLITZ_CUDA(clear(visibility,rows));
        if (loss)
            BLITZ_CUDA(clear(loss,sizeof(float)));
        BLITZ_CUDA(scratch.acquire(scratch.projected_grad,temporary.projected_grad,rows,projected_grad));
        if (sensitivity)
            BLITZ_CUDA(clear(projected_grad,rows*sizeof(ProjectionGradient)));
        if (need_depth_grad)
            BLITZ_CUDA(scratch.acquire(scratch.depth_gradient,temporary.depth_gradient,rows,depth_gradient));
    }
    if (count) {
        BLITZ_CUDA(scratch.acquire(scratch.projected,temporary.projected,rows,projected));
        if (normal_loss)
            BLITZ_CUDA(scratch.acquire(scratch.normals,temporary.normals,rows,normals));
        BLITZ_CUDA(scratch.acquire(scratch.sizes,temporary.sizes,rows+1,sizes));
        BLITZ_CUDA(scratch.acquire(scratch.offsets,temporary.offsets,rows+1,offsets));
        BLITZ_CUDA(scratch.acquire(scratch.depth_bounds,temporary.depth_bounds,1,depth_bounds));
        if (!scratch.host_ordering)
            BLITZ_CUDA(cudaMallocHost(reinterpret_cast<void**>(&scratch.host_ordering),sizeof(OrderingInfo)));
        if (!bounded_depth_order) {
            BLITZ_CUDA(cudaMemsetAsync(&depth_bounds->minimum,255,sizeof(unsigned),stream));
            BLITZ_CUDA(clear(&depth_bounds->maximum,sizeof(OrderingInfo)-sizeof(unsigned)));
        }
        std::size_t scan_bytes = 0;
        BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(nullptr,scan_bytes,sizes,offsets,count+1,stream));
        BLITZ_CUDA(scratch.acquire(scratch.temp,scan_temporary,scan_bytes,scan));
        BLITZ_CUDA(clear(sizes+rows,sizeof(unsigned long long)));
        const auto launch_project = [&](auto normal_tag, auto dropout_tag) {
            constexpr bool normal = decltype(normal_tag)::value;
            constexpr bool regularized = decltype(dropout_tag)::value;
            auto* zero_grad = (training && !sensitivity) ? projected_grad : nullptr;
            auto* zero_depth = (training && !sensitivity) ? depth_gradient : nullptr;
            const float tl_inv_f = thin_lens ? thin_lens->inv_focus : 0.f;
            const float tl_ap_r = thin_lens ? thin_lens->aperture_radius : 0.f;
            if (adam.bf16_sh)
                project<true,normal,regularized><<<(count+cluster_size-1)/cluster_size,cluster_size,0,stream>>>(p,adam.bf16_sh,count,c,timestamp,
                    tiles_x,projected,sizes,spatial_antialiasing,normals,adam.dropout,adam.directional_sh,adam.sh_degree,access,zero_grad,zero_depth,adam.cluster_bounds,tl_inv_f,tl_ap_r);
            else
                project<false,normal,regularized><<<(count+cluster_size-1)/cluster_size,cluster_size,0,stream>>>(p,nullptr,count,c,timestamp,
                    tiles_x,projected,sizes,spatial_antialiasing,normals,adam.dropout,adam.directional_sh,adam.sh_degree,access,zero_grad,zero_depth,adam.cluster_bounds,tl_inv_f,tl_ap_r);
        };
        const auto projection = [&](auto normal_tag) {
            if (adam.dropout.gaussian_threshold || adam.dropout.sh_threshold || adam.dropout.opacity_scale != 1.f)
                launch_project(normal_tag,std::true_type{});
            else
                launch_project(normal_tag,std::false_type{});
        };
        if (normal_loss) projection(std::true_type{});
        else projection(std::false_type{});
        BLITZ_CUDA(cudaPeekAtLastError());
        BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(scan,scan_bytes,sizes,offsets,count+1,stream));
        if (bounded_depth_order)
            count_intersections<<<1,1,0,stream>>>(offsets,count,depth_bounds);
        else if (consider_wide && !bounded)
            depth_range<true><<<(count+255)/256,256,0,stream>>>(count,projected,sizes,offsets,depth_bounds);
        else
            depth_range<false><<<(count+255)/256,256,0,stream>>>(count,projected,sizes,offsets,depth_bounds);
        BLITZ_CUDA(cudaPeekAtLastError());
        auto bits_for = [](unsigned value) {
            int bits = 0;
            for (; value; value >>= 1)
                ++bits;
            return bits;
        };
        const int tile_bits = bits_for(tiles_x*tiles_y-1);
        int depth = 0;
        unsigned base = 0;
        if (bounded) {
            if (!bounded_depth_order)
                bounded_depth_bits = std::min(31,32-tile_bits);
            intersection_count = capacity;
        } else {
            BLITZ_CUDA(cudaMemcpyAsync(scratch.host_ordering,depth_bounds,sizeof(OrderingInfo),cudaMemcpyDeviceToHost,stream));
        }
        timing.record(RasterTiming::projection, stream);
        if (!bounded) {
            BLITZ_CUDA(cudaStreamSynchronize(stream));
            const auto& ordering = *scratch.host_ordering;
            intersection_count = ordering.intersections;
            if (intersection_count > static_cast<unsigned>(std::numeric_limits<int>::max()-255))
                return cudaErrorMemoryAllocation;
            if (bounded_enabled && rates && intersection_count > scratch.ordering_capacity)
                scratch.ordering_capacity = unsigned(std::min<std::size_t>(maximum_bounded_intersections+1,
                    (intersection_count+intersection_count/16+255) & ~std::size_t(255)));
            if (bounded_enabled && rates && !scratch.ordering_capacity)
                scratch.ordering_capacity = 256;
            depth = bits_for(ordering.maximum-ordering.minimum);
            base = ordering.minimum;
        }
        const auto order_wide = [&]() {
            const int wide_x = (tiles_x+1)/2, wide_y = (tiles_y+1)/2;
            const auto tile_count = std::size_t(tiles_x)*tiles_y;
            const auto wide_count = std::size_t(wide_x)*wide_y;
            const auto coarse_count = scratch.host_ordering->wide_intersections;
            if (!coarse_count || coarse_count >= intersection_count || coarse_count > std::numeric_limits<int>::max()-255)
                return cudaSuccess;
            const bool direct = intersection_count < 1'000'000;
            // Projection counts have already been scanned into offsets.
            auto* coarse_offsets = sizes;
            BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(scan,scan_bytes,coarse_offsets,coarse_offsets,count+1,stream));
            const auto coarse_entries = int(coarse_count);
            uint2* coarse_ranges = nullptr;
            unsigned *fine_counts = nullptr, *fine_ids = nullptr, *quadrant_masks = nullptr;
            BLITZ_CUDA(scratch.acquire(scratch.wide_ranges,temporary.wide_ranges,wide_count,coarse_ranges));
            const int tile_bits = bits_for(unsigned(wide_count-1));
            const int narrow_depth = std::min(depth,32-tile_bits);
            std::size_t fine_scan_bytes = 0;
            if (!direct) {
                BLITZ_CUDA(scratch.acquire(scratch.fine_counts,temporary.fine_counts,tile_count+1,fine_counts));
                BLITZ_CUDA(scratch.acquire(scratch.quadrant_masks,temporary.quadrant_masks,coarse_entries,quadrant_masks));
                BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(nullptr,fine_scan_bytes,fine_counts,fine_counts,int(tile_count+1),stream));
            }
            const unsigned* coarse_ids = nullptr;
            int fine_buffer = 0;
            const auto sort_wide = [&](auto& cached_keys, auto& fallback_keys, int depth_bits) {
                using Key = std::remove_pointer_t<decltype(cached_keys[0].ptr)>;
                Key* coarse_keys[2]{};
                for (int i = 0; i < 2; ++i) {
                    BLITZ_CUDA(scratch.acquire(cached_keys[i],fallback_keys[i],coarse_entries,coarse_keys[i]));
                    BLITZ_CUDA(scratch.acquire(scratch.ids[i],temporary.ids[i],coarse_entries,ids[i]));
                }
                cub::DoubleBuffer<Key> key_buffers(coarse_keys[0],coarse_keys[1]);
                cub::DoubleBuffer<unsigned> id_buffers(ids[0],ids[1]);
                const int end_bit = std::max(1,depth_bits+tile_bits);
                std::size_t sort_bytes = 0;
                BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,key_buffers,id_buffers,
                                                            coarse_entries,0,end_bit,stream));
                BLITZ_CUDA(scratch.acquire(scratch.temp,temporary.temp,std::max(sort_bytes,fine_scan_bytes),sort));
                BLITZ_CUDA(clear(coarse_ranges,wide_count*sizeof(uint2)));
                emit_wide_bins<<<(count+255)/256,256,0,stream>>>(count,wide_x,projected,coarse_offsets,
                    coarse_keys[0],ids[0],base,depth_bits,depth-depth_bits);
                BLITZ_CUDA(cudaPeekAtLastError());
                BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(sort,sort_bytes,key_buffers,id_buffers,
                                                            coarse_entries,0,end_bit,stream));
                coarse_ids = id_buffers.Current();
                fine_buffer = 1-id_buffers.selector;
                if constexpr (std::is_same_v<Key,unsigned>) {
                    if (depth != depth_bits) {
                        refine_depth_and_find_ranges<<<(coarse_entries+255)/256,256,0,stream>>>(
                            coarse_entries,key_buffers.Current(),id_buffers.Current(),projected,coarse_ranges,
                            depth_bits,nullptr);
                        return cudaPeekAtLastError();
                    }
                }
                find_ranges<<<(coarse_entries+255)/256,256,0,stream>>>(coarse_entries,key_buffers.Current(),
                                                                      coarse_ranges,depth_bits);
                return cudaPeekAtLastError();
            };
            if (depth-narrow_depth <= 8)
                BLITZ_CUDA(sort_wide(scratch.short_keys,temporary.short_keys,narrow_depth));
            else
                BLITZ_CUDA(sort_wide(scratch.keys,temporary.keys,depth));
            const dim3 wide_grid(wide_x,wide_y);
            if (direct) {
                BLITZ_CUDA(scratch.acquire(scratch.ids[fine_buffer],temporary.ids[fine_buffer],4*coarse_count,fine_ids));
                expand_wide_bins_direct<<<wide_grid,128,0,stream>>>(projected,coarse_ids,coarse_ranges,
                                                                    ranges,fine_ids,tiles_x,tiles_y);
                BLITZ_CUDA(cudaPeekAtLastError());
                wide_slots = 4*coarse_count;
                sorted_ids = fine_ids;
                return cudaSuccess;
            }
            BLITZ_CUDA(clear(fine_counts+tile_count,sizeof(unsigned)));
            count_wide_quadrants<<<wide_grid,128,0,stream>>>(projected,coarse_ids,coarse_ranges,
                                                              fine_counts,quadrant_masks,tiles_x,tiles_y);
            BLITZ_CUDA(cudaPeekAtLastError());
            BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(sort,fine_scan_bytes,fine_counts,fine_counts,int(tile_count+1),stream));
            // The other radix buffer no longer holds live IDs and can take the fine output.
            // wide_fine_mask uses the exact same tile_overlaps predicate as project(), so
            // total expanded entries equal intersection_count without a blocking D2H sync.
            BLITZ_CUDA(scratch.acquire(scratch.ids[fine_buffer],temporary.ids[fine_buffer],
                                        intersection_count,fine_ids));
            expand_wide_bins<<<wide_grid,128,0,stream>>>(coarse_ids,coarse_ranges,fine_counts,
                                                          quadrant_masks,ranges,fine_ids,tiles_x,tiles_y);
            BLITZ_CUDA(cudaPeekAtLastError());
            sorted_ids = fine_ids;
            return cudaSuccess;
        };
        if (consider_wide && !bounded && intersection_count) {
            const auto coarse_count = scratch.host_ordering->wide_intersections;
            const bool dense_tiles = intersection_count >= 1'000'000 && intersection_count >= 2*rows;
            const bool overlap_savings = intersection_count >= 32'768 && coarse_count <= intersection_count/2;
            // Direct expansion avoids the extra scan and readback on moderately large lists.
            const bool direct_overlap = intersection_count >= 131'072 && intersection_count < 1'000'000 &&
                intersection_count >= 4*rows && coarse_count <= intersection_count*2/3;
            if (dense_tiles || overlap_savings || direct_overlap || wide_tile_override == 1)
                BLITZ_CUDA(order_wide());
        }
        if (const auto entries = sorted_ids ? 0 : static_cast<int>(intersection_count)) {
            for (int i = 0; i < 2; ++i)
                BLITZ_CUDA(scratch.acquire(scratch.ids[i],temporary.ids[i],
                                            bounded_depth_order ? std::max(count,entries) : entries,ids[i]));
            const auto order = [&](auto& cache, auto& fallback, int depth_bits, int depth_shift = 0) {
                using Key = std::remove_pointer_t<decltype(cache[0].ptr)>;
                Key* keys[2]{};
                cudaError_t status;
                for (int i = 0; i < 2; ++i) {
                    status = scratch.acquire(cache[i],fallback[i],entries,keys[i]);
                    if (status != cudaSuccess) return status;
                }
                cub::DoubleBuffer<Key> key_buffers(keys[0],keys[1]);
                cub::DoubleBuffer<unsigned> id_buffers(ids[0],ids[1]);
                std::size_t sort_bytes = 0;
                const int end_bit = bounded ? 32 : std::max(1,depth_bits+tile_bits);
                status = cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,key_buffers,id_buffers,
                                                        entries,0,end_bit,stream);
                if (status != cudaSuccess) return status;
                status = scratch.acquire(scratch.temp,temporary.temp,sort_bytes,sort);
                if (status != cudaSuccess) return status;
                if constexpr (std::is_same_v<Key,unsigned>) {
                    if (bounded) {
                        pad_order<<<(entries+255)/256,256,0,stream>>>(depth_bounds,entries,depth_bits,keys[0],ids[0]);
                        status = cudaPeekAtLastError();
                        if (status != cudaSuccess) return status;
                    }
                }
                intersections<<<(count+255)/256,256,0,stream>>>(count,tiles_x,projected,offsets,
                    keys[0],ids[0],base,depth_bits,depth_shift,bounded ? depth_bounds : nullptr,entries);
                status = cudaPeekAtLastError();
                if (status != cudaSuccess) return status;
                status = cub::DeviceRadixSort::SortPairs(sort,sort_bytes,key_buffers,id_buffers,
                                                        entries,0,end_bit,stream);
                if (status != cudaSuccess) return status;
                sorted_ids = id_buffers.Current();
                if constexpr (std::is_same_v<Key,unsigned>) {
                    if (depth_shift || bounded) {
                        refine_depth_and_find_ranges<<<(entries+255)/256,256,0,stream>>>(entries,key_buffers.Current(),
                            id_buffers.Current(),projected,ranges,depth_bits,bounded ? depth_bounds : nullptr);
                        return cudaPeekAtLastError();
                    }
                }
                find_ranges<<<(entries+255)/256,256,0,stream>>>(entries,key_buffers.Current(),ranges,depth_bits);
                return cudaPeekAtLastError();
            };
            const unsigned visible_count = bounded ? unsigned(count) : scratch.host_ordering->visible;
            const bool compact_visible = !bounded_depth_order && !bounded && visible_count > 0 && visible_count < unsigned(count);
            const int depth_sort_count = compact_visible ? int(visible_count) : count;
            const int narrow_depth_check = std::min(depth,std::min(31,32-tile_bits));
            const int omitted_check = depth-narrow_depth_check;
            const bool depth_first = depth_first_override < 0
                ? (entries >= 500'000 && depth_sort_count > 0 && entries >= depth_sort_count &&
                   (std::size_t(entries) >= 2*std::size_t(depth_sort_count) || omitted_check > 8))
                : depth_first_override == 1;
            if (bounded_depth_order || (!bounded && depth_first && entries >= depth_sort_count)) {
                const int depth_order_bits = bounded_depth_order ? 31 : std::max(1,depth);
                const unsigned sentinel = unsigned(tiles_x)*tiles_y;
                const int bin_order_bits = std::max(1,bounded_depth_order ? bits_for(sentinel) : tile_bits);
                // The first stable sort establishes exact depth and row order.
                // Only the macro-tile bits are needed in the second stable sort.
                // Reuse the depth key storage for the tile sort. The two key types
                // are used in sequence, after the depth permutation is complete.
                const auto order_tiles = [&](auto tile_key) {
                    using TileKey = decltype(tile_key);
                    constexpr std::size_t keys_per_word = sizeof(unsigned)/sizeof(TileKey);
                    const auto key_words = std::max(std::size_t(depth_sort_count),(std::size_t(entries)+keys_per_word-1)/keys_per_word);
                    unsigned* key_storage[2]{};
                    for (int i = 0; i < 2; ++i)
                        BLITZ_CUDA(scratch.acquire(scratch.short_keys[i],temporary.short_keys[i],key_words,key_storage[i]));
                    cub::DoubleBuffer<unsigned> depth_keys(key_storage[0],key_storage[1]);
                    cub::DoubleBuffer<unsigned> depth_rows(ids[0],ids[1]);
                    cub::DoubleBuffer<TileKey> tile_buffers(reinterpret_cast<TileKey*>(key_storage[0]),
                                                            reinterpret_cast<TileKey*>(key_storage[1]));
                    cub::DoubleBuffer<unsigned> tile_rows(ids[1],ids[0]);
                    std::size_t depth_bytes = 0, tile_bytes = 0;
                    BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(nullptr,depth_bytes,depth_keys,depth_rows,depth_sort_count,0,
                                                               depth_order_bits,stream));
                    BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(nullptr,tile_bytes,tile_buffers,tile_rows,entries,0,
                                                               bin_order_bits,stream));
                    BLITZ_CUDA(scratch.acquire(scratch.temp,temporary.temp,
                                                std::max({scan_bytes,depth_bytes,tile_bytes}),sort));
                    if (compact_visible)
                        compact_visible_depth_keys<<<(count+255)/256,256,0,stream>>>(count,projected,offsets,base,key_storage[0],ids[0],depth_bounds);
                    else
                        depth_order_keys<<<(count+255)/256,256,0,stream>>>(count,projected,offsets,base,key_storage[0],ids[0]);
                    BLITZ_CUDA(cudaPeekAtLastError());
                    BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(sort,depth_bytes,depth_keys,depth_rows,depth_sort_count,0,
                                                               depth_order_bits,stream));
                    depth_order_sizes<<<(depth_sort_count+256)/256,256,0,stream>>>(depth_sort_count,depth_rows.Current(),offsets,sizes);
                    BLITZ_CUDA(cudaPeekAtLastError());
                    BLITZ_CUDA(cub::DeviceScan::ExclusiveSum(sort,scan_bytes,sizes,sizes,depth_sort_count+1,stream));
                    // Emit into the ID buffer that does not contain the depth permutation.
                    const int output = depth_rows.Current() == ids[0] ? 1 : 0;
                    tile_rows = cub::DoubleBuffer<unsigned>(ids[output],ids[1-output]);
                    const auto* bounded_order = bounded_depth_order ? depth_bounds : nullptr;
                    if (bounded_order) {
                        pad_tile_order<<<(entries+255)/256,256,0,stream>>>(bounded_order,entries,sentinel,
                            tile_buffers.Current(),ids[output]);
                        BLITZ_CUDA(cudaPeekAtLastError());
                    }
                    intersections<TileKey,true><<<(depth_sort_count+255)/256,256,0,stream>>>(depth_sort_count,tiles_x,projected,sizes,
                        tile_buffers.Current(),ids[output],0,0,0,bounded_order,entries,depth_rows.Current());
                    BLITZ_CUDA(cudaPeekAtLastError());
                    BLITZ_CUDA(cub::DeviceRadixSort::SortPairs(sort,tile_bytes,tile_buffers,tile_rows,entries,0,
                                                               bin_order_bits,stream));
                    sorted_ids = tile_rows.Current();
                    find_ranges<<<(entries+255)/256,256,0,stream>>>(entries,tile_buffers.Current(),ranges,0,bounded_order);
                    BLITZ_CUDA(cudaPeekAtLastError());
                    mask_fine_tiles<<<dim3(tiles_x,tiles_y),128,0,stream>>>(projected,tile_rows.Current(),ranges);
                    return cudaPeekAtLastError();
                };
                if (bin_order_bits <= 16)
                    BLITZ_CUDA(order_tiles(std::uint16_t{}));
                else
                    BLITZ_CUDA(order_tiles(unsigned{}));
            } else {
                const int narrow_depth = std::min(depth,std::min(31,32-tile_bits));
                const int omitted = depth-narrow_depth;
                if (bounded) {
                    BLITZ_CUDA(order(scratch.short_keys,temporary.short_keys,bounded_depth_bits));
                } else if (omitted <= 8) {
                    BLITZ_CUDA(order(scratch.short_keys,temporary.short_keys,narrow_depth,omitted));
                } else {
                    BLITZ_CUDA(order(scratch.keys,temporary.keys,depth));
                }
            }
        }
        if (bounded)
            BLITZ_CUDA(cudaMemcpyAsync(scratch.host_ordering,depth_bounds,sizeof(OrderingInfo),cudaMemcpyDeviceToHost,stream));
    }
    if (!count) timing.record(RasterTiming::projection, stream);
    timing.record(RasterTiming::ordering, stream);
    const dim3 tiles((c.width+tile-1)/tile,(c.height+tile-1)/tile), threads(tile,tile);
    const int paired_blocks = (tiles.x*tiles.y+paired_warps_per_block-1)/paired_warps_per_block;
    if constexpr (!training) {
        if (rgb)
            forward_pairs<false><<<paired_blocks,32*paired_warps_per_block,0,stream>>>(c.width,c.height,
                projected,sorted_ids,ranges,rgb,nullptr,nullptr,nullptr);
        if (out_depth)
            blend_median_depth<<<tiles,threads,0,stream>>>(c.width,c.height,projected,sorted_ids,ranges,out_depth);
    } else if (ssim_weight > 0 || photo || surface_loss || sensitivity) {
        const int pixels = c.width*c.height, channels = pixels*3;
        const int stride = c.width*3;
        const dim3 loss_tiles((c.width+loss_w-1)/loss_w,(c.height+loss_h-1)/loss_h,3);
        unsigned* stops = nullptr;
        unsigned* masks = nullptr;
        const auto mask_bins = wide_slots ? 4*std::size_t((tiles_x+1)/2)*((tiles_y+1)/2) : std::size_t(tiles_x)*tiles_y;
        const auto mask_count = 4*(mask_bins+((wide_slots ? wide_slots : intersection_count)+31)/32);
        BLITZ_CUDA(scratch.acquire(scratch.contribution_masks,temporary.contribution_masks,mask_count,masks));
        float *image_gradient = nullptr, *transmission = nullptr;
        std::byte* coefficients = nullptr;
        static const bool fp32_image_loss = std::getenv("BLITZ_FP32_IMAGE_LOSS") != nullptr;
        const bool compact_coefficients = rates && ssim_weight > 0 && !fp32_image_loss;
        const auto coefficient_bytes = compact_coefficients ? sizeof(__half) : sizeof(float);
        BLITZ_CUDA(scratch.acquire(scratch.pixel_stops,temporary.pixel_stops,pixels,stops));
        BLITZ_CUDA(scratch.acquire(scratch.transmission,temporary.transmission,pixels,transmission));
        BLITZ_CUDA(scratch.acquire(scratch.image_gradient,temporary.image_gradient,channels,image_gradient));
        if (!sensitivity)
            BLITZ_CUDA(scratch.acquire(scratch.coefficients,temporary.coefficients,
                                        std::size_t(channels)*3*coefficient_bytes,coefficients));
        PixelMoments* moments = nullptr;
        NormalMoments* normal_moments = nullptr;
        if (depth_rgb_loss) {
            distortion.depth /= pixels;
            distortion.rgb /= channels;
            BLITZ_CUDA(scratch.acquire(scratch.image_moments,temporary.image_moments,pixels,moments));
            if (need_depth_grad && sensitivity)
                BLITZ_CUDA(clear(depth_gradient,rows*sizeof(float)));
        }
        if (normal_loss) {
            distortion.normal /= channels;
            BLITZ_CUDA(scratch.acquire(scratch.normal_moments,temporary.normal_moments,pixels,normal_moments));
            BLITZ_CUDA(scratch.acquire(scratch.normal_gradient,temporary.normal_gradient,rows,normal_gradient));
            BLITZ_CUDA(clear(normal_gradient,rows*sizeof(Vec)));
        }
        const auto launch_forward = [&](auto moments_tag, auto normal_tag, auto geom_tag) {
            forward_pairs<true,decltype(moments_tag)::value,decltype(normal_tag)::value,decltype(geom_tag)::value>
                <<<paired_blocks,32*paired_warps_per_block,0,stream>>>(c.width,c.height,projected,sorted_ids,ranges,
                    rgb,stops,transmission,masks,moments,distortion,loss,normals,normal_moments,wide_slots != 0,geometry_loss);
        };
        if (depth_rgb_loss && normal_loss) {
            if (geometry_loss) launch_forward(std::true_type{},std::true_type{},std::true_type{});
            else launch_forward(std::true_type{},std::true_type{},std::false_type{});
        } else if (depth_rgb_loss) {
            if (geometry_loss) launch_forward(std::true_type{},std::false_type{},std::true_type{});
            else launch_forward(std::true_type{},std::false_type{},std::false_type{});
        } else if (normal_loss) launch_forward(std::false_type{},std::true_type{},std::false_type{});
        else launch_forward(std::false_type{},std::false_type{},std::false_type{});
        BLITZ_CUDA(cudaPeekAtLastError());
        timing.record(RasterTiming::forward, stream);
        float* calibrated = rgb;
        if (photo) {
            BLITZ_CUDA(scratch.acquire(scratch.photo_rgb,temporary.photo_rgb,channels,calibrated));
            BLITZ_CUDA(ppisp_apply(*photo,rgb,calibrated,c.width,c.height,stream));
        }
        const auto launch_image_loss = [&](auto mask_tag, const auto* reference, auto* derivatives) {
            constexpr bool masked = decltype(mask_tag)::value;
            similarity_tiles<masked><<<loss_tiles,loss_threads,0,stream>>>(
                stride,c.height,calibrated,reference,ssim_weight,derivatives,loss,validity);
            BLITZ_CUDA(cudaPeekAtLastError());
            similarity_adjoint_tiles<masked><<<loss_tiles,loss_threads,0,stream>>>(
                stride,c.height,calibrated,reference,derivatives,ssim_weight,image_gradient,validity);
            return cudaPeekAtLastError();
        };
        const auto image_loss = [&](auto mask_tag, const auto* reference) {
            if (compact_coefficients)
                return launch_image_loss(mask_tag,reference,reinterpret_cast<__half*>(coefficients));
            return launch_image_loss(mask_tag,reference,reinterpret_cast<float*>(coefficients));
        };
        if (sensitivity) {
            unit_rgb_adjoint<<<(channels+255)/256,256,0,stream>>>(image_gradient,channels,validity.pixels);
            BLITZ_CUDA(cudaPeekAtLastError());
        } else if (target_bytes) {
            if (validity.pixels)
                BLITZ_CUDA(image_loss(std::true_type{},target_bytes));
            else
                BLITZ_CUDA(image_loss(std::false_type{},target_bytes));
        } else if (validity.pixels) {
            BLITZ_CUDA(image_loss(std::true_type{},target));
        } else {
            BLITZ_CUDA(image_loss(std::false_type{},target));
        }
        if (photo) {
            BLITZ_CUDA(ppisp_adjoint(*photo,rgb,image_gradient,calibrated,c.width,c.height,stream));
            image_gradient = calibrated;
        }
        float4* geometry_adjoints = nullptr;
        GeometryTotals* geometry_totals = nullptr;
        Vec* normal_adjoints = nullptr;
        if (geometry_loss) {
            BLITZ_CUDA(scratch.acquire(scratch.geometry_adjoints,temporary.geometry_adjoints,pixels,geometry_adjoints));
            BLITZ_CUDA(scratch.acquire(scratch.geometry_totals,temporary.geometry_totals,1,geometry_totals));
            BLITZ_CUDA(clear(geometry_totals,sizeof(GeometryTotals)));
            measure_geometry<<<(pixels+255)/256,256,0,stream>>>(
                moments,transmission,pixels,geometry,validity,geometry_adjoints,geometry_totals);
            BLITZ_CUDA(cudaPeekAtLastError());
            if (orientation_supervision) {
                BLITZ_CUDA(scratch.acquire(scratch.normal_adjoints,temporary.normal_adjoints,pixels,normal_adjoints));
                measure_normals<true><<<(pixels+255)/256,256,0,stream>>>(
                    c,moments,transmission,geometry,validity,geometry_adjoints,geometry_totals,normal_moments,normal_adjoints);
                BLITZ_CUDA(cudaPeekAtLastError());
            } else if (geometry.normal_weight) {
                measure_normals<false><<<(pixels+255)/256,256,0,stream>>>(
                    c,moments,transmission,geometry,validity,geometry_adjoints,geometry_totals);
                BLITZ_CUDA(cudaPeekAtLastError());
            }
            if (loss) {
                sum_geometry_loss<<<1,1,0,stream>>>(geometry_totals,geometry,loss);
                BLITZ_CUDA(cudaPeekAtLastError());
            }
        }
        timing.record(RasterTiming::image_loss, stream);
        const auto launch_backward = [&](auto moments_tag, auto normal_tag, auto geom_tag) {
            backward_suffix<decltype(moments_tag)::value,decltype(normal_tag)::value,decltype(geom_tag)::value>
                <<<dim3(tiles_x,tiles_y),32*paired_warps_per_block,0,stream>>>(c.width,c.height,projected,sorted_ids,ranges,
                    image_gradient,stops,transmission,masks,projected_grad,rgb,moments,depth_gradient,distortion,
                    normals,normal_moments,normal_gradient,wide_slots != 0,geometry_adjoints,geometry_totals,geometry,normal_adjoints);
        };
        if (depth_rgb_loss && normal_loss) {
            if (geometry_loss) launch_backward(std::true_type{},std::true_type{},std::true_type{});
            else launch_backward(std::true_type{},std::true_type{},std::false_type{});
        } else if (depth_rgb_loss) {
            if (geometry_loss) launch_backward(std::true_type{},std::false_type{},std::true_type{});
            else launch_backward(std::true_type{},std::false_type{},std::false_type{});
        } else if (normal_loss) launch_backward(std::false_type{},std::true_type{},std::false_type{});
        else launch_backward(std::false_type{},std::false_type{},std::false_type{});
    } else if (validity.pixels) {
        blend<training,true><<<tiles,threads,0,stream>>>(c.width,c.height,
            projected,sorted_ids,ranges,rgb,target,projected_grad,loss,validity);
    } else {
        blend<training><<<tiles,threads,0,stream>>>(c.width,c.height,
            projected,sorted_ids,ranges,rgb,target,projected_grad,loss);
    }
    BLITZ_CUDA(cudaPeekAtLastError());
    timing.record(RasterTiming::backward, stream);
    bool initialized_cached_bias = false;
    if (training && count && sensitivity) {
        accumulate_sensitivity<<<(count+255)/256,256,0,stream>>>(p,count,projected,projected_grad,sensitivity);
        BLITZ_CUDA(cudaPeekAtLastError());
    } else if (training && count) {
        constexpr int pullback_threads = 128;
        const int pullback_blocks = (count+pullback_threads-1)/pullback_threads;
        const auto dispatch_pullback = [&](auto normal_tag) {
            constexpr bool normal = decltype(normal_tag)::value;
            if (rates) {
                AdamCorrection* bias = nullptr;
                BLITZ_CUDA(scratch.acquire(scratch.adam_biases,temporary.adam_biases,adam_bias_count,bias));
                if (!scratch.adam_bias_ready || bias != scratch.adam_biases.ptr) {
                    populate_adam_biases<<<(adam_bias_count+127)/128,128,0,stream>>>(bias);
                    BLITZ_CUDA(cudaPeekAtLastError());
                    initialized_cached_bias = bias == scratch.adam_biases.ptr;
                }
                if (bounded) {
                    const auto launch_guarded = [&](auto packing, auto paging, auto motion) {
                        pullback<true,false,decltype(packing)::value,decltype(paging)::value,
                                 false,false,decltype(motion)::value,true><<<pullback_blocks,pullback_threads,0,stream>>>(
                            p,count,c,timestamp,offsets,projected,projected_grad,nullptr,visibility,adam,rates,bias,
                            gradient_fields,nullptr,nullptr,nullptr,depth_bounds,int(capacity),bounded_depth_bits);
                    };
                    const auto storage = [&](auto motion) {
                        if (adam.cached_moments)
                            launch_guarded(std::true_type{},std::true_type{},motion);
                        else if (adam.packed_moments)
                            launch_guarded(std::true_type{},std::false_type{},motion);
                        else
                            launch_guarded(std::false_type{},std::false_type{},motion);
                    };
                    if (adam.velocity_constraints.maximum_scale > 0.f)
                        storage(std::true_type{});
                    else
                        storage(std::false_type{});
                    return cudaPeekAtLastError();
                }
                const auto launch = [&](auto recording, auto packing, auto paging, auto normal_mode, auto motion) {
                    constexpr bool record = decltype(recording)::value;
                    constexpr bool packed = decltype(packing)::value;
                    constexpr bool paged = decltype(paging)::value;
                    constexpr bool motion_normalized = decltype(motion)::value;
                    constexpr bool with_normals = decltype(normal_mode)::value;
                    if (adam.scale_observations)
                        pullback<true,record,packed,paged,true,with_normals,motion_normalized><<<pullback_blocks,pullback_threads,0,stream>>>(
                            p,count,c,timestamp,offsets,projected,projected_grad,gradient,visibility,adam,rates,bias,gradient_fields,
                            depth_gradient,normals,normal_gradient);
                    else
                        pullback<true,record,packed,paged,false,with_normals,motion_normalized><<<pullback_blocks,pullback_threads,0,stream>>>(
                            p,count,c,timestamp,offsets,projected,projected_grad,gradient,visibility,adam,rates,bias,gradient_fields,
                            depth_gradient,normals,normal_gradient);
                };
                const auto by_storage = [&](auto recording, auto motion) {
                    if (adam.cached_moments)
                        launch(recording,std::true_type{},std::true_type{},normal_tag,motion);
                    else if (adam.packed_moments)
                        launch(recording,std::true_type{},std::false_type{},normal_tag,motion);
                    else
                        launch(recording,std::false_type{},std::false_type{},normal_tag,motion);
                };
                const auto by_recording = [&](auto motion) {
                    if (gradient)
                        by_storage(std::true_type{},motion);
                    else
                        by_storage(std::false_type{},motion);
                };
                if (adam.velocity_constraints.maximum_scale > 0.f)
                    by_recording(std::true_type{});
                else
                    by_recording(std::false_type{});
            } else {
                pullback<false,true,false,false,false,normal><<<pullback_blocks,pullback_threads,0,stream>>>(p,count,c,timestamp,offsets,projected,projected_grad,
                                                                gradient,visibility,adam,nullptr,nullptr,gradient_fields,depth_gradient,normals,normal_gradient);
            }
            return cudaPeekAtLastError();
        };
        if (normal_loss)
            BLITZ_CUDA(dispatch_pullback(std::true_type{}));
        else
            BLITZ_CUDA(dispatch_pullback(std::false_type{}));
    }
#undef BLITZ_CUDA
    timing.record(RasterTiming::pullback, stream);
    if (submit == TrainingSubmit::queued && !stream && !bounded && !profile &&
        !scratch.spilled && !initialized_cached_bias)
        return cudaSuccess;
    const auto status = cudaStreamSynchronize(stream);
    if (status == cudaSuccess) {
        scratch.adam_bias_ready |= initialized_cached_bias;
        if (bounded) {
            const auto& result = *scratch.host_ordering;
            const auto total = result.intersections;
            const auto largest_difference = (1ull << (bounded_depth_bits+8))-1;
            if (total > capacity || (bounded_depth_bits && total && result.maximum-result.minimum > largest_difference)) {
                if (profile)
                    std::fprintf(stderr,"Bounded ordering retry: %llu intersections, capacity %u\n",total,capacity);
                return raster<training>(p,rows,c,timestamp,target,rgb,gradient,visibility,loss,stream,
                    ssim_weight,adam,rates,spatial_antialiasing,gradient_output,false,photo,submit,distortion,validity,sensitivity,target_bytes,geometry);
            }
            intersection_count = total;
        }
        timing.report(rows,c.width,c.height,intersection_count,scratch.retained,scratch.spilled,wide_slots);
    }
    return status;
}

}

cudaError_t raster_pruning_sensitivity(const float* p, std::size_t rows, const Camera& camera, float time,
                                       float* rgb, PruningSensitivity* scores, RgbValidity validity,
                                       bool spatial_antialiasing, unsigned short* bf16_sh, bool directional_sh, int sh_degree) {
    if (!scores || sh_degree < 1 || sh_degree > max_sh_degree)
        return cudaErrorInvalidValue;
    AdamState appearance{};
    appearance.bf16_sh = bf16_sh;
    appearance.directional_sh = directional_sh;
    appearance.sh_degree = sh_degree;
    appearance.fields = parameters_for_sh(sh_degree);
    return raster<true>(p,rows,camera,time,nullptr,rgb,nullptr,nullptr,nullptr,nullptr,
                        0.f,appearance,nullptr,spatial_antialiasing,GradientOutput::full,false,
                        nullptr,TrainingSubmit::synchronous,{},validity,scores);
}

cudaError_t raster_forward(const float* p, std::size_t rows, const Camera& c, float t,
                           float* rgb, cudaStream_t stream, bool spatial_antialiasing, unsigned short* bf16_sh,
                           bool directional_sh, int sh_degree, const ClusterBounds* cluster_bounds) {
    if (sh_degree < 1 || sh_degree > max_sh_degree)
        return cudaErrorInvalidValue;
    AdamState appearance{};
    appearance.bf16_sh = bf16_sh;
    appearance.directional_sh = directional_sh;
    appearance.sh_degree = sh_degree;
    appearance.cluster_bounds = cluster_bounds;
    return raster<false>(p,rows,c,t,nullptr,rgb,nullptr,nullptr,nullptr,stream,0.f,appearance,nullptr,
                         spatial_antialiasing);
}

cudaError_t raster_forward_depth(const float* p, std::size_t rows, const Camera& c, float t,
                                 float* depth_out, cudaStream_t stream, bool spatial_antialiasing, unsigned short* bf16_sh,
                                 bool directional_sh, int sh_degree, const ClusterBounds* cluster_bounds) {
    if (sh_degree < 1 || sh_degree > max_sh_degree || !depth_out)
        return cudaErrorInvalidValue;
    AdamState appearance{};
    appearance.bf16_sh = bf16_sh;
    appearance.directional_sh = directional_sh;
    appearance.sh_degree = sh_degree;
    appearance.cluster_bounds = cluster_bounds;
    return raster<false>(p,rows,c,t,nullptr,nullptr,nullptr,nullptr,nullptr,stream,0.f,appearance,nullptr,
                         spatial_antialiasing,GradientOutput::full,true,nullptr,TrainingSubmit::synchronous,
                         {},{},nullptr,nullptr,{},nullptr,depth_out);
}

cudaError_t raster_forward_thin_lens(const float* p, std::size_t rows, const Camera& c, float t,
                                     float focus, float aperture_radius,
                                     const ThinLensSample* samples, int sample_count,
                                     float* rgb, cudaStream_t stream, bool spatial_antialiasing,
                                     unsigned short* bf16_sh, bool directional_sh, int sh_degree,
                                     const ClusterBounds* cluster_bounds) {
    if (sh_degree < 1 || sh_degree > max_sh_degree || !samples || sample_count < 1 || sample_count > max_thin_lens_samples)
        return cudaErrorInvalidValue;
    AdamState appearance{};
    appearance.bf16_sh = bf16_sh;
    appearance.directional_sh = directional_sh;
    appearance.sh_degree = sh_degree;
    appearance.cluster_bounds = cluster_bounds;
    ThinLensConfig tl{};
    tl.inv_focus = 1.f / std::max(focus, 1e-5f);
    tl.aperture_radius = std::max(0.f, aperture_radius);
    return raster<false>(p,rows,c,t,nullptr,rgb,nullptr,nullptr,nullptr,stream,0.f,appearance,nullptr,
                         spatial_antialiasing,GradientOutput::full,true,nullptr,TrainingSubmit::synchronous,
                         {},{},nullptr,nullptr,{},&tl);
}

template<class Target>
__global__ void l1_rgb_adjoint(const float* rgb, const Target* target, std::size_t channels,
                               RgbValidity validity, float* gradient, float* loss) {
    const auto id = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    float error = 0;
    if (id < channels) {
        const bool keep = !validity.pixels || (validity.pixels[id/3]&valid_rgb);
        const float inverse = validity.pixels ? validity.inverse_rgb : 1.f/channels;
        const float delta = rgb[id]-target_channel(target,id);
        gradient[id] = keep ? ((delta > 0)-(delta < 0))*inverse : 0.f;
        if (keep)
            error = fabsf(delta)*inverse;
    }
    if (loss)
        sum_loss<256>(error,threadIdx.x,loss);
}

cudaError_t rgb_loss_adjoint(const Camera& camera, const float* rgb, const float* target,
                            float ssim_weight, RgbValidity validity, void* coefficients,
                            float* gradient, float* loss, const unsigned char* target_bytes) {
    if (!rgb || !gradient || (!target && !target_bytes) || camera.width < 1 || camera.height < 1 ||
        !(ssim_weight >= 0.f && ssim_weight <= 1.f) || (ssim_weight > 0.f && !coefficients))
        return cudaErrorInvalidValue;
    if (loss) {
        const auto result = cudaMemsetAsync(loss,0,sizeof(float));
        if (result != cudaSuccess)
            return result;
    }
    const auto stride = camera.width*3;
    const auto launch = [&](const auto* reference) {
        if (ssim_weight == 0.f) {
            const auto channels = std::size_t(stride)*camera.height;
            l1_rgb_adjoint<<<(channels+255)/256,256>>>(rgb,reference,channels,validity,gradient,loss);
            return cudaPeekAtLastError();
        }
        const auto similarity = [&](auto masked) {
            constexpr bool use_mask = decltype(masked)::value;
            const dim3 tiles((camera.width+loss_w-1)/loss_w,(camera.height+loss_h-1)/loss_h,3);
            auto* scratch = static_cast<__half*>(coefficients);
            similarity_tiles<use_mask><<<tiles,loss_threads>>>(stride,camera.height,rgb,reference,ssim_weight,
                                                               scratch,loss,validity);
            const auto status = cudaPeekAtLastError();
            if (status != cudaSuccess)
                return status;
            similarity_adjoint_tiles<use_mask><<<tiles,loss_threads>>>(stride,camera.height,rgb,reference,scratch,
                                                                       ssim_weight,gradient,validity);
            return cudaPeekAtLastError();
        };
        return validity.pixels ? similarity(std::true_type{}) : similarity(std::false_type{});
    };
    return target_bytes ? launch(target_bytes) : launch(target);
}

__device__ __forceinline__ int float_to_ordered_int(float f) {
    const int bits = __float_as_int(f);
    return bits >= 0 ? bits : (bits ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int bits) {
    return __int_as_float(bits >= 0 ? bits : (bits ^ 0x7fffffff));
}

__device__ __forceinline__ unsigned expand_bits_10_gpu(unsigned v) {
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8))  & 0x0300F00Fu;
    v = (v | (v << 4))  & 0x030C30C3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

__global__ void morton_bounds_kernel(const float* p, int count, int* bounds) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    float lx = CUDART_INF_F, ly = CUDART_INF_F, lz = CUDART_INF_F, lt = CUDART_INF_F;
    float hx = -CUDART_INF_F, hy = -CUDART_INF_F, hz = -CUDART_INF_F, ht = -CUDART_INF_F;
    if (id < count) {
        lx = hx = p[std::size_t(x)*count + id];
        ly = hy = p[std::size_t(y)*count + id];
        lz = hz = p[std::size_t(z)*count + id];
        lt = ht = p[std::size_t(time)*count + id];
    }
    constexpr unsigned full = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        lx = fminf(lx, __shfl_down_sync(full, lx, offset));
        ly = fminf(ly, __shfl_down_sync(full, ly, offset));
        lz = fminf(lz, __shfl_down_sync(full, lz, offset));
        lt = fminf(lt, __shfl_down_sync(full, lt, offset));
        hx = fmaxf(hx, __shfl_down_sync(full, hx, offset));
        hy = fmaxf(hy, __shfl_down_sync(full, hy, offset));
        hz = fmaxf(hz, __shfl_down_sync(full, hz, offset));
        ht = fmaxf(ht, __shfl_down_sync(full, ht, offset));
    }
    if ((threadIdx.x & 31) == 0 && lx <= hx) {
        atomicMin(bounds + 0, float_to_ordered_int(lx));
        atomicMin(bounds + 1, float_to_ordered_int(ly));
        atomicMin(bounds + 2, float_to_ordered_int(lz));
        atomicMin(bounds + 3, float_to_ordered_int(lt));
        atomicMax(bounds + 4, float_to_ordered_int(hx));
        atomicMax(bounds + 5, float_to_ordered_int(hy));
        atomicMax(bounds + 6, float_to_ordered_int(hz));
        atomicMax(bounds + 7, float_to_ordered_int(ht));
    }
}

__global__ void morton_keys_kernel(const float* p, int count, const int* bounds, unsigned* keys, unsigned* indices) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    const float min_x = ordered_int_to_float(bounds[0]), max_x = ordered_int_to_float(bounds[4]);
    const float min_y = ordered_int_to_float(bounds[1]), max_y = ordered_int_to_float(bounds[5]);
    const float min_z = ordered_int_to_float(bounds[2]), max_z = ordered_int_to_float(bounds[6]);
    const float min_t = ordered_int_to_float(bounds[3]), max_t = ordered_int_to_float(bounds[7]);
    const float inv_x = max_x > min_x ? 255.f / (max_x - min_x) : 0.f;
    const float inv_y = max_y > min_y ? 255.f / (max_y - min_y) : 0.f;
    const float inv_z = max_z > min_z ? 255.f / (max_z - min_z) : 0.f;
    const float inv_t = max_t > min_t ? 255.f / (max_t - min_t) : 0.f;
    const unsigned qx = unsigned(fminf(fmaxf((p[std::size_t(x)*count + id] - min_x) * inv_x, 0.f), 255.f));
    const unsigned qy = unsigned(fminf(fmaxf((p[std::size_t(y)*count + id] - min_y) * inv_y, 0.f), 255.f));
    const unsigned qz = unsigned(fminf(fmaxf((p[std::size_t(z)*count + id] - min_z) * inv_z, 0.f), 255.f));
    const float sigma_t = expf(fminf(fmaxf(p[std::size_t(log_width)*count + id], -16.f), 8.f));
    // Separate long-lived/static Gaussians (sigma_t >= 0.35) from short-lived dynamic Gaussians
    // so static Gaussians never widen dynamic clusters' [t_min, t_max] bounds, and static clusters
    // pack purely by 3D spatial Morton code for tighter frustum culling.
    const unsigned is_static = (sigma_t >= 0.35f) ? 1u : 0u;
    const unsigned qt = is_static ? 0u : unsigned(fminf(fmaxf((p[std::size_t(time)*count + id] - min_t) * inv_t, 0.f), 127.f));
    const unsigned m3 = expand_bits_10_gpu(qx) | (expand_bits_10_gpu(qy) << 1) | (expand_bits_10_gpu(qz) << 2);
    keys[id] = (is_static << 31) | (qt << 24) | (m3 & 0x00FFFFFFu);
    indices[id] = unsigned(id);
}

cudaError_t build_cluster_bounds(const float* values, std::size_t rows, ClusterBounds* bounds,
                                 float spatial_margin, float temporal_margin, cudaStream_t stream,
                                 const int* row_order) {
    if (!rows)
        return cudaSuccess;
    if (!values || !bounds || rows > std::size_t(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const int count = int(rows);
    build_cluster_bounds_kernel<<<(count + cluster_size - 1) / cluster_size, cluster_size, 0, stream>>>(
        values, count, bounds, spatial_margin, temporal_margin, row_order);
    return cudaPeekAtLastError();
}

void release_raster_scratch() {
    training_raster_scratch().release_all();
}

cudaError_t morton_4d_order(const float* values, std::size_t rows, unsigned* order, cudaStream_t stream) {
    if (!rows)
        return cudaSuccess;
    if (!values || !order || rows > std::size_t(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const int count = int(rows);
    DeviceBuffer<int> bounds;
    cudaError_t status = bounds.reserve(8);
    if (status != cudaSuccess) return status;
    const int init_bounds[8] = {
        0x7f7fffff, 0x7f7fffff, 0x7f7fffff, 0x7f7fffff,
        int(0x80800001u), int(0x80800001u), int(0x80800001u), int(0x80800001u)
    };
    status = cudaMemcpyAsync(bounds.ptr, init_bounds, sizeof(init_bounds), cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    morton_bounds_kernel<<<(count + 255) / 256, 256, 0, stream>>>(values, count, bounds.ptr);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    DeviceBuffer<unsigned> keys_in, keys_out, vals_in;
    if ((status = keys_in.reserve(rows)) != cudaSuccess) return status;
    if ((status = keys_out.reserve(rows)) != cudaSuccess) return status;
    if ((status = vals_in.reserve(rows)) != cudaSuccess) return status;
    morton_keys_kernel<<<(count + 255) / 256, 256, 0, stream>>>(values, count, bounds.ptr, keys_in.ptr, vals_in.ptr);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    std::size_t temp_bytes = 0;
    status = cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, keys_in.ptr, keys_out.ptr,
                                             vals_in.ptr, order, count, 0, 32, stream);
    if (status != cudaSuccess) return status;
    DeviceBuffer<std::byte> temp;
    if ((status = temp.reserve(temp_bytes)) != cudaSuccess) return status;
    return cub::DeviceRadixSort::SortPairs(temp.ptr, temp_bytes, keys_in.ptr, keys_out.ptr,
                                           vals_in.ptr, order, count, 0, 32, stream);
}

cudaError_t raster_loss_backward(const float* p, std::size_t rows, const Camera& c, float t,
                                const float* target, float* rgb, float* gradient,
                                unsigned char* visibility, float* loss, cudaStream_t stream) {

    return raster<true>(p,rows,c,t,target,rgb,gradient,visibility,loss,stream);
}

cudaError_t raster_loss_backward(const float* p, std::size_t rows, const Camera& c, float t,
                                const float* target, float* rgb, float* gradient,
                                unsigned char* visibility, float* loss, cudaStream_t stream,
                                float ssim_weight, bool spatial_antialiasing, DistortionWeights distortion, RgbValidity validity,
                                SparseDropout dropout, DepthSupervision geometry) {
    AdamState state{};
    state.dropout = dropout;
    return raster<true>(p,rows,c,t,target,rgb,gradient,visibility,loss,stream,ssim_weight,state,nullptr,
                        spatial_antialiasing,GradientOutput::full,true,nullptr,TrainingSubmit::synchronous,distortion,validity,nullptr,nullptr,geometry);
}

cudaError_t raster_train(AdamState adam, const float* rates, std::size_t rows, const Camera& c,
                         float t, const float* target, float* rgb, float* gradients, float* loss,
                         cudaStream_t stream, float ssim_weight, bool spatial_antialiasing,
                         GradientOutput gradient_output, const PpispStep* photo, TrainingSubmit submit,
                         DistortionWeights distortion, RgbValidity validity, const unsigned char* target_bytes,
                         DepthSupervision geometry) {
    if (!rates || (rows && (!adam.value || !adam.observations ||
                           (!adam.packed_moments && (!adam.first || !adam.second)))))
        return cudaErrorInvalidValue;
    return raster<true>(adam.value,rows,c,t,target,rgb,gradients,nullptr,loss,stream,
                        ssim_weight,adam,rates,spatial_antialiasing,gradient_output,true,photo,submit,distortion,validity,nullptr,target_bytes,geometry);
}

}

