// Ray intersection, conservative tile bounds and hybrid blending.
#include "cuda/ray_raster.hpp"
#include "cuda/buffer.hpp"
#include "cuda/adam_update.cuh"
#include "cuda/shape_regularization.cuh"
#include "core/gaussians.hpp"
#include "core/spherical_harmonics.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

namespace blitz {
namespace {

constexpr int threads = 256;
constexpr float cutoff = 1.f/255.f, maximum_q = 11.088899f;

struct Vec {
    float x, y, z;
    __device__ __forceinline__ Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    __device__ __forceinline__ Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    __device__ __forceinline__ Vec operator*(float s) const { return {x*s,y*s,z*s}; }
    __device__ __forceinline__ float dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    __device__ __forceinline__ Vec cross(Vec b) const {
        return {fmaf(y,b.z,-z*b.y),fmaf(z,b.x,-x*b.z),fmaf(x,b.y,-y*b.x)};
    }
};

struct GaussianRay {
    Vec origin, axis[3], color;
    float opacity, depth;
};

// 64-byte float4-aligned primitive layout for coalesced shared-memory loads:
// v0 = {origin.x, origin.y, origin.z, opacity}
// v1 = {axis[0].x, axis[0].y, axis[0].z, color.x}
// v2 = {axis[1].x, axis[1].y, axis[1].z, color.y}
// v3 = {axis[2].x, axis[2].y, axis[2].z, color.z}
struct alignas(16) PackedRay {
    float4 v0, v1, v2, v3;
};
static_assert(sizeof(PackedRay) == 64, "PackedRay must be 4 float4s");

__device__ __forceinline__ GaussianRay unpack_ray(const PackedRay& p, float depth = 0.f) {
    return {{p.v0.x,p.v0.y,p.v0.z},
            {{p.v1.x,p.v1.y,p.v1.z},{p.v2.x,p.v2.y,p.v2.z},{p.v3.x,p.v3.y,p.v3.z}},
            {p.v1.w,p.v2.w,p.v3.w},
            p.v0.w, depth};
}

struct TileConic {
    float active;
    float uc, vc, A00, A01, A11, rhs, det;
};

template<int TileSize>
__device__ __forceinline__ void row_tile_span(
    const TileConic& tc, int tx0, int tx1, int ty, int w, int h,
    float fx, float fy, float cx, float cy, int& out_tx0, int& out_tx1
) {
    float va = (float(ty * TileSize) - cy) / fy - tc.vc;
    float vb = (float(min((ty + 1) * TileSize - 1, h - 1)) - cy) / fy - tc.vc;
    const float pad_v = 0.5f / fy;
    va -= pad_v;
    vb += pad_v;

    float u_min = 1e30f;
    float u_max = -1e30f;
    const auto check_v = [&](float v) {
        const float disc = tc.A01 * tc.A01 * v * v - tc.A00 * (tc.A11 * v * v - tc.rhs);
        if (disc > 0.f) {
            const float s = sqrtf(disc);
            const float center = -tc.A01 * v;
            const float inv_a00 = __frcp_rn(tc.A00);
            u_min = fminf(u_min, (center - s) * inv_a00);
            u_max = fmaxf(u_max, (center + s) * inv_a00);
        }
    };
    check_v(va);
    check_v(vb);

    const float u_ext = sqrtf(fmaxf(tc.rhs * tc.A11 / tc.det, 0.f));
    const float v_right = -(tc.A01 / tc.A11) * u_ext;
    const float v_left = -v_right;
    if (v_left >= va && v_left <= vb) u_min = fminf(u_min, -u_ext);
    if (v_right >= va && v_right <= vb) u_max = fmaxf(u_max, u_ext);

    if (u_max < u_min) {
        out_tx0 = 1;
        out_tx1 = 0;
        return;
    }
    const float px0 = (tc.uc + u_min) * fx + cx - 0.5f;
    const float px1 = (tc.uc + u_max) * fx + cx + 0.5f;
    const int txa = int(floorf(px0 / float(TileSize)));
    const int txb = int(floorf(px1 / float(TileSize)));
    out_tx0 = max(tx0, txa);
    out_tx1 = min(tx1, txb);
}

struct RayAccess {
    const float* cached_values = nullptr;
    const unsigned short* cached_appearance = nullptr;
    const int* mapping = nullptr;
    const float* temporal_metadata = nullptr;
    const int* row_order = nullptr;
    int stride = 0;
    const ClusterBounds* clusters = nullptr;
};

__device__ __forceinline__ float ray_value(const float* values, int rows, int id, int field, RayAccess access) {
    const int cached = access.mapping ? access.mapping[id] : -1;
    if (cached >= 0)
        return access.cached_values[std::size_t(field)*access.stride+cached];
    if (access.temporal_metadata) {
        if (field == time) return access.temporal_metadata[id];
        if (field == log_width) return access.temporal_metadata[rows+id];
        if (field == opacity_logit) return access.temporal_metadata[2*rows+id];
    }
    return values[std::size_t(field)*rows+id];
}

__device__ __forceinline__ float scale(float value) { return expf(fminf(8.f,fmaxf(-16.f,value))); }

__device__ __forceinline__ float ray_sh(const float* values, const unsigned short* bf16, int rows, int id, int field,
                                        RayAccess access = {}) {
    if (bf16) {
        const int cached = access.mapping ? access.mapping[id] : -1;
        const auto bits = cached < 0 ? bf16[std::size_t(field-sh_dc)*rows+id]
                                     : access.cached_appearance[std::size_t(field-sh_dc)*access.stride+cached];
        return __uint_as_float(unsigned(bits)<<16);
    }
    return ray_value(values,rows,id,field,access);
}

__device__ __forceinline__ Vec rgb_at(const float* values, const unsigned short* bf16, int rows, int id, int degree,
                                      Vec direction, RayAccess access) {
    const auto read = [&](int i) {
        const int field = sh_dc+3*i;
        return Vec{ray_sh(values,bf16,rows,id,field,access),ray_sh(values,bf16,rows,id,field+1,access),
                   ray_sh(values,bf16,rows,id,field+2,access)};
    };
    constexpr float sh1 = .4886025119029199f;
    Vec rgb = Vec{.5f,.5f,.5f}+read(0)*.2820947917738781f;
    if (degree)
        rgb = rgb+read(1)*(-sh1*direction.y)+read(2)*(sh1*direction.z)+read(3)*(-sh1*direction.x);
    if (degree > 1)
        higher_sh(degree,direction.x,direction.y,direction.z,
                  [&](int i, float value, float, float, float) { rgb = rgb+read(i)*value; });
    return {fmaxf(0.f,rgb.x),fmaxf(0.f,rgb.y),fmaxf(0.f,rgb.z)};
}

__device__ __forceinline__ bool ray_cluster_is_culled(const ClusterBounds& b, const Camera& camera,
                                                       float timestamp, float near) {
    if (timestamp < b.t_min || timestamp > b.t_max)
        return true;
    const float* m = camera.world_to_camera;
    const float near_z = near - 1e-4f;
    const float left_k = (-camera.cx - 1.f) / camera.fx;
    const float right_k = (float(camera.width) + 1.f - camera.cx) / camera.fx;
    const float top_k = (-camera.cy - 1.f) / camera.fy;
    const float bot_k = (float(camera.height) + 1.f - camera.cy) / camera.fy;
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
            if (cx >= left_k * cz) all_left = 0;
            if (cx <= right_k * cz) all_right = 0;
            if (cy >= top_k * cz) all_top = 0;
            if (cy <= bot_k * cz) all_bot = 0;
        }
    }
    return all_near || (all_pos && (all_left || all_right || all_top || all_bot));
}

template<bool ellipsoid, int TileSize = 8>
__global__ void prepare(const float* values, int rows, Camera camera, float timestamp, int degree,
                        float near, bool antialiasing, const unsigned short* bf16, PackedRay* output,
                        float* depths, float* dmins, int4* boxes, TileConic* conics,
                        unsigned long long* counts, RayAccess access) {
    __shared__ bool cluster_culled;
    if (threadIdx.x == 0)
        cluster_culled = access.clusters && !access.row_order &&
            ray_cluster_is_culled(access.clusters[blockIdx.x], camera, timestamp, near);
    __syncthreads();
    const int ordinal = blockIdx.x*blockDim.x+threadIdx.x;
    if (ordinal >= rows)
        return;
    if (cluster_culled) {
        counts[ordinal] = 0;
        return;
    }
    const int i = access.row_order ? access.row_order[ordinal] : ordinal;
    counts[i] = 0;
    const auto read = [&](int parameter) { return ray_value(values,rows,i,parameter,access); };
    const auto vec = [&](int parameter) { return Vec{read(parameter),read(parameter+1),read(parameter+2)}; };
    const float dt = timestamp-read(time), u_t = dt/scale(read(log_width));
    constexpr float gaussian_radius = 3.33f;
    const float t = u_t/gaussian_radius;
    [[maybe_unused]] const float temporal_slice = 1.f-t*t;
    float attenuation = 0.f;
    if constexpr (ellipsoid) {
        if (!(temporal_slice > .01f))
            return;
    } else {
        attenuation = expf(-.5f*u_t*u_t)/(1.f+expf(-read(opacity_logit)));
        if (!(attenuation >= cutoff))
            return;
    }
    const auto* m = camera.world_to_camera;
    const Vec rows_cam[]{{m[0],m[1],m[2]},{m[4],m[5],m[6]},{m[8],m[9],m[10]}};
    const auto center = vec(x)+vec(vx)*dt;
    const Vec point{rows_cam[0].dot(center)+m[3],rows_cam[1].dot(center)+m[7],rows_cam[2].dot(center)+m[11]};
    if (!isfinite(point.x) || !isfinite(point.y) || !isfinite(point.z))
        return;
    Vec q = vec(qx);
    float w = read(qw), norm = w*w+q.dot(q);
    const float inv_norm = norm > 1e-12f ? rsqrtf(norm) : 0.f;
    q = q*inv_norm;
    w = norm > 1e-12f ? w*inv_norm : 1.f;
    Vec axes[3], covariance[3];
    float sigmas[]{scale(read(log_scale_x)),scale(read(log_scale_y)),scale(read(log_scale_z))};
    if constexpr (ellipsoid) {
        const float longest = gaussian_radius*fmaxf(sigmas[0],fmaxf(sigmas[1],sigmas[2]));
        const float logit = fminf(read(opacity_logit),4.59511985f);
        const float depth = fmaxf(logit,0.f)+log1pf(expf(-fabsf(logit)));
        attenuation = .75f*depth*temporal_slice/longest;
        const float radius = gaussian_radius*sqrtf(temporal_slice);
        for (float& sigma : sigmas)
            sigma *= radius;
    }
    if (antialiasing) {
        const float pixel_width = point.z/fminf(camera.fx,camera.fy);
        for (float& sigma : sigmas) {
            const float filtered = hypotf(sigma,pixel_width);
            attenuation *= sigma/filtered;
            sigma = filtered;
        }
    }
    if (!(attenuation > 0.f) || (!ellipsoid && attenuation < cutoff))
        return;
    const float support = ellipsoid ? 1.001f : sqrtf(fminf(maximum_q,2.f*logf(attenuation/cutoff))+.002f);
    for (int j = 0; j < 3; ++j) {
        const Vec e{float(j==0),float(j==1),float(j==2)};
        const Vec axis = e+q.cross(q.cross(e)+e*w)*2.f;
        const Vec camera_axis{rows_cam[0].dot(axis),rows_cam[1].dot(axis),rows_cam[2].dot(axis)};
        const float sigma = sigmas[j];
        axes[j] = camera_axis*(1.f/sigma);
        covariance[j] = camera_axis*(sigma*support);
    }
    const Vec a{covariance[0].x,covariance[1].x,covariance[2].x};
    const Vec b{covariance[0].y,covariance[1].y,covariance[2].y};
    const Vec c{covariance[0].z,covariance[1].z,covariance[2].z};
    const float xx = a.dot(a), yy = b.dot(b), zz = c.dot(c);
    const float xy = a.dot(b), xz = a.dot(c), yz = b.dot(c);
    const float rz = sqrtf(zz);
    if (camera.clamped_projection ? !(point.z > near) : (point.z+rz < near-1e-5f))
        return;

    float left = 0.f, right = float(camera.width-1);
    float top = 0.f, bottom = float(camera.height-1);
    double u = 0., v = 0., uu = 0., uv = 0., vv = 0.;
    const bool stable = point.z > rz + 1e-4f;
    if (stable) {
        const double divisor = double(point.z)*point.z - double(zz);
        u = (double(point.x)*point.z - double(xz)) / divisor;
        v = (double(point.y)*point.z - double(yz)) / divisor;
        uu = u*u - (double(point.x)*point.x - double(xx)) / divisor;
        uv = u*v - (double(point.x)*point.y - double(xy)) / divisor;
        vv = v*v - (double(point.y)*point.y - double(yy)) / divisor;
        const double du = sqrt(fmax(0., uu));
        const double dv = sqrt(fmax(0., vv));
        left = float(camera.fx*(u - du) + camera.cx - .65);
        right = float(camera.fx*(u + du) + camera.cx + .65);
        top = float(camera.fy*(v - dv) + camera.cy - .65);
        bottom = float(camera.fy*(v + dv) + camera.cy + .65);
    } else {
        const float rx = sqrtf(xx) + 1e-4f, ry = sqrtf(yy) + 1e-4f, back = fmaxf(point.z + rz, near);
        if (point.x > rx) left = camera.fx*(point.x - rx)/back + camera.cx - 1.f;
        if (point.x < -rx) right = camera.fx*(point.x + rx)/back + camera.cx + 1.f;
        if (point.y > ry) top = camera.fy*(point.y - ry)/back + camera.cy - 1.f;
        if (point.y < -ry) bottom = camera.fy*(point.y + ry)/back + camera.cy + 1.f;
    }
    if (right < 0.f || bottom < 0.f || left >= camera.width || top >= camera.height)
        return;

    const int4 box = make_int4(int(fmaxf(left,0.f))/TileSize, int(fmaxf(top,0.f))/TileSize,
                               int(fminf(right,camera.width-1.f))/TileSize, int(fminf(bottom,camera.height-1.f))/TileSize);
    boxes[i] = box;
    unsigned long long tile_count = (box.z-box.x+1)*static_cast<unsigned long long>(box.w-box.y+1);
    TileConic tc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const double det = uu*vv - uv*uv;
    if (stable && (box.z - box.x > 1) && (box.w - box.y > 1) && det > 1e-5*uu*vv && uu > 0. && vv > 0.) {
        tc = {1.f, float(u), float(v), float(vv), float(-uv), float(uu), float(det * 1.005), float(det)};
        unsigned long long culled = 0;
        for (int ty = box.y; ty <= box.w; ++ty) {
            int rx0, rx1;
            row_tile_span<TileSize>(tc, box.x, box.z, ty, camera.width, camera.height,
                                    camera.fx, camera.fy, camera.cx, camera.cy, rx0, rx1);
            if (rx1 >= rx0) culled += static_cast<unsigned long long>(rx1 - rx0 + 1);
        }
        tile_count = culled;
    }
    conics[i] = tc;
    counts[i] = tile_count;
    if (!tile_count)
        return;

    const auto world_ray = rows_cam[0]*point.x+rows_cam[1]*point.y+rows_cam[2]*point.z;
    const Vec color = rgb_at(values,bf16,rows,i,degree,world_ray*rsqrtf(fmaxf(1e-16f,world_ray.dot(world_ray))),access);
    const Vec origin{-axes[0].dot(point),-axes[1].dot(point),-axes[2].dot(point)};
    output[i] = {
        make_float4(origin.x, origin.y, origin.z, attenuation),
        make_float4(axes[0].x, axes[0].y, axes[0].z, color.x),
        make_float4(axes[1].x, axes[1].y, axes[1].z, color.y),
        make_float4(axes[2].x, axes[2].y, axes[2].z, color.z)
    };
    depths[i] = fmaxf(near, point.z);
    if constexpr (ellipsoid) {
        const float max_s = fmaxf(sigmas[0], fmaxf(sigmas[1], sigmas[2]));
        dmins[i] = fmaxf(0.f, sqrtf(point.dot(point)) - max_s);
    }
}

template<typename KeyT>
__device__ __forceinline__ KeyT make_tile_key(int tile_id, float depth_val) {
    if constexpr (sizeof(KeyT) == 4) {
        return (std::uint32_t(tile_id) << 16) | (__float_as_uint(depth_val) >> 15);
    } else {
        return (std::uint64_t(tile_id) << 32) | __float_as_uint(depth_val);
    }
}

template<int TileSize, typename KeyT>
__global__ void emit_tiles(const float* __restrict__ depths, const int4* __restrict__ boxes,
                           const TileConic* __restrict__ conics, const unsigned long long* __restrict__ counts,
                           const unsigned long long* __restrict__ offsets, int count, Camera camera, int tiles_x,
                           KeyT* __restrict__ keys, int* __restrict__ ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const bool valid = i < count;
    const unsigned long long cnt = valid ? counts[i] : 0ull;
    const bool active = valid && cnt > 0ull;
    const int4 b = active ? boxes[i] : make_int4(0, 0, -1, -1);
    const float depth = active ? depths[i] : 0.f;
    const TileConic tc = active ? conics[i] : TileConic{};
    const auto at = active ? offsets[i] : 0ull;

    if (active && cnt <= 4ull) {
        auto write_at = at;
        if (tc.active <= 0.5f) {
            for (int y = b.y; y <= b.w; ++y)
                for (int x = b.x; x <= b.z; ++x) {
                    keys[write_at] = make_tile_key<KeyT>(y * tiles_x + x, depth);
                    ids[write_at++] = i;
                }
        } else {
            for (int y = b.y; y <= b.w; ++y) {
                int rx0, rx1;
                row_tile_span<TileSize>(tc, b.x, b.z, y, camera.width, camera.height,
                                        camera.fx, camera.fy, camera.cx, camera.cy, rx0, rx1);
                for (int x = rx0; x <= rx1; ++x) {
                    keys[write_at] = make_tile_key<KeyT>(y * tiles_x + x, depth);
                    ids[write_at++] = i;
                }
            }
        }
    }

    unsigned coop_mask = __ballot_sync(0xffffffffu, active && cnt > 4ull);
    while (coop_mask) {
        const int src = __ffs(coop_mask) - 1;
        coop_mask &= coop_mask - 1u;
        const int src_i = __shfl_sync(0xffffffffu, i, src);
        const unsigned long long src_at = __shfl_sync(0xffffffffu, at, src);
        const float src_depth = __shfl_sync(0xffffffffu, depth, src);
        const int bx = __shfl_sync(0xffffffffu, b.x, src);
        const int by = __shfl_sync(0xffffffffu, b.y, src);
        const int bz = __shfl_sync(0xffffffffu, b.z, src);
        const int bw = __shfl_sync(0xffffffffu, b.w, src);
        TileConic src_tc;
        src_tc.active = __shfl_sync(0xffffffffu, tc.active, src);
        src_tc.uc = __shfl_sync(0xffffffffu, tc.uc, src);
        src_tc.vc = __shfl_sync(0xffffffffu, tc.vc, src);
        src_tc.A00 = __shfl_sync(0xffffffffu, tc.A00, src);
        src_tc.A01 = __shfl_sync(0xffffffffu, tc.A01, src);
        src_tc.A11 = __shfl_sync(0xffffffffu, tc.A11, src);
        src_tc.rhs = __shfl_sync(0xffffffffu, tc.rhs, src);
        src_tc.det = __shfl_sync(0xffffffffu, tc.det, src);

        if (src_tc.active <= 0.5f) {
            const int nx = bz - bx + 1;
            const int total_tiles = nx * (bw - by + 1);
            for (int k = lane; k < total_tiles; k += 32) {
                const int y = by + k / nx;
                const int x = bx + k % nx;
                keys[src_at + k] = make_tile_key<KeyT>(y * tiles_x + x, src_depth);
                ids[src_at + k] = src_i;
            }
        } else {
            unsigned long long row_at = src_at;
            for (int y = by; y <= bw; ++y) {
                int rx0 = 1, rx1 = 0;
                if (lane == 0)
                    row_tile_span<TileSize>(src_tc, bx, bz, y, camera.width, camera.height,
                                            camera.fx, camera.fy, camera.cx, camera.cy, rx0, rx1);
                rx0 = __shfl_sync(0xffffffffu, rx0, 0);
                rx1 = __shfl_sync(0xffffffffu, rx1, 0);
                const int len = rx1 >= rx0 ? (rx1 - rx0 + 1) : 0;
                for (int dx = lane; dx < len; dx += 32) {
                    const int x = rx0 + dx;
                    keys[row_at + dx] = make_tile_key<KeyT>(y * tiles_x + x, src_depth);
                    ids[row_at + dx] = src_i;
                }
                row_at += len;
            }
        }
    }
}

template<typename KeyT>
__global__ void ranges(const KeyT* keys, int count, int2* tiles) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    constexpr int shift = sizeof(KeyT) == 4 ? 16 : 32;
    const auto tile_id = keys[i] >> shift;
    if (i == 0 || (keys[i-1] >> shift) != tile_id)
        tiles[tile_id].x = i;
    if (i == count-1 || (keys[i+1] >> shift) != tile_id)
        tiles[tile_id].y = i+1;
}

struct Fragment { float depth, alpha; };

struct HitDetail {
    Vec d, cross;
    float depth, response, raw, inv_len, clip_delta;
    __device__ __forceinline__ float alpha() const { return fminf(.99f, raw); }
};

template<bool CullEarly = true>
__device__ __forceinline__ HitDetail hit_packed(const PackedRay& g, Vec ray, float near) {
    const Vec origin{g.v0.x, g.v0.y, g.v0.z};
    const Vec d{
        g.v1.x*ray.x + g.v1.y*ray.y + g.v1.z*ray.z,
        g.v2.x*ray.x + g.v2.y*ray.y + g.v2.z*ray.z,
        g.v3.x*ray.x + g.v3.y*ray.y + g.v3.z*ray.z
    };
    const Vec cross = origin.cross(d);
    const float d_len_sq = d.dot(d);
    const float cross_sq = cross.dot(cross);
    if constexpr (CullEarly) {
        if (d_len_sq >= 1e-30f && cross_sq > 11.09f * d_len_sq)
            return {d, cross, near, 0.f, 0.f, 0.f, 0.f};
    }
    const float inv_len = __frcp_rn(fmaxf(d_len_sq, 1e-30f));
    const float peak = -origin.dot(d) * inv_len;
    const float depth = fmaxf(peak, near);
    const float delta = depth - peak;
    const float q = fmaf(delta * delta, d_len_sq, cross_sq * inv_len);
    const float response = q <= maximum_q ? __expf(-.5f * q) : 0.f;
    return {d, cross, depth, response, g.v0.w * response, inv_len, delta};
}

__device__ __forceinline__ void compute_hit_grad(const HitDetail& f, Vec direction, float alpha_gradient,
                                                 float& dop, Vec& dorig, Vec& da0, Vec& da1, Vec& da2) {
    dop = alpha_gradient * f.response;
    const Vec perpendicular = f.d.cross(f.cross) * f.inv_len + f.d * f.clip_delta;
    dorig = perpendicular * (-alpha_gradient * f.raw);
    const Vec displacement = direction * f.depth;
    da0 = displacement * dorig.x;
    da1 = displacement * dorig.y;
    da2 = displacement * dorig.z;
}

__device__ __forceinline__ void add_depth_grad(const PackedRay& g, const HitDetail& f, Vec direction,
                                               float ddepth, Vec& dorig, Vec& da0, Vec& da1, Vec& da2) {
    if (f.clip_delta != 0.f || ddepth == 0.f) return;
    const Vec origin{g.v0.x, g.v0.y, g.v0.z};
    const float s = -ddepth * f.inv_len;
    dorig = dorig + f.d * s;
    const Vec dd = (origin + f.d * (2.f * f.depth)) * s;
    da0 = da0 + direction * dd.x;
    da1 = da1 + direction * dd.y;
    da2 = da2 + direction * dd.z;
}

#include "cuda/ray_gradient.cuh"
#include "cuda/ellipsoid_overlap.cuh"

// 8x4 warp-tile pixel mapping: 8 warps/tile for 16x16, 2 warps/tile for 8x8.
template<int TileSize = 16>
__device__ __forceinline__ void warp_pixel(int tile_id, int tiles_x, int& x, int& y) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    if constexpr (TileSize == 8) {
        x = (tile_id % tiles_x) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 8 + warp_id * 4 + (lane >> 3);
    } else {
        x = (tile_id % tiles_x) * 16 + (warp_id & 1) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 16 + (warp_id >> 1) * 4 + (lane >> 3);
    }
}

// Shared-memory batched Global Ray compositor (forward + warp-reduced backward).
template<bool backward, bool Distortion = false>
__global__ void __launch_bounds__(256, 2)
blend_global(const PackedRay* __restrict__ rows, Camera camera, float near,
             const int* __restrict__ ids, const int2* __restrict__ limits,
             float* __restrict__ image, const float* __restrict__ prediction,
             const float* __restrict__ upstream, RayGradient* __restrict__ gradient,
             float4* __restrict__ distortion_moments = nullptr,
             DistortionWeights dist = {}, float* __restrict__ dist_loss = nullptr) {
    constexpr int batch = 128;
    __shared__ PackedRay candidates[batch];
    __shared__ int candidate_ids[batch];

    const int tile_id = blockIdx.x;
    const int tiles_x = (camera.width + 15) / 16;
    int x, y;
    warp_pixel<16>(tile_id, tiles_x, x, y);
    bool valid = x < camera.width && y < camera.height;
    const std::size_t pixel_idx = valid ? (std::size_t(y) * camera.width + x) : 0;
    const std::size_t pixel = pixel_idx * 3;
    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};

    float transmittance = 1.f;
    Vec color{};
    [[maybe_unused]] Vec image_gradient{}, total_color{};
    [[maybe_unused]] float dist_W = 0.f, dist_Sd = 0.f, dist_Q = 0.f;
    [[maybe_unused]] float rem_w = 0.f, rem_sd = 0.f, rem_q = 0.f;
    if constexpr (backward) {
        if (valid) {
            image_gradient = {upstream[pixel], upstream[pixel + 1], upstream[pixel + 2]};
            if constexpr (Distortion) {
                const float4 m = distortion_moments[pixel_idx];
                dist_W = rem_w = m.x;
                dist_Sd = rem_sd = m.y;
                dist_Q = rem_q = m.z;
                valid = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f || dist_W > 0.f;
            } else {
                valid = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f;
            }
            if (valid) {
                color = {prediction[pixel], prediction[pixel + 1], prediction[pixel + 2]};
                total_color = color;
            }
        }
    }

    const int2 range = limits[tile_id];
    const int tid = threadIdx.x;
    for (int base = range.x; base < range.y; base += batch) {
        if (!__syncthreads_or(valid && transmittance >= 1e-4f))
            break;
        const int n = min(batch, range.y - base);
        // Coalesced float4 load: 4 float4s per primitive, 256 threads load up to 64 primitives/iter.
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int local_idx = slot >> 2;
            const int id = ids[base + local_idx];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            if ((slot & 3) == 0) candidate_ids[local_idx] = id;
        }
        __syncthreads();

        if (__any_sync(0xffffffffu, valid && transmittance >= 1e-4f)) {
            for (int i = 0; i < n; ++i) {
                const bool live = valid && transmittance >= 1e-4f;
                if constexpr (backward) {
                    if (!__any_sync(0xffffffffu, live)) break;
                } else {
                    if (!live) break;
                }
                const PackedRay& g = candidates[i];
                HitDetail f{};
                float a = 0.f;
                if (live) {
                    f = hit_packed<true>(g, direction, near);
                    a = f.alpha();
                }
                const bool hit = a >= cutoff;
                if constexpr (!backward) {
                    if (hit) {
                        const Vec c{g.v1.w, g.v2.w, g.v3.w};
                        const float weight = transmittance * a;
                        color = color + c * weight;
                        if constexpr (Distortion) {
                            const float d = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                            const float q = dist.depth * d * d + dist.rgb * c.dot(c);
                            dist_W += weight;
                            dist_Sd += weight * d;
                            dist_Q += weight * q;
                        }
                        transmittance *= 1.f - a;
                    }
                } else {
                    const unsigned hits = __ballot_sync(0xffffffffu, hit);
                    if (!hits) continue;
                    Vec dc{}, dorig{}, da0{}, da1{}, da2{};
                    float dop = 0.f;
                    bool geom = false;
                    if (hit) {
                        const Vec c{g.v1.w, g.v2.w, g.v3.w};
                        const float weight = transmittance * a;
                        color = color - c * weight;
                        dc = image_gradient * weight;
                        const float inv_1ma = 1.f / (1.f - a);
                        float alpha_grad = image_gradient.dot(c * transmittance - color * inv_1ma);
                        if constexpr (Distortion) {
                            const float d = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                            const float q = dist.depth * d * d + dist.rgb * c.dot(c);
                            rem_w -= weight;
                            rem_sd -= weight * d;
                            rem_q -= weight * q;
                            const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * d - 2.f * dist.rgb * total_color.dot(c);
                            const float suffix_gw = dist_Q * rem_w + dist_W * rem_q - 2.f * dist.depth * dist_Sd * rem_sd - 2.f * dist.rgb * total_color.dot(color);
                            alpha_grad += gw * transmittance - suffix_gw * inv_1ma;
                            if (dist.rgb > 0.f)
                                dc = dc + (c * dist_W - total_color) * (2.f * dist.rgb * weight);
                        }
                        if (f.raw < .99f && alpha_grad != 0.f) {
                            compute_hit_grad(f, direction, alpha_grad, dop, dorig, da0, da1, da2);
                            geom = true;
                        }
                        if constexpr (Distortion) {
                            if (dist.depth > 0.f && f.depth > 1e-6f) {
                                const float d = logf(f.depth);
                                const float ddepth = (2.f * dist.depth * weight * (dist_W * d - dist_Sd)) / f.depth;
                                add_depth_grad(g, f, direction, ddepth, dorig, da0, da1, da2);
                                geom = true;
                            }
                        }
                        transmittance *= 1.f - a;
                    }
                    gradient[candidate_ids[i]].accumulate_warp(dc, dop, dorig, da0, da1, da2, hits, geom);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!backward) {
        if (valid) {
            image[pixel] = color.x;
            image[pixel + 1] = color.y;
            image[pixel + 2] = color.z;
            if constexpr (Distortion) {
                if (distortion_moments)
                    distortion_moments[pixel_idx] = make_float4(dist_W, dist_Sd, dist_Q, 0.f);
            }
        }
        if constexpr (Distortion) {
            if (dist_loss) {
                float v = valid ? (dist_W * dist_Q - dist.depth * dist_Sd * dist_Sd - dist.rgb * color.dot(color)) : 0.f;
                for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
                if ((tid & 31) == 0 && v != 0.f) atomicAdd(dist_loss, v);
            }
        }
    }
}

constexpr int hybrid_core_size = 16;

// Shared-memory batched Hybrid / Weighted Forward (optionally saves core slots, tail state, and warp hit masks).
template<int K, bool weighted, bool save_state, bool Distortion = false, int TileSize = 8>
__global__ void __launch_bounds__(TileSize * TileSize, 2)
blend_hybrid_forward(const PackedRay* __restrict__ rows, Camera camera, float near,
                     const int* __restrict__ ids, const int2* __restrict__ limits,
                     float* __restrict__ image, int* __restrict__ saved_core,
                     float* __restrict__ saved_tail, unsigned* __restrict__ hit_masks,
                     float4* __restrict__ distortion_moments = nullptr,
                     DistortionWeights dist = {}, float* __restrict__ dist_loss = nullptr) {
    constexpr int batch = 64;
    constexpr int tile_warps = (TileSize * TileSize) >> 5;
    __shared__ PackedRay candidates[batch];

    const int tile_id = blockIdx.x;
    const int tiles_x = (camera.width + TileSize - 1) / TileSize;
    int x, y;
    warp_pixel<TileSize>(tile_id, tiles_x, x, y);
    const bool valid = x < camera.width && y < camera.height;
    const std::size_t pixel_idx = valid ? (std::size_t(y) * camera.width + x) : 0;
    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};
    const int tid = threadIdx.x;
    [[maybe_unused]] const int lane = tid & 31, warp_id = tid >> 5;
    [[maybe_unused]] const std::size_t pixels = std::size_t(camera.width) * camera.height;
    const int2 range = limits[tile_id];

    float depths[K];
    int slots[K];
    float alphas[K];
    Vec colors[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        depths[k] = 3.402823466e+38f;
        slots[k] = INT_MAX;
        alphas[k] = 0.f;
        colors[k] = {0.f, 0.f, 0.f};
    }
    [[maybe_unused]] Vec tail_color{};
    [[maybe_unused]] float tail_alpha = 0.f, tail_transmittance = 1.f;
    [[maybe_unused]] float tail_sd = 0.f, tail_q = 0.f;
    int count = 0;

    // Pass 1: Shared-memory batched scan to select top-K nearest fragments (+ accumulate weighted tail + hit masks).
    for (int base = range.x; base < range.y; base += batch) {
        const int n = min(batch, range.y - base);
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int id = ids[base + (slot >> 2)];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
        }
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            const PackedRay& g = candidates[i];
            float a = 0.f, d = 0.f;
            if (valid) {
                const HitDetail f = hit_packed<true>(g, direction, near);
                a = f.alpha();
                d = f.depth;
            }
            const bool hit = a >= cutoff;
            if constexpr (save_state) {
                if (hit_masks) {
                    const unsigned mask = __ballot_sync(0xffffffffu, hit);
                    if (lane == 0)
                        hit_masks[std::size_t(base + i) * tile_warps + warp_id] = mask;
                }
            }
            if (!hit) continue;
            const int slot = base + i;
            if (count == K && d >= depths[K - 1]) {
                if constexpr (weighted) {
                    const Vec c{g.v1.w, g.v2.w, g.v3.w};
                    tail_color = tail_color + c * a;
                    tail_alpha += a;
                    tail_transmittance *= 1.f - a;
                    if constexpr (Distortion) {
                        const float ld = dist.depth > 0.f ? logf(fmaxf(d, 1e-6f)) : 0.f;
                        tail_sd += a * ld;
                        tail_q += a * (dist.depth * ld * ld + dist.rgb * c.dot(c));
                    }
                }
                continue;
            }
            if constexpr (weighted) {
                if (count == K) {
                    const Vec ec = colors[K - 1];
                    const float ea = alphas[K - 1];
                    tail_color = tail_color + ec * ea;
                    tail_alpha += ea;
                    tail_transmittance *= 1.f - ea;
                    if constexpr (Distortion) {
                        const float ld = dist.depth > 0.f ? logf(fmaxf(depths[K - 1], 1e-6f)) : 0.f;
                        tail_sd += ea * ld;
                        tail_q += ea * (dist.depth * ld * ld + dist.rgb * ec.dot(ec));
                    }
                }
            }
            count = min(count + 1, K);
            float next_d = d;
            int next_slot = slot;
            float next_a = a;
            Vec next_c{g.v1.w, g.v2.w, g.v3.w};
#pragma unroll
            for (int at = 0; at < K; ++at) {
                if (next_d < depths[at] || (next_d == depths[at] && next_slot < slots[at])) {
                    const float td = depths[at];
                    const int ts = slots[at];
                    const float ta = alphas[at];
                    const Vec tc = colors[at];
                    depths[at] = next_d;
                    slots[at] = next_slot;
                    alphas[at] = next_a;
                    colors[at] = next_c;
                    next_d = td;
                    next_slot = ts;
                    next_a = ta;
                    next_c = tc;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (save_state) {
        if (valid) {
#pragma unroll
            for (int i = 0; i < K; ++i)
                saved_core[std::size_t(i) * pixels + pixel_idx] = i < count ? slots[i] : -1;
            if constexpr (weighted) {
                constexpr int stride = Distortion ? 7 : 5;
                float* st = saved_tail + std::size_t(stride) * pixel_idx;
                st[0] = tail_color.x;
                st[1] = tail_color.y;
                st[2] = tail_color.z;
                st[3] = tail_alpha;
                st[4] = tail_transmittance;
                if constexpr (Distortion) {
                    st[5] = tail_sd;
                    st[6] = tail_q;
                }
            }
        }
    }

    Vec color{};
    float transmittance = 1.f;
    [[maybe_unused]] float dist_W = 0.f, dist_Sd = 0.f, dist_Q = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            if (i >= count || transmittance < 1e-4f) break;
            const Vec c = colors[i];
            const float weight = transmittance * alphas[i];
            color = color + c * weight;
            if constexpr (Distortion) {
                const float ld = dist.depth > 0.f ? logf(fmaxf(depths[i], 1e-6f)) : 0.f;
                const float q = dist.depth * ld * ld + dist.rgb * c.dot(c);
                dist_W += weight;
                dist_Sd += weight * ld;
                dist_Q += weight * q;
            }
            transmittance *= 1.f - alphas[i];
        }
    }

    if constexpr (weighted) {
        if (valid && tail_alpha > 0.f && transmittance >= 1e-4f) {
            const float absorption = 1.f - tail_transmittance;
            const float scale = transmittance * absorption / tail_alpha;
            color = color + tail_color * scale;
            if constexpr (Distortion) {
                dist_W += transmittance * absorption;
                dist_Sd += tail_sd * scale;
                dist_Q += tail_q * scale;
            }
        }
    } else {
        // Pass 2 (hybrid tail): shared-memory batched, skipping missed primitives via hit_masks when available.
        const bool has_tail = valid && count == K && transmittance >= 1e-4f;
        const float end_depth = has_tail ? depths[K - 1] : 0.f;
        const int end_slot = has_tail ? slots[K - 1] : -1;
        bool live = has_tail;
        for (int base = range.x; base < range.y; base += batch) {
            if (!__syncthreads_or(live)) break;
            const int n = min(batch, range.y - base);
            float4* smem4 = reinterpret_cast<float4*>(candidates);
            const float4* gmem4 = reinterpret_cast<const float4*>(rows);
            for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
                const int id = ids[base + (slot >> 2)];
                smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            }
            __syncthreads();
            if (__any_sync(0xffffffffu, live)) {
                for (int i = 0; i < n; ++i) {
                    const unsigned live_lanes = __ballot_sync(0xffffffffu, live);
                    if (!live_lanes) break;
                    if constexpr (save_state) {
                        if (hit_masks) {
                            const unsigned mask = hit_masks[std::size_t(base + i) * tile_warps + warp_id];
                            if (!(live_lanes & mask)) continue;
                            if (!(mask & (1u << lane))) continue;
                        }
                    }
                    if (!live) continue;
                    const PackedRay& g = candidates[i];
                    const HitDetail f = hit_packed<true>(g, direction, near);
                    const float a = f.alpha();
                    if (a >= cutoff && (f.depth > end_depth || (f.depth == end_depth && base + i > end_slot))) {
                        const Vec c{g.v1.w, g.v2.w, g.v3.w};
                        const float weight = transmittance * a;
                        color = color + c * weight;
                        if constexpr (Distortion) {
                            const float ld = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                            const float q = dist.depth * ld * ld + dist.rgb * c.dot(c);
                            dist_W += weight;
                            dist_Sd += weight * ld;
                            dist_Q += weight * q;
                        }
                        transmittance *= 1.f - a;
                        live = transmittance >= 1e-4f;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (valid) {
        const std::size_t pixel = pixel_idx * 3;
        image[pixel] = color.x;
        image[pixel + 1] = color.y;
        image[pixel + 2] = color.z;
        if constexpr (Distortion) {
            if (distortion_moments)
                distortion_moments[pixel_idx] = make_float4(dist_W, dist_Sd, dist_Q, 0.f);
        }
    }
    if constexpr (Distortion) {
        if (dist_loss) {
            float v = valid ? (dist_W * dist_Q - dist.depth * dist_Sd * dist_Sd - dist.rgb * color.dot(color)) : 0.f;
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0 && v != 0.f) atomicAdd(dist_loss, v);
        }
    }
}

// Cached Hybrid / Weighted Backward (reads saved_core, saved_tail, hit_masks from forward).
template<int K, bool weighted, bool Distortion = false, int TileSize = 8>
__global__ void __launch_bounds__(TileSize * TileSize, 2)
blend_hybrid_backward_cached(const PackedRay* __restrict__ rows, Camera camera, float near,
                             const int* __restrict__ ids, const int2* __restrict__ limits,
                             const float* __restrict__ prediction, const float* __restrict__ upstream,
                             const int* __restrict__ saved_core, const float* __restrict__ saved_tail,
                             const unsigned* __restrict__ hit_masks, RayGradient* __restrict__ gradient,
                             const float4* __restrict__ distortion_moments = nullptr,
                             DistortionWeights dist = {}) {
    constexpr int batch = 64;
    constexpr int tile_warps = (TileSize * TileSize) >> 5;
    __shared__ PackedRay candidates[batch];
    __shared__ int candidate_ids[batch];

    const int tile_id = blockIdx.x;
    const int tiles_x = (camera.width + TileSize - 1) / TileSize;
    int x, y;
    warp_pixel<TileSize>(tile_id, tiles_x, x, y);
    bool live = x < camera.width && y < camera.height;
    [[maybe_unused]] const std::size_t pixels = std::size_t(camera.width) * camera.height;
    const std::size_t pixel_idx = live ? (std::size_t(y) * camera.width + x) : 0;
    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};
    const int tid = threadIdx.x, lane = tid & 31, warp_id = tid >> 5;

    Vec image_gradient{}, color{}, total_color{};
    [[maybe_unused]] float dist_W = 0.f, dist_Sd = 0.f, dist_Q = 0.f;
    [[maybe_unused]] float rem_w = 0.f, rem_sd = 0.f, rem_q = 0.f;
    if (live) {
        const std::size_t pixel = pixel_idx * 3;
        image_gradient = {upstream[pixel], upstream[pixel + 1], upstream[pixel + 2]};
        if constexpr (Distortion) {
            const float4 m = distortion_moments[pixel_idx];
            dist_W = rem_w = m.x;
            dist_Sd = rem_sd = m.y;
            dist_Q = rem_q = m.z;
            live = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f || dist_W > 0.f;
        } else {
            live = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f;
        }
        if (live) {
            color = {prediction[pixel], prediction[pixel + 1], prediction[pixel + 2]};
            total_color = color;
        }
    }

    float transmittance = 1.f;
    float end_depth = 0.f;
    int end_slot = -1;
    for (int i = 0; i < K; ++i) {
        const int slot = (live && transmittance >= 1e-4f) ? saved_core[std::size_t(i) * pixels + pixel_idx] : -1;
        const unsigned active = __ballot_sync(0xffffffffu, slot >= 0);
        if (!active) break;
        int id = -1;
        Vec dc{}, dorig{}, da0{}, da1{}, da2{};
        float dop = 0.f;
        bool geom = false;
        if (slot >= 0) {
            id = ids[slot];
            const PackedRay& g = rows[id];
            const HitDetail f = hit_packed<false>(g, direction, near);
            const float a = f.alpha();
            const Vec c{g.v1.w, g.v2.w, g.v3.w};
            const float weight = transmittance * a;
            color = color - c * weight;
            dc = image_gradient * weight;
            const float inv_1ma = 1.f / (1.f - a);
            float alpha_grad = image_gradient.dot(c * transmittance - color * inv_1ma);
            if constexpr (Distortion) {
                const float ld = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                const float q = dist.depth * ld * ld + dist.rgb * c.dot(c);
                rem_w -= weight;
                rem_sd -= weight * ld;
                rem_q -= weight * q;
                const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * ld - 2.f * dist.rgb * total_color.dot(c);
                const float suffix_gw = dist_Q * rem_w + dist_W * rem_q - 2.f * dist.depth * dist_Sd * rem_sd - 2.f * dist.rgb * total_color.dot(color);
                alpha_grad += gw * transmittance - suffix_gw * inv_1ma;
                if (dist.rgb > 0.f)
                    dc = dc + (c * dist_W - total_color) * (2.f * dist.rgb * weight);
            }
            if (f.raw < .99f && alpha_grad != 0.f) {
                compute_hit_grad(f, direction, alpha_grad, dop, dorig, da0, da1, da2);
                geom = true;
            }
            if constexpr (Distortion) {
                if (dist.depth > 0.f && f.depth > 1e-6f) {
                    const float ld = logf(f.depth);
                    const float ddepth = (2.f * dist.depth * weight * (dist_W * ld - dist_Sd)) / f.depth;
                    add_depth_grad(g, f, direction, ddepth, dorig, da0, da1, da2);
                    geom = true;
                }
            }
            transmittance *= 1.f - a;
            if (i == K - 1) {
                end_depth = f.depth;
                end_slot = slot;
            }
        }
        RayGradient::accumulate_slot_warp(gradient, id, active, dc, dop, dorig, da0, da1, da2, geom);
    }

    [[maybe_unused]] Vec tail_mean{};
    [[maybe_unused]] float tail_weight = 0.f, tail_trans_grad = 0.f, tail_gw_mean = 0.f;
    if (live) {
        live = end_slot >= 0 && transmittance >= 1e-4f;
        if constexpr (weighted) {
            if (live) {
                constexpr int stride = Distortion ? 7 : 5;
                const float* st = saved_tail + std::size_t(stride) * pixel_idx;
                live = st[3] > 0.f;
                if (live) {
                    const float inv_alpha = 1.f / st[3];
                    tail_mean = Vec{st[0], st[1], st[2]} * inv_alpha;
                    tail_weight = transmittance * (1.f - st[4]) * inv_alpha;
                    if constexpr (Distortion) {
                        const float mean_sd = st[5] * inv_alpha;
                        const float mean_q = st[6] * inv_alpha;
                        tail_gw_mean = dist_Q + dist_W * mean_q - 2.f * dist.depth * dist_Sd * mean_sd - 2.f * dist.rgb * total_color.dot(tail_mean);
                    }
                    tail_trans_grad = transmittance * st[4] * (image_gradient.dot(tail_mean) + tail_gw_mean);
                }
            }
        }
    }

    const int2 range = limits[tile_id];
    for (int base = range.x; base < range.y; base += batch) {
        if (!__syncthreads_or(live)) break;
        const int n = min(batch, range.y - base);
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int local_idx = slot >> 2;
            const int id = ids[base + local_idx];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            if ((slot & 3) == 0) candidate_ids[local_idx] = id;
        }
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            const unsigned live_lanes = __ballot_sync(0xffffffffu, live);
            if (!live_lanes) break;
            const unsigned possible = hit_masks
                ? (live_lanes & hit_masks[std::size_t(base + i) * tile_warps + warp_id])
                : live_lanes;
            if (!possible) continue;
            bool hit = false, geom = false;
            Vec dc{}, dorig{}, da0{}, da1{}, da2{};
            float dop = 0.f;
            if (possible & (1u << lane)) {
                const PackedRay& g = candidates[i];
                const HitDetail f = hit_packed<true>(g, direction, near);
                const float a = f.alpha();
                hit = a >= cutoff && (f.depth > end_depth || (f.depth == end_depth && base + i > end_slot));
                if (hit) {
                    const Vec c{g.v1.w, g.v2.w, g.v3.w};
                    float alpha_grad = 0.f;
                    float eff_weight = 0.f;
                    if constexpr (weighted) {
                        eff_weight = tail_weight * a;
                        dc = image_gradient * eff_weight;
                        float extra_gw = 0.f;
                        if constexpr (Distortion) {
                            const float ld = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                            const float q = dist.depth * ld * ld + dist.rgb * c.dot(c);
                            const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * ld - 2.f * dist.rgb * total_color.dot(c);
                            extra_gw = gw - tail_gw_mean;
                            if (dist.rgb > 0.f)
                                dc = dc + (c * dist_W - total_color) * (2.f * dist.rgb * eff_weight);
                        }
                        if (f.raw < .99f)
                            alpha_grad = tail_trans_grad / (1.f - a) + tail_weight * (image_gradient.dot(c - tail_mean) + extra_gw);
                    } else {
                        eff_weight = transmittance * a;
                        color = color - c * eff_weight;
                        dc = image_gradient * eff_weight;
                        const float inv_1ma = 1.f / (1.f - a);
                        alpha_grad = image_gradient.dot(c * transmittance - color * inv_1ma);
                        if constexpr (Distortion) {
                            const float ld = dist.depth > 0.f ? logf(fmaxf(f.depth, 1e-6f)) : 0.f;
                            const float q = dist.depth * ld * ld + dist.rgb * c.dot(c);
                            rem_w -= eff_weight;
                            rem_sd -= eff_weight * ld;
                            rem_q -= eff_weight * q;
                            const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * ld - 2.f * dist.rgb * total_color.dot(c);
                            const float suffix_gw = dist_Q * rem_w + dist_W * rem_q - 2.f * dist.depth * dist_Sd * rem_sd - 2.f * dist.rgb * total_color.dot(color);
                            alpha_grad += gw * transmittance - suffix_gw * inv_1ma;
                            if (dist.rgb > 0.f)
                                dc = dc + (c * dist_W - total_color) * (2.f * dist.rgb * eff_weight);
                        }
                        transmittance *= 1.f - a;
                        live = transmittance >= 1e-4f;
                    }
                    if (f.raw < .99f && alpha_grad != 0.f) {
                        compute_hit_grad(f, direction, alpha_grad, dop, dorig, da0, da1, da2);
                        geom = true;
                    }
                    if constexpr (Distortion) {
                        if (dist.depth > 0.f && f.depth > 1e-6f) {
                            const float ld = logf(f.depth);
                            const float ddepth = (2.f * dist.depth * eff_weight * (dist_W * ld - dist_Sd)) / f.depth;
                            add_depth_grad(g, f, direction, ddepth, dorig, da0, da1, da2);
                            geom = true;
                        }
                    }
                }
            }
            const unsigned hits = __ballot_sync(0xffffffffu, hit);
            if (hits)
                gradient[candidate_ids[i]].accumulate_warp(dc, dop, dorig, da0, da1, da2, hits, geom);
        }
        __syncthreads();
    }
}

template<class T>
struct RayBuffer {
    DeviceBuffer<T> data{0};
    std::size_t capacity{};
    T* get(std::size_t size) {
        if (size > capacity) {
            capacity = std::max(size,capacity+capacity/4);
            data = DeviceBuffer<T>(capacity);
        }
        return data.get();
    }
};

struct RayWorkspace {
    RayBuffer<PackedRay> packed;
    RayBuffer<float> depths, dmins;
    RayBuffer<int4> boxes;
    RayBuffer<TileConic> conics;
    RayBuffer<unsigned long long> counts, offsets;
    RayBuffer<int> visible_count;
    RayBuffer<std::uint64_t> keys, sorted;
    RayBuffer<int> ids, ordered;
    RayBuffer<int2> limits;
    RayBuffer<unsigned char> cub;
    RayBuffer<int> saved_core, tile_tail_end;
    RayBuffer<float> saved_tail, core_trans, core_prefix;
    RayBuffer<float4> distortion_moments, core_dist_prefix;
    RayBuffer<unsigned> hit_masks;
    RayBuffer<RayGradient> adjoints;
    RayBuffer<float> coefficient_gradient, image_gradient, corrected;
    RayBuffer<unsigned short> ssim_coefficients;
};

struct RayLoss {
    const float* target;
    const unsigned char* target_bytes;
    float weight;
    RgbValidity validity;
    const PpispStep* photo;
    float* loss;
    float core_distortion, core_variance;
    DistortionWeights distortion;
};

__global__ void count_visible_rays(const unsigned long long* counts, int rows, int* visible) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row < rows && counts[row] > 0)
        atomicAdd(visible,1);
}

int tile_bit_width(int tiles_count) {
    int bits = 1;
    while ((1 << bits) < std::max(1, tiles_count)) ++bits;
    return bits;
}

template<class Fn>
void dispatch_core_size(int k, Fn&& fn) {
    switch (k) {
        case 1:  fn(std::integral_constant<int, 1>{});  break;
        case 2:  fn(std::integral_constant<int, 2>{});  break;
        case 3:  fn(std::integral_constant<int, 3>{});  break;
        case 4:  fn(std::integral_constant<int, 4>{});  break;
        case 8:  fn(std::integral_constant<int, 8>{});  break;
        case 16: fn(std::integral_constant<int, 16>{}); break;
        default: throw std::invalid_argument("Ray core size must be 1, 2, 3, 4, 8, or 16");
    }
}

template<bool forward, bool backward>
void raster_rays(RayWorkspace& work, const float* parameters, std::size_t rows, const Camera& camera,
                 float timestamp, int degree, RayRenderMode mode, bool antialiasing, const unsigned short* bf16,
                 float* rgb, const float* prediction = nullptr, const float* upstream = nullptr,
                 float* gradient = nullptr, const RayLoss* training = nullptr, ScreenGradient* screen = nullptr,
                 float core_distortion = 0.f, float core_variance = 0.f, float* core_loss = nullptr,
                 RayAccess access = {}, int core_size = 0, DistortionWeights distortion = {}) {
    if (!parameters || !rows || rows >= INT_MAX || degree < 0 || degree > max_sh_degree ||
        camera.width <= 0 || camera.height <= 0 || !(camera.fx > 0.f && camera.fy > 0.f) ||
        mode == RayRenderMode::splat)
        throw std::invalid_argument("Invalid Gaussian ray rasterization");
    const int resolved_k = core_size > 0 ? core_size : default_ray_core_size(mode);
    if (mode != RayRenderMode::global && resolved_k != 1 && resolved_k != 2 && resolved_k != 3 &&
        resolved_k != 4 && resolved_k != 8 && resolved_k != 16)
        throw std::invalid_argument("Ray core size must be 1, 2, 3, 4, 8, or 16");

    const int count = int(rows), blocks = 1+(count-1)/threads;
    constexpr int tile_8 = 8, tile_16 = 16;
    const bool use_tile_8 = mode != RayRenderMode::global;
    const int tile_size = use_tile_8 ? tile_8 : tile_16;
    const int tile_threads = tile_size * tile_size;
    const int tile_warps = tile_threads >> 5;
    const int tiles_x = (camera.width+tile_size-1)/tile_size;
    const int tiles_count = tiles_x*((camera.height+tile_size-1)/tile_size);
    const float near = camera.clamped_projection ? clamped_near_depth : gaussian_near_depth;
    auto* packed = work.packed.get(rows);
    auto* depths = work.depths.get(rows);
    auto* dmins = mode == RayRenderMode::ellipsoid ? work.dmins.get(rows) : nullptr;
    auto* boxes = work.boxes.get(rows);
    auto* conics = work.conics.get(rows);
    auto* counts = work.counts.get(rows+1);
    auto* offsets = work.offsets.get(rows+1);
    cuda_check(cudaMemsetAsync(counts+rows,0,sizeof(unsigned long long)));
    const int prepare_blocks = (count + cluster_size - 1) / cluster_size;
    if (mode == RayRenderMode::ellipsoid)
        prepare<true, 8><<<prepare_blocks,cluster_size>>>(parameters,count,camera,timestamp,degree,near,antialiasing,bf16,
                                          packed,depths,dmins,boxes,conics,counts,access);
    else if (use_tile_8)
        prepare<false, 8><<<prepare_blocks,cluster_size>>>(parameters,count,camera,timestamp,degree,near,antialiasing,bf16,
                                           packed,depths,dmins,boxes,conics,counts,access);
    else
        prepare<false, 16><<<prepare_blocks,cluster_size>>>(parameters,count,camera,timestamp,degree,near,antialiasing,bf16,
                                           packed,depths,dmins,boxes,conics,counts,access);
    cuda_check(cudaGetLastError());
    size_t bytes = 0;
    cuda_check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,counts,offsets,count+1));
    cuda_check(cub::DeviceScan::ExclusiveSum(work.cub.get(bytes),bytes,counts,offsets,count+1));
    unsigned long long total{};
    cuda_check(cudaMemcpy(&total,offsets+rows,sizeof(total),cudaMemcpyDeviceToHost));
    if (total > INT_MAX)
        throw std::length_error("Too many ray tile intersections");
    const auto pixels = std::size_t(camera.width)*camera.height;
    const auto channels = pixels*3;
    auto* limits = work.limits.get(tiles_count);
    auto* ordered = work.ordered.get(total);
    cuda_check(cudaMemsetAsync(limits,0,tiles_count*sizeof(int2)));
    if (total) {
        const int intersections = int(total);
        auto* ids = work.ids.get(total);
        const float* sort_depths = mode == RayRenderMode::ellipsoid ? dmins : depths;
        const bool use_32bit_keys = tiles_count <= 65535;
        auto emit_and_sort = [&](auto tile_tag) {
            constexpr int TileSize = decltype(tile_tag)::value;
            if (use_32bit_keys) {
                auto* keys = reinterpret_cast<std::uint32_t*>(work.keys.get((total + 1) / 2));
                auto* sorted = reinterpret_cast<std::uint32_t*>(work.sorted.get((total + 1) / 2));
                emit_tiles<TileSize, std::uint32_t><<<blocks,threads>>>(
                    sort_depths,boxes,conics,counts,offsets,count,camera,tiles_x,keys,ids);
                cuda_check(cudaGetLastError());
                const int end_bit = std::min(32, 16 + tile_bit_width(tiles_count));
                cuda_check(cub::DeviceRadixSort::SortPairs(nullptr,bytes,keys,sorted,ids,ordered,intersections,0,end_bit));
                cuda_check(cub::DeviceRadixSort::SortPairs(work.cub.get(bytes),bytes,keys,sorted,ids,ordered,intersections,0,end_bit));
                ranges<std::uint32_t><<<1+(intersections-1)/threads,threads>>>(sorted,intersections,limits);
            } else {
                auto* keys = work.keys.get(total);
                auto* sorted = work.sorted.get(total);
                emit_tiles<TileSize, std::uint64_t><<<blocks,threads>>>(
                    sort_depths,boxes,conics,counts,offsets,count,camera,tiles_x,keys,ids);
                cuda_check(cudaGetLastError());
                const int end_bit = std::min(64, 32 + tile_bit_width(tiles_count));
                cuda_check(cub::DeviceRadixSort::SortPairs(nullptr,bytes,keys,sorted,ids,ordered,intersections,0,end_bit));
                cuda_check(cub::DeviceRadixSort::SortPairs(work.cub.get(bytes),bytes,keys,sorted,ids,ordered,intersections,0,end_bit));
                ranges<std::uint64_t><<<1+(intersections-1)/threads,threads>>>(sorted,intersections,limits);
            }
        };
        if (use_tile_8)
            emit_and_sort(std::integral_constant<int, 8>{});
        else
            emit_and_sort(std::integral_constant<int, 16>{});
        cuda_check(cudaGetLastError());
    }

    const bool is_hybrid_family = mode == RayRenderMode::hybrid;
    const bool is_ellipsoid = mode == RayRenderMode::ellipsoid;
    const bool cache_hybrid = is_hybrid_family && backward;
    const bool cache_ellipsoid = is_ellipsoid && backward;
    DistortionWeights pixel_dist = training ? training->distortion : distortion;
    const bool use_distortion = backward && (pixel_dist.depth > 0.f || pixel_dist.rgb > 0.f);
    if (use_distortion) {
        pixel_dist.depth /= float(pixels);
        pixel_dist.rgb /= float(channels);
    }
    int* saved_core = (cache_hybrid || cache_ellipsoid) ? work.saved_core.get(pixels * std::size_t(resolved_k)) : nullptr;
    unsigned* hit_masks = (cache_hybrid && total) ? work.hit_masks.get(total * tile_warps) : nullptr;
    float* core_trans = cache_ellipsoid ? work.core_trans.get(pixels) : nullptr;
    float* core_prefix = cache_ellipsoid ? work.core_prefix.get(channels) : nullptr;
    int* tile_tail_end = cache_ellipsoid ? work.tile_tail_end.get(tiles_count) : nullptr;
    float4* dist_moments = use_distortion ? work.distortion_moments.get(pixels) : nullptr;
    float4* core_dist_prefix = (use_distortion && cache_ellipsoid) ? work.core_dist_prefix.get(pixels) : nullptr;
    float* dist_loss_ptr = use_distortion ? (training ? training->loss : core_loss) : nullptr;

    if constexpr (forward) {
        if (mode == RayRenderMode::global) {
            if (use_distortion)
                blend_global<false,true><<<tiles_count,tile_threads>>>(
                    packed,camera,near,ordered,limits,rgb,nullptr,nullptr,nullptr,dist_moments,pixel_dist,nullptr);
            else
                blend_global<false,false><<<tiles_count,tile_threads>>>(
                    packed,camera,near,ordered,limits,rgb,nullptr,nullptr,nullptr);
        } else if (mode == RayRenderMode::hybrid) {
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (cache_hybrid && use_distortion)
                    blend_hybrid_forward<K,false,true,true><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,rgb,saved_core,nullptr,hit_masks,dist_moments,pixel_dist,nullptr);
                else if (cache_hybrid)
                    blend_hybrid_forward<K,false,true,false><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,rgb,saved_core,nullptr,hit_masks);
                else
                    blend_hybrid_forward<K,false,false,false><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,rgb,nullptr,nullptr,nullptr);
            });
        } else {
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (cache_ellipsoid && use_distortion)
                    blend_ellipsoid_forward<K,true,true><<<tiles_count,tile_threads>>>(
                        packed,dmins,camera,near,ordered,limits,rgb,saved_core,core_trans,core_prefix,tile_tail_end,
                        dist_moments,core_dist_prefix,pixel_dist,nullptr);
                else if (cache_ellipsoid)
                    blend_ellipsoid_forward<K,true,false><<<tiles_count,tile_threads>>>(
                        packed,dmins,camera,near,ordered,limits,rgb,saved_core,core_trans,core_prefix,tile_tail_end);
                else
                    blend_ellipsoid_forward<K,false,false><<<tiles_count,tile_threads>>>(
                        packed,dmins,camera,near,ordered,limits,rgb,nullptr,nullptr,nullptr,nullptr);
            });
        }
        cuda_check(cudaGetLastError());
    } else if constexpr (backward) {
        // Standalone backward_gaussian_rays without prior forward: populate cache once using batched forward.
        if (mode == RayRenderMode::global && use_distortion) {
            auto* dummy_rgb = work.corrected.get(channels);
            blend_global<false,true><<<tiles_count,tile_threads>>>(
                packed,camera,near,ordered,limits,dummy_rgb,nullptr,nullptr,nullptr,dist_moments,pixel_dist,dist_loss_ptr);
            cuda_check(cudaGetLastError());
        } else if (is_hybrid_family) {
            auto* dummy_rgb = work.corrected.get(channels);
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (use_distortion)
                    blend_hybrid_forward<K,false,true,true><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,dummy_rgb,saved_core,nullptr,hit_masks,dist_moments,pixel_dist,dist_loss_ptr);
                else
                    blend_hybrid_forward<K,false,true,false><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,dummy_rgb,saved_core,nullptr,hit_masks);
            });
            cuda_check(cudaGetLastError());
        } else if (is_ellipsoid) {
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (use_distortion)
                    blend_ellipsoid_forward<K,true,true><<<tiles_count,tile_threads>>>(
                        packed,dmins,camera,near,ordered,limits,nullptr,saved_core,core_trans,core_prefix,tile_tail_end,
                        dist_moments,core_dist_prefix,pixel_dist,dist_loss_ptr);
                else
                    blend_ellipsoid_forward<K,true,false><<<tiles_count,tile_threads>>>(
                        packed,dmins,camera,near,ordered,limits,nullptr,saved_core,core_trans,core_prefix,tile_tail_end);
            });
            cuda_check(cudaGetLastError());
        }
    }

    if (training) {
        auto* image_gradient = work.image_gradient.get(channels);
        auto* coefficients = training->weight > 0.f ? work.ssim_coefficients.get(3*channels) : nullptr;
        float* predicted = rgb;
        if (training->photo) {
            predicted = work.corrected.get(channels);
            cuda_check(ppisp_apply(*training->photo,rgb,predicted,camera.width,camera.height,nullptr));
        }
        cuda_check(rgb_loss_adjoint(camera,predicted,training->target,training->weight,training->validity,
                                    coefficients,image_gradient,training->loss,training->target_bytes));
        if (training->photo) {
            cuda_check(ppisp_adjoint(*training->photo,rgb,image_gradient,predicted,camera.width,camera.height,nullptr));
            image_gradient = predicted;
        }
        prediction = rgb;
        upstream = image_gradient;
    }

    if constexpr (backward) {
        auto* adjoint = work.adjoints.get(rows);
        cuda_check(cudaMemsetAsync(adjoint,0,rows*sizeof(RayGradient)));
        if (mode == RayRenderMode::global) {
            if (use_distortion)
                blend_global<true,true><<<tiles_count,tile_threads>>>(
                    packed,camera,near,ordered,limits,nullptr,prediction,upstream,adjoint,dist_moments,pixel_dist);
            else
                blend_global<true,false><<<tiles_count,tile_threads>>>(
                    packed,camera,near,ordered,limits,nullptr,prediction,upstream,adjoint);
        } else if (mode == RayRenderMode::hybrid) {
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (use_distortion)
                    blend_hybrid_backward_cached<K,false,true><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,prediction,upstream,saved_core,nullptr,hit_masks,adjoint,dist_moments,pixel_dist);
                else
                    blend_hybrid_backward_cached<K,false,false><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,prediction,upstream,saved_core,nullptr,hit_masks,adjoint);
            });
        } else {
            const float dw = training ? training->core_distortion : core_distortion;
            const float vw = training ? training->core_variance : core_variance;
            float* loss_ptr = training ? training->loss : core_loss;
            const float normalizer = 1.f / float(pixels);
            const dim3 core_grid((camera.width + 15) / 16, (camera.height + 7) / 8);
            dispatch_core_size(resolved_k, [&](auto tag) {
                constexpr int K = decltype(tag)::value;
                if (dw != 0.f || vw != 0.f) {
                    if (use_distortion)
                        blend_ellipsoid_backward_core<K,true,true><<<core_grid,128>>>(
                            packed,camera,near,saved_core,core_trans,prediction,upstream,adjoint,
                            dw*normalizer,vw*normalizer,loss_ptr,dist_moments,pixel_dist);
                    else
                        blend_ellipsoid_backward_core<K,true,false><<<core_grid,128>>>(
                            packed,camera,near,saved_core,core_trans,prediction,upstream,adjoint,
                            dw*normalizer,vw*normalizer,loss_ptr);
                } else if (use_distortion) {
                    blend_ellipsoid_backward_core<K,false,true><<<core_grid,128>>>(
                        packed,camera,near,saved_core,core_trans,prediction,upstream,adjoint,
                        0.f,0.f,nullptr,dist_moments,pixel_dist);
                } else {
                    blend_ellipsoid_backward_core<K,false,false><<<core_grid,128>>>(
                        packed,camera,near,saved_core,core_trans,prediction,upstream,adjoint,
                        0.f,0.f,nullptr);
                }
                if (use_distortion)
                    blend_ellipsoid_backward_tail<K,true><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,tile_tail_end,saved_core,core_trans,core_prefix,
                        prediction,upstream,adjoint,dist_moments,core_dist_prefix,pixel_dist);
                else
                    blend_ellipsoid_backward_tail<K,false><<<tiles_count,tile_threads>>>(
                        packed,camera,near,ordered,limits,tile_tail_end,saved_core,core_trans,core_prefix,
                        prediction,upstream,adjoint);
            });
        }
        cuda_check(cudaGetLastError());
        if (mode == RayRenderMode::ellipsoid)
            ray_parameter_adjoint<true><<<blocks,threads>>>(parameters,count,camera,timestamp,degree,antialiasing,bf16,
                                                            counts,packed,adjoint,gradient,screen,access);
        else
            ray_parameter_adjoint<false><<<blocks,threads>>>(parameters,count,camera,timestamp,degree,antialiasing,bf16,
                                                             counts,packed,adjoint,gradient,screen,access);
        cuda_check(cudaGetLastError());
    }
}

RayWorkspace& thread_ray_workspace() {
    thread_local RayWorkspace work;
    return work;
}

} // namespace

void render_gaussian_rays(const float* parameters, std::size_t rows, const Camera& camera,
                          float timestamp, int degree, RayRenderMode mode, float* rgb, bool antialiasing,
                          const unsigned short* bf16_sh, bool directional, int core_size) {
    raster_rays<true,false>(thread_ray_workspace(),parameters,rows,camera,timestamp,directional ? degree : 0,
                            mode,antialiasing,bf16_sh,rgb,nullptr,nullptr,nullptr,nullptr,nullptr,
                            0.f,0.f,nullptr,{},core_size);
    cuda_check(cudaStreamSynchronize(nullptr));
}

void backward_gaussian_rays(const float* parameters, std::size_t rows, const Camera& camera,
                            float timestamp, int degree, RayRenderMode mode, const float* rgb,
                            const float* image_gradient, float* gradients, bool antialiasing,
                            float core_distortion, float core_variance, float* core_loss, int core_size, DistortionWeights distortion) {
    if (distortion.normal)
        throw std::invalid_argument("Ray normal distortion is unsupported by this kernel");
    if (!rgb || !image_gradient || !gradients)
        throw std::invalid_argument("Missing Gaussian ray adjoint buffers");
    cuda_check(cudaMemsetAsync(gradients,0,std::size_t(parameters_for_sh(degree))*rows*sizeof(float)));
    if (core_loss) cuda_check(cudaMemsetAsync(core_loss,0,sizeof(float)));
    raster_rays<false,true>(thread_ray_workspace(),parameters,rows,camera,timestamp,degree,mode,antialiasing,nullptr,
                           nullptr,rgb,image_gradient,gradients,nullptr,nullptr,
                           core_distortion,core_variance,core_loss,{},core_size,distortion);
    cuda_check(cudaStreamSynchronize(nullptr));
}

struct GaussianRayTrainer::Workspace : RayWorkspace {};

GaussianRayTrainer::GaussianRayTrainer() : scratch_(std::make_unique<Workspace>()) {}
GaussianRayTrainer::~GaussianRayTrainer() = default;

void GaussianRayTrainer::step(AdamState adam, const float* rates, std::size_t rows, const Camera& camera, float time,
                              RayRenderMode mode, const float* target, const unsigned char* target_bytes, float ssim,
                              RgbValidity validity, const PpispStep* photo, bool antialiasing, float* rgb,
                              float* position_gradient, float* loss, float core_distortion, float core_variance,
                              float opacity_regularizer, float scale_regularizer, int core_size, DistortionWeights distortion) {
    if (distortion.normal)
        throw std::invalid_argument("Ray normal distortion is unsupported by this kernel");
    auto& work = *scratch_;
    auto* gradients = work.coefficient_gradient.get(rows*adam.fields);
    if (position_gradient)
        cuda_check(cudaMemsetAsync(gradients,0,3*rows*sizeof(float)));
    const RayLoss objective{target,target_bytes,ssim,validity,photo,loss,core_distortion,core_variance,distortion};
    raster_rays<true,true>(work,adam.value,rows,camera,time,adam.directional_sh ? adam.sh_degree : 0,
                           mode,antialiasing,adam.bf16_sh,rgb,nullptr,nullptr,gradients,&objective,adam.screen_gradients,
                           0.f,0.f,nullptr,{adam.cached_values,adam.cached_appearance,adam.value_pages,
                                           adam.temporal_metadata,adam.gaussian_row_order,adam.value_stride,
                                           adam.cluster_bounds},core_size);
    adam.gradient = gradients;
    int* visible_count = nullptr;
    if (opacity_regularizer > 0.f || scale_regularizer > 0.f) {
        visible_count = work.visible_count.get(1);
        cuda_check(cudaMemsetAsync(visible_count,0,sizeof(int)));
        count_visible_rays<<<(rows+127)/128,128>>>(work.counts.data.get(),int(rows),visible_count);
        cuda_check(cudaGetLastError());
    }
    const auto launch = [&](auto packed,auto paged) {
        ray_adam<decltype(packed)::value,decltype(paged)::value><<<(rows+127)/128,128>>>(
            adam,rates,rows,work.adjoints.data.get(),work.counts.data.get(),visible_count,
            opacity_regularizer,scale_regularizer,loss);
    };
    if (adam.cached_moments)
        launch(std::true_type{},std::true_type{});
    else if (adam.packed_moments)
        launch(std::true_type{},std::false_type{});
    else
        launch(std::false_type{},std::false_type{});
    cuda_check(cudaGetLastError());
    if (position_gradient)
        cuda_check(cudaMemcpyAsync(position_gradient,gradients,3*rows*sizeof(float),cudaMemcpyDeviceToDevice));
}

}
