#include "effects/autofocus_cuda.hpp"
#include "core/gaussians.hpp"
#include "cuda/raster.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace blitz::effects {
namespace {

constexpr int kAfGridX = 16;
constexpr int kAfGridY = 16;
constexpr int kAfRays = kAfGridX * kAfGridY;
constexpr int kAfBins = 128;
constexpr float kAlphaCutoff = 1.0f / 255.0f;
constexpr float kMaxQ = 11.088899f;

void check_af_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

struct AfVec {
    float x, y, z;
    __device__ __forceinline__ AfVec operator+(AfVec b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ __forceinline__ AfVec operator*(float s) const { return {x * s, y * s, z * s}; }
    __device__ __forceinline__ float dot(AfVec b) const { return x * b.x + y * b.y + z * b.z; }
    __device__ __forceinline__ AfVec cross(AfVec b) const {
        return {fmaf(y, b.z, -z * b.y), fmaf(z, b.x, -x * b.z), fmaf(x, b.y, -y * b.x)};
    }
};

struct AfZoneConfig {
    float u0, u1, v0, v1;
    float target_u, target_v;
    float inv_two_sigma_sq;
    float prominence;
    float min_z, max_z;
    float log_min_z, inv_log_span;
    float near_z;
};

__device__ __forceinline__ float af_scale(float value) {
    return expf(fminf(8.0f, fmaxf(-16.0f, value)));
}

template<bool Ellipsoid>
__global__ void accumulate_af_splats_kernel(const float* __restrict__ values,
                                            std::size_t rows,
                                            Camera camera,
                                            float timestamp,
                                            bool antialiasing,
                                            AfZoneConfig zone,
                                            float* __restrict__ bins) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows)
        return;

    const auto read = [&](int param) -> float {
        return values[std::size_t(param) * rows + i];
    };
    const auto read_vec = [&](int param) -> AfVec {
        return {read(param), read(param + 1), read(param + 2)};
    };

    const float dt = timestamp - read(time);
    const float u_t = dt / af_scale(read(log_width));
    constexpr float gaussian_radius = 3.33f;
    const float t_rel = u_t / gaussian_radius;
    [[maybe_unused]] const float temporal_slice = 1.0f - t_rel * t_rel;
    float attenuation = 0.0f;
    if constexpr (Ellipsoid) {
        if (!(temporal_slice > 0.01f))
            return;
    } else {
        attenuation = expf(-0.5f * u_t * u_t) / (1.0f + expf(-read(opacity_logit)));
        if (!(attenuation >= kAlphaCutoff))
            return;
    }

    const float* m = camera.world_to_camera;
    const AfVec cam_rows[3]{{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}};
    const AfVec center = read_vec(x) + read_vec(vx) * dt;
    const AfVec point{
        cam_rows[0].dot(center) + m[3],
        cam_rows[1].dot(center) + m[7],
        cam_rows[2].dot(center) + m[11]
    };
    if (!isfinite(point.x) || !isfinite(point.y) || !isfinite(point.z))
        return;

    float sigmas[3]{
        af_scale(read(log_scale_x)),
        af_scale(read(log_scale_y)),
        af_scale(read(log_scale_z))
    };
    if constexpr (Ellipsoid) {
        const float longest = gaussian_radius * fmaxf(sigmas[0], fmaxf(sigmas[1], sigmas[2]));
        const float logit = fminf(read(opacity_logit), 4.59511985f);
        const float softplus = fmaxf(logit, 0.0f) + log1pf(expf(-fabsf(logit)));
        attenuation = 0.75f * softplus * temporal_slice / fmaxf(longest, 1e-8f);
        const float radius = gaussian_radius * sqrtf(temporal_slice);
        for (float& s : sigmas)
            s *= radius;
    }
    if (antialiasing && point.z > 0.0f) {
        const float pixel_width = point.z / fminf(camera.fx, camera.fy);
        for (float& s : sigmas) {
            const float filtered = hypotf(s, pixel_width);
            attenuation *= s / fmaxf(filtered, 1e-12f);
            s = filtered;
        }
    }
    if (!(attenuation > 0.0f) || (!Ellipsoid && attenuation < kAlphaCutoff))
        return;

    const float support = Ellipsoid
        ? 1.001f
        : sqrtf(fminf(kMaxQ, 2.0f * logf(attenuation / kAlphaCutoff)) + 0.002f);

    AfVec q = read_vec(qx);
    float w = read(qw);
    const float norm = w * w + q.dot(q);
    const float inv_norm = norm > 1e-12f ? rsqrtf(norm) : 0.0f;
    q = q * inv_norm;
    w = norm > 1e-12f ? w * inv_norm : 1.0f;

    AfVec axes[3], cov[3];
    for (int j = 0; j < 3; ++j) {
        const AfVec e{float(j == 0), float(j == 1), float(j == 2)};
        const AfVec world_axis = e + q.cross(q.cross(e) + e * w) * 2.0f;
        const AfVec cam_axis{
            cam_rows[0].dot(world_axis),
            cam_rows[1].dot(world_axis),
            cam_rows[2].dot(world_axis)
        };
        const float s = fmaxf(sigmas[j], 1e-8f);
        axes[j] = cam_axis * (1.0f / s);
        cov[j] = cam_axis * (s * support);
    }

    const float rx = sqrtf(cov[0].x * cov[0].x + cov[1].x * cov[1].x + cov[2].x * cov[2].x);
    const float ry = sqrtf(cov[0].y * cov[0].y + cov[1].y * cov[1].y + cov[2].y * cov[2].y);
    const float rz = sqrtf(cov[0].z * cov[0].z + cov[1].z * cov[1].z + cov[2].z * cov[2].z);

    if (point.z + rz <= zone.near_z || point.z + rz < zone.min_z || point.z - rz > zone.max_z)
        return;

    const float z_lo = fmaxf(zone.near_z, point.z - rz);
    const float z_hi = fmaxf(z_lo + 1e-6f, point.z + rz);
    const float x_lo = point.x - rx, x_hi = point.x + rx;
    const float y_lo = point.y - ry, y_hi = point.y + ry;

    const float tx_min = x_lo / (x_lo < 0.0f ? z_lo : z_hi);
    const float tx_max = x_hi / (x_hi > 0.0f ? z_lo : z_hi);
    const float ty_min = y_lo / (y_lo < 0.0f ? z_lo : z_hi);
    const float ty_max = y_hi / (y_hi > 0.0f ? z_lo : z_hi);

    const float inv_w = 1.0f / float(camera.width);
    const float inv_h = 1.0f / float(camera.height);
    const float u_min = (tx_min * camera.fx + camera.cx) * inv_w;
    const float u_max = (tx_max * camera.fx + camera.cx) * inv_w;
    const float v_min = (ty_min * camera.fy + camera.cy) * inv_h;
    const float v_max = (ty_max * camera.fy + camera.cy) * inv_h;

    if (u_max < zone.u0 || u_min > zone.u1 || v_max < zone.v0 || v_min > zone.v1)
        return;

    const float du_zone = fmaxf(zone.u1 - zone.u0, 1e-6f);
    const float dv_zone = fmaxf(zone.v1 - zone.v0, 1e-6f);
    const int ix0 = max(0, int(floorf((u_min - zone.u0) / du_zone * float(kAfGridX))));
    const int ix1 = min(kAfGridX - 1, int(floorf((u_max - zone.u0) / du_zone * float(kAfGridX))));
    const int iy0 = max(0, int(floorf((v_min - zone.v0) / dv_zone * float(kAfGridY))));
    const int iy1 = min(kAfGridY - 1, int(floorf((v_max - zone.v0) / dv_zone * float(kAfGridY))));
    if (ix0 > ix1 || iy0 > iy1)
        return;

    const AfVec origin{-axes[0].dot(point), -axes[1].dot(point), -axes[2].dot(point)};

    for (int iy = iy0; iy <= iy1; ++iy) {
        const float v_r = zone.v0 + (float(iy) + 0.5f) * (dv_zone / float(kAfGridY));
        const float ray_y = (v_r * float(camera.height) - camera.cy) / camera.fy;
        for (int ix = ix0; ix <= ix1; ++ix) {
            const float u_r = zone.u0 + (float(ix) + 0.5f) * (du_zone / float(kAfGridX));
            const float ray_x = (u_r * float(camera.width) - camera.cx) / camera.fx;
            const AfVec raw_ray{ray_x, ray_y, 1.0f};
            const float inv_ray_norm = rsqrtf(raw_ray.dot(raw_ray));
            const AfVec ray = raw_ray * inv_ray_norm;

            const AfVec d{
                axes[0].dot(ray),
                axes[1].dot(ray),
                axes[2].dot(ray)
            };
            const float d_len_sq = d.dot(d);
            if (!(d_len_sq >= 1e-24f))
                continue;
            const AfVec cr = origin.cross(d);
            const float cross_sq = cr.dot(cr);
            const float inv_len = __frcp_rn(d_len_sq);

            float tau = 0.0f;
            float z_hit = 0.0f;

            if constexpr (Ellipsoid) {
                if (cross_sq >= 0.99f * d_len_sq)
                    continue;
                const float r_sq = cross_sq * inv_len;
                const float midpoint = -origin.dot(d) * inv_len;
                const float half = sqrtf(fmaxf(0.0f, (1.0f - r_sq) * inv_len));
                const float near_dist = zone.near_z / fmaxf(ray.z, 1e-4f);
                const float lower = fmaxf(midpoint - half, near_dist);
                const float upper = midpoint + half;
                if (!(upper > lower) || !(half > 1e-8f))
                    continue;
                const float peak = attenuation * (1.0f - r_sq);
                const float inv_h = __frcp_rn(half);
                const float ua = (lower - midpoint) * inv_h;
                const float ub = (upper - midpoint) * inv_h;
                tau = fmaxf(0.0f, peak * half * ((ub - ua) - (ub * ub * ub - ua * ua * ua) * (1.0f / 3.0f)));
                z_hit = 0.5f * (lower + upper) * ray.z;
            } else {
                if (cross_sq > 11.09f * d_len_sq)
                    continue;
                const float near_dist = zone.near_z / fmaxf(ray.z, 1e-4f);
                const float peak = -origin.dot(d) * inv_len;
                const float t_dist = fmaxf(peak, near_dist);
                const float delta = t_dist - peak;
                const float q_val = fmaf(delta * delta, d_len_sq, cross_sq * inv_len);
                if (q_val > kMaxQ)
                    continue;
                const float alpha = fminf(0.99f, attenuation * __expf(-0.5f * q_val));
                if (alpha < kAlphaCutoff)
                    continue;
                tau = -__logf(1.0f - alpha);
                z_hit = t_dist * ray.z;
            }

            if (!(tau > 1e-4f) || z_hit < zone.min_z || z_hit > zone.max_z)
                continue;

            const float log_norm = (__logf(z_hit) - zone.log_min_z) * zone.inv_log_span;
            const int bin = min(kAfBins - 1, max(0, int(log_norm * float(kAfBins))));
            const int ray_id = iy * kAfGridX + ix;
            const int base = (ray_id * kAfBins + bin) * 2;
            atomicAdd(&bins[base + 0], tau);
            atomicAdd(&bins[base + 1], tau * z_hit);
        }
    }
}

__global__ void resolve_af_histogram_kernel(const float* __restrict__ bins,
                                            AfZoneConfig zone,
                                            float* __restrict__ out_result) {
    __shared__ float hist_w[kAfBins];
    __shared__ float hist_wz[kAfBins];
    __shared__ float smooth_w[kAfBins];

    const int tid = threadIdx.x;
    if (tid < kAfBins) {
        hist_w[tid] = 0.0f;
        hist_wz[tid] = 0.0f;
    }
    __syncthreads();

    if (tid < kAfRays) {
        const int ix = tid % kAfGridX;
        const int iy = tid / kAfGridX;
        const float du_zone = zone.u1 - zone.u0;
        const float dv_zone = zone.v1 - zone.v0;
        const float u_r = zone.u0 + (float(ix) + 0.5f) * (du_zone / float(kAfGridX));
        const float v_r = zone.v0 + (float(iy) + 0.5f) * (dv_zone / float(kAfGridY));
        const float du = u_r - zone.target_u;
        const float dv = v_r - zone.target_v;
        const float w_spatial = __expf(-(du * du + dv * dv) * zone.inv_two_sigma_sq);

        float T = 1.0f;
        const int ray_base = tid * kAfBins * 2;
        for (int b = 0; b < kAfBins; ++b) {
            const float tau = bins[ray_base + b * 2 + 0];
            if (tau > 1e-6f) {
                const float tau_z = bins[ray_base + b * 2 + 1];
                const float alpha_b = 1.0f - __expf(-fminf(tau, 20.0f));
                const float vis = T * alpha_b;
                const float z_mean = tau_z / tau;
                const float vw = w_spatial * vis;
                atomicAdd(&hist_w[b], vw);
                atomicAdd(&hist_wz[b], vw * z_mean);
                T *= (1.0f - alpha_b);
                if (T < 1e-3f)
                    break;
            }
        }
    }
    __syncthreads();

    if (tid < kAfBins) {
        const auto at = [&](int idx) -> float {
            return hist_w[min(kAfBins - 1, max(0, idx))];
        };
        smooth_w[tid] = (at(tid - 2) + 4.0f * at(tid - 1) + 6.0f * at(tid) +
                         4.0f * at(tid + 1) + at(tid + 2)) * (1.0f / 16.0f);
    }
    __syncthreads();

    if (tid == 0) {
        float total_w = 0.0f;
        float peak_max = 0.0f;
        int global_best = 0;
        for (int b = 0; b < kAfBins; ++b) {
            total_w += hist_w[b];
            if (smooth_w[b] > peak_max) {
                peak_max = smooth_w[b];
                global_best = b;
            }
        }
        if (!(total_w >= 0.02f && peak_max > 1e-6f)) {
            out_result[0] = -1.0f;
            out_result[1] = 0.0f;
            return;
        }

        const float threshold = zone.prominence * peak_max;
        int chosen = global_best;
        for (int b = 0; b < kAfBins; ++b) {
            const float cur = smooth_w[b];
            if (cur < threshold)
                continue;
            const float prev = b > 0 ? smooth_w[b - 1] : cur;
            const float next = (b + 1 < kAfBins) ? smooth_w[b + 1] : cur;
            if (cur >= prev && cur >= next) {
                chosen = b;
                break;
            }
        }

        const int lo = max(0, chosen - 2);
        const int hi = min(kAfBins - 1, chosen + 2);
        float w_sum = 0.0f;
        float wz_sum = 0.0f;
        for (int b = lo; b <= hi; ++b) {
            w_sum += hist_w[b];
            wz_sum += hist_wz[b];
        }
        out_result[0] = (w_sum > 1e-8f) ? (wz_sum / w_sum) : -1.0f;
        out_result[1] = total_w;
    }
}

} // namespace

SplatAutofocusSensor::~SplatAutofocusSensor() {
    if (d_bins_) cudaFree(d_bins_);
    if (d_result_) cudaFree(d_result_);
}

std::optional<double> SplatAutofocusSensor::measure(const float* d_values,
                                                    std::size_t count,
                                                    const Camera& camera,
                                                    float timestamp,
                                                    bool epanechnikov,
                                                    bool spatial_antialiasing,
                                                    const OpticsState& optics) {
    if (!d_values || count == 0 || camera.width <= 0 || camera.height <= 0 ||
        !(camera.fx > 0.0f && camera.fy > 0.0f) || optics.autofocus_mode == 3)
        return std::nullopt;

    const float min_z = std::max(0.02f, optics.autofocus_min_m);
    const float max_z = std::max(min_z * 1.02f, optics.autofocus_max_m);

    float target_u = 0.5f;
    float target_v = 0.5f;
    float half_u = 0.08f;
    float half_v = 0.08f;
    float sigma_uv = 0.045f;
    float prominence = 0.35f;

    if (optics.autofocus_mode == 1) {
        target_u = std::clamp(optics.autofocus_target[0], 0.0f, 1.0f);
        target_v = std::clamp(optics.autofocus_target[1], 0.0f, 1.0f);
        half_u = 0.07f;
        half_v = 0.07f;
        sigma_uv = 0.038f;
        prominence = 0.35f;
    } else if (optics.autofocus_mode == 2) {
        target_u = 0.5f;
        target_v = 0.5f;
        half_u = 0.24f;
        half_v = 0.24f;
        sigma_uv = 0.16f;
        prominence = 0.20f;
    }

    AfZoneConfig zone{};
    zone.u0 = std::clamp(target_u - half_u, 0.0f, 0.99f);
    zone.u1 = std::clamp(target_u + half_u, zone.u0 + 0.01f, 1.0f);
    zone.v0 = std::clamp(target_v - half_v, 0.0f, 0.99f);
    zone.v1 = std::clamp(target_v + half_v, zone.v0 + 0.01f, 1.0f);
    zone.target_u = target_u;
    zone.target_v = target_v;
    zone.inv_two_sigma_sq = 1.0f / (2.0f * sigma_uv * sigma_uv);
    zone.prominence = prominence;
    zone.min_z = min_z;
    zone.max_z = max_z;
    zone.log_min_z = std::log(min_z);
    zone.inv_log_span = 1.0f / std::max(1e-5f, std::log(max_z) - zone.log_min_z);
    zone.near_z = camera.clamped_projection ? clamped_near_depth : gaussian_near_depth;

    constexpr std::size_t kBinsFloats = std::size_t(kAfRays) * kAfBins * 2;
    if (!d_bins_)
        check_af_cuda(cudaMalloc(reinterpret_cast<void**>(&d_bins_), kBinsFloats * sizeof(float)),
                      "Allocate autofocus depth histogram");
    if (!d_result_)
        check_af_cuda(cudaMalloc(reinterpret_cast<void**>(&d_result_), 2 * sizeof(float)),
                      "Allocate autofocus result buffer");

    check_af_cuda(cudaMemsetAsync(d_bins_, 0, kBinsFloats * sizeof(float)),
                  "Clear autofocus depth histogram");

    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    if (epanechnikov) {
        accumulate_af_splats_kernel<true><<<blocks, 256>>>(
            d_values, count, camera, timestamp, spatial_antialiasing, zone, d_bins_);
    } else {
        accumulate_af_splats_kernel<false><<<blocks, 256>>>(
            d_values, count, camera, timestamp, spatial_antialiasing, zone, d_bins_);
    }
    check_af_cuda(cudaGetLastError(), "Autofocus splat accumulation");

    resolve_af_histogram_kernel<<<1, 256>>>(d_bins_, zone, d_result_);
    check_af_cuda(cudaGetLastError(), "Autofocus histogram resolution");

    float host_res[2]{-1.0f, 0.0f};
    check_af_cuda(cudaMemcpy(host_res, d_result_, sizeof(host_res), cudaMemcpyDeviceToHost),
                  "Download autofocus depth");

    if (host_res[0] > 0.0f && std::isfinite(host_res[0]))
        return std::clamp(static_cast<double>(host_res[0]),
                          static_cast<double>(optics.autofocus_min_m),
                          static_cast<double>(optics.autofocus_max_m));
    return std::nullopt;
}

} // namespace blitz::effects
