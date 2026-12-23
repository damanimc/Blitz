// Subframe 6-DoF correspondence helpers.
// Blitz launches the compact FP32 solver through CUDA Runtime without LibTorch.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxCams = 8;
constexpr int kMaxPairs = kMaxCams * (kMaxCams - 1) / 2;
constexpr float kTauScale = 100.0f;
constexpr float kTauScaleSq = kTauScale * kTauScale;

struct RigParams32 {
    float poses[kMaxCams * 12];   // 3x4 world(centered)-to-camera
    float ks[kMaxCams * 4];       // fx, fy, cx, cy
    float raws[kMaxCams * 4];     // raw fx, fy, cx, cy
    float dist[kMaxCams * 5];     // k1, k2, p1, p2, k3
    float cam_c[kMaxCams * 3];    // centered camera centers
    float max_static_span;
    float taus[kMaxCams];         // tau_seconds
    double origin[3];             // world rig centroid added back on output
    uint8_t has_dist[kMaxCams];
    uint8_t pair_a[kMaxPairs];
    uint8_t pair_b[kMaxPairs];
};

__device__ __forceinline__ float norm2f(float dx, float dy) {
    return sqrtf(dx * dx + dy * dy);
}

__device__ __forceinline__ void sample_map3(const float* __restrict__ map, float u, float v,
                                            int gw, int gh, float inv_w_gw, float inv_h_gh,
                                            float& o0, float& o1, float& o2) {
    float x = u * inv_w_gw - 0.5f;
    float y = v * inv_h_gh - 0.5f;
    int bx = static_cast<int>(floorf(x));
    int by = static_cast<int>(floorf(y));
    float fx = x - static_cast<float>(bx);
    float fy = y - static_cast<float>(by);
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    auto load_corner = [&](int px, int py, float& v0, float& v1, float& v2) {
        if (px >= 0 && px < gw && py >= 0 && py < gh) {
            const float* p = map + (py * gw + px) * 3;
            v0 = __ldg(p + 0);
            v1 = __ldg(p + 1);
            v2 = __ldg(p + 2);
        } else {
            v0 = -999.0f;
            v1 = -999.0f;
            v2 = -999.0f;
        }
    };
    float a0, a1, a2, b0, b1, b2, c0, c1, c2, d0, d1, d2;
    load_corner(bx,     by,     a0, a1, a2);
    load_corner(bx + 1, by,     b0, b1, b2);
    load_corner(bx,     by + 1, c0, c1, c2);
    load_corner(bx + 1, by + 1, d0, d1, d2);
    o0 = a0 * w00 + b0 * w10 + c0 * w01 + d0 * w11;
    o1 = a1 * w00 + b1 * w10 + c1 * w01 + d1 * w11;
    o2 = a2 * w00 + b2 * w10 + c2 * w01 + d2 * w11;
}

__device__ __forceinline__ void undistort_pt32(float u, float v, int c, const RigParams32& rig, float* out) {
    const float* raw = rig.raws + c * 4;
    const float* k = rig.ks + c * 4;
    float x0 = (u - raw[2]) / raw[0];
    float y0 = (v - raw[3]) / raw[1];
    float x = x0, y = y0;
    if (rig.has_dist[c]) {
        const float* d = rig.dist + c * 5;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            float r2 = x * x + y * y;
            float denom = 1.0f + ((d[4] * r2 + d[1]) * r2 + d[0]) * r2;
            if (denom <= 0.0f) { x = x0; y = y0; break; }
            float inv = 1.0f / denom;
            float dx = 2.0f * d[2] * x * y + d[3] * (r2 + 2.0f * x * x);
            float dy = d[2] * (r2 + 2.0f * y * y) + 2.0f * d[3] * x * y;
            x = (x0 - dx) * inv;
            y = (y0 - dy) * inv;
        }
    }
    out[0] = x * k[0] + k[2];
    out[1] = y * k[1] + k[3];
}

__device__ __forceinline__ void project_pt32(const float* x, const float* p, const float* k, float* uv, float& z) {
    float a = p[0] * x[0] + p[1] * x[1] + p[2] * x[2] + p[3];
    float b = p[4] * x[0] + p[5] * x[1] + p[6] * x[2] + p[7];
    z = p[8] * x[0] + p[9] * x[1] + p[10] * x[2] + p[11];
    float inv_d = 1.0f / fmaxf(z, 1e-7f);
    uv[0] = k[0] * a * inv_d + k[2];
    uv[1] = k[1] * b * inv_d + k[3];
}

__device__ __forceinline__ bool solve3x3_sf32(float s00, float s01, float s02, float s11, float s12, float s22,
                                              float b0, float b1, float b2, float* x) {
    float c00 = s11 * s22 - s12 * s12;
    float c01 = s02 * s12 - s01 * s22;
    float c02 = s01 * s12 - s02 * s11;
    float det = s00 * c00 + s01 * c01 + s02 * c02;
    if (!(fabsf(det) > 1e-12f) || !isfinite(det)) return false;
    float c11 = s00 * s22 - s02 * s02;
    float c12 = s01 * s02 - s00 * s12;
    float c22 = s00 * s11 - s01 * s01;
    float inv = 1.0f / det;
    x[0] = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
    x[1] = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
    x[2] = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
    return isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]);
}

__device__ __forceinline__ bool dlt_2_f32(const float* na, const float* nb, const float* pa, const float* pb, float* x) {
    float r[4][4] = {
        {na[0] * pa[8] - pa[0], na[0] * pa[9] - pa[1], na[0] * pa[10] - pa[2], -(na[0] * pa[11] - pa[3])},
        {na[1] * pa[8] - pa[4], na[1] * pa[9] - pa[5], na[1] * pa[10] - pa[6], -(na[1] * pa[11] - pa[7])},
        {nb[0] * pb[8] - pb[0], nb[0] * pb[9] - pb[1], nb[0] * pb[10] - pb[2], -(nb[0] * pb[11] - pb[3])},
        {nb[1] * pb[8] - pb[4], nb[1] * pb[9] - pb[5], nb[1] * pb[10] - pb[6], -(nb[1] * pb[11] - pb[7])},
    };
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s11 = 0.0f, s12 = 0.0f, s22 = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a0 = r[i][0], a1 = r[i][1], a2 = r[i][2], rh = r[i][3];
        s00 += a0 * a0; s01 += a0 * a1; s02 += a0 * a2; s11 += a1 * a1; s12 += a1 * a2; s22 += a2 * a2;
        b0 += a0 * rh; b1 += a1 * rh; b2 += a2 * rh;
    }
    return solve3x3_sf32(s00, s01, s02, s11, s12, s22, b0, b1, b2, x);
}

template <bool INDEX_BY_CAM = false>
__device__ __forceinline__ bool dlt_m_f32(const int* cams, const float (*uv)[2], int m, const RigParams32& rig, float* x) {
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s11 = 0.0f, s12 = 0.0f, s22 = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (int i = 0; i < m; ++i) {
        int c = cams[i];
        int ui = INDEX_BY_CAM ? c : i;
        const float* p = rig.poses + c * 12;
        const float* k = rig.ks + c * 4;
        float rx = (uv[ui][0] - k[2]) / k[0], ry = (uv[ui][1] - k[3]) / k[1];
        float r00 = rx * p[8] - p[0], r01 = rx * p[9] - p[1], r02 = rx * p[10] - p[2], rh0 = -(rx * p[11] - p[3]);
        float r10 = ry * p[8] - p[4], r11 = ry * p[9] - p[5], r12 = ry * p[10] - p[6], rh1 = -(ry * p[11] - p[7]);
        s00 += r00 * r00 + r10 * r10;
        s01 += r00 * r01 + r10 * r11;
        s02 += r00 * r02 + r10 * r12;
        s11 += r01 * r01 + r11 * r11;
        s12 += r01 * r02 + r11 * r12;
        s22 += r02 * r02 + r12 * r12;
        b0 += r00 * rh0 + r10 * rh1;
        b1 += r01 * rh0 + r11 * rh1;
        b2 += r02 * rh0 + r12 * rh1;
    }
    return solve3x3_sf32(s00, s01, s02, s11, s12, s22, b0, b1, b2, x);
}

// Well-conditioned FP32 6x6 Gaussian elimination with partial pivoting (tau scaled by 100x so cond ~ O(10)).
__device__ bool solve6x6_sf32(float M[6][7], float x[6]) {
    #pragma unroll
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        float best = fabsf(M[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            float v = fabsf(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-10f) || !isfinite(best)) return false;
        if (piv != col) {
            for (int c = col; c < 7; ++c) {
                float tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp;
            }
        }
        float inv = 1.0f / M[col][col];
        for (int r = col + 1; r < 6; ++r) {
            float f = M[r][col] * inv;
            M[r][col] = 0.0f;
            for (int c = col + 1; c < 7; ++c) M[r][c] -= f * M[col][c];
        }
    }
    #pragma unroll
    for (int r = 5; r >= 0; --r) {
        float s = M[r][6];
        for (int c = r + 1; c < 6; ++c) s -= M[r][c] * x[c];
        x[r] = s / M[r][r];
        if (!isfinite(x[r])) return false;
    }
    return true;
}

__device__ __forceinline__ void world_ray32(int c, const float* uv, const RigParams32& rig, float* rw) {
    const float* p = rig.poses + c * 12;
    const float* k = rig.ks + c * 4;
    float rx = (uv[0] - k[2]) / k[0];
    float ry = (uv[1] - k[3]) / k[1];
    float wx = p[0] * rx + p[4] * ry + p[8];
    float wy = p[1] * rx + p[5] * ry + p[9];
    float wz = p[2] * rx + p[6] * ry + p[10];
    float inv = rsqrtf(fmaxf(wx * wx + wy * wy + wz * wz, 1e-20f));
    rw[0] = wx * inv;
    rw[1] = wy * inv;
    rw[2] = wz * inv;
}

// Well-conditioned FP32 damped 6-DOF solver (X0_rel, V) using u_tau = 100 * tau, v_tilde = V / 100.
template <bool INDEX_BY_CAM = false>
__device__ bool fit_subframe_6dof_f32(
    const int* cams, const float (*uv)[2], const float* taus, int m,
    const RigParams32& rig,
    const float* v_prior, float w_prior_perp, float w_prior_para,
    const float* mean_dir, float w_rad_reg, float w_iso_reg,
    float* out_x, float* out_v, float& max_err) {

    float M[6][7] = {};
    for (int i = 0; i < m; ++i) {
        int c = cams[i];
        int ui = INDEX_BY_CAM ? c : i;
        float rw[3];
        world_ray32(c, uv[ui], rig, rw);
        const float* cc = rig.cam_c + c * 3;
        float utau = taus[ui] * kTauScale;
        float dC = rw[0] * cc[0] + rw[1] * cc[1] + rw[2] * cc[2];
        float BC[3] = { cc[0] - rw[0] * dC, cc[1] - rw[1] * dC, cc[2] - rw[2] * dC };
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            M[a][6] += BC[a];
            M[3 + a][6] += utau * BC[a];
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float bab = ((a == b) ? 1.0f : 0.0f) - rw[a] * rw[b];
                M[a][b] += bab;
                M[a][3 + b] += utau * bab;
                M[3 + a][b] += utau * bab;
                M[3 + a][3 + b] += utau * utau * bab;
            }
        }
    }

    float wr = w_rad_reg * kTauScaleSq;
    float wi = w_iso_reg * kTauScaleSq;
    float wpp = w_prior_para * kTauScaleSq;
    float wpe = w_prior_perp * kTauScaleSq;
    float vp_scaled[3] = {
        v_prior ? v_prior[0] * (1.0f / kTauScale) : 0.0f,
        v_prior ? v_prior[1] * (1.0f / kTauScale) : 0.0f,
        v_prior ? v_prior[2] * (1.0f / kTauScale) : 0.0f,
    };

    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            M[3 + a][3 + b] += wr * mean_dir[a] * mean_dir[b];
            if (v_prior) {
                float vp = (wpp - wpe) * mean_dir[a] * mean_dir[b] + ((a == b) ? wpe : 0.0f);
                M[3 + a][3 + b] += vp;
                M[3 + a][6] += vp * vp_scaled[b];
            }
        }
        M[3 + a][3 + a] += wi;
    }

    float th[6];
    if (!solve6x6_sf32(M, th)) return false;

    constexpr float kPxRadW = (1.0f / (65.0f * 65.0f)) * kTauScaleSq;
    constexpr float kPxIsoW = (1.0f / (320.0f * 320.0f)) * kTauScaleSq;
    for (int it = 0; it < 4; ++it) {
        #pragma unroll
        for (int r = 0; r < 6; ++r)
            #pragma unroll
            for (int col = 0; col < 7; ++col)
                M[r][col] = 0.0f;
        for (int i = 0; i < m; ++i) {
            int c = cams[i];
            int ui = INDEX_BY_CAM ? c : i;
            const float* P = rig.poses + c * 12;
            const float* K = rig.ks + c * 4;
            float utau = taus[ui] * kTauScale;
            float pos[3] = { th[0] + utau * th[3], th[1] + utau * th[4], th[2] + utau * th[5] };
            float xc = P[0] * pos[0] + P[1] * pos[1] + P[2] * pos[2] + P[3];
            float yc = P[4] * pos[0] + P[5] * pos[1] + P[6] * pos[2] + P[7];
            float zc = P[8] * pos[0] + P[9] * pos[1] + P[10] * pos[2] + P[11];
            if (!isfinite(zc) || zc <= 0.1f) return false;
            float iz = 1.0f / zc, iz2 = iz * iz;
            float r0 = (K[0] * xc * iz + K[2]) - uv[ui][0];
            float r1 = (K[1] * yc * iz + K[3]) - uv[ui][1];
            float j00 = K[0] * iz, j02 = -K[0] * xc * iz2;
            float j11 = K[1] * iz, j12 = -K[1] * yc * iz2;
            float J0[6], J1[6];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                float v0 = j00 * P[k] + j02 * P[8 + k];
                float v1 = j11 * P[4 + k] + j12 * P[8 + k];
                J0[k] = v0; J0[3 + k] = utau * v0;
                J1[k] = v1; J1[3 + k] = utau * v1;
            }
            #pragma unroll
            for (int r = 0; r < 6; ++r) {
                M[r][6] -= J0[r] * r0 + J1[r] * r1;
                for (int col = r; col < 6; ++col) {
                    M[r][col] += J0[r] * J0[col] + J1[r] * J1[col];
                }
            }
        }
        float vdotd = mean_dir[0] * th[3] + mean_dir[1] * th[4] + mean_dir[2] * th[5];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            M[3 + a][6] -= kPxRadW * vdotd * mean_dir[a] + kPxIsoW * th[3 + a];
            M[3 + a][3 + a] += kPxIsoW + 1e-6f * kTauScaleSq;
            for (int b = a; b < 3; ++b) {
                M[3 + a][3 + b] += kPxRadW * mean_dir[a] * mean_dir[b];
            }
            if (v_prior) {
                float vp_para = wpp * 1000.0f;
                float vp_perp = wpe * 1000.0f;
                float dv[3] = { th[3] - vp_scaled[0], th[4] - vp_scaled[1], th[5] - vp_scaled[2] };
                float dvdotd = dv[0] * mean_dir[0] + dv[1] * mean_dir[1] + dv[2] * mean_dir[2];
                M[3 + a][6] -= (vp_para - vp_perp) * dvdotd * mean_dir[a] + vp_perp * dv[a];
                M[3 + a][3 + a] += vp_perp;
                for (int b = a; b < 3; ++b) {
                    M[3 + a][3 + b] += (vp_para - vp_perp) * mean_dir[a] * mean_dir[b];
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 6; ++r)
            for (int col = 0; col < r; ++col)
                M[r][col] = M[col][r];
        float step[6];
        if (!solve6x6_sf32(M, step)) break;
        float sn2 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 6; ++r) { th[r] += step[r]; sn2 += step[r] * step[r]; }
        if (sn2 < 1e-8f) break;
    }

    max_err = 0.0f;
    for (int i = 0; i < m; ++i) {
        int c = cams[i];
        int ui = INDEX_BY_CAM ? c : i;
        float utau = taus[ui] * kTauScale;
        float pos[3] = { th[0] + utau * th[3], th[1] + utau * th[4], th[2] + utau * th[5] };
        float pr[2], z;
        project_pt32(pos, rig.poses + c * 12, rig.ks + c * 4, pr, z);
        if (!isfinite(z) || z <= 0.1f) return false;
        float pe = norm2f(pr[0] - uv[ui][0], pr[1] - uv[ui][1]);
        if (!isfinite(pe)) return false;
        if (pe > max_err) max_err = pe;
    }
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        out_x[k] = th[k];
        out_v[k] = th[3 + k] * kTauScale;
    }
    return true;
}

__device__ __forceinline__ void sample_rgb_u8(const uint8_t* __restrict__ images, int c, float u, float v, int w, int h, float* out_rgb) {
    int ix = min(w - 1, max(0, static_cast<int>(floorf(u))));
    int iy = min(h - 1, max(0, static_cast<int>(floorf(v))));
    int64_t off = (static_cast<int64_t>(c * h + iy) * w + ix) * 3;
    out_rgb[0] = __ldg(images + off + 0) * (1.0f / 255.0f);
    out_rgb[1] = __ldg(images + off + 1) * (1.0f / 255.0f);
    out_rgb[2] = __ldg(images + off + 2) * (1.0f / 255.0f);
}

template <typename xyz_scalar_t, typename err_scalar_t>
__global__ void __launch_bounds__(256, 2) subframe_pass1_kernel(
    const float* __restrict__ maps,
    const uint8_t* __restrict__ images,
    const uint8_t* __restrict__ motion_mask,
    RigParams32 rig,
    xyz_scalar_t* __restrict__ out_xyz,
    float* __restrict__ out_vel,
    float* __restrict__ out_uv,
    err_scalar_t* __restrict__ out_err,
    int16_t* __restrict__ out_obs,
    uint8_t* __restrict__ out_rgb,
    bool* __restrict__ out_valid,
    bool* __restrict__ out_pass2,
    float* __restrict__ vel_grid,
    int* __restrict__ vel_score,
    int nc, int gh, int gw, int h, int w,
    float static_tol, float dyn_tol, float conf_thresh, float max_vel) {

    int64_t area = static_cast<int64_t>(gh) * gw;
    int local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (local >= area) return;
    int pair = static_cast<int>(blockIdx.y);
    int64_t index = static_cast<int64_t>(pair) * area + local;

    out_valid[index] = false;
    out_pass2[index] = false;

    int a = rig.pair_a[pair];
    int b = rig.pair_b[pair];

    const float* fwd = maps + (a * nc + b) * area * 3;
    const float* rev = maps + (b * nc + a) * area * 3;

    float inv_w_gw = static_cast<float>(gw) / static_cast<float>(w);
    float inv_h_gh = static_cast<float>(gh) / static_cast<float>(h);
    int ly = local / gw;
    int lx = local - ly * gw;
    float raw_a[2] = {
        (static_cast<float>(lx) + 0.5f) * (static_cast<float>(w) / static_cast<float>(gw)),
        (static_cast<float>(ly) + 0.5f) * (static_cast<float>(h) / static_cast<float>(gh))
    };
    float raw_b[2] = { __ldg(fwd + local * 3 + 0), __ldg(fwd + local * 3 + 1) };
    float conf_ab = __ldg(fwd + local * 3 + 2);
    if (!(conf_ab >= conf_thresh && raw_b[0] >= 1.0f && raw_b[0] < w - 1.0f && raw_b[1] >= 1.0f && raw_b[1] < h - 1.0f))
        return;

    float bx, by, conf_ba;
    sample_map3(rev, raw_b[0], raw_b[1], gw, gh, inv_w_gw, inv_h_gh, bx, by, conf_ba);
    float cyc_ab = norm2f(bx - raw_a[0], by - raw_a[1]);

    float static_cyc_max = fmaxf(1.5f, 1.5f * (static_cast<float>(w) / static_cast<float>(gw)));
    bool static_cyc_ok = (conf_ba >= conf_thresh && cyc_ab <= static_cyc_max);
    bool dyn_cyc_ok = (conf_ab >= fmaxf(0.10f, conf_thresh) && conf_ba >= fmaxf(0.08f, conf_thresh * 0.8f) && cyc_ab <= 6.0f);
    if (!static_cyc_ok && !dyn_cyc_ok) return;

    float raw_all[kMaxCams][2];
    float uv_all[kMaxCams][2];
    float conf_all[kMaxCams];
    float cyc_all[kMaxCams];
    uint8_t has_cam_mask = static_cast<uint8_t>((1u << a) | (1u << b));

    raw_all[a][0] = raw_a[0]; raw_all[a][1] = raw_a[1];
    raw_all[b][0] = raw_b[0]; raw_all[b][1] = raw_b[1];
    conf_all[a] = conf_ab; conf_all[b] = conf_ba;
    cyc_all[a] = 0.0f; cyc_all[b] = cyc_ab;

    for (int c = 0; c < nc; ++c) {
        if (c == a || c == b) continue;
        const float* fac = maps + (a * nc + c) * area * 3;
        const float* fca = maps + (c * nc + a) * area * 3;
        float ux = __ldg(fac + local * 3 + 0), uy = __ldg(fac + local * 3 + 1);
        float cf = __ldg(fac + local * 3 + 2);
        bool okc = false;
        if (cf >= conf_thresh && ux >= 1.0f && ux < w - 1.0f && uy >= 1.0f && uy < h - 1.0f) {
            float rx, ry, cr;
            sample_map3(fca, ux, uy, gw, gh, inv_w_gw, inv_h_gh, rx, ry, cr);
            float cy = norm2f(rx - raw_a[0], ry - raw_a[1]);
            if (cr >= conf_thresh * 0.6f && cy <= 6.0f) {
                raw_all[c][0] = ux; raw_all[c][1] = uy;
                conf_all[c] = fminf(cf, cr); cyc_all[c] = cy;
                okc = true;
            }
        }
        if (!okc) {
            const float* fbc = maps + (b * nc + c) * area * 3;
            const float* fcb = maps + (c * nc + b) * area * 3;
            float ux2, uy2, cf2;
            sample_map3(fbc, raw_b[0], raw_b[1], gw, gh, inv_w_gw, inv_h_gh, ux2, uy2, cf2);
            if (cf2 >= fmaxf(0.10f, conf_thresh) && ux2 >= 1.0f && ux2 < w - 1.0f && uy2 >= 1.0f && uy2 < h - 1.0f) {
                float rx2, ry2, cr2;
                sample_map3(fcb, ux2, uy2, gw, gh, inv_w_gw, inv_h_gh, rx2, ry2, cr2);
                float cy2 = norm2f(rx2 - raw_b[0], ry2 - raw_b[1]);
                if (cr2 >= fmaxf(0.08f, conf_thresh * 0.8f) && cy2 <= 6.0f) {
                    raw_all[c][0] = ux2; raw_all[c][1] = uy2;
                    conf_all[c] = fminf(cf2, cr2); cyc_all[c] = cy2;
                    okc = true;
                }
            }
        }
        if (okc) has_cam_mask |= static_cast<uint8_t>(1u << c);
    }

    for (int c = 0; c < nc; ++c) {
        if (has_cam_mask & (1u << c)) {
            undistort_pt32(raw_all[c][0], raw_all[c][1], c, rig, uv_all[c]);
        }
    }

    float rgb_a[3], rgb_b[3];
    sample_rgb_u8(images, a, raw_a[0], raw_a[1], w, h, rgb_a);
    sample_rgb_u8(images, b, raw_b[0], raw_b[1], w, h, rgb_b);
    float rgb_mid[3] = { 0.5f * (rgb_a[0] + rgb_b[0]), 0.5f * (rgb_a[1] + rgb_b[1]), 0.5f * (rgb_a[2] + rgb_b[2]) };
    float col_diff_ab = (fabsf(rgb_a[0] - rgb_b[0]) + fabsf(rgb_a[1] - rgb_b[1]) + fabsf(rgb_a[2] - rgb_b[2])) * (1.0f / 3.0f);

    bool conflict_for_dyn = false;
    int conflict_cnt = 0;
    float static_X[3], static_err = 1e9f;
    int static_cnt = 0;
    uint8_t static_mask = 0;

    if (static_cyc_ok) {
        const float* pa = rig.poses + a * 12;
        const float* pb = rig.poses + b * 12;
        const float* ka = rig.ks + a * 4;
        const float* kb = rig.ks + b * 4;
        float na[2] = { (uv_all[a][0] - ka[2]) / ka[0], (uv_all[a][1] - ka[3]) / ka[1] };
        float nb[2] = { (uv_all[b][0] - kb[2]) / kb[0], (uv_all[b][1] - kb[3]) / kb[1] };
        if (dlt_2_f32(na, nb, pa, pb, static_X)) {
            float qa[2], qb[2], za, zb;
            project_pt32(static_X, pa, ka, qa, za);
            project_pt32(static_X, pb, kb, qb, zb);
            float err2 = fmaxf(norm2f(qa[0] - uv_all[a][0], qa[1] - uv_all[a][1]),
                               norm2f(qb[0] - uv_all[b][0], qb[1] - uv_all[b][1]));
            float rwa[3], rwb[3];
            world_ray32(a, uv_all[a], rig, rwa);
            world_ray32(b, uv_all[b], rig, rwb);
            float dot_ab = fabsf(rwa[0] * rwb[0] + rwa[1] * rwb[1] + rwa[2] * rwb[2]);
            // Low-parallax background can still have independently verified multi-camera support.
            // Keep the one-degree requirement for pairs; require a third view below it.
            const bool weak_parallax = dot_ab > 0.9998477f;
            if (za > 0.1f && zb > 0.1f && dot_ab < 1.f && err2 <= static_tol) {
                static_cnt = 2;
                static_err = err2;
                static_mask = static_cast<uint8_t>((1u << a) | (1u << b));
                float earliest = fminf(rig.taus[a],rig.taus[b]), latest = fmaxf(rig.taus[a],rig.taus[b]);
                for (int c = 0; c < nc; ++c) {
                    if (c == a || c == b) continue;
                    if (rig.max_static_span > 0.f &&
                        fmaxf(latest,rig.taus[c])-fminf(earliest,rig.taus[c]) > rig.max_static_span)
                        continue;
                    float pc[2], zc;
                    project_pt32(static_X, rig.poses + c * 12, rig.ks + c * 4, pc, zc);
                    if (!(zc > 0.1f)) continue;
                    if (has_cam_mask & (1u << c)) {
                        float pe = norm2f(pc[0] - uv_all[c][0], pc[1] - uv_all[c][1]);
                        if (pe <= static_tol) {
                            static_mask |= static_cast<uint8_t>(1u << c);
                            static_err = fmaxf(static_err, pe);
                            ++static_cnt;
                            earliest = fminf(earliest,rig.taus[c]);
                            latest = fmaxf(latest,rig.taus[c]);
                        } else if (pe > 3.5f && conf_all[c] >= 0.35f && cyc_all[c] <= 5.0f) {
                            float rgb_c[3]; sample_rgb_u8(images, c, raw_all[c][0], raw_all[c][1], w, h, rgb_c);
                            float dc = (fabsf(rgb_c[0] - rgb_mid[0]) + fabsf(rgb_c[1] - rgb_mid[1]) + fabsf(rgb_c[2] - rgb_mid[2])) * (1.0f / 3.0f);
                            if (dc <= 0.25f) ++conflict_cnt;
                        }
                    } else {
                        const float* fac = maps + (a * nc + c) * area * 3;
                        float cf = __ldg(fac + local * 3 + 2);
                        if (cf >= conf_thresh) {
                            float mx = __ldg(fac + local * 3 + 0), my = __ldg(fac + local * 3 + 1);
                            if (mx >= 1.0f && mx < w - 1.0f && my >= 1.0f && my < h - 1.0f) {
                                float mu[2];
                                undistort_pt32(mx, my, c, rig, mu);
                                float pe = norm2f(pc[0] - mu[0], pc[1] - mu[1]);
                                if (pe <= static_tol) {
                                    uv_all[c][0] = mu[0]; uv_all[c][1] = mu[1];
                                    static_mask |= static_cast<uint8_t>(1u << c);
                                    static_err = fmaxf(static_err, pe);
                                    ++static_cnt;
                                    earliest = fminf(earliest,rig.taus[c]);
                                    latest = fmaxf(latest,rig.taus[c]);
                                }
                            }
                        }
                    }
                }
                if (static_cnt == 2 && fminf(conf_ab, conf_ba) < 0.22f && col_diff_ab > 0.28f) {
                    static_cnt = 0;
                    static_err = 1e9f;
                }
                conflict_for_dyn = (static_cnt == 2) ? (conflict_cnt > 0) : (conflict_cnt >= static_cnt - 1);
                if (static_cnt >= (weak_parallax ? 3 : 2) && !conflict_for_dyn) {
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        out_xyz[index * 3 + k] = static_cast<xyz_scalar_t>(static_cast<double>(static_X[k]) + rig.origin[k]);
                        out_vel[index * 3 + k] = 0.0f;
                    }
                    for (int c = 0; c < nc; ++c) {
                        const bool has_s = (static_mask & (1u << c)) != 0;
                        *reinterpret_cast<float2*>(out_uv + (index * nc + c) * 2) =
                            has_s ? make_float2(uv_all[c][0], uv_all[c][1]) : make_float2(NAN, NAN);
                    }
                    int ix = min(w - 1, max(0, static_cast<int>(floorf(raw_a[0]))));
                    int iy = min(h - 1, max(0, static_cast<int>(floorf(raw_a[1]))));
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        out_rgb[index * 3 + k] = __ldg(images + (static_cast<int64_t>(a * h + iy) * w + ix) * 3 + k);
                    }
                    out_err[index] = static_cast<err_scalar_t>(static_err);
                    out_obs[index] = static_cast<int16_t>(static_cnt);
                    out_valid[index] = true;
                    return;
                }
            }
        }
    }

    if (max_vel == 0.f)
        return;

    if (motion_mask != nullptr) {
        int ixa = min(w - 1, max(0, static_cast<int>(floorf(raw_a[0]))));
        int iya = min(h - 1, max(0, static_cast<int>(floorf(raw_a[1]))));
        int ixb = min(w - 1, max(0, static_cast<int>(floorf(raw_b[0]))));
        int iyb = min(h - 1, max(0, static_cast<int>(floorf(raw_b[1]))));
        bool moving_a = __ldg(motion_mask + (static_cast<int64_t>(a) * h + iya) * w + ixa) != 0;
        bool moving_b = __ldg(motion_mask + (static_cast<int64_t>(b) * h + iyb) * w + ixb) != 0;
        if (!moving_a && !moving_b)
            return;
    }

    int cams_d[kMaxCams];
    int m_d = 0;

    if (dyn_cyc_ok && col_diff_ab <= 0.18f) {
        cams_d[m_d++] = a;
        cams_d[m_d++] = b;
        for (int c = 0; c < nc; ++c) {
            if (c == a || c == b || !(has_cam_mask & (1u << c))) continue;
            float rgb_c[3]; sample_rgb_u8(images, c, raw_all[c][0], raw_all[c][1], w, h, rgb_c);
            float dc = (fabsf(rgb_c[0] - rgb_mid[0]) + fabsf(rgb_c[1] - rgb_mid[1]) + fabsf(rgb_c[2] - rgb_mid[2])) * (1.0f / 3.0f);
            if (dc <= 0.18f) {
                cams_d[m_d++] = c;
            }
        }
    }

    bool emitted_dyn = false;
    if (m_d >= 3) {
        float t_min = 1e9f, t_max = -1e9f;
        for (int i = 0; i < m_d; ++i) {
            float ti = rig.taus[cams_d[i]];
            if (ti < t_min) t_min = ti;
            if (ti > t_max) t_max = ti;
        }
        float mean_dir[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < m_d; ++i) {
            int ci = cams_d[i];
            float r[3];
            world_ray32(ci, uv_all[ci], rig, r);
            mean_dir[0] += r[0]; mean_dir[1] += r[1]; mean_dir[2] += r[2];
        }
        float inv_mdn = rsqrtf(fmaxf(mean_dir[0]*mean_dir[0] + mean_dir[1]*mean_dir[1] + mean_dir[2]*mean_dir[2], 1e-20f));
        mean_dir[0] *= inv_mdn; mean_dir[1] *= inv_mdn; mean_dir[2] *= inv_mdn;

        if (t_max - t_min >= 0.003f) {
            auto try_subset = [&](const int* sc, int sm,
                                  float* bx_out, float* bv_out, float& berr_out) -> bool {
                float tmax = -1e9f, tmin = 1e9f;
                for (int i = 0; i < sm; ++i) {
                    float ti = rig.taus[sc[i]];
                    tmin = fminf(tmin, ti);
                    tmax = fmaxf(tmax, ti);
                }
                if (tmax - tmin < 0.003f) return false;
                float Xs_sub[3];
                float stat_e = 1e9f;
                if (dlt_m_f32<true>(sc, uv_all, sm, rig, Xs_sub)) {
                    stat_e = 0.0f;
                    for (int i = 0; i < sm; ++i) {
                        int ci = sc[i];
                        float p2[2], z;
                        project_pt32(Xs_sub, rig.poses + ci * 12, rig.ks + ci * 4, p2, z);
                        stat_e = (z > 0.1f) ? fmaxf(stat_e, norm2f(p2[0] - uv_all[ci][0], p2[1] - uv_all[ci][1])) : 1e9f;
                    }
                }
                float cand_x[3], cand_v[3], cand_e;
                if (!fit_subframe_6dof_f32<true>(sc, uv_all, rig.taus, sm, rig, nullptr, 0.0f, 0.0f, mean_dir, 1.5e-3f, 2e-5f, cand_x, cand_v, cand_e))
                    return false;
                float vnorm = sqrtf(cand_v[0]*cand_v[0] + cand_v[1]*cand_v[1] + cand_v[2]*cand_v[2]);
                if (cand_e > fminf(dyn_tol, 2.2f) || vnorm > max_vel) return false;
                if (!(stat_e > 1.8f && cand_e < stat_e * 0.60f)) return false;
                for (int k = 0; k < 3; ++k) { bx_out[k] = cand_x[k]; bv_out[k] = cand_v[k]; }
                berr_out = cand_e;
                return true;
            };

            float best_x[3], best_v[3], best_e = 1e9f;
            int best_m = 0;
            int best_drop = -1;

            if (try_subset(cams_d, m_d, best_x, best_v, best_e)) {
                best_m = m_d;
            } else if (m_d == 4) {
                for (int drop = 2; drop < 4; ++drop) {
                    int sc[3], si = 0;
                    for (int i = 0; i < 4; ++i) {
                        if (i == drop) continue;
                        sc[si++] = cams_d[i];
                    }
                    float cx[3], cv[3], ce;
                    if (try_subset(sc, 3, cx, cv, ce) && ce < best_e) {
                        best_m = 3; best_e = ce; best_drop = drop;
                        for (int k = 0; k < 3; ++k) { best_x[k] = cx[k]; best_v[k] = cv[k]; }
                    }
                }
            }

            if (best_m >= 3) {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    out_xyz[index * 3 + k] = static_cast<xyz_scalar_t>(static_cast<double>(best_x[k]) + rig.origin[k]);
                    out_vel[index * 3 + k] = best_v[k];
                }
                for (int c = 0; c < nc; ++c) {
                    *reinterpret_cast<float2*>(out_uv + (index * nc + c) * 2) = make_float2(NAN, NAN);
                }
                for (int i = 0; i < m_d; ++i) {
                    if (i == best_drop) continue;
                    int c = cams_d[i];
                    *reinterpret_cast<float2*>(out_uv + (index * nc + c) * 2) = make_float2(uv_all[c][0], uv_all[c][1]);

                    int gx = min(gw - 1, max(0, static_cast<int>(floorf(raw_all[c][0] * inv_w_gw))));
                    int gy = min(gh - 1, max(0, static_cast<int>(floorf(raw_all[c][1] * inv_h_gh))));
                    const float* pc = rig.poses + c * 12;
                    float zc = pc[8] * best_x[0] + pc[9] * best_x[1] + pc[10] * best_x[2] + pc[11];
                    int sc_q = static_cast<int>((best_m * 100.0f - best_e * 10.0f) * 1000.0f);
                    int64_t gidx = static_cast<int64_t>(c * area) + gy * gw + gx;
                    int prev = atomicMax(vel_score + gidx, sc_q);
                    if (sc_q > prev) {
                        vel_grid[gidx * 4 + 0] = best_v[0];
                        vel_grid[gidx * 4 + 1] = best_v[1];
                        vel_grid[gidx * 4 + 2] = best_v[2];
                        vel_grid[gidx * 4 + 3] = zc;
                    }
                }
                int ix = min(w - 1, max(0, static_cast<int>(floorf(raw_a[0]))));
                int iy = min(h - 1, max(0, static_cast<int>(floorf(raw_a[1]))));
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    out_rgb[index * 3 + k] = __ldg(images + (static_cast<int64_t>(a * h + iy) * w + ix) * 3 + k);
                }
                out_err[index] = static_cast<err_scalar_t>(best_e);
                out_obs[index] = static_cast<int16_t>(best_m);
                out_valid[index] = true;
                emitted_dyn = true;
            }
        }
    }

    if (!emitted_dyn && static_cyc_ok && conflict_for_dyn && cyc_ab <= 1.2f && static_err <= 1.2f && static_cnt >= 2) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            out_xyz[index * 3 + k] = static_cast<xyz_scalar_t>(static_cast<double>(static_X[k]) + rig.origin[k]);
            out_vel[index * 3 + k] = 0.0f;
        }
        for (int c = 0; c < nc; ++c) {
            const bool has_s = (static_mask & (1u << c)) != 0;
            out_uv[(index * nc + c) * 2 + 0] = has_s ? uv_all[c][0] : NAN;
            out_uv[(index * nc + c) * 2 + 1] = has_s ? uv_all[c][1] : NAN;
        }
        int ix = min(w - 1, max(0, static_cast<int>(floorf(raw_a[0]))));
        int iy = min(h - 1, max(0, static_cast<int>(floorf(raw_a[1]))));
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            out_rgb[index * 3 + k] = __ldg(images + (static_cast<int64_t>(a * h + iy) * w + ix) * 3 + k);
        }
        out_err[index] = static_cast<err_scalar_t>(static_err);
        out_obs[index] = static_cast<int16_t>(static_cnt);
        out_valid[index] = true;
        return;
    }

    if (!emitted_dyn && conf_ab >= fmaxf(0.15f, conf_thresh) && conf_ba >= fmaxf(0.12f, conf_thresh) && cyc_ab <= 5.0f && col_diff_ab <= 0.18f) {
        out_pass2[index] = true;
    }
}

template <typename xyz_scalar_t, typename err_scalar_t>
__global__ void __launch_bounds__(256, 3) subframe_pass2_knn_kernel(
    const float* __restrict__ maps,
    const uint8_t* __restrict__ images,
    RigParams32 rig,
    const int64_t* __restrict__ cand_indices,
    const float* __restrict__ vel_grid,
    const int* __restrict__ vel_score,
    xyz_scalar_t* __restrict__ out_xyz,
    float* __restrict__ out_vel,
    float* __restrict__ out_uv,
    err_scalar_t* __restrict__ out_err,
    int16_t* __restrict__ out_obs,
    uint8_t* __restrict__ out_rgb,
    bool* __restrict__ out_valid,
    int64_t num_cands, int nc, int gh, int gw, int h, int w,
    float dyn_tol, float max_vel) {

    int64_t cid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cid >= num_cands) return;

    int64_t index = cand_indices[cid];
    int64_t area = static_cast<int64_t>(gh) * gw;
    int pair = static_cast<int>(index / area);
    int local = static_cast<int>(index - static_cast<int64_t>(pair) * area);
    int a = rig.pair_a[pair];
    int b = rig.pair_b[pair];

    float inv_w_gw = static_cast<float>(gw) / static_cast<float>(w);
    float inv_h_gh = static_cast<float>(gh) / static_cast<float>(h);
    const float* fwd = maps + (a * nc + b) * area * 3;
    float raw_a[2] = {
        (static_cast<float>(local % gw) + 0.5f) * (static_cast<float>(w) / static_cast<float>(gw)),
        (static_cast<float>(local / gw) + 0.5f) * (static_cast<float>(h) / static_cast<float>(gh))
    };
    float raw_b[2] = { __ldg(fwd + local * 3 + 0), __ldg(fwd + local * 3 + 1) };

    float ua[2], ub[2];
    undistort_pt32(raw_a[0], raw_a[1], a, rig, ua);
    undistort_pt32(raw_b[0], raw_b[1], b, rig, ub);

    float wsum = 0.0f, vx_s = 0.0f, vy_s = 0.0f, vz_s = 0.0f, za_s = 0.0f, waz = 0.0f;
    int gxa = min(gw - 1, max(0, static_cast<int>(floorf(raw_a[0] * inv_w_gw))));
    int gya = min(gh - 1, max(0, static_cast<int>(floorf(raw_a[1] * inv_h_gh))));
    int gxb = min(gw - 1, max(0, static_cast<int>(floorf(raw_b[0] * inv_w_gw))));
    int gyb = min(gh - 1, max(0, static_cast<int>(floorf(raw_b[1] * inv_h_gh))));

    constexpr int kRad = 14;
    auto gather_knn = [&](int cam, int cx0, int cy0, bool is_a) {
        int y0 = max(0, cy0 - kRad), y1 = min(gh - 1, cy0 + kRad);
        int x0 = max(0, cx0 - kRad), x1 = min(gw - 1, cx0 + kRad);
        for (int yy = y0; yy <= y1; ++yy) {
            int dy = yy - cy0;
            for (int xx = x0; xx <= x1; ++xx) {
                int64_t gidx = static_cast<int64_t>(cam * area) + yy * gw + xx;
                if (__ldg(vel_score + gidx) <= 0) continue;
                int dx = xx - cx0;
                float w_ij = 1.0f / static_cast<float>(1 + dx * dx + dy * dy);
                float4 vg = *reinterpret_cast<const float4*>(vel_grid + gidx * 4);
                vx_s += w_ij * vg.x;
                vy_s += w_ij * vg.y;
                vz_s += w_ij * vg.z;
                wsum += w_ij;
                if (is_a) {
                    za_s += w_ij * vg.w;
                    waz += w_ij;
                }
            }
        }
    };
    gather_knn(a, gxa, gya, true);
    gather_knn(b, gxb, gyb, false);

    bool has_knn = (wsum > 0.0f);
    if (!has_knn) return;
    float inv_ws = 1.0f / wsum;
    float v_knn[3] = { vx_s * inv_ws, vy_s * inv_ws, vz_s * inv_ws };
    float v_knn_norm = sqrtf(v_knn[0]*v_knn[0] + v_knn[1]*v_knn[1] + v_knn[2]*v_knn[2]);
    if (v_knn_norm <= 0.01f) return;
    float z_hint = (waz > 0.0f) ? (za_s / waz) : 0.0f;

    bool near_sync = (fabsf(rig.taus[a] - rig.taus[b]) <= 0.0022f);

    float X_out[3], V_out[3], err_out = 1e9f;
    const float* pa = rig.poses + a * 12;
    const float* pb = rig.poses + b * 12;
    const float* ka = rig.ks + a * 4;
    const float* kb = rig.ks + b * 4;

    float rwa[3], rwb[3];
    world_ray32(a, ua, rig, rwa);
    world_ray32(b, ub, rig, rwb);
    if (fabsf(rwa[0]*rwb[0] + rwa[1]*rwb[1] + rwa[2]*rwb[2]) > 0.99965f) return;

    if (near_sync) {
        float na[2] = { (ua[0] - ka[2]) / ka[0], (ua[1] - ka[3]) / ka[1] };
        float nb[2] = { (ub[0] - kb[2]) / kb[0], (ub[1] - kb[3]) / kb[1] };
        float Xm[3];
        if (!dlt_2_f32(na, nb, pa, pb, Xm)) return;
        float qa[2], qb[2], za, zb;
        project_pt32(Xm, pa, ka, qa, za);
        project_pt32(Xm, pb, kb, qb, zb);
        err_out = fmaxf(norm2f(qa[0] - ua[0], qa[1] - ua[1]), norm2f(qb[0] - ub[0], qb[1] - ub[1]));
        if (!(za > 0.1f && zb > 0.1f && err_out <= fminf(dyn_tol, 2.0f))) return;
        float t_mp = 0.5f * (rig.taus[a] + rig.taus[b]);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            V_out[k] = v_knn[k];
            X_out[k] = Xm[k] - V_out[k] * t_mp;
        }
    } else {
        int cams2[2] = { a, b };
        float uv2[2][2] = { {ua[0], ua[1]}, {ub[0], ub[1]} };
        float tau2[2] = { rig.taus[a], rig.taus[b] };
        float mean_dir[3] = { 0.5f*(rwa[0]+rwb[0]), 0.5f*(rwa[1]+rwb[1]), 0.5f*(rwa[2]+rwb[2]) };
        float inv_mdn = rsqrtf(fmaxf(mean_dir[0]*mean_dir[0] + mean_dir[1]*mean_dir[1] + mean_dir[2]*mean_dir[2], 1e-20f));
        mean_dir[0] *= inv_mdn; mean_dir[1] *= inv_mdn; mean_dir[2] *= inv_mdn;
        if (!fit_subframe_6dof_f32(cams2, uv2, tau2, 2, rig, v_knn, 5e-4f, 2.5e-2f, mean_dir, 1e-4f, 1e-6f, X_out, V_out, err_out))
            return;
        float za = pa[8]*X_out[0] + pa[9]*X_out[1] + pa[10]*X_out[2] + pa[11];
        float zb = pb[8]*X_out[0] + pb[9]*X_out[1] + pb[10]*X_out[2] + pb[11];
        float vnorm = sqrtf(V_out[0]*V_out[0] + V_out[1]*V_out[1] + V_out[2]*V_out[2]);
        if (!(za > 0.1f && zb > 0.1f && err_out <= fminf(dyn_tol, 2.0f) && vnorm <= max_vel)) return;
        if (!(z_hint > 0.1f && fabsf(za - z_hint) <= 0.25f * z_hint)) return;
    }

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        out_xyz[index * 3 + k] = static_cast<xyz_scalar_t>(static_cast<double>(X_out[k]) + rig.origin[k]);
        out_vel[index * 3 + k] = V_out[k];
    }
    for (int c = 0; c < nc; ++c) {
        out_uv[(index * nc + c) * 2 + 0] = NAN;
        out_uv[(index * nc + c) * 2 + 1] = NAN;
    }
    out_uv[(index * nc + a) * 2 + 0] = ua[0];
    out_uv[(index * nc + a) * 2 + 1] = ua[1];
    out_uv[(index * nc + b) * 2 + 0] = ub[0];
    out_uv[(index * nc + b) * 2 + 1] = ub[1];

    int ix = min(w - 1, max(0, static_cast<int>(floorf(raw_a[0]))));
    int iy = min(h - 1, max(0, static_cast<int>(floorf(raw_a[1]))));
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        out_rgb[index * 3 + k] = __ldg(images + (static_cast<int64_t>(a * h + iy) * w + ix) * 3 + k);
    }
    out_err[index] = static_cast<err_scalar_t>(err_out);
    out_obs[index] = 2;
    out_valid[index] = true;
}

RigParams32 build_rig_params32(const double* P, const double* K, const double* R,
                               const double* D, const double* T, int nc) {
    RigParams32 rig = {};
    double cc_world[kMaxCams][3];
    for (int c = 0; c < nc; ++c) {
        const double* pc = P + c * 12;
        cc_world[c][0] = -(pc[0] * pc[3] + pc[4] * pc[7] + pc[8] * pc[11]);
        cc_world[c][1] = -(pc[1] * pc[3] + pc[5] * pc[7] + pc[9] * pc[11]);
        cc_world[c][2] = -(pc[2] * pc[3] + pc[6] * pc[7] + pc[10] * pc[11]);
        rig.origin[0] += cc_world[c][0];
        rig.origin[1] += cc_world[c][1];
        rig.origin[2] += cc_world[c][2];
    }
    rig.origin[0] /= static_cast<double>(nc);
    rig.origin[1] /= static_cast<double>(nc);
    rig.origin[2] /= static_cast<double>(nc);

    for (int c = 0; c < nc; ++c) {
        const double* pc = P + c * 12;
        float* pf = rig.poses + c * 12;
        for (int row = 0; row < 3; ++row) {
            double r0 = pc[row * 4 + 0], r1 = pc[row * 4 + 1], r2 = pc[row * 4 + 2], tr = pc[row * 4 + 3];
            pf[row * 4 + 0] = static_cast<float>(r0);
            pf[row * 4 + 1] = static_cast<float>(r1);
            pf[row * 4 + 2] = static_cast<float>(r2);
            pf[row * 4 + 3] = static_cast<float>(tr + r0 * rig.origin[0] + r1 * rig.origin[1] + r2 * rig.origin[2]);
        }
        rig.cam_c[c * 3 + 0] = static_cast<float>(cc_world[c][0] - rig.origin[0]);
        rig.cam_c[c * 3 + 1] = static_cast<float>(cc_world[c][1] - rig.origin[1]);
        rig.cam_c[c * 3 + 2] = static_cast<float>(cc_world[c][2] - rig.origin[2]);

        const double* kc = K + c * 9;
        rig.ks[c * 4 + 0] = static_cast<float>(kc[0]);
        rig.ks[c * 4 + 1] = static_cast<float>(kc[4]);
        rig.ks[c * 4 + 2] = static_cast<float>(kc[2]);
        rig.ks[c * 4 + 3] = static_cast<float>(kc[5]);

        const double* rc = R + c * 9;
        rig.raws[c * 4 + 0] = static_cast<float>(rc[0]);
        rig.raws[c * 4 + 1] = static_cast<float>(rc[4]);
        rig.raws[c * 4 + 2] = static_cast<float>(rc[2]);
        rig.raws[c * 4 + 3] = static_cast<float>(rc[5]);

        double max_d = 0.0;
        for (int k = 0; k < 5; ++k) {
            double dv = D[c * 5 + k];
            rig.dist[c * 5 + k] = static_cast<float>(dv);
            max_d = std::max(max_d, std::abs(dv));
        }
        rig.has_dist[c] = (max_d > 1e-10) ? 1 : 0;
        rig.taus[c] = static_cast<float>(T[c]);
    }

    int pidx = 0;
    for (int i = 0; i < nc; ++i) {
        for (int j = i + 1; j < nc; ++j) {
            rig.pair_a[pidx] = static_cast<uint8_t>(i);
            rig.pair_b[pidx] = static_cast<uint8_t>(j);
            ++pidx;
        }
    }
    return rig;
}

}  // namespace


struct TrackBuffers {
    float *xyz, *velocity, *uv, *error;
    int16_t* observations;
    uint8_t* rgb;
    bool *valid, *needs_prior;
    float* velocity_grid;
    int* velocity_score;
};

extern "C" __declspec(dllexport) int blitz_subframe_tracks(
    const float* maps, const uint8_t* images, const double* poses, const double* intrinsics,
    const double* raw_intrinsics, const double* distortion, const double* offsets,
    int camera_count, int grid_height, int grid_width, int height, int width,
    float static_tolerance, float dynamic_tolerance, float confidence, float max_velocity, float max_static_span,
    const uint8_t* motion_mask,
    const TrackBuffers* output, const int64_t* candidates, int64_t candidate_count, cudaStream_t stream) {
    if (camera_count < 2 || camera_count > kMaxCams || grid_height < 1 || grid_width < 1 ||
        height < 2 || width < 2 || !output)
        return cudaErrorInvalidValue;

    auto rig = build_rig_params32(poses,intrinsics,raw_intrinsics,distortion,offsets,camera_count);
    rig.max_static_span = max_static_span;
    const auto& out = *output;
    if (candidates && candidate_count > 0) {
        subframe_pass2_knn_kernel<float,float><<<(candidate_count+255)/256,256,0,stream>>>(
            maps,images,rig,candidates,out.velocity_grid,out.velocity_score,
            out.xyz,out.velocity,out.uv,out.error,out.observations,out.rgb,out.valid,
            candidate_count,camera_count,grid_height,grid_width,height,width,dynamic_tolerance,max_velocity);
    } else if (!candidates) {
        const auto area = int64_t(grid_height) * grid_width;
        const unsigned np = static_cast<unsigned>(camera_count * (camera_count - 1) / 2);
        const dim3 grid(static_cast<unsigned>((area + 255) / 256), np);
        subframe_pass1_kernel<float,float><<<grid,256,0,stream>>>(
            maps,images,motion_mask,rig,out.xyz,out.velocity,out.uv,out.error,out.observations,out.rgb,out.valid,
            out.needs_prior,out.velocity_grid,out.velocity_score,camera_count,grid_height,grid_width,
            height,width,static_tolerance,dynamic_tolerance,confidence,max_velocity);
    }
    return cudaGetLastError();
}
