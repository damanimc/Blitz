// Analytic-moment Epanechnikov interval compositing and warp-reduced adjoints
// Ellipsoid overlap helpers for the 4EVER renderer.
#pragma once

struct EllipsoidFragment {
    float lower, upper, midpoint, half, peak;
    int id;
};

constexpr int ellipsoid_core_size = 4;
constexpr int ellipsoid_tile_batch = 64;

// Positive Taylor seed (degree 24) for exponential moments E_n(tau) = int_0^1 u^n exp(-tau u) du.
template<int Highest>
__device__ __forceinline__ float ellipsoid_moment_seed(float tau) {
    if constexpr (Highest == 8) {
        float value = 4.64338652229525067e-33f;
        value = fmaf(value, tau, 1.53231755235743269e-31f);
        value = fmaf(value, tau, 4.90341616754378462e-30f);
        value = fmaf(value, tau, 1.52005901193857322e-28f);
        value = fmaf(value, tau, 4.56017703581571914e-27f);
        value = fmaf(value, tau, 1.32245134038655871e-25f);
        value = fmaf(value, tau, 3.70286375308236394e-24f);
        value = fmaf(value, tau, 9.99773213332238301e-23f);
        value = fmaf(value, tau, 2.59941035466381977e-21f);
        value = fmaf(value, tau, 6.49852588665954894e-20f);
        value = fmaf(value, tau, 1.55964621279829184e-18f);
        value = fmaf(value, tau, 3.58718628943607139e-17f);
        value = fmaf(value, tau, 7.89180983675935681e-16f);
        value = fmaf(value, tau, 1.65728006571946494e-14f);
        value = fmaf(value, tau, 3.31456013143892963e-13f);
        value = fmaf(value, tau, 6.29766424973396619e-12f);
        value = fmaf(value, tau, 1.13357956495211403e-10f);
        value = fmaf(value, tau, 1.92708526041859370e-09f);
        value = fmaf(value, tau, 3.08333641666974993e-08f);
        value = fmaf(value, tau, 4.62500462500462482e-07f);
        value = fmaf(value, tau, 6.47500647500647528e-06f);
        value = fmaf(value, tau, 8.41750841750841795e-05f);
        value = fmaf(value, tau, 1.01010101010101010e-03f);
        value = fmaf(value, tau, 1.11111111111111115e-02f);
        value = fmaf(value, tau, 1.11111111111111105e-01f);
        return value;
    }
    if constexpr (Highest == 10) {
        float value = 3.51180493282834055e-34f;
        value = fmaf(value, tau, 1.22913172648991917e-32f);
        value = fmaf(value, tau, 4.17904787006572533e-31f);
        value = fmaf(value, tau, 1.37908579712168948e-29f);
        value = fmaf(value, tau, 4.41307455078940634e-28f);
        value = fmaf(value, tau, 1.36805311074471581e-26f);
        value = fmaf(value, tau, 4.10415933223414732e-25f);
        value = fmaf(value, tau, 1.19020620634790277e-23f);
        value = fmaf(value, tau, 3.33257737777412783e-22f);
        value = fmaf(value, tau, 8.99795891999014452e-21f);
        value = fmaf(value, tau, 2.33946931919743767e-19f);
        value = fmaf(value, tau, 5.84867329799359402e-18f);
        value = fmaf(value, tau, 1.40368159151846250e-16f);
        value = fmaf(value, tau, 3.22846766049246398e-15f);
        value = fmaf(value, tau, 7.10262885308342099e-14f);
        value = fmaf(value, tau, 1.49155205914751838e-12f);
        value = fmaf(value, tau, 2.98310411829503685e-11f);
        value = fmaf(value, tau, 5.66789782476057027e-10f);
        value = fmaf(value, tau, 1.02022160845690254e-08f);
        value = fmaf(value, tau, 1.73437673437673438e-07f);
        value = fmaf(value, tau, 2.77500277500277500e-06f);
        value = fmaf(value, tau, 4.16250416250416250e-05f);
        value = fmaf(value, tau, 5.82750582750582750e-04f);
        value = fmaf(value, tau, 7.57575757575757597e-03f);
        value = fmaf(value, tau, 9.09090909090909116e-02f);
        return value;
    }
    return 0.f;
}

template<int Highest>
__device__ __forceinline__ void ellipsoid_moments(float tau, float* e) {
    const float ex = expf(-tau);
    if (tau < 8.f) {
        e[Highest] = ex * ellipsoid_moment_seed<Highest>(tau);
#pragma unroll
        for (int n = Highest; n > 0; --n)
            e[n - 1] = (tau * e[n] + ex) * (1.f / float(n));
    } else {
        const float inv_tau = __frcp_rn(tau);
        e[0] = -expm1f(-tau) * inv_tau;
#pragma unroll
        for (int n = 1; n <= Highest; ++n)
            e[n] = (float(n) * e[n - 1] - ex) * inv_tau;
    }
}

__device__ __forceinline__ bool ellipsoid_hit_packed(const PackedRay& g, Vec ray, float near, int id,
                                                     EllipsoidFragment& f) {
    const Vec origin{g.v0.x, g.v0.y, g.v0.z};
    const Vec d{
        g.v1.x * ray.x + g.v1.y * ray.y + g.v1.z * ray.z,
        g.v2.x * ray.x + g.v2.y * ray.y + g.v2.z * ray.z,
        g.v3.x * ray.x + g.v3.y * ray.y + g.v3.z * ray.z
    };
    const float length = fmaxf(d.dot(d), 1e-30f);
    const Vec cross = origin.cross(d);
    const float cross_sq = cross.dot(cross);
    if (cross_sq >= .99f * length)
        return false;
    const float inv_len = __frcp_rn(length);
    const float radius_squared = cross_sq * inv_len;
    const float midpoint = -origin.dot(d) * inv_len;
    const float half = sqrtf((1.f - radius_squared) * inv_len);
    const float lower = fmaxf(midpoint - half, near);
    const float upper = midpoint + half;
    if (!(upper > lower))
        return false;
    f = {lower, upper, midpoint, half, g.v0.w * (1.f - radius_squared), id};
    return true;
}

__device__ __forceinline__ float ellipsoid_chord_tau(const EllipsoidFragment& f) {
    const float inv_h = __frcp_rn(f.half);
    const float u = (f.lower - f.midpoint) * inv_h;
    const float v = (f.upper - f.midpoint) * inv_h;
    return fmaxf(0.f, f.peak * f.half * ((v - u) - (v * v * v - u * u * u) * (1.f / 3.f)));
}

__device__ __forceinline__ float ellipsoid_poly_integral(const EllipsoidFragment& f, float t0, float t1) {
    const float inv_h = __frcp_rn(f.half);
    const float a = (t0 - f.midpoint) * inv_h;
    const float b = (t1 - f.midpoint) * inv_h;
    return fmaxf(0.f, f.peak * f.half * ((b - a) - (b * b * b - a * a * a) * (1.f / 3.f)));
}

__device__ __forceinline__ void ellipsoid_rho_vals(const EllipsoidFragment& f, float a, float delta, float* r) {
    const float inv_h = __frcp_rn(f.half);
    const float w = (a - f.midpoint) * inv_h;
    const float v = delta * inv_h;
    r[0] = f.peak * (1.f - w * w);
    r[1] = -2.f * f.peak * w * v;
    r[2] = -f.peak * v * v;
}

__device__ __forceinline__ void ellipsoid_endpoints(const EllipsoidFragment* f, int n, float* e, uint8_t* owner) {
    for (int i = 0; i < n; ++i) {
        const float value = f[i].upper;
        int at = i;
        while (at > 0 && value < e[at - 1]) {
            e[at] = e[at - 1];
            owner[at] = owner[at - 1];
            --at;
        }
        e[at] = value;
        owner[at] = uint8_t(i + n);
    }
    int lo = n - 1, hi = n - 1;
    for (int at = 2 * n - 1; at >= 0; --at) {
        if (hi < 0 || (lo >= 0 && f[lo].lower > e[hi])) {
            e[at] = f[lo].lower;
            owner[at] = uint8_t(lo--);
        } else {
            e[at] = e[hi];
            owner[at] = owner[hi--];
        }
    }
}

__device__ __forceinline__ unsigned ellipsoid_endpoint_bit(int owner, int count) {
    return 1u << (owner < count ? owner : owner - count);
}

__device__ __forceinline__ unsigned ellipsoid_segment_members(const EllipsoidFragment* fragments, int count,
                                                              unsigned active, float lo, float hi, float delta) {
    const float midpoint = lo + .5f * delta;
    if (midpoint < hi) return active;
    unsigned mask = 0;
    for (int i = 0; i < count; ++i)
        if (midpoint >= fragments[i].lower && midpoint < fragments[i].upper) mask |= 1u << i;
    return mask;
}

template<bool KeepMoment9 = false>
struct EllipsoidSeg {
    float D[3], R[3], F[3];
    float E[KeepMoment9 ? 11 : 9];
    float tau, den, beta, gamma;
    Vec Q[3], color;
    unsigned mask;
};

template<bool KeepMoment9 = false>
__device__ __forceinline__ EllipsoidSeg<KeepMoment9> ellipsoid_segment_eval(
    const EllipsoidFragment* f, unsigned active, const Vec* core_colors, float a, float delta
) {
    EllipsoidSeg<KeepMoment9> t;
    t.mask = active;
    t.D[0] = t.D[1] = t.D[2] = 0.f;
    t.R[0] = t.R[1] = t.R[2] = 0.f;
    t.Q[0] = t.Q[1] = t.Q[2] = {0.f, 0.f, 0.f};

    for (unsigned bits = active; bits; bits &= bits - 1) {
        const int i = __ffs(bits) - 1;
        float r[3];
        ellipsoid_rho_vals(f[i], a, delta, r);
        t.D[0] += r[0];
        t.D[1] += r[1];
        t.D[2] += r[2];
    }
    if (!t.mask) {
        t.tau = 0.f;
        t.color = {0.f, 0.f, 0.f};
        return t;
    }

    t.tau = fmaxf(delta * (t.D[0] + .5f * t.D[1] + t.D[2] * (1.f / 3.f)), 0.f);
    t.beta = .5f * delta * t.D[1];
    t.gamma = delta * t.D[2] * (1.f / 3.f);
    const float A = -t.beta - t.gamma;
    const float S0 = 1.f, S1 = -A, S2 = .5f * A * A - t.beta, S3 = A * t.beta - t.gamma;
    const float S4 = .5f * t.beta * t.beta + A * t.gamma, S5 = t.beta * t.gamma, S6 = .5f * t.gamma * t.gamma;
    ellipsoid_moments<KeepMoment9 ? 10 : 8>(t.tau, t.E);

#pragma unroll
    for (int j = 0; j < 3; ++j) {
        t.F[j] = S0 * t.E[j] + S1 * t.E[j + 1] + S2 * t.E[j + 2] + S3 * t.E[j + 3]
               + S4 * t.E[j + 4] + S5 * t.E[j + 5] + S6 * t.E[j + 6];
    }

    for (unsigned bits = t.mask; bits; bits &= bits - 1) {
        const int i = __ffs(bits) - 1;
        float r[3];
        ellipsoid_rho_vals(f[i], a, delta, r);
        if (r[0] * t.F[0] + r[1] * t.F[1] + r[2] * t.F[2] <= 0.f) continue;
        const Vec c = core_colors[i];
        t.R[0] += r[0];
        t.R[1] += r[1];
        t.R[2] += r[2];
        t.Q[0] = t.Q[0] + c * r[0];
        t.Q[1] = t.Q[1] + c * r[1];
        t.Q[2] = t.Q[2] + c * r[2];
    }

    t.den = t.R[0] * t.F[0] + t.R[1] * t.F[1] + t.R[2] * t.F[2];
    if (t.den <= 1e-12f) {
        t.den = 0.f;
        t.color = {0.f, 0.f, 0.f};
        return t;
    }
    const Vec num = t.Q[0] * t.F[0] + t.Q[1] * t.F[1] + t.Q[2] * t.F[2];
    t.color = num * __frcp_rn(t.den);
    return t;
}

__device__ __forceinline__ bool ellipsoid_in_core(int id, const int* core_ids, int n,
                                                  unsigned bloom0, unsigned bloom1) {
    if (!(bloom0 & (1u << (id & 31))) || !(bloom1 & (1u << ((id >> 5) & 31))))
        return false;
    for (int i = 0; i < n; ++i)
        if (core_ids[i] == id) return true;
    return false;
}

__device__ __forceinline__ void compute_ellipsoid_grad(const PackedRay& g, Vec ray, const EllipsoidFragment& f,
                                                       float peak_gradient, float midpoint_gradient,
                                                       float half_gradient,
                                                       float& dop, Vec& dorig, Vec& da0, Vec& da1, Vec& da2) {
    const Vec origin{g.v0.x, g.v0.y, g.v0.z};
    const Vec slope{
        g.v1.x * ray.x + g.v1.y * ray.y + g.v1.z * ray.z,
        g.v2.x * ray.x + g.v2.y * ray.y + g.v2.z * ray.z,
        g.v3.x * ray.x + g.v3.y * ray.y + g.v3.z * ray.z
    };
    const float length = fmaxf(slope.dot(slope), 1e-30f);
    const float inv_len = __frcp_rn(length);
    const float support = f.half * f.half * length;
    const Vec perpendicular = origin + slope * f.midpoint;
    const float radius_gradient = -g.v0.w * peak_gradient
                                - f.half * half_gradient * __frcp_rn(2.f * fmaxf(support, 1e-30f));
    const float length_gradient = -f.half * half_gradient * (0.5f * inv_len);
    dorig = slope * (-midpoint_gradient * inv_len) + perpendicular * (2.f * radius_gradient);
    const Vec slope_gradient = (origin + slope * (2.f * f.midpoint)) * (-midpoint_gradient * inv_len)
                             + perpendicular * (2.f * f.midpoint * radius_gradient)
                             + slope * (2.f * length_gradient);
    da0 = ray * slope_gradient.x;
    da1 = ray * slope_gradient.y;
    da2 = ray * slope_gradient.z;
    dop = support * peak_gradient;
}

// Shared-memory batched Epanechnikov Forward (with dmin early exit, analytic core integration, and optional state cache).
template<int K, bool save_state, bool Distortion = false, int TileSize = 8>
__global__ void __launch_bounds__(TileSize * TileSize, 2)
blend_ellipsoid_forward(const PackedRay* __restrict__ rows, const float* __restrict__ dmins,
                        Camera camera, float near, const int* __restrict__ ids, const int2* __restrict__ limits,
                        float* __restrict__ image, int* __restrict__ saved_core,
                        float* __restrict__ core_trans_out, float* __restrict__ core_prefix_out,
                        int* __restrict__ tile_tail_end,
                        float4* __restrict__ distortion_moments = nullptr,
                        float4* __restrict__ core_dist_prefix = nullptr,
                        DistortionWeights dist = {}, float* __restrict__ dist_loss = nullptr) {
    constexpr int batch = ellipsoid_tile_batch;
    __shared__ PackedRay candidates[batch];
    __shared__ int candidate_ids[batch];
    __shared__ float candidate_dmin[batch];

    const int tile_id = blockIdx.x;
    const int tiles_x = (camera.width + TileSize - 1) / TileSize;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    int x, y;
    if constexpr (TileSize == 8) {
        x = (tile_id % tiles_x) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 8 + warp_id * 4 + (lane >> 3);
    } else {
        x = (tile_id % tiles_x) * 16 + (warp_id & 1) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 16 + (warp_id >> 1) * 4 + (lane >> 3);
    }
    const bool valid = x < camera.width && y < camera.height;
    [[maybe_unused]] const std::size_t pixels = std::size_t(camera.width) * camera.height;
    const std::size_t pixel_idx = valid ? (std::size_t(y) * camera.width + x) : 0;

    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};
    const float ray_len = sqrtf(direction.dot(direction));
    const Vec unit = direction * __frcp_rn(ray_len);
    const float near_ray = near * ray_len;

    const int2 range = limits[tile_id];
    EllipsoidFragment core[K];
    int count = 0;

    // Pass 1: Shared-memory batched core selection with exact dmin early exit.
    for (int base = range.x; base < range.y; base += batch) {
        const float bmin = dmins[ids[base]];
        if (!__syncthreads_or(valid && (count < K || bmin <= core[K - 1].lower)))
            break;
        const int n = min(batch, range.y - base);
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int local_idx = slot >> 2;
            const int id = ids[base + local_idx];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            if ((slot & 3) == 0) {
                candidate_ids[local_idx] = id;
                candidate_dmin[local_idx] = dmins[id];
            }
        }
        __syncthreads();

        if (valid) {
            for (int k = 0; k < n; ++k) {
                if (count == K && candidate_dmin[k] > core[K - 1].lower)
                    break;
                EllipsoidFragment f;
                if (!ellipsoid_hit_packed(candidates[k], unit, near_ray, candidate_ids[k], f))
                    continue;
                if (count == K && (f.lower > core[K - 1].lower ||
                                   (f.lower == core[K - 1].lower && f.id > core[K - 1].id)))
                    continue;
                int at = count < K ? count++ : K - 1;
                while (at > 0 && (f.lower < core[at - 1].lower ||
                                  (f.lower == core[at - 1].lower && f.id < core[at - 1].id))) {
                    core[at] = core[at - 1];
                    --at;
                }
                core[at] = f;
            }
        }
        __syncthreads();
    }

    int core_ids[K];
    unsigned bloom0 = 0u, bloom1 = 0u;
    Vec core_colors[K];
    if (valid) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int cid = i < count ? core[i].id : -1;
            core_ids[i] = cid;
            if constexpr (save_state)
                saved_core[std::size_t(i) * pixels + pixel_idx] = cid;
            if (cid >= 0) {
                bloom0 |= 1u << (cid & 31);
                bloom1 |= 1u << ((cid >> 5) & 31);
                const PackedRay& pr = rows[cid];
                core_colors[i] = {pr.v1.w, pr.v2.w, pr.v3.w};
            }
        }
    }

    // Core analytic moment integration (exact fast path when a segment has only 1 active ellipsoid).
    Vec color{};
    float transmittance = 1.f;
    [[maybe_unused]] float dist_w = 0.f, dist_sd = 0.f, dist_q = 0.f;
    const auto accum_dist = [&](float w, float z, Vec c) {
        if constexpr (Distortion) {
            const float d = dist.depth > 0.f ? logf(fmaxf(z, 1e-6f)) : 0.f;
            const float q = dist.depth * d * d + dist.rgb * c.dot(c);
            dist_w += w;
            dist_sd += w * d;
            dist_q += w * q;
        }
    };
    if (valid && count > 0) {
        if (count == 1) {
            const float tau = ellipsoid_chord_tau(core[0]);
            const float absorption = -expm1f(-tau);
            color = core_colors[0] * absorption;
            accum_dist(absorption, .5f * (core[0].lower + core[0].upper), core_colors[0]);
            transmittance = expf(-tau);
        } else {
            float e[2 * K];
            uint8_t owner[2 * K];
            ellipsoid_endpoints(core, count, e, owner);
            unsigned active = 0u;
            for (int j = 0; j < 2 * count - 1; ++j) {
                active ^= ellipsoid_endpoint_bit(owner[j], count);
                const float delta = e[j + 1] - e[j];
                if (delta <= 0.f) continue;
                const unsigned mask = ellipsoid_segment_members(core, count, active, e[j], e[j + 1], delta);
                if (!mask) continue;
                if ((mask & (mask - 1u)) == 0u) {
                    const int i = __ffs(mask) - 1;
                    const float tau = ellipsoid_poly_integral(core[i], e[j], e[j + 1]);
                    const float absorption = -expm1f(-tau);
                    const float w = transmittance * absorption;
                    color = color + core_colors[i] * w;
                    accum_dist(w, e[j] + .5f * delta, core_colors[i]);
                    transmittance *= expf(-tau);
                } else {
                    const auto seg = ellipsoid_segment_eval<false>(core, mask, core_colors, e[j], delta);
                    const float absorption = -expm1f(-seg.tau);
                    const float w = transmittance * absorption;
                    color = color + seg.color * w;
                    accum_dist(w, e[j] + .5f * delta, seg.color);
                    transmittance *= expf(-seg.tau);
                }
            }
        }
    }

    if constexpr (save_state) {
        if (valid) {
            core_trans_out[pixel_idx] = transmittance;
            core_prefix_out[pixel_idx * 3 + 0] = color.x;
            core_prefix_out[pixel_idx * 3 + 1] = color.y;
            core_prefix_out[pixel_idx * 3 + 2] = color.z;
            if constexpr (Distortion) {
                if (core_dist_prefix)
                    core_dist_prefix[pixel_idx] = make_float4(dist_w, dist_sd, dist_q, 0.f);
            }
        }
    }

    // Pass 2: Shared-memory batched tail compositing with bloom-filter core skip.
    [[maybe_unused]] int last_tail_end = range.x;
    for (int base = range.x; base < range.y; base += batch) {
        if (!__syncthreads_or(valid && count == K && transmittance >= 1e-4f))
            break;
        const int n = min(batch, range.y - base);
        last_tail_end = base + n;
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int local_idx = slot >> 2;
            const int id = ids[base + local_idx];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            if ((slot & 3) == 0) candidate_ids[local_idx] = id;
        }
        __syncthreads();

        if (valid && count == K && transmittance >= 1e-4f) {
            for (int k = 0; k < n && transmittance >= 1e-4f; ++k) {
                const int id = candidate_ids[k];
                if (ellipsoid_in_core(id, core_ids, count, bloom0, bloom1))
                    continue;
                EllipsoidFragment f;
                if (!ellipsoid_hit_packed(candidates[k], unit, near_ray, id, f))
                    continue;
                const float tau = ellipsoid_chord_tau(f);
                const float absorption = -expm1f(-tau);
                const PackedRay& g = candidates[k];
                const Vec tc{g.v1.w, g.v2.w, g.v3.w};
                const float w = transmittance * absorption;
                color = color + tc * w;
                accum_dist(w, f.midpoint, tc);
                transmittance *= expf(-tau);
            }
        }
        __syncthreads();
    }

    if constexpr (save_state) {
        if (tid == 0 && tile_tail_end)
            tile_tail_end[tile_id] = last_tail_end;
    }

    if (valid && image) {
        const std::size_t pixel = pixel_idx * 3;
        image[pixel] = color.x;
        image[pixel + 1] = color.y;
        image[pixel + 2] = color.z;
    }
    if constexpr (Distortion) {
        if (valid && distortion_moments)
            distortion_moments[pixel_idx] = make_float4(dist_w, dist_sd, dist_q, 0.f);
        if (dist_loss) {
            float v = valid ? (dist_w * dist_q - dist.depth * dist_sd * dist_sd - dist.rgb * color.dot(color)) : 0.f;
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0 && v != 0.f) atomicAdd(dist_loss, v);
        }
    }
}

// Epanechnikov Core Backward: 128 threads/block = 4 warps of 8x4 pixels, reads SoA saved_core directly,
// runs analytic moment adjoint, and merges gradients across the full warp via accumulate_slot_warp.
template<int K, bool CoreReg, bool Distortion = false>
__global__ void __launch_bounds__(128, 2)
blend_ellipsoid_backward_core(const PackedRay* __restrict__ rows, Camera camera, float near,
                              const int* __restrict__ saved_core, const float* __restrict__ core_trans_in,
                              const float* __restrict__ prediction, const float* __restrict__ upstream,
                              RayGradient* __restrict__ gradients,
                              float distortion_weight, float variance_weight, float* __restrict__ loss,
                              const float4* __restrict__ distortion_moments = nullptr,
                              DistortionWeights dist = {}) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    const int x = int(blockIdx.x) * 16 + (warp_id & 1) * 8 + (lane & 7);
    const int y = int(blockIdx.y) * 8 + (warp_id >> 1) * 4 + (lane >> 3);
    const bool valid = x < camera.width && y < camera.height;
    const std::size_t pixels = std::size_t(camera.width) * camera.height;
    const std::size_t pixel_idx = valid ? (std::size_t(y) * camera.width + x) : 0;

    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};
    const float ray_len = sqrtf(direction.dot(direction));
    const Vec unit = direction * __frcp_rn(ray_len);
    const float near_ray = near * ray_len;

    Vec image_gradient{}, total{};
    [[maybe_unused]] float dist_W = 0.f, dist_Sd = 0.f, dist_Q = 0.f;
    bool active_px = valid;
    if (active_px) {
        const std::size_t pixel = pixel_idx * 3;
        image_gradient = {upstream[pixel], upstream[pixel + 1], upstream[pixel + 2]};
        if constexpr (Distortion) {
            const float4 m = distortion_moments[pixel_idx];
            dist_W = m.x; dist_Sd = m.y; dist_Q = m.z;
        }
        if constexpr (!CoreReg && !Distortion) {
            active_px = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f;
        } else {
            active_px = (image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f ||
                         distortion_weight != 0.f || variance_weight != 0.f || dist_W > 0.f);
        }
        if (active_px) total = {prediction[pixel], prediction[pixel + 1], prediction[pixel + 2]};
    }

    EllipsoidFragment f[K];
    Vec core_colors[K];
    int n = 0;
    if (active_px) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int cid = saved_core[std::size_t(i) * pixels + pixel_idx];
            if (cid < 0) break;
            const PackedRay& pr = rows[cid];
            if (ellipsoid_hit_packed(pr, unit, near_ray, cid, f[n])) {
                core_colors[n] = {pr.v1.w, pr.v2.w, pr.v3.w};
                ++n;
            }
        }
    }

    float gm[K]{}, gh[K]{}, gp[K]{};
    Vec gc[K]{};

    if (active_px && n > 0) {
        float e[2 * K], ge[2 * K]{};
        uint8_t owner[2 * K];
        ellipsoid_endpoints(f, n, e, owner);

        // Optional core regularizer prepass (only instantiated when CoreReg == true).
        [[maybe_unused]] Vec reg_mean{};
        [[maybe_unused]] float reg_A = 0.f, reg_var = 0.f, reg_gamma_v = 0.f;
        [[maybe_unused]] float dist_gt_suffix_total = 0.f, dist_gt_dA_Tcore = 0.f;
        [[maybe_unused]] bool active_reg = false;
        if constexpr (CoreReg) {
            const float core_T_px = core_trans_in[pixel_idx];
            reg_A = 1.f - core_T_px;
            if (reg_A > 1e-3f && (distortion_weight != 0.f || variance_weight != 0.f)) {
                active_reg = true;
                Vec C_core{};
                float S2 = 0.f, J1 = 0.f, J2 = 0.f, tau_p = 0.f, T_loc = 1.f;
                unsigned active = 0u;
                for (int j = 0; j < 2 * n - 1; ++j) {
                    active ^= ellipsoid_endpoint_bit(owner[j], n);
                    const float delta = e[j + 1] - e[j];
                    if (delta <= 0.f) continue;
                    const unsigned mask = ellipsoid_segment_members(f, n, active, e[j], e[j + 1], delta);
                    const auto s = ellipsoid_segment_eval<false>(f, mask, core_colors, e[j], delta);
                    if (!s.mask) {
                        if (distortion_weight != 0.f && tau_p > 0.f) {
                            const float e_gap = expf(-tau_p);
                            const float f_gap = 1.f - e_gap;
                            J1 += delta * f_gap;
                            J2 += delta * f_gap * f_gap;
                            const float c_gap = f_gap / reg_A;
                            if (c_gap < 1.f)
                                dist_gt_suffix_total += distortion_weight * (2.f * delta * (1.f - 2.f * c_gap) * e_gap / reg_A);
                        }
                        continue;
                    }
                    const float wt = T_loc * (-expm1f(-s.tau));
                    C_core = C_core + s.color * wt;
                    if (variance_weight != 0.f && wt > 0.f) {
                        const float inv_den = __frcp_rn(s.den);
                        for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                            const int i = __ffs(bits) - 1;
                            float p3[3];
                            ellipsoid_rho_vals(f[i], e[j], delta, p3);
                            const float rw = p3[0] * s.F[0] + p3[1] * s.F[1] + p3[2] * s.F[2];
                            if (rw > 0.f) S2 += wt * (rw * inv_den) * core_colors[i].dot(core_colors[i]);
                        }
                    }
                    if (distortion_weight != 0.f) {
                        constexpr float U0 = 0.11270166537925831f, U1 = 0.5f, U2 = 0.8872983346207417f;
                        constexpr float W0 = 0.2777777777777778f, W1 = 0.4444444444444444f, W2 = 0.2777777777777778f;
                        float dt0 = 0.f, dt1 = 0.f, dt2 = 0.f;
                        const float xq0 = e[j] + delta * U0, xq1 = e[j] + delta * U1, xq2 = e[j] + delta * U2;
                        for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                            const int i = __ffs(bits) - 1;
                            dt0 += ellipsoid_poly_integral(f[i], e[j], xq0);
                            dt1 += ellipsoid_poly_integral(f[i], e[j], xq1);
                            dt2 += ellipsoid_poly_integral(f[i], e[j], xq2);
                        }
                        const float e0 = expf(-(tau_p + dt0)), e1 = expf(-(tau_p + dt1)), e2 = expf(-(tau_p + dt2));
                        const float f0 = 1.f - e0, f1 = 1.f - e1, f2 = 1.f - e2;
                        J1 += delta * (W0 * f0 + W1 * f1 + W2 * f2);
                        J2 += delta * (W0 * f0 * f0 + W1 * f1 * f1 + W2 * f2 * f2);
                        const float c0 = f0 / reg_A, c1 = f1 / reg_A, c2 = f2 / reg_A;
                        const float g_q0 = (c0 < 1.f) ? (2.f * delta * W0 * (1.f - 2.f * c0) * e0 / reg_A) : 0.f;
                        const float g_q1 = (c1 < 1.f) ? (2.f * delta * W1 * (1.f - 2.f * c1) * e1 / reg_A) : 0.f;
                        const float g_q2 = (c2 < 1.f) ? (2.f * delta * W2 * (1.f - 2.f * c2) * e2 / reg_A) : 0.f;
                        dist_gt_suffix_total += distortion_weight * (g_q0 + g_q1 + g_q2);
                        tau_p += s.tau;
                    }
                    T_loc *= expf(-s.tau);
                }
                reg_mean = C_core * __frcp_rn(reg_A);
                reg_var = fmaxf(S2 / reg_A - reg_mean.dot(reg_mean), 0.f);
                reg_gamma_v = variance_weight / reg_A;
                const float d_px = fmaxf(2.f * (J1 / reg_A - J2 / (reg_A * reg_A)), 0.f);
                if (loss) atomicAdd(loss, distortion_weight * d_px + variance_weight * reg_var);
                const float dD_dA = -2.f * J1 / (reg_A * reg_A) + 4.f * J2 / (reg_A * reg_A * reg_A);
                dist_gt_dA_Tcore = distortion_weight * dD_dA * core_T_px;
            }
        }

        Vec prefix{};
        float T = 1.f;
        [[maybe_unused]] float prefix_var = 0.f, dist_gt_running = 0.f, tau_p_bwd = 0.f;
        [[maybe_unused]] float prefix_dw = 0.f, prefix_dsd = 0.f, prefix_dq = 0.f;
        unsigned active = 0u;
        for (int j = 0; j < 2 * n - 1; ++j) {
            active ^= ellipsoid_endpoint_bit(owner[j], n);
            const float delta = e[j + 1] - e[j];
            if (delta <= 0.f) continue;
            const unsigned mask = ellipsoid_segment_members(f, n, active, e[j], e[j + 1], delta);
            if (!mask) {
                if constexpr (CoreReg) {
                    if (active_reg && distortion_weight != 0.f && tau_p_bwd > 0.f) {
                        const float e_gap = expf(-tau_p_bwd);
                        const float c_gap = (1.f - e_gap) / reg_A;
                        const float g_gap = (c_gap < 1.f) ? (distortion_weight * 2.f * delta * (1.f - 2.f * c_gap) * e_gap / reg_A) : 0.f;
                        dist_gt_running += g_gap;
                        const float d_gap = distortion_weight * 2.f * c_gap * (1.f - c_gap);
                        ge[j] -= d_gap;
                        ge[j + 1] += d_gap;
                    }
                }
                continue;
            }
            // Exact single-member fast path when CoreReg is inactive (skips moments<10> and 7-term Taylor adjoint).
            if constexpr (!CoreReg) {
                if ((mask & (mask - 1u)) == 0u) {
                    const int i = __ffs(mask) - 1;
                    const float inv_h = __frcp_rn(f[i].half);
                    const float u = (e[j] - f[i].midpoint) * inv_h;
                    const float v = (e[j + 1] - f[i].midpoint) * inv_h;
                    const float J = (v - u) - (v * v * v - u * u * u) * (1.f / 3.f);
                    const float tau = fmaxf(0.f, f[i].peak * f[i].half * J);
                    const float e_m = expf(-tau);
                    const float afterT = T * e_m;
                    const float weight = T - afterT;
                    const Vec c = core_colors[i];
                    prefix = prefix + c * weight;
                    const Vec after = total - prefix;
                    float gt = image_gradient.dot(c * afterT - after);
                    gc[i] = gc[i] + image_gradient * weight;
                    if constexpr (Distortion) {
                        const float z = e[j] + .5f * delta;
                        const float d = dist.depth > 0.f ? logf(fmaxf(z, 1e-6f)) : 0.f;
                        const float q = dist.depth * d * d + dist.rgb * c.dot(c);
                        const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * d - 2.f * dist.rgb * total.dot(c);
                        prefix_dw += weight;
                        prefix_dsd += weight * d;
                        prefix_dq += weight * q;
                        const float after_gw = dist_Q * (dist_W - prefix_dw) + dist_W * (dist_Q - prefix_dq)
                                             - 2.f * dist.depth * dist_Sd * (dist_Sd - prefix_dsd)
                                             - 2.f * dist.rgb * total.dot(after);
                        gt += gw * afterT - after_gw;
                        if (dist.rgb > 0.f)
                            gc[i] = gc[i] + (c * dist_W - total) * (2.f * dist.rgb * weight);
                        if (dist.depth > 0.f && z > 1e-6f) {
                            const float dz = (dist.depth * weight * (dist_W * d - dist_Sd)) / z;
                            ge[j] += dz;
                            ge[j + 1] += dz;
                        }
                    }
                    const float gu = gt * f[i].peak * f[i].half * (-1.f + u * u);
                    const float gv = gt * f[i].peak * f[i].half * (1.f - v * v);
                    gp[i] += gt * f[i].half * J;
                    gm[i] -= (gu + gv) * inv_h;
                    gh[i] += gt * f[i].peak * J - (gu * u + gv * v) * inv_h;
                    ge[j] += gu * inv_h;
                    ge[j + 1] += gv * inv_h;
                    T = afterT;
                    continue;
                }
            }
            const auto s = ellipsoid_segment_eval<true>(f, mask, core_colors, e[j], delta);
            if (s.den <= 1e-12f) {
                T *= expf(-s.tau);
                continue;
            }

            const float e_m = expf(-s.tau);
            const float afterT = T * e_m;
            const float weight = T - afterT;
            prefix = prefix + s.color * weight;
            const Vec after = total - prefix;
            float gt = image_gradient.dot(s.color * afterT - after);
            Vec seg_gc = image_gradient * weight;
            if constexpr (Distortion) {
                const float z = e[j] + .5f * delta;
                const float d = dist.depth > 0.f ? logf(fmaxf(z, 1e-6f)) : 0.f;
                const float q = dist.depth * d * d + dist.rgb * s.color.dot(s.color);
                const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * d - 2.f * dist.rgb * total.dot(s.color);
                prefix_dw += weight;
                prefix_dsd += weight * d;
                prefix_dq += weight * q;
                const float after_gw = dist_Q * (dist_W - prefix_dw) + dist_W * (dist_Q - prefix_dq)
                                     - 2.f * dist.depth * dist_Sd * (dist_Sd - prefix_dsd)
                                     - 2.f * dist.rgb * total.dot(after);
                gt += gw * afterT - after_gw;
                if (dist.rgb > 0.f)
                    seg_gc = seg_gc + (s.color * dist_W - total) * (2.f * dist.rgb * weight);
                if (dist.depth > 0.f && z > 1e-6f) {
                    const float dz = (dist.depth * weight * (dist_W * d - dist_Sd)) / z;
                    ge[j] += dz;
                    ge[j + 1] += dz;
                }
            }

            float bar_v = 0.f;
            if constexpr (CoreReg) {
                if (active_reg && variance_weight != 0.f) {
                    const float inv_den = __frcp_rn(s.den);
                    for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                        const int i = __ffs(bits) - 1;
                        float p3[3];
                        ellipsoid_rho_vals(f[i], e[j], delta, p3);
                        const float rw = p3[0] * s.F[0] + p3[1] * s.F[1] + p3[2] * s.F[2];
                        if (rw > 0.f) {
                            const Vec dc = core_colors[i] - reg_mean;
                            bar_v += (rw * inv_den) * reg_gamma_v * (dc.dot(dc) - reg_var);
                        }
                    }
                    prefix_var += weight * bar_v;
                    gt += afterT * bar_v + prefix_var;
                }
                if (active_reg && distortion_weight != 0.f) {
                    constexpr float U0 = 0.11270166537925831f, U1 = 0.5f, U2 = 0.8872983346207417f;
                    constexpr float W0 = 0.2777777777777778f, W1 = 0.4444444444444444f, W2 = 0.2777777777777778f;
                    float dt0 = 0.f, dt1 = 0.f, dt2 = 0.f;
                    const float xq0 = e[j] + delta * U0, xq1 = e[j] + delta * U1, xq2 = e[j] + delta * U2;
                    for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                        const int i = __ffs(bits) - 1;
                        dt0 += ellipsoid_poly_integral(f[i], e[j], xq0);
                        dt1 += ellipsoid_poly_integral(f[i], e[j], xq1);
                        dt2 += ellipsoid_poly_integral(f[i], e[j], xq2);
                    }
                    const float e0 = expf(-(tau_p_bwd + dt0)), e1 = expf(-(tau_p_bwd + dt1)), e2 = expf(-(tau_p_bwd + dt2));
                    const float c0 = (1.f - e0) / reg_A, c1 = (1.f - e1) / reg_A, c2 = (1.f - e2) / reg_A;
                    const float g_q0 = (c0 < 1.f) ? (distortion_weight * 2.f * delta * W0 * (1.f - 2.f * c0) * e0 / reg_A) : 0.f;
                    const float g_q1 = (c1 < 1.f) ? (distortion_weight * 2.f * delta * W1 * (1.f - 2.f * c1) * e1 / reg_A) : 0.f;
                    const float g_q2 = (c2 < 1.f) ? (distortion_weight * 2.f * delta * W2 * (1.f - 2.f * c2) * e2 / reg_A) : 0.f;
                    dist_gt_running += g_q0 + g_q1 + g_q2;
                    gt += (dist_gt_suffix_total - dist_gt_running) + dist_gt_dA_Tcore;

                    const float D_seg_val = 2.f * (W0 * c0 * (1.f - c0) + W1 * c1 * (1.f - c1) + W2 * c2 * (1.f - c2));
                    const float g_delta_dist = distortion_weight * D_seg_val;
                    ge[j] -= g_delta_dist;
                    ge[j + 1] += g_delta_dist;

                    const float gqs[3] = {g_q0, g_q1, g_q2};
                    const float uqs[3] = {U0, U1, U2};
                    for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                        const int i = __ffs(bits) - 1;
                        const float inv_h = __frcp_rn(f[i].half);
                        const float a_n = (e[j] - f[i].midpoint) * inv_h;
                        const float a2 = a_n * a_n, a3 = a2 * a_n;
                        const float pi = f[i].peak, hi = f[i].half;
                        for (int q = 0; q < 3; ++q) {
                            const float gq_v = gqs[q];
                            if (gq_v == 0.f) continue;
                            const float xq = e[j] + delta * uqs[q];
                            const float b_n = (xq - f[i].midpoint) * inv_h;
                            const float b2 = b_n * b_n, b3 = b2 * b_n;
                            gp[i] += gq_v * hi * ((b_n - b3 * (1.f / 3.f)) - (a_n - a3 * (1.f / 3.f)));
                            gm[i] += gq_v * pi * (b2 - a2);
                            gh[i] += gq_v * (2.f / 3.f) * pi * (b3 - a3);
                            const float db = gq_v * pi * (1.f - b2);
                            const float da = gq_v * pi * (1.f - a2);
                            ge[j] += db * (1.f - uqs[q]) - da;
                            ge[j + 1] += db * uqs[q];
                        }
                    }
                    tau_p_bwd += s.tau;
                }
            }

            const float inv = __frcp_rn(s.den);
            const float gden = (-seg_gc.dot(s.color) - (active_reg && variance_weight != 0.f ? weight * bar_v : 0.f)) * inv;
            float gD[3]{}, gR[3], gF[3];
            Vec gQ[3];
            float ga = 0.f, gdelta = 0.f;
#pragma unroll
            for (int l = 0; l < 3; ++l) {
                gR[l] = gden * s.F[l];
                gQ[l] = seg_gc * (s.F[l] * inv);
                gF[l] = seg_gc.dot(s.Q[l]) * inv + gden * s.R[l];
            }
            if constexpr (CoreReg) {
                if (active_reg && variance_weight != 0.f) {
                    for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                        const int i = __ffs(bits) - 1;
                        float p3[3];
                        ellipsoid_rho_vals(f[i], e[j], delta, p3);
                        if (p3[0] * s.F[0] + p3[1] * s.F[1] + p3[2] * s.F[2] > 0.f) {
                            const Vec dc = core_colors[i] - reg_mean;
                            const float wvi = weight * reg_gamma_v * (dc.dot(dc) - reg_var) * inv;
                            gF[0] += p3[0] * wvi;
                            gF[1] += p3[1] * wvi;
                            gF[2] += p3[2] * wvi;
                        }
                    }
                }
            }
            const float A = -s.beta - s.gamma;
            const float S_v[7] = {1.f, -A, .5f * A * A - s.beta, A * s.beta - s.gamma,
                                  .5f * s.beta * s.beta + A * s.gamma, s.beta * s.gamma, .5f * s.gamma * s.gamma};
            float gS[7]{};
#pragma unroll
            for (int l = 0; l < 3; ++l) {
#pragma unroll
                for (int m = 0; m < 7; ++m) {
                    gS[m] += gF[l] * s.E[m + l];
                    gt -= gF[l] * S_v[m] * s.E[m + l + 1];
                }
            }
            const float dB[7] = {0.f, 1.f, -A - 1.f, A - s.beta, s.beta - s.gamma, s.gamma, 0.f};
            const float dG[7] = {0.f, 1.f, -A, -s.beta - 1.f, A - s.gamma, s.beta, s.gamma};
            float gB = 0.f, gG = 0.f;
#pragma unroll
            for (int l = 0; l < 7; ++l) {
                gB += gS[l] * dB[l];
                gG += gS[l] * dG[l];
            }
            gD[0] += gt * delta;
            gD[1] += .5f * gt * delta + .5f * gB * delta;
            gD[2] += (gt + gG) * delta * (1.f / 3.f);
            gdelta += gt * (s.D[0] + .5f * s.D[1] + s.D[2] * (1.f / 3.f))
                    + .5f * gB * s.D[1] + gG * s.D[2] * (1.f / 3.f);

            for (unsigned bits = s.mask; bits; bits &= bits - 1) {
                const int i = __ffs(bits) - 1;
                float rho_i[3];
                ellipsoid_rho_vals(f[i], e[j], delta, rho_i);
                const float rw = rho_i[0] * s.F[0] + rho_i[1] * s.F[1] + rho_i[2] * s.F[2];
                const bool positive = rw > 0.f;
                const Vec c = core_colors[i];
                float extra_w = 0.f;
                if constexpr (CoreReg) {
                    if (positive && active_reg && variance_weight != 0.f) {
                        const Vec dc = c - reg_mean;
                        extra_w = weight * reg_gamma_v * (dc.dot(dc) - reg_var) * inv;
                        gc[i] = gc[i] + dc * (2.f * reg_gamma_v * (weight * rw * inv));
                    }
                }
                float gr[3];
#pragma unroll
                for (int l = 0; l < 3; ++l)
                    gr[l] = gD[l] + (positive ? (gR[l] + gQ[l].dot(c) + extra_w * s.F[l]) : 0.f);
                if (positive) gc[i] = gc[i] + seg_gc * (rw * inv);
                const float inv_h = __frcp_rn(f[i].half);
                const float wv = (e[j] - f[i].midpoint) * inv_h;
                const float vv = delta * inv_h;
                const float p = f[i].peak;
                gp[i] += gr[0] * (1.f - wv * wv) - 2.f * gr[1] * wv * vv - gr[2] * vv * vv;
                const float gw = -2.f * p * (wv * gr[0] + vv * gr[1]);
                const float gv = -2.f * p * (wv * gr[1] + vv * gr[2]);
                gm[i] -= gw * inv_h;
                gh[i] -= (gw * wv + gv * vv) * inv_h;
                ga += gw * inv_h;
                gdelta += gv * inv_h;
            }
            ge[j] += ga - gdelta;
            ge[j + 1] += gdelta;
            T = afterT;
        }

        for (int j = 0; j < 2 * n; ++j) {
            const int at = int(owner[j]), i = at < n ? at : (at - n);
            if (at < n) {
                if (f[i].midpoint - f[i].half > near_ray) {
                    gm[i] += ge[j];
                    gh[i] -= ge[j];
                }
            } else {
                gm[i] += ge[j];
                gh[i] += ge[j];
            }
        }
    }

    // Full-warp reduction per core slot before atomicAdd.
    for (int i = 0; i < K; ++i) {
        const bool has_slot = active_px && (i < n);
        if (!__any_sync(0xffffffffu, has_slot)) break;
        bool active = has_slot && (
            gm[i] != 0.f || gh[i] != 0.f || gp[i] != 0.f ||
            gc[i].x != 0.f || gc[i].y != 0.f || gc[i].z != 0.f
        );
        int fid = -1;
        Vec dc{}, dorig{}, da0{}, da1{}, da2{};
        float dop = 0.f;
        if (active) {
            fid = f[i].id;
            compute_ellipsoid_grad(rows[fid], unit, f[i], gp[i], gm[i], gh[i], dop, dorig, da0, da1, da2);
            dc = gc[i];
            const float chk = dc.x + dc.y + dc.z + dop + dorig.x + dorig.y + dorig.z
                            + da0.x + da0.y + da0.z + da1.x + da1.y + da1.z + da2.x + da2.y + da2.z;
            if (!isfinite(chk)) {
                active = false;
                dc = dorig = da0 = da1 = da2 = {};
                dop = 0.f;
            }
        }
        const unsigned active_mask = __ballot_sync(0xffffffffu, active);
        if (active_mask)
            RayGradient::accumulate_slot_warp(gradients, fid, active_mask, dc, dop, dorig, da0, da1, da2, true);
    }
}

// Shared-memory batched Epanechnikov Tail Backward with bloom-filter core skip and warp_scatter_sum<16, 16>.
template<int K, bool Distortion = false, int TileSize = 8>
__global__ void __launch_bounds__(TileSize * TileSize, 2)
blend_ellipsoid_backward_tail(const PackedRay* __restrict__ rows, Camera camera, float near,
                              const int* __restrict__ ids, const int2* __restrict__ limits,
                              const int* __restrict__ tile_tail_end, const int* __restrict__ saved_core,
                              const float* __restrict__ core_trans_in, const float* __restrict__ core_prefix_in,
                              const float* __restrict__ prediction, const float* __restrict__ upstream,
                              RayGradient* __restrict__ gradients,
                              const float4* __restrict__ distortion_moments = nullptr,
                              const float4* __restrict__ core_dist_prefix = nullptr,
                              DistortionWeights dist = {}) {
    constexpr int batch = ellipsoid_tile_batch;
    __shared__ PackedRay candidates[batch];
    __shared__ int candidate_ids[batch];

    const int tile_id = blockIdx.x;
    const int2 range = limits[tile_id];
    const int end = tile_tail_end ? min(range.y, tile_tail_end[tile_id]) : range.y;
    if (range.x >= end) return;

    const int tiles_x = (camera.width + TileSize - 1) / TileSize;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5, lane = tid & 31;
    int x, y;
    if constexpr (TileSize == 8) {
        x = (tile_id % tiles_x) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 8 + warp_id * 4 + (lane >> 3);
    } else {
        x = (tile_id % tiles_x) * 16 + (warp_id & 1) * 8 + (lane & 7);
        y = (tile_id / tiles_x) * 16 + (warp_id >> 1) * 4 + (lane >> 3);
    }
    const bool valid = x < camera.width && y < camera.height;
    const std::size_t pixels = std::size_t(camera.width) * camera.height;
    const std::size_t pixel_idx = valid ? (std::size_t(y) * camera.width + x) : 0;

    float transmittance = valid ? core_trans_in[pixel_idx] : 0.f;
    Vec image_gradient{}, total{}, prefix{};
    [[maybe_unused]] float dist_W = 0.f, dist_Sd = 0.f, dist_Q = 0.f;
    [[maybe_unused]] float prefix_dw = 0.f, prefix_dsd = 0.f, prefix_dq = 0.f;
    int core_ids[K];
    unsigned bloom0 = 0u, bloom1 = 0u;
    int core_count = 0;
    bool need_tail = valid && transmittance >= 1e-4f;
    if (need_tail) {
        const std::size_t pixel = pixel_idx * 3;
        image_gradient = {upstream[pixel], upstream[pixel + 1], upstream[pixel + 2]};
        if constexpr (Distortion) {
            const float4 m = distortion_moments[pixel_idx];
            dist_W = m.x; dist_Sd = m.y; dist_Q = m.z;
            need_tail = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f || dist_W > 0.f;
        } else {
            need_tail = image_gradient.x != 0.f || image_gradient.y != 0.f || image_gradient.z != 0.f;
        }
        if (need_tail) {
#pragma unroll
            for (int i = 0; i < K; ++i) {
                const int cid = saved_core[std::size_t(i) * pixels + pixel_idx];
                core_ids[i] = cid;
                if (cid >= 0) {
                    ++core_count;
                    bloom0 |= 1u << (cid & 31);
                    bloom1 |= 1u << ((cid >> 5) & 31);
                }
            }
            need_tail = core_count == K;
            if (need_tail) {
                total = {prediction[pixel], prediction[pixel + 1], prediction[pixel + 2]};
                prefix = {core_prefix_in[pixel], core_prefix_in[pixel + 1], core_prefix_in[pixel + 2]};
                if constexpr (Distortion) {
                    const float4 pm = core_dist_prefix[pixel_idx];
                    prefix_dw = pm.x; prefix_dsd = pm.y; prefix_dq = pm.z;
                }
            }
        }
    }
    if (!__syncthreads_or(need_tail)) return;

    const Vec direction{(x + .5f - camera.cx) / camera.fx, (y + .5f - camera.cy) / camera.fy, 1.f};
    const float ray_len = sqrtf(direction.dot(direction));
    const Vec unit = direction * __frcp_rn(ray_len);
    const float near_ray = near * ray_len;

    for (int base = range.x; base < end; base += batch) {
        if (!__syncthreads_or(need_tail && transmittance >= 1e-4f)) break;
        const int n = min(batch, end - base);
        float4* smem4 = reinterpret_cast<float4*>(candidates);
        const float4* gmem4 = reinterpret_cast<const float4*>(rows);
        for (int slot = tid; slot < 4 * n; slot += blockDim.x) {
            const int local_idx = slot >> 2;
            const int id = ids[base + local_idx];
            smem4[slot] = gmem4[4 * std::size_t(id) + (slot & 3)];
            if ((slot & 3) == 0) candidate_ids[local_idx] = id;
        }
        __syncthreads();

        if (__any_sync(0xffffffffu, need_tail && transmittance >= 1e-4f)) {
            for (int k = 0; k < n; ++k) {
                if (!__any_sync(0xffffffffu, need_tail && transmittance >= 1e-4f)) break;
                const int cand_id = candidate_ids[k];
                bool hit = false;
                Vec dc{}, dorig{}, da0{}, da1{}, da2{};
                float dop = 0.f;

                if (need_tail && transmittance >= 1e-4f &&
                    !ellipsoid_in_core(cand_id, core_ids, K, bloom0, bloom1)) {
                    const PackedRay& g = candidates[k];
                    EllipsoidFragment f;
                    if (ellipsoid_hit_packed(g, unit, near_ray, cand_id, f)) {
                        const float tau = ellipsoid_chord_tau(f);
                        const float e_m = expf(-tau);
                        const float afterT = transmittance * e_m;
                        const float weight = transmittance - afterT;
                        const Vec c{g.v1.w, g.v2.w, g.v3.w};
                        prefix = prefix + c * weight;
                        const Vec after = total - prefix;
                        float gt = image_gradient.dot(c * afterT - after);
                        Vec tail_dc = image_gradient * weight;
                        float extra_gradm = 0.f;
                        if constexpr (Distortion) {
                            const float z = f.midpoint;
                            const float d = dist.depth > 0.f ? logf(fmaxf(z, 1e-6f)) : 0.f;
                            const float q = dist.depth * d * d + dist.rgb * c.dot(c);
                            const float gw = dist_Q + dist_W * q - 2.f * dist.depth * dist_Sd * d - 2.f * dist.rgb * total.dot(c);
                            prefix_dw += weight;
                            prefix_dsd += weight * d;
                            prefix_dq += weight * q;
                            const float after_gw = dist_Q * (dist_W - prefix_dw) + dist_W * (dist_Q - prefix_dq)
                                                 - 2.f * dist.depth * dist_Sd * (dist_Sd - prefix_dsd)
                                                 - 2.f * dist.rgb * total.dot(after);
                            gt += gw * afterT - after_gw;
                            if (dist.rgb > 0.f)
                                tail_dc = tail_dc + (c * dist_W - total) * (2.f * dist.rgb * weight);
                            if (dist.depth > 0.f && z > 1e-6f)
                                extra_gradm = (2.f * dist.depth * weight * (dist_W * d - dist_Sd)) / z;
                        }
                        const float inv_h = __frcp_rn(f.half);
                        const float u = (f.lower - f.midpoint) * inv_h;
                        const float v = (f.upper - f.midpoint) * inv_h;
                        const float J = (v - u) - (v * v * v - u * u * u) * (1.f / 3.f);
                        const float gu = gt * f.peak * f.half * (-1.f + u * u);
                        const float gv = gt * f.peak * f.half * (1.f - v * v);
                        float gradm = -(gu + gv) * inv_h + extra_gradm;
                        float gradh = gt * f.peak * J - (gu * u + gv * v) * inv_h;
                        if (f.midpoint - f.half > near_ray) {
                            gradm += gu * inv_h;
                            gradh -= gu * inv_h;
                        }
                        gradm += gv * inv_h;
                        gradh += gv * inv_h;
                        const float gradp = gt * f.half * J;
                        transmittance = afterT;

                        if (gradm != 0.f || gradh != 0.f || gradp != 0.f || weight != 0.f) {
                            compute_ellipsoid_grad(g, unit, f, gradp, gradm, gradh, dop, dorig, da0, da1, da2);
                            dc = tail_dc;
                            const float chk = dc.x + dc.y + dc.z + dop + dorig.x + dorig.y + dorig.z
                                            + da0.x + da0.y + da0.z + da1.x + da1.y + da1.z + da2.x + da2.y + da2.z;
                            if (isfinite(chk)) hit = true;
                        }
                    }
                }
                const unsigned hits = __ballot_sync(0xffffffffu, hit);
                if (hits)
                    gradients[cand_id].accumulate_warp(dc, dop, dorig, da0, da1, da2, hits, true);
            }
        }
        __syncthreads();
    }
}
