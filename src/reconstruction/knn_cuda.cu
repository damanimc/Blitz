#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

#ifdef _WIN32
#define BLITZ_EXPORT extern "C" __declspec(dllexport)
#else
#define BLITZ_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

__device__ __forceinline__ uint64_t splitmix64_key(int64_t key) {
    uint64_t h = static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return h;
}

__global__ void build_cell_hash_kernel(
    const int64_t* __restrict__ cell_keys,
    const int32_t* __restrict__ cell_starts,
    const int32_t* __restrict__ cell_ends,
    int32_t n_cells,
    int64_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_starts,
    int32_t* __restrict__ ht_ends,
    int64_t mask) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_cells) return;
    const int64_t key = cell_keys[i];
    const uint64_t umask = static_cast<uint64_t>(mask);
    int64_t slot = static_cast<int64_t>(splitmix64_key(key) & umask);
    const unsigned long long empty_val = 0xFFFFFFFFFFFFFFFFULL;
    const unsigned long long key_u = static_cast<unsigned long long>(key);
    while (true) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
            empty_val,
            key_u);
        if (prev == empty_val) {
            ht_starts[slot] = cell_starts[i];
            ht_ends[slot] = cell_ends[i];
            return;
        }
        slot = (slot + 1) & mask;
    }
}

template <int K_MAX>
__global__ void radius_knn_kernel(
    const float* __restrict__ ref_sorted,
    const float* __restrict__ query_xyz,
    const int64_t* __restrict__ ht_keys,
    const int32_t* __restrict__ ht_starts,
    const int32_t* __restrict__ ht_ends,
    int64_t mask,
    const int32_t* __restrict__ sorted_idx,
    int32_t m,
    int32_t n_ref,
    double inv_r,
    float r2,
    int32_t k,
    float* __restrict__ out_dist,
    int32_t* __restrict__ out_idx) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= m) return;

    const float qx = query_xyz[i * 3 + 0];
    const float qy = query_xyz[i * 3 + 1];
    const float qz = query_xyz[i * 3 + 2];

    const int64_t cx = static_cast<int64_t>(floor(static_cast<double>(qx) * inv_r)) + (1LL << 20);
    const int64_t cy = static_cast<int64_t>(floor(static_cast<double>(qy) * inv_r)) + (1LL << 20);
    const int64_t cz = static_cast<int64_t>(floor(static_cast<double>(qz) * inv_r)) + (1LL << 20);

    float best_d2[K_MAX];
    int32_t best_idx[K_MAX];
    int32_t filled = 0;
    float worst_d2 = r2;
    const uint64_t umask = static_cast<uint64_t>(mask);

    for (int dx = -1; dx <= 1; ++dx) {
        const int64_t nx = cx + dx;
        if (nx < 0 || nx >= (1LL << 21)) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            const int64_t ny = cy + dy;
            if (ny < 0 || ny >= (1LL << 21)) continue;
            const int64_t base = (nx << 42) | (ny << 21);
            for (int dz = -1; dz <= 1; ++dz) {
                const int64_t nz = cz + dz;
                if (nz < 0 || nz >= (1LL << 21)) continue;
                const int64_t key = base | nz;
                int64_t slot = static_cast<int64_t>(splitmix64_key(key) & umask);
                while (true) {
                    const int64_t hk = __ldg(&ht_keys[slot]);
                    if (hk == -1) break;
                    if (hk == key) {
                        const int32_t p_start = __ldg(&ht_starts[slot]);
                        const int32_t p_end = __ldg(&ht_ends[slot]);
                        for (int32_t p = p_start; p < p_end; ++p) {
                            const float ddx = __ldg(&ref_sorted[p * 3 + 0]) - qx;
                            const float ddy = __ldg(&ref_sorted[p * 3 + 1]) - qy;
                            const float ddz = __ldg(&ref_sorted[p * 3 + 2]) - qz;
                            const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if (d2 <= worst_d2) {
                                const int32_t idx = __ldg(&sorted_idx[p]);
                                if (d2 < worst_d2 || (filled == k && d2 == worst_d2 && idx < best_idx[k - 1])) {
                                    int32_t pos = (filled < k) ? filled : (k - 1);
                                    if (filled < k) ++filled;
                                    while (pos > 0 && (d2 < best_d2[pos - 1] ||
                                                       (d2 == best_d2[pos - 1] && idx < best_idx[pos - 1]))) {
                                        best_d2[pos] = best_d2[pos - 1];
                                        best_idx[pos] = best_idx[pos - 1];
                                        --pos;
                                    }
                                    best_d2[pos] = d2;
                                    best_idx[pos] = idx;
                                    if (filled == k) {
                                        worst_d2 = best_d2[k - 1];
                                    }
                                }
                            }
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    }

    const int64_t row_off = static_cast<int64_t>(i) * k;
    const float inf_f = __int_as_float(0x7f800000);
    for (int32_t j = 0; j < filled; ++j) {
        out_dist[row_off + j] = sqrtf(best_d2[j]);
        out_idx[row_off + j] = best_idx[j];
    }
    for (int32_t j = filled; j < k; ++j) {
        out_dist[row_off + j] = inf_f;
        out_idx[row_off + j] = n_ref;
    }
}

__global__ void occupancy_votes_kernel(
    const float* __restrict__ pts,
    const float* __restrict__ vel,
    const float* __restrict__ offsets,
    const float* __restrict__ measured,
    const float* __restrict__ edges,
    const float* __restrict__ cameras,
    const float* __restrict__ lenses,
    int32_t n,
    int32_t num_cams,
    int32_t h,
    int32_t w,
    int32_t minimum,
    float relative,
    float clearance,
    float edge_relative,
    uint8_t* __restrict__ out_empty) {
    constexpr int kMaxSharedCams = 64;
    __shared__ float s_cameras[kMaxSharedCams * 12];
    __shared__ float s_lenses[kMaxSharedCams * 4];
    __shared__ float s_offsets[kMaxSharedCams];
    const bool use_shared = (num_cams <= kMaxSharedCams);
    if (use_shared) {
        const int cam_floats = num_cams * 12;
        for (int idx = threadIdx.x; idx < cam_floats; idx += blockDim.x)
            s_cameras[idx] = cameras[idx];
        const int lens_floats = num_cams * 4;
        for (int idx = threadIdx.x; idx < lens_floats; idx += blockDim.x)
            s_lenses[idx] = lenses[idx];
        if (vel && threadIdx.x < num_cams)
            s_offsets[threadIdx.x] = offsets[threadIdx.x];
        __syncthreads();
    }

    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;

    const float px0 = __ldg(&pts[i * 3 + 0]);
    const float py0 = __ldg(&pts[i * 3 + 1]);
    const float pz0 = __ldg(&pts[i * 3 + 2]);
    const float vx = vel ? __ldg(&vel[i * 3 + 0]) : 0.0f;
    const float vy = vel ? __ldg(&vel[i * 3 + 1]) : 0.0f;
    const float vz = vel ? __ldg(&vel[i * 3 + 2]) : 0.0f;
    const float max_u = static_cast<float>(w - 2);
    const float max_v = static_cast<float>(h - 2);
    const int64_t hw = static_cast<int64_t>(h) * w;
    const float* cam_base = use_shared ? s_cameras : cameras;
    const float* lens_base = use_shared ? s_lenses : lenses;
    const float* off_base = use_shared ? s_offsets : offsets;

    int32_t votes = 0;
    for (int32_t c = 0; c < num_cams; ++c) {
        float wx = px0, wy = py0, wz = pz0;
        if (vel) {
            const float dt = off_base[c];
            wx += vx * dt;
            wy += vy * dt;
            wz += vz * dt;
        }
        const float* cam = cam_base + c * 12;
        const float cz = cam[8] * wx + cam[9] * wy + cam[10] * wz + cam[11];
        if (!isfinite(cz) || cz <= 0.0f) continue;
        const float cx = cam[0] * wx + cam[1] * wy + cam[2] * wz + cam[3];
        const float cy = cam[4] * wx + cam[5] * wy + cam[6] * wz + cam[7];
        const float inv_z = 1.0f / fmaxf(cz, 1e-8f);
        const float* lens = lens_base + c * 4;
        const float u = cx * inv_z * lens[0] + lens[2];
        const float v = cy * inv_z * lens[1] + lens[3];
        if (!isfinite(u) || !isfinite(v) || u < 1.0f || v < 1.0f || u >= max_u || v >= max_v) continue;
        int32_t ix = static_cast<int32_t>(rintf(u));
        int32_t iy = static_cast<int32_t>(rintf(v));
        if (ix < 0) ix = 0; else if (ix >= w) ix = w - 1;
        if (iy < 0) iy = 0; else if (iy >= h) iy = h - 1;
        const int64_t pix = static_cast<int64_t>(c) * hw + static_cast<int64_t>(iy) * w + ix;
        const float target = __ldg(&measured[pix]);
        if (isfinite(target) && target > 0.0f && __ldg(&edges[pix]) < edge_relative) {
            const float margin = fmaxf(relative * target, clearance);
            if ((target - cz) > margin) {
                ++votes;
                if (votes >= minimum) {
                    out_empty[i] = 1;
                    return;
                }
            }
        }
    }
    out_empty[i] = 0;
}

__global__ void correct_velocity_kernel(
    const float* __restrict__ nx_sorted,
    const float* __restrict__ nrgb_sorted,
    const int64_t* __restrict__ ht_keys,
    const int32_t* __restrict__ ht_starts,
    const int32_t* __restrict__ ht_ends,
    int64_t mask,
    const float* __restrict__ xq,
    const float* __restrict__ vq,
    const float* __restrict__ rq,
    int32_t m,
    double inv_r,
    float rad2,
    float disp2,
    float color_tol3,
    float* __restrict__ out_vel,
    uint8_t* __restrict__ out_changed) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= m) return;

    const float x0 = xq[i * 3 + 0];
    const float y0 = xq[i * 3 + 1];
    const float z0 = xq[i * 3 + 2];
    const float vx = vq[i * 3 + 0];
    const float vy = vq[i * 3 + 1];
    const float vz = vq[i * 3 + 2];
    const float qx = x0 + vx;
    const float qy = y0 + vy;
    const float qz = z0 + vz;
    const float r0 = rq[i * 3 + 0];
    const float g0 = rq[i * 3 + 1];
    const float b0 = rq[i * 3 + 2];

    const int64_t cx = static_cast<int64_t>(floor(static_cast<double>(qx) * inv_r)) + (1LL << 20);
    const int64_t cy = static_cast<int64_t>(floor(static_cast<double>(qy) * inv_r)) + (1LL << 20);
    const int64_t cz = static_cast<int64_t>(floor(static_cast<double>(qz) * inv_r)) + (1LL << 20);
    const uint64_t umask = static_cast<uint64_t>(mask);

    float best_d2 = rad2;
    float best_dx = vx, best_dy = vy, best_dz = vz;
    uint8_t found = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        const int64_t nx = cx + dx;
        if (nx < 0 || nx >= (1LL << 21)) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            const int64_t ny = cy + dy;
            if (ny < 0 || ny >= (1LL << 21)) continue;
            const int64_t base = (nx << 42) | (ny << 21);
            for (int dz = -1; dz <= 1; ++dz) {
                const int64_t nz = cz + dz;
                if (nz < 0 || nz >= (1LL << 21)) continue;
                const int64_t key = base | nz;
                int64_t slot = static_cast<int64_t>(splitmix64_key(key) & umask);
                while (true) {
                    const int64_t hk = __ldg(&ht_keys[slot]);
                    if (hk == -1) break;
                    if (hk == key) {
                        const int32_t p_start = __ldg(&ht_starts[slot]);
                        const int32_t raw_end = __ldg(&ht_ends[slot]);
                        const int32_t p_end = (raw_end - p_start > 16) ? (p_start + 16) : raw_end;
                        for (int32_t p = p_start; p < p_end; ++p) {
                            const float tx = __ldg(&nx_sorted[p * 3 + 0]);
                            const float ty = __ldg(&nx_sorted[p * 3 + 1]);
                            const float tz = __ldg(&nx_sorted[p * 3 + 2]);
                            const float ddx = tx - qx;
                            const float ddy = ty - qy;
                            const float ddz = tz - qz;
                            const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if (d2 < best_d2) {
                                const float cdiff = fabsf(__ldg(&nrgb_sorted[p * 3 + 0]) - r0)
                                                  + fabsf(__ldg(&nrgb_sorted[p * 3 + 1]) - g0)
                                                  + fabsf(__ldg(&nrgb_sorted[p * 3 + 2]) - b0);
                                if (cdiff < color_tol3) {
                                    const float ex = tx - x0;
                                    const float ey = ty - y0;
                                    const float ez = tz - z0;
                                    if (ex * ex + ey * ey + ez * ez < disp2) {
                                        best_d2 = d2;
                                        best_dx = ex;
                                        best_dy = ey;
                                        best_dz = ez;
                                        found = 1;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    }

    out_vel[i * 3 + 0] = best_dx;
    out_vel[i * 3 + 1] = best_dy;
    out_vel[i * 3 + 2] = best_dz;
    out_changed[i] = found;
}

}  // namespace

BLITZ_EXPORT int blitz_build_cell_hash_cuda(
    const int64_t* cell_keys,
    const int32_t* cell_starts,
    const int32_t* cell_ends,
    int32_t n_cells,
    int64_t* ht_keys,
    int32_t* ht_starts,
    int32_t* ht_ends,
    int64_t mask,
    void* stream_ptr) {
    if (n_cells <= 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int threads = 256;
    const int blocks = (n_cells + threads - 1) / threads;
    build_cell_hash_kernel<<<blocks, threads, 0, stream>>>(
        cell_keys, cell_starts, cell_ends, n_cells,
        ht_keys, ht_starts, ht_ends, mask);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

BLITZ_EXPORT int blitz_radius_knn_cuda(
    const float* ref_sorted,
    const float* query_xyz,
    const int64_t* ht_keys,
    const int32_t* ht_starts,
    const int32_t* ht_ends,
    int64_t mask,
    const int32_t* sorted_idx,
    int32_t m,
    int32_t n_ref,
    double inv_r,
    float r2,
    int32_t k,
    float* out_dist,
    int32_t* out_idx,
    void* stream_ptr) {
    if (m <= 0 || k <= 0 || k > 32) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int threads = 256;
    const int blocks = (m + threads - 1) / threads;
    if (k <= 8) {
        radius_knn_kernel<8><<<blocks, threads, 0, stream>>>(
            ref_sorted, query_xyz, ht_keys, ht_starts, ht_ends,
            mask, sorted_idx, m, n_ref, inv_r, r2, k, out_dist, out_idx);
    } else {
        radius_knn_kernel<32><<<blocks, threads, 0, stream>>>(
            ref_sorted, query_xyz, ht_keys, ht_starts, ht_ends,
            mask, sorted_idx, m, n_ref, inv_r, r2, k, out_dist, out_idx);
    }
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

BLITZ_EXPORT int blitz_occupancy_votes_cuda(
    const float* pts,
    const float* vel,
    const float* offsets,
    const float* measured,
    const float* edges,
    const float* cameras,
    const float* lenses,
    int32_t n,
    int32_t num_cams,
    int32_t h,
    int32_t w,
    int32_t minimum,
    float relative,
    float clearance,
    float edge_relative,
    uint8_t* out_empty,
    void* stream_ptr) {
    if (n <= 0 || num_cams <= 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    occupancy_votes_kernel<<<blocks, threads, 0, stream>>>(
        pts, vel, offsets, measured, edges, cameras, lenses,
        n, num_cams, h, w, minimum, relative, clearance, edge_relative, out_empty);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}

BLITZ_EXPORT int blitz_correct_velocity_cuda(
    const float* nx_sorted,
    const float* nrgb_sorted,
    const int64_t* ht_keys,
    const int32_t* ht_starts,
    const int32_t* ht_ends,
    int64_t mask,
    const float* xq,
    const float* vq,
    const float* rq,
    int32_t m,
    double inv_r,
    float rad2,
    float disp2,
    float color_tol3,
    float* out_vel,
    uint8_t* out_changed,
    void* stream_ptr) {
    if (m <= 0) return 0;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int threads = 256;
    const int blocks = (m + threads - 1) / threads;
    correct_velocity_kernel<<<blocks, threads, 0, stream>>>(
        nx_sorted, nrgb_sorted, ht_keys, ht_starts, ht_ends, mask,
        xq, vq, rq, m, inv_r, rad2, disp2, color_tol3, out_vel, out_changed);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : static_cast<int>(err);
}
