#include "effects/wave_cuda.hpp"
#include "core/gaussians.hpp"

#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace blitz::effects {
namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

__device__ __forceinline__ float clamp01(float v) {
    return fminf(1.0f, fmaxf(0.0f, v));
}

__device__ __forceinline__ float smooth01(float v) {
    v = clamp01(v);
    return v * v * (3.0f - 2.0f * v);
}

struct DeviceWaveSpec {
    float cx, cy, cz;
    float radius, age, sphere_min, sphere_max, overshoot, particles, particle_drift;
};

__global__ void wave_soa_kernel(const float* __restrict__ src,
                                float* __restrict__ dst,
                                std::size_t count,
                                float timestamp,
                                DeviceWaveSpec spec) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const float t0 = src[std::size_t(Parameter::time) * count + i];
    const float lw = src[std::size_t(Parameter::log_width) * count + i];
    const float dt = timestamp - t0;

    float px = src[std::size_t(Parameter::x) * count + i] + src[std::size_t(Parameter::vx) * count + i] * dt;
    float py = src[std::size_t(Parameter::y) * count + i] + src[std::size_t(Parameter::vy) * count + i] * dt;
    float pz = src[std::size_t(Parameter::z) * count + i] + src[std::size_t(Parameter::vz) * count + i] * dt;

    const float dx = px - spec.cx;
    const float dy = py - spec.cy;
    const float dz = pz - spec.cz;
    const float raw_dist = sqrtf(dx * dx + dy * dy + dz * dz);
    const float norm_dist = raw_dist / fmaxf(spec.radius, 1e-8f);

    const float onset = 0.18f * powf(clamp01(norm_dist), 0.7f);
    const float visible = smooth01((spec.age - onset) / 0.030f);
    const float blend = smooth01((spec.age - onset - 0.055f) / 0.085f);

    const float lsx = src[std::size_t(Parameter::log_scale_x) * count + i];
    const float lsy = src[std::size_t(Parameter::log_scale_y) * count + i];
    const float lsz = src[std::size_t(Parameter::log_scale_z) * count + i];

    float sphere = expf((lsx + lsy + lsz) * (1.0f / 3.0f));
    sphere = fminf(spec.sphere_max, fmaxf(spec.sphere_min, sphere));

    constexpr float kPi = 3.14159265359f;
    const float pop = 1.0f + spec.overshoot * sinf(kPi * blend);
    const float gx = ((1.0f - blend) * sphere + blend * expf(lsx)) * pop;
    const float gy = ((1.0f - blend) * sphere + blend * expf(lsy)) * pop;
    const float gz = ((1.0f - blend) * sphere + blend * expf(lsz)) * pop;

    if (spec.particles > 0.0f) {
        const std::uint64_t hashed = (std::uint64_t(i) * 2654435761ull + 1013904223ull) & 0xffffffffull;
        const float frac = float(hashed) * (1.0f / 4294967296.0f);
        if (frac < spec.particles) {
            const float inv_len = 1.0f / fmaxf(raw_dist, 1e-12f);
            const float travel = visible * (1.0f - blend) * spec.particle_drift * spec.radius;
            px += dx * inv_len * travel;
            py += dy * inv_len * travel;
            pz += dz * inv_len * travel;
        }
    }

    const float op_logit = src[std::size_t(Parameter::opacity_logit) * count + i];
    const float base_alpha = 1.0f / (1.0f + expf(-op_logit));
    const float q = dt * expf(-lw);
    const float sliced_alpha = base_alpha * expf(-0.5f * q * q) * visible;
    float new_logit = -25.0f;
    if (sliced_alpha > 1e-7f) {
        const float a = fminf(sliced_alpha, 1.0f - 1e-6f);
        new_logit = logf(a / (1.0f - a));
    }

    dst[std::size_t(Parameter::x) * count + i] = px;
    dst[std::size_t(Parameter::y) * count + i] = py;
    dst[std::size_t(Parameter::z) * count + i] = pz;
    dst[std::size_t(Parameter::vx) * count + i] = 0.0f;
    dst[std::size_t(Parameter::vy) * count + i] = 0.0f;
    dst[std::size_t(Parameter::vz) * count + i] = 0.0f;
    dst[std::size_t(Parameter::time) * count + i] = timestamp;
    dst[std::size_t(Parameter::log_width) * count + i] = 15.0f;
    dst[std::size_t(Parameter::log_scale_x) * count + i] = logf(fmaxf(gx, 1e-12f));
    dst[std::size_t(Parameter::log_scale_y) * count + i] = logf(fmaxf(gy, 1e-12f));
    dst[std::size_t(Parameter::log_scale_z) * count + i] = logf(fmaxf(gz, 1e-12f));
    dst[std::size_t(Parameter::qw) * count + i] = src[std::size_t(Parameter::qw) * count + i];
    dst[std::size_t(Parameter::qx) * count + i] = src[std::size_t(Parameter::qx) * count + i];
    dst[std::size_t(Parameter::qy) * count + i] = src[std::size_t(Parameter::qy) * count + i];
    dst[std::size_t(Parameter::qz) * count + i] = src[std::size_t(Parameter::qz) * count + i];
    dst[std::size_t(Parameter::opacity_logit) * count + i] = new_logit;
}

} // namespace

void apply_wave_soa_cuda(const float* src_values,
                         float* dst_values,
                         std::size_t count,
                         int fields,
                         float timestamp,
                         const EvaluatedWave& wave,
                         cudaStream_t stream) {
    if (count == 0)
        return;
    if (fields > int(Parameter::sh_dc)) {
        const std::size_t sh_offset = std::size_t(Parameter::sh_dc) * count;
        const std::size_t sh_floats = std::size_t(fields - int(Parameter::sh_dc)) * count;
        check_cuda(cudaMemcpyAsync(dst_values + sh_offset, src_values + sh_offset,
                                   sh_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                   "Copy wave SH parameters");
    }
    const DeviceWaveSpec dspec{
        wave.center[0], wave.center[1], wave.center[2],
        wave.radius, wave.age, wave.sphere_min, wave.sphere_max,
        wave.overshoot, wave.particles, wave.particle_drift
    };
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    wave_soa_kernel<<<blocks, 256, 0, stream>>>(src_values, dst_values, count, timestamp, dspec);
    check_cuda(cudaGetLastError(), "Launch wave_soa_kernel");
}

namespace {

struct TemporalActiveOp {
    const float* t;
    const float* lw;
    const float* op;
    float timestamp;

    __device__ __forceinline__ bool operator()(int i) const {
        const float dt = timestamp - t[i];
        const float sigma = expf(fminf(8.f, fmaxf(-16.f, lw[i])));
        const float dt_sigma = dt / sigma;
        const float window = expf(-0.5f * dt_sigma * dt_sigma);
        const float alpha = 1.f / (1.f + expf(-op[i]));
        return (alpha * window) > (1.f / 255.f);
    }
};

__global__ void gather_soa_kernel(const float* __restrict__ src,
                                  float* __restrict__ dst,
                                  const int* __restrict__ indices,
                                  std::size_t src_count,
                                  std::size_t active_count,
                                  int fields) {
    const std::size_t j = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int f = blockIdx.y;
    if (j >= active_count || f >= fields)
        return;
    const int src_i = indices[j];
    dst[std::size_t(f) * active_count + j] = src[std::size_t(f) * src_count + src_i];
}

} // namespace

std::size_t select_active_gaussians_cuda(const float* src_values,
                                         std::size_t count,
                                         float timestamp,
                                         int* d_indices,
                                         int* d_num_selected,
                                         void** d_temp,
                                         std::size_t* temp_bytes,
                                         cudaStream_t stream) {
    if (count == 0)
        return 0;
    const int n = static_cast<int>(count);
    cub::CountingInputIterator<int> counting(0);
    TemporalActiveOp pred{
        src_values + std::size_t(Parameter::time) * count,
        src_values + std::size_t(Parameter::log_width) * count,
        src_values + std::size_t(Parameter::opacity_logit) * count,
        timestamp
    };

    std::size_t needed = 0;
    check_cuda(cub::DeviceSelect::If(nullptr, needed, counting, d_indices, d_num_selected, n, pred, stream),
               "Query CUB DeviceSelect::If temp storage");
    if (needed > *temp_bytes) {
        if (*d_temp) {
            cudaFree(*d_temp);
            *d_temp = nullptr;
            *temp_bytes = 0;
        }
        check_cuda(cudaMalloc(d_temp, needed), "Allocate CUB DeviceSelect::If temp storage");
        *temp_bytes = needed;
    }

    check_cuda(cub::DeviceSelect::If(*d_temp, *temp_bytes, counting, d_indices, d_num_selected, n, pred, stream),
               "Run CUB DeviceSelect::If for temporal compaction");
    int host_selected = 0;
    check_cuda(cudaMemcpyAsync(&host_selected, d_num_selected, sizeof(int), cudaMemcpyDeviceToHost, stream),
               "Download active Gaussian count");
    check_cuda(cudaStreamSynchronize(stream), "Sync active Gaussian count");
    return static_cast<std::size_t>(host_selected > 0 ? host_selected : 0);
}

void gather_soa_cuda(const float* src_values,
                     float* dst_values,
                     const int* d_indices,
                     std::size_t src_count,
                     std::size_t active_count,
                     int fields,
                     cudaStream_t stream) {
    if (active_count == 0 || fields <= 0)
        return;
    const dim3 grid(static_cast<unsigned>((active_count + 255) / 256), static_cast<unsigned>(fields));
    gather_soa_kernel<<<grid, 256, 0, stream>>>(src_values, dst_values, d_indices, src_count, active_count, fields);
    check_cuda(cudaGetLastError(), "Launch gather_soa_kernel");
}

} // namespace blitz::effects
