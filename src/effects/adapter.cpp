#include "effects/adapter.hpp"
#include "effects/autofocus_cuda.hpp"
#include "effects/wave_cuda.hpp"
#include "capture/media.hpp"
#include "cuda/buffer.hpp"
#include "cuda/raster.hpp"
#include "cuda/ray_raster.hpp"
#include "scene/model_io.hpp"
#include "scene/ply.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace blitz::effects {
namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

std::filesystem::path u8_path(std::string_view utf8) {
    if (utf8.empty())
        return {};
#ifdef _WIN32
    return std::filesystem::u8path(utf8.begin(), utf8.end());
#else
    return std::filesystem::path(utf8);
#endif
}

std::filesystem::path resolve_path(const std::filesystem::path& base_dir, std::string_view raw) {
    if (raw.empty())
        return {};
    const auto p = u8_path(raw);
    if (p.is_absolute() || base_dir.empty())
        return p.lexically_normal();
    return (base_dir / p).lexically_normal();
}

RayRenderMode to_blitz_ray_mode(SceneBackend backend, bool epanechnikov) {
    switch (backend) {
    case SceneBackend::blitz_ray_global: return RayRenderMode::global;
    case SceneBackend::blitz_ray_sorted: return RayRenderMode::hybrid;
    case SceneBackend::blitz_ellipsoid: return RayRenderMode::ellipsoid;
    case SceneBackend::auto_detect:
        return epanechnikov ? RayRenderMode::ellipsoid : RayRenderMode::splat;
    default:
        return RayRenderMode::splat;
    }
}

bool same_wave(const EvaluatedWave& a, const EvaluatedWave& b) {
    return a.center == b.center &&
           a.radius == b.radius &&
           a.age == b.age &&
           a.sphere_min == b.sphere_min &&
           a.sphere_max == b.sphere_max &&
           a.overshoot == b.overshoot &&
           a.particles == b.particles &&
           a.particle_drift == b.particle_drift;
}

std::uint32_t expand_bits_10(std::uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

std::uint32_t morton30(float x, float y, float z,
                       float min_x, float inv_dx,
                       float min_y, float inv_dy,
                       float min_z, float inv_dz) {
    const auto q = [](float v, float lo, float inv) -> std::uint32_t {
        const float n = std::min(1.0f, std::max(0.0f, (v - lo) * inv));
        return static_cast<std::uint32_t>(n * 1023.0f);
    };
    return (expand_bits_10(q(x, min_x, inv_dx)) << 2) |
           (expand_bits_10(q(y, min_y, inv_dy)) << 1) |
            expand_bits_10(q(z, min_z, inv_dz));
}

class BlitzSceneAdapter final : public SceneAdapter {
public:
    BlitzSceneAdapter(const std::filesystem::path& model_path,
                      SceneBackend requested_backend,
                      int requested_sh_degree) {
        std::vector<Gaussian> rows;
        int file_degree = 1;
        if (is_standard_gaussian_ply(model_path)) {
            rows = load_standard_gaussian_ply(model_path, &file_degree);
            spatial_antialiasing_ = false;
            clamped_projection_ = true;
            epanechnikov_ = false;
        } else {
            rows = load_scene(model_path, &spatial_antialiasing_, nullptr, nullptr,
                              &clamped_projection_, &file_degree, &epanechnikov_);
        }
        if (rows.empty())
            throw std::runtime_error("Loaded Blitz scene contains zero primitives");

        count_ = rows.size();
        active_sh_degree_ = (requested_sh_degree >= 0)
            ? std::min(requested_sh_degree, file_degree)
            : file_degree;
        alloc_sh_degree_ = std::max(0, file_degree);
        fields_ = parameters_for_sh(alloc_sh_degree_);

        // Sort rows by quantized timestamp + 30-bit spatial Morton code so 128-Gaussian clusters
        // are tight in both time and space, maximizing ClusterBounds culling and gather locality.
        std::vector<std::uint32_t> order(count_);
        {
            float min_x = 1e30f, min_y = 1e30f, min_z = 1e30f;
            float max_x = -1e30f, max_y = -1e30f, max_z = -1e30f;
            for (const auto& g : rows) {
                min_x = std::min(min_x, g.values[Parameter::x]);
                min_y = std::min(min_y, g.values[Parameter::y]);
                min_z = std::min(min_z, g.values[Parameter::z]);
                max_x = std::max(max_x, g.values[Parameter::x]);
                max_y = std::max(max_y, g.values[Parameter::y]);
                max_z = std::max(max_z, g.values[Parameter::z]);
            }
            const float inv_dx = (max_x > min_x) ? 1.0f / (max_x - min_x) : 0.0f;
            const float inv_dy = (max_y > min_y) ? 1.0f / (max_y - min_y) : 0.0f;
            const float inv_dz = (max_z > min_z) ? 1.0f / (max_z - min_z) : 0.0f;

            struct SortEntry {
                std::uint64_t key;
                std::uint32_t idx;
            };
            std::vector<SortEntry> entries(count_);
            for (std::size_t j = 0; j < count_; ++j) {
                const auto& v = rows[j].values;
                const double t_scaled = std::min(1e6, std::max(-1e6, double(v[Parameter::time]) * 200.0));
                const std::uint32_t t_bucket = static_cast<std::uint32_t>(std::llround(t_scaled) + 200000000ll);
                const std::uint32_t m = morton30(v[Parameter::x], v[Parameter::y], v[Parameter::z],
                                                 min_x, inv_dx, min_y, inv_dy, min_z, inv_dz);
                entries[j] = {(std::uint64_t(t_bucket) << 30) | std::uint64_t(m), static_cast<std::uint32_t>(j)};
            }
            std::sort(entries.begin(), entries.end(),
                      [](const SortEntry& a, const SortEntry& b) { return a.key < b.key; });
            for (std::size_t j = 0; j < count_; ++j)
                order[j] = entries[j].idx;
        }

        std::vector<float> packed(std::size_t(fields_) * count_);
        for (int f = 0; f < fields_; ++f)
            for (std::size_t j = 0; j < count_; ++j)
                packed[std::size_t(f) * count_ + j] = rows[order[j]].values[f];

        check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_values_), packed.size() * sizeof(float)), "Allocate Blitz scene GPU SOA");
        check_cuda(cudaMemcpy(d_values_, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice),
                   "Upload Blitz scene GPU SOA");

        // Build tight GPU ClusterBounds once on load so full-scene fallback also skips
        // out-of-time and out-of-frustum 128-Gaussian clusters.
        if (count_ >= 4096) {
            const std::size_t n_clusters = (count_ + cluster_size - 1) / cluster_size;
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_cluster_bounds_), n_clusters * sizeof(ClusterBounds)),
                       "Allocate Blitz scene cluster bounds");
            check_cuda(build_cluster_bounds(d_values_, count_, d_cluster_bounds_, 0.0f, 0.0f),
                       "Build Blitz scene cluster bounds");
        }

        mode_ = to_blitz_ray_mode(requested_backend, epanechnikov_);
        if (epanechnikov_ && requested_backend == SceneBackend::blitz_splat) {
            // Preserve explicit override if requested, otherwise ellipsoid scenes default to ellipsoid
        }
    }

    ~BlitzSceneAdapter() override {
        if (d_compact_bounds_) cudaFree(d_compact_bounds_);
        if (d_compact_values_) cudaFree(d_compact_values_);
        if (d_select_temp_) cudaFree(d_select_temp_);
        if (d_select_count_) cudaFree(d_select_count_);
        if (d_select_indices_) cudaFree(d_select_indices_);
        if (d_cluster_bounds_) cudaFree(d_cluster_bounds_);
        if (d_wave_values_) cudaFree(d_wave_values_);
        if (d_values_) cudaFree(d_values_);
    }

    void set_blitz_renderer(int idx) override {
        if (idx >= 0 && idx <= 4)
            mode_ = static_cast<RayRenderMode>(idx);
    }

    struct ActiveSlice {
        const float* params = nullptr;
        std::size_t count = 0;
        const ClusterBounds* bounds = nullptr;
    };

    ActiveSlice compact_for_time(float ts) {
        if (count_ < 8192 || compaction_disabled_)
            return {d_values_, count_, d_cluster_bounds_};

        if (has_compact_cache_ && cached_compact_time_ == ts) {
            if (cached_compact_active_)
                return {d_compact_values_, cached_compact_count_, d_compact_bounds_};
            return {d_values_, count_, d_cluster_bounds_};
        }

        if (!d_select_indices_) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_select_indices_), count_ * sizeof(int)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_select_count_), sizeof(int)) != cudaSuccess) {
                cudaGetLastError();
                compaction_disabled_ = true;
                return {d_values_, count_, d_cluster_bounds_};
            }
        }

        const std::size_t active = select_active_gaussians_cuda(
            d_values_, count_, ts, d_select_indices_, d_select_count_,
            &d_select_temp_, &select_temp_bytes_);

        has_compact_cache_ = true;
        cached_compact_time_ = ts;

        // Skip compaction if almost the whole scene is active (e.g. static 3DGS) or empty.
        if (active == 0 || active * 100 >= count_ * 85) {
            cached_compact_active_ = false;
            cached_compact_count_ = count_;
            return {d_values_, count_, d_cluster_bounds_};
        }

        if (active > compact_capacity_) {
            const std::size_t new_cap = std::min(count_, active + active / 6 + 4096);
            if (d_compact_values_) {
                cudaFree(d_compact_values_);
                d_compact_values_ = nullptr;
            }
            if (d_compact_bounds_) {
                cudaFree(d_compact_bounds_);
                d_compact_bounds_ = nullptr;
            }
            compact_capacity_ = 0;

            const std::size_t n_clusters = (new_cap + cluster_size - 1) / cluster_size;
            if (cudaMalloc(reinterpret_cast<void**>(&d_compact_values_),
                           std::size_t(fields_) * new_cap * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&d_compact_bounds_),
                           n_clusters * sizeof(ClusterBounds)) != cudaSuccess) {
                cudaGetLastError();
                if (d_compact_values_) { cudaFree(d_compact_values_); d_compact_values_ = nullptr; }
                if (d_compact_bounds_) { cudaFree(d_compact_bounds_); d_compact_bounds_ = nullptr; }
                cached_compact_active_ = false;
                cached_compact_count_ = count_;
                return {d_values_, count_, d_cluster_bounds_};
            }
            compact_capacity_ = new_cap;
        }

        gather_soa_cuda(d_values_, d_compact_values_, d_select_indices_, count_, active, fields_);
        const ClusterBounds* cbounds = nullptr;
        if (active >= 4096) {
            check_cuda(build_cluster_bounds(d_compact_values_, active, d_compact_bounds_, 0.0f, 0.0f),
                       "Build compacted Blitz cluster bounds");
            cbounds = d_compact_bounds_;
        }
        cached_compact_active_ = true;
        cached_compact_count_ = active;
        return {d_compact_values_, active, cbounds};
    }

    ActiveSlice active_slice_for(float ts, const EvaluatedWave* wave) {
        const ActiveSlice base = compact_for_time(ts);
        if (wave == nullptr)
            return base;
        if (base.count > wave_capacity_) {
            if (d_wave_values_) {
                cudaFree(d_wave_values_);
                d_wave_values_ = nullptr;
            }
            wave_capacity_ = 0;
            const std::size_t new_cap = std::min(count_, base.count + base.count / 6 + 4096);
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_wave_values_),
                                  std::size_t(fields_) * new_cap * sizeof(float)),
                       "Allocate wave GPU SOA buffer");
            wave_capacity_ = new_cap;
        }
        if (!cached_wave_ || cached_wave_time_ != ts || cached_wave_count_ != base.count || !same_wave(*cached_wave_, *wave)) {
            apply_wave_soa_cuda(base.params, d_wave_values_, base.count, fields_, ts, *wave);
            cached_wave_ = *wave;
            cached_wave_time_ = ts;
            cached_wave_count_ = base.count;
        }
        return {d_wave_values_, base.count, nullptr};
    }

    int render_tile(const Camera& camera_in,
                    double source_time,
                    const EvaluatedWave* wave,
                    float* d_tile_out) override {
        Camera cam = camera_in;
        cam.clamped_projection = clamped_projection_;
        const float ts = static_cast<float>(source_time);
        const ActiveSlice slice = active_slice_for(ts, wave);

        const int render_deg = std::max(1, active_sh_degree_);
        const bool dir_sh = active_sh_degree_ > 0;
        if (mode_ == RayRenderMode::splat) {
            check_cuda(raster_forward(slice.params, slice.count, cam, ts, d_tile_out,
                                      nullptr, spatial_antialiasing_, nullptr, dir_sh, render_deg, slice.bounds),
                       "Blitz splat raster_forward");
        } else {
            render_gaussian_rays(slice.params, slice.count, cam, ts, render_deg, mode_,
                                 d_tile_out, spatial_antialiasing_, nullptr, dir_sh, 0);
        }
        return 3;
    }

    bool render_thin_lens(const Camera& camera_in,
                          double source_time,
                          const EvaluatedWave* wave,
                          float focus,
                          float aperture_radius,
                          const ThinLensSample* samples,
                          int sample_count,
                          float* d_rgb_out) override {
        if (mode_ != RayRenderMode::splat || !samples || sample_count < 1 || sample_count > 256)
            return false;
        Camera cam = camera_in;
        cam.clamped_projection = clamped_projection_;
        const float ts = static_cast<float>(source_time);
        const ActiveSlice slice = active_slice_for(ts, wave);
        const int render_deg = std::max(1, active_sh_degree_);
        const bool dir_sh = active_sh_degree_ > 0;
        check_cuda(raster_forward_thin_lens(slice.params, slice.count, cam, ts,
                                            focus, aperture_radius, samples, sample_count,
                                            d_rgb_out, nullptr, spatial_antialiasing_, nullptr,
                                            dir_sh, render_deg, slice.bounds),
                   "Blitz splat raster_forward_thin_lens");
        return true;
    }

    bool render_depth(const Camera& camera_in,
                      double source_time,
                      const EvaluatedWave* wave,
                      float* d_depth_out) override {
        if (!d_depth_out)
            return false;
        Camera cam = camera_in;
        cam.clamped_projection = clamped_projection_;
        const float ts = static_cast<float>(source_time);
        const ActiveSlice slice = active_slice_for(ts, wave);
        const int render_deg = std::max(1, active_sh_degree_);
        const bool dir_sh = active_sh_degree_ > 0;
        check_cuda(raster_forward_depth(slice.params, slice.count, cam, ts, d_depth_out,
                                        nullptr, spatial_antialiasing_, nullptr, dir_sh, render_deg, slice.bounds),
                   "Blitz splat raster_forward_depth");
        return true;
    }

    std::optional<double> measure_autofocus(const Camera& camera_in,
                                            double source_time,
                                            const EvaluatedWave* wave,
                                            const OpticsState& optics) override {
        Camera cam = camera_in;
        cam.clamped_projection = clamped_projection_;
        const float ts = static_cast<float>(source_time);
        const ActiveSlice slice = active_slice_for(ts, wave);
        return af_sensor_.measure(slice.params, slice.count, cam, ts,
                                  mode_ == RayRenderMode::ellipsoid,
                                  spatial_antialiasing_, optics);
    }

    std::size_t primitive_count() const override { return count_; }

    std::string backend_label() const override {
        switch (mode_) {
        case RayRenderMode::splat: return "splat";
        case RayRenderMode::global: return "ray-global";
        case RayRenderMode::hybrid: return "ray-sorted";
        case RayRenderMode::ellipsoid: return "ellipsoid";
        }
        return "splat";
    }

private:
    std::size_t count_ = 0;
    int fields_ = 0;
    int alloc_sh_degree_ = 1;
    int active_sh_degree_ = 1;
    bool spatial_antialiasing_ = false;
    bool clamped_projection_ = false;
    bool epanechnikov_ = false;
    RayRenderMode mode_ = RayRenderMode::splat;
    float* d_values_ = nullptr;
    float* d_wave_values_ = nullptr;
    std::size_t wave_capacity_ = 0;
    ClusterBounds* d_cluster_bounds_ = nullptr;

    // Per-timestamp active-Gaussian compaction cache (reused across aperture samples & frozen frames)
    int* d_select_indices_ = nullptr;
    int* d_select_count_ = nullptr;
    void* d_select_temp_ = nullptr;
    std::size_t select_temp_bytes_ = 0;
    float* d_compact_values_ = nullptr;
    ClusterBounds* d_compact_bounds_ = nullptr;
    std::size_t compact_capacity_ = 0;
    bool compaction_disabled_ = false;
    bool has_compact_cache_ = false;
    bool cached_compact_active_ = false;
    float cached_compact_time_ = -1e9f;
    std::size_t cached_compact_count_ = 0;

    std::optional<EvaluatedWave> cached_wave_;
    float cached_wave_time_ = -1e9f;
    std::size_t cached_wave_count_ = 0;
    SplatAutofocusSensor af_sensor_;
};

#ifdef _WIN32
std::wstring wide_from_u8(std::string_view s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(std::size_t(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), needed);
    return out;
}

std::wstring quote_arg(const std::wstring& arg) {
    std::wstring res = L"\"";
    std::size_t slashes = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') { ++slashes; continue; }
        res.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        res += ch;
    }
    res.append(2 * slashes, L'\\');
    return res + L'"';
}
#endif

} // namespace

std::unique_ptr<SceneAdapter> create_scene_adapter(const SceneSource& scene,
                                                   const EditRuntime&,
                                                   const std::filesystem::path& base_dir,
                                                   const std::filesystem::path&) {
    const auto model_path = resolve_path(base_dir, scene.path);
    const auto resolved = resolve_scene_backend(scene, base_dir);
    return std::make_unique<BlitzSceneAdapter>(model_path, resolved, scene.sh_degree);
}

} // namespace blitz::effects
