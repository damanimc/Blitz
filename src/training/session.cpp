#include "training/session.hpp"
#include "core/json.hpp"
#include "training/checkpoint_sh.hpp"
#include "training/densification.hpp"
#include "core/temporal.hpp"
#include "cuda/buffer.hpp"
#include "cuda/footprint.hpp"
#include "cuda/growth.hpp"
#include "cuda/optimizer.hpp"
#include "cuda/pruning.hpp"
#include "cuda/raster.hpp"
#include "render/ppm.hpp"
#include "render/cameras.hpp"
#include "cuda/target.hpp"
#include "scene/model_io.hpp"
#include "training/schedule.hpp"
#include "training/ppisp_training.hpp"
#include "training/spawning.hpp"
#include "training/validity.hpp"
#include "training/sensitivity.hpp"
#include "training/spectrum.hpp"
#include "training/adam_pages.hpp"
#include "training/gaussian_pages.hpp"
#include "training/target_cache.hpp"
#include "training/depth_target.hpp"
#include "training/temporal_windows.hpp"
#include "reconstruction/seed_initialization.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <fstream>
#include <thread>
#include <functional>
#include <system_error>
#include <iostream>
#include <map>
#include <iomanip>
#include <sstream>
#include <memory>
#include <optional>
#include <numeric>
#include <random>
#include <thread>
#include <tuple>
#include <cstdint>
#include <cstring>
#include <limits>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace blitz {
namespace {
using Clock = std::chrono::steady_clock;
using PostGrowthPruning = TrainingOptions::PostGrowthPruning;
constexpr unsigned online_pruning_round_limit = 2;
constexpr int online_pruning_period = 500;
constexpr int ramped_sh_interval = 1000;

const float invisible_logit = -std::log(255.f);
double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

std::vector<float> pack(const std::vector<Gaussian>& rows, int fields) {
    std::vector<float> result(rows.size()*fields);
    for (size_t j = 0; j < rows.size(); ++j)
        for (int i = 0; i < fields; ++i)
            result[i*rows.size()+j] = rows[j].values[i];
    return result;
}

struct DeviceScene {
    size_t count;
    bool spatial_antialiasing, clamped_projection;
    int sh_degree, active_sh_degree;
    DeviceBuffer<float> values;
    DeviceBuffer<unsigned short> appearance;

    DeviceScene(size_t rows, bool antialiasing, bool compact_sh, bool clamped, int degree = 1,
                bool offload_gaussians = false)
        : count(rows), spatial_antialiasing(antialiasing), clamped_projection(clamped), sh_degree(degree),
          active_sh_degree(degree), values(count*(compact_sh ? int(sh_dc) : parameters_for_sh(degree)),offload_gaussians,offload_gaussians),
          appearance(compact_sh ? count*(parameters_for_sh(degree)-sh_dc) : 0,offload_gaussians,offload_gaussians) {}

    explicit DeviceScene(const std::vector<Gaussian>& rows, bool antialiasing, bool compact_sh = false,
                         bool clamped = false, int degree = 1)
        : DeviceScene(rows.size(),antialiasing,compact_sh,clamped,std::max(1,degree)) {
        active_sh_degree = degree;
        upload(rows);
    }

    void upload(const std::vector<Gaussian>& rows) {
        const bool compact_sh = appearance.get() != nullptr;
        const int fields = compact_sh ? int(sh_dc) : parameters_for_sh(sh_degree);
        const auto packed = pack(rows,fields);
        values.upload(packed.data(),packed.size());
        if (compact_sh) {
            std::vector<unsigned short> bits(count*(parameters_for_sh(sh_degree)-sh_dc));
            for (int i = sh_dc; i < parameters_for_sh(sh_degree); ++i)
                for (size_t j = 0; j < count; ++j) {
                    std::uint32_t value;
                    std::memcpy(&value,&rows[j].values[i],sizeof(value));
                    bits[(i-sh_dc)*count+j] = static_cast<unsigned short>((value+0x7fffu+((value>>16)&1u))>>16);
                }
            appearance.upload(bits.data(),bits.size());
        }
    }

    int fields() const { return parameters_for_sh(sh_degree); }
    int render_degree() const { return std::max(1,active_sh_degree); }
    bool directional_sh() const { return active_sh_degree > 0; }

    Camera camera_for(Camera camera) const {
        camera.clamped_projection = clamped_projection;
        return camera;
    }

    std::vector<Gaussian> download() const {
        const auto packed = values.download();
        const int fields = appearance.get() ? int(sh_dc) : parameters_for_sh(sh_degree);
        std::vector<Gaussian> rows(count);
        for (size_t j = 0; j < count; ++j)
            for (int i = 0; i < fields; ++i)
                rows[j].values[i] = packed[i*count+j];
        if (appearance.get()) {
            const auto bits = appearance.download();
            for (int i = sh_dc; i < parameters_for_sh(sh_degree); ++i)
                for (size_t j = 0; j < count; ++j) {
                    const std::uint32_t value = std::uint32_t(bits[(i-sh_dc)*count+j])<<16;
                    std::memcpy(&rows[j].values[i],&value,sizeof(value));
                }
        }
        return rows;
    }
};

struct Population : DeviceScene {
    float minimum_log_width;
    bool host_moments;
    bool host_gaussians;
    DeviceBuffer<float> gradient, first, second, scale_floors;
    DeviceBuffer<ScreenGradient> screen_gradients;
    DeviceBuffer<ObservationActivity> activity;
    DeviceBuffer<OnlineSensitivity> online_sensitivity;
    DeviceBuffer<unsigned> observations, packed_moments, scale_observations, sh_observations;

    Population(size_t rows, bool packed_adam, float minimum_width,
               bool antialiasing, bool spatial_nyquist, bool offload_adam, bool compact_sh, bool screen_densification,
               bool shape_regularization, bool observation_clock, bool clamped_projection, bool delayed_sh,
               bool online_pruning, int degree, bool offload_gaussians = false, bool zero_initialize = true)
        : DeviceScene(rows,antialiasing,compact_sh,clamped_projection,degree,offload_gaussians), minimum_log_width(minimum_width), host_moments(offload_adam),
          host_gaussians(offload_gaussians),
          gradient(screen_densification ? 0 : count*3), first(packed_adam ? 0 : count*fields(), offload_adam),
          second(packed_adam ? 0 : count*fields(), offload_adam),
          scale_floors(spatial_nyquist ? count : 0), screen_gradients(screen_densification ? count : 0),
          activity(observation_clock ? count : 0), online_sensitivity(online_pruning ? count : 0),
          observations(count),
          packed_moments(packed_adam ? count*fields() : 0, offload_adam),
          scale_observations(shape_regularization ? count : 0), sh_observations(delayed_sh ? count : 0) {
        if (zero_initialize) {
            sh_observations.clear();
            online_sensitivity.clear();
            scale_observations.clear();
            activity.clear();
            screen_gradients.clear();
            packed_moments.clear();
            first.clear();
            second.clear();
            observations.clear();
        }
    }

    Population(const std::vector<Gaussian>& rows, bool packed_adam, float minimum_width,
               bool antialiasing, bool spatial_nyquist, bool offload_adam, bool compact_sh, bool screen_densification,
               bool shape_regularization, bool observation_clock, bool clamped_projection, bool delayed_sh,
               bool online_pruning, int degree, bool offload_gaussians = false)
        : Population(rows.size(),packed_adam,minimum_width,antialiasing,spatial_nyquist,offload_adam,compact_sh,
                     screen_densification,shape_regularization,observation_clock,clamped_projection,delayed_sh,online_pruning,degree,
                     offload_gaussians) {
        upload(rows);
    }

    std::unique_ptr<Population> empty_replacement(size_t rows, bool offload_adam, bool offload_gaussians,
                                                  bool zero_initialize = true) const {
        auto replacement = std::make_unique<Population>(rows,packed_moments.get() != nullptr,
            minimum_log_width,spatial_antialiasing,scale_floors.get() != nullptr,
            offload_adam,appearance.get() != nullptr,screen_gradients.get() != nullptr,
            scale_observations.get() != nullptr,activity.get() != nullptr,clamped_projection,
            sh_observations.get() != nullptr,online_sensitivity.get() != nullptr,sh_degree,offload_gaussians,
            zero_initialize);
        replacement->active_sh_degree = active_sh_degree;
        return replacement;
    }

    std::unique_ptr<Population> empty_replacement(size_t rows, bool zero_initialize = true) const {
        return empty_replacement(rows, host_moments, host_gaussians, zero_initialize);
    }

    AdamState adam() const {
        AdamState state{values.get(),nullptr,first.get(),second.get(),observations.get(),packed_moments.get(),
                        minimum_log_width,scale_floors.get(),host_moments};
        state.bf16_sh = appearance.get();
        state.screen_gradients = screen_gradients.get();
        state.scale_observations = scale_observations.get();
        state.activity = activity.get();
        state.sh_observations = sh_observations.get();
        state.directional_sh = directional_sh();
        state.sh_degree = render_degree();
        state.fields = fields();
        state.online_sensitivity = online_sensitivity.get();
        return state;
    }

    size_t adam_moment_bytes() const {
        return count * fields() * (packed_moments.get() ? sizeof(unsigned) : 2*sizeof(float));
    }

    size_t gaussian_bytes() const {
        return count*(appearance.get() ? size_t(sh_dc)*sizeof(float) +
            size_t(fields()-sh_dc)*sizeof(unsigned short) : size_t(fields())*sizeof(float));
    }
};

std::vector<TrainingCameraPosition> training_camera_positions(const std::vector<const View*>& views, bool clamped_projection) {
    std::map<std::array<float, 3>, std::pair<float, float>> intervals;
    for (const auto* view : views) {
        const auto& pose = view->camera.world_to_camera;
        std::array<float, 3> center;
        for (int i = 0; i < 3; ++i)
            center[i] = -(pose[i]*pose[3]+pose[i+4]*pose[7]+pose[i+8]*pose[11]);
        auto& range = intervals.try_emplace(center, view->time, view->time).first->second;
        range.first = std::min(range.first, view->time);
        range.second = std::max(range.second, view->time);
    }
    std::vector<TrainingCameraPosition> cameras;
    cameras.reserve(intervals.size());
    for (const auto& [center, range] : intervals)
        cameras.push_back({center[0], center[1], center[2], range.first, range.second,
                           clamped_projection ? clamped_near_depth : gaussian_near_depth});
    return cameras;
}

struct TrainingFootprints {
    DeviceBuffer<FootprintCamera> cameras{0};
    DeviceBuffer<float> timestamps{0};
    size_t camera_count{};

    TrainingFootprints(const std::vector<const View*>& views, bool clamped_projection) {
        std::map<std::array<float,18>, std::vector<float>> groups;
        for (const auto* view : views) {
            const auto& camera = view->camera;
            std::array<float,18> key;
            std::copy_n(camera.world_to_camera,12,key.begin());
            key[12] = camera.fx; key[13] = camera.fy; key[14] = camera.cx; key[15] = camera.cy;
            key[16] = float(camera.width); key[17] = float(camera.height);
            groups[key].push_back(view->time);
        }
        std::vector<FootprintCamera> host_cameras;
        std::vector<float> host_times;
        for (auto& [key, times] : groups) {
            std::sort(times.begin(),times.end());
            times.erase(std::unique(times.begin(),times.end()),times.end());
            FootprintCamera group{};
            auto& camera = group.camera;
            std::copy_n(key.begin(),12,camera.world_to_camera);
            camera.fx = key[12]; camera.fy = key[13]; camera.cx = key[14]; camera.cy = key[15];
            camera.width = int(key[16]); camera.height = int(key[17]);
            camera.clamped_projection = clamped_projection;
            group.timestamp_offset = unsigned(host_times.size());
            group.timestamp_count = unsigned(times.size());
            host_cameras.push_back(group);
            host_times.insert(host_times.end(),times.begin(),times.end());
        }
        camera_count = host_cameras.size();
        cameras = DeviceBuffer<FootprintCamera>(camera_count);
        timestamps = DeviceBuffer<float>(host_times.size());
        cameras.upload(host_cameras.data(),camera_count);
        timestamps.upload(host_times.data(),host_times.size());
    }

    void refresh(DeviceScene& model, float* floors, float scale = 1.f) const {
        cuda_check(refresh_spatial_floor(model.values.get(),model.count,cameras.get(),camera_count,timestamps.get(),floors,scale));
    }
    void refresh(Population& model, float scale = 1.f) const { refresh(model,model.scale_floors.get(),scale); }
};

std::vector<unsigned char> pruning_reasons(const Population& model, float cutoff,
                                           const TrainingCameraPosition* cameras, size_t camera_count,
                                           const ObservationActivity* activity = nullptr, unsigned iteration = 0,
                                           DepthGeometryGuard geometry = {}) {
    DeviceBuffer<unsigned char> classified(model.count);
    cuda_check(classify_pruning(model.values.get(),model.count,cutoff,cameras,camera_count,classified.get(),
                               nullptr,activity,iteration,geometry));
    return classified.download();
}

struct RecyclingGrowth {
    std::size_t recycled{}, retired{}, inplace_splits{};
    double selection_seconds{};
    bool morton_ordered{};
    bool time_ordered{};
    std::optional<GpuSplitSampler> device_sampler;
};

struct TimeSortKey {
    std::uint64_t key;
    unsigned index;
};

inline std::uint64_t pack_time_sort_key(int tier, float t) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &t, sizeof(bits));
    const std::uint32_t sortable = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (std::uint64_t(std::uint32_t(tier)) << 32) | std::uint64_t(sortable);
}

std::vector<unsigned> compute_time_sort_order(const float* times_src, const float* widths_src,
                                              size_t count, bool host_mapped) {
    std::vector<unsigned> order(count);
    if (count == 0)
        return order;
    // Copy write-combined / host-mapped columns sequentially into cached RAM first so sorting
    // never performs O(N log N) uncached random reads from cudaHostAllocWriteCombined memory.
    std::vector<float> times_buf, widths_buf;
    const float* times = times_src;
    const float* widths = widths_src;
    if (host_mapped) {
        times_buf.resize(count);
        widths_buf.resize(count);
        std::memcpy(times_buf.data(), times_src, count * sizeof(float));
        std::memcpy(widths_buf.data(), widths_src, count * sizeof(float));
        times = times_buf.data();
        widths = widths_buf.data();
    }
    std::vector<TimeSortKey> keys(count);
    bool already_sorted = true;
    std::uint64_t prev_key = 0;
    for (size_t i = 0; i < count; ++i) {
        const float t = std::isfinite(times[i]) ? times[i] : 0.f;
        const std::uint64_t k = pack_time_sort_key(temporal_hierarchy_tier(widths[i]), t);
        if (i > 0 && k < prev_key)
            already_sorted = false;
        prev_key = k;
        keys[i] = {k, unsigned(i)};
    }
    if (already_sorted) {
        std::iota(order.begin(), order.end(), 0u);
        return order;
    }
    std::sort(keys.begin(), keys.end(), [](const TimeSortKey& a, const TimeSortKey& b) {
        return a.key < b.key;
    });
    for (size_t i = 0; i < count; ++i)
        order[i] = keys[i].index;
    return order;
}

struct StagedHostBuffers {
    size_t old_rows{};
    int fields{};
    int val_fields{};
    int app_fields{};
    bool has_values{};
    bool has_appearance{};
    bool has_packed_moments{};
    bool has_first_second{};
    std::vector<float> values;
    std::vector<unsigned short> appearance;
    std::vector<unsigned> packed_moments;
    std::vector<float> first;
    std::vector<float> second;

    // Copies any host-mapped (cudaHostAllocMapped) buffers out into normal pageable RAM and
    // immediately frees the pinned/mapped allocations on `src` so allocating `replacement`
    // never doubles peak Windows WDDM mapped memory (eliminating cudaErrorAlreadyMapped).
    static StagedHostBuffers detach(Population& src, bool stage_values, bool stage_moments) {
        StagedHostBuffers out;
        out.old_rows = src.count;
        out.fields = src.fields();
        out.val_fields = src.appearance.get() ? int(sh_dc) : out.fields;
        out.app_fields = src.appearance.get() ? (out.fields - int(sh_dc)) : 0;
        if (stage_values && src.host_gaussians && src.values.host()) {
            out.has_values = true;
            out.values.resize(src.values.size());
            std::memcpy(out.values.data(), src.values.host(), out.values.size() * sizeof(float));
            src.values = DeviceBuffer<float>(0);
            if (src.appearance.host() && out.app_fields > 0) {
                out.has_appearance = true;
                out.appearance.resize(src.appearance.size());
                std::memcpy(out.appearance.data(), src.appearance.host(), out.appearance.size() * sizeof(unsigned short));
                src.appearance = DeviceBuffer<unsigned short>(0);
            }
        }
        if (stage_moments && src.host_moments) {
            if (src.packed_moments.host()) {
                out.has_packed_moments = true;
                out.packed_moments.resize(src.packed_moments.size());
                std::memcpy(out.packed_moments.data(), src.packed_moments.host(), out.packed_moments.size() * sizeof(unsigned));
                src.packed_moments = DeviceBuffer<unsigned>(0);
            } else if (src.first.host() && src.second.host()) {
                out.has_first_second = true;
                out.first.resize(src.first.size());
                out.second.resize(src.second.size());
                std::memcpy(out.first.data(), src.first.host(), out.first.size() * sizeof(float));
                std::memcpy(out.second.data(), src.second.host(), out.second.size() * sizeof(float));
                src.first = DeviceBuffer<float>(0);
                src.second = DeviceBuffer<float>(0);
            }
        }
        return out;
    }

    void scatter_into(Population& dst, const std::vector<unsigned>& mapping) const {
        if (mapping.empty())
            return;
        const size_t new_rows = mapping.size();
        const unsigned* map = mapping.data();
        const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const size_t chunk = (new_rows + threads - 1) / threads;
        auto scatter_soa = [&](const auto* cached, auto* d, int nfields) {
            if (!cached || !d || nfields <= 0)
                return;
            auto work = [&](size_t begin, size_t end) {
                for (int p = 0; p < nfields; ++p) {
                    const auto* sp = cached + size_t(p) * old_rows;
                    auto* dp = d + size_t(p) * new_rows;
                    for (size_t r = begin; r < end; ++r) {
                        const unsigned old_row = map[r];
                        if (old_row < old_rows)
                            dp[r] = sp[old_row];
                    }
                }
            };
            if (threads == 1 || new_rows < 65536) {
                work(0, new_rows);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(threads);
                for (unsigned t = 0; t < threads; ++t) {
                    const size_t begin = size_t(t) * chunk;
                    if (begin >= new_rows)
                        break;
                    const size_t end = std::min(new_rows, begin + chunk);
                    pool.emplace_back(work, begin, end);
                }
                for (auto& th : pool)
                    th.join();
            }
        };
        if (has_values && dst.host_gaussians) {
            scatter_soa(values.data(), dst.values.host(), val_fields);
            if (has_appearance)
                scatter_soa(appearance.data(), dst.appearance.host(), app_fields);
        }
        if (dst.host_moments) {
            if (has_packed_moments)
                scatter_soa(packed_moments.data(), dst.packed_moments.host(), fields);
            else if (has_first_second) {
                scatter_soa(first.data(), dst.first.host(), fields);
                scatter_soa(second.data(), dst.second.host(), fields);
            }
        }
    }
};

std::unique_ptr<Population> empty_replacement_with_flags(const Population& src, size_t rows,
                                                         bool packed_adam, bool compact_sh,
                                                         bool offload_adam, bool offload_gaussians,
                                                         bool zero_initialize = false) {
    auto replacement = std::make_unique<Population>(rows, packed_adam,
        src.minimum_log_width, src.spatial_antialiasing, src.scale_floors.get() != nullptr,
        offload_adam, compact_sh, src.screen_gradients.get() != nullptr,
        src.scale_observations.get() != nullptr, src.activity.get() != nullptr, src.clamped_projection,
        src.sh_observations.get() != nullptr, src.online_sensitivity.get() != nullptr, src.sh_degree,
        offload_gaussians, zero_initialize);
    replacement->active_sh_degree = src.active_sh_degree;
    return replacement;
}

void remap_host_buffers(const Population& src, Population& dst, const std::vector<unsigned>& mapping) {
    const bool copy_values = src.host_gaussians && dst.host_gaussians;
    const bool copy_moments = src.host_moments && dst.host_moments;
    if ((!copy_values && !copy_moments) || mapping.empty())
        return;
    const size_t old_rows = src.count;
    const size_t new_rows = mapping.size();
    const unsigned* map = mapping.data();
    const int fields = src.fields();
    const int val_fields = src.appearance.get() ? int(sh_dc) : fields;
    const int app_fields = src.appearance.get() ? (fields - int(sh_dc)) : 0;
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    // Stage one source field at a time via sequential memcpy into cached RAM before
    // parallel gather into dst so we never perform random CPU reads on write-combined
    // or pinned host-mapped buffers.
    auto copy_soa = [&](const auto* s, auto* d, int nfields) {
        if (!s || !d || nfields <= 0)
            return;
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(s)>>;
        std::vector<T> staged(old_rows);
        const size_t chunk = (new_rows + threads - 1) / threads;
        for (int p = 0; p < nfields; ++p) {
            const T* sp = s + size_t(p) * old_rows;
            T* dp = d + size_t(p) * new_rows;
            std::memcpy(staged.data(), sp, old_rows * sizeof(T));
            const T* cached = staged.data();
            auto gather_range = [&](size_t begin, size_t end) {
                for (size_t r = begin; r < end; ++r) {
                    const unsigned old_row = map[r];
                    if (old_row < old_rows)
                        dp[r] = cached[old_row];
                }
            };
            if (threads == 1 || new_rows < 65536) {
                gather_range(0, new_rows);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(threads);
                for (unsigned t = 0; t < threads; ++t) {
                    const size_t begin = size_t(t) * chunk;
                    if (begin >= new_rows)
                        break;
                    const size_t end = std::min(new_rows, begin + chunk);
                    pool.emplace_back(gather_range, begin, end);
                }
                for (auto& th : pool)
                    th.join();
            }
        }
    };

    if (copy_values) {
        copy_soa(src.values.host(), dst.values.host(), val_fields);
        if (app_fields)
            copy_soa(src.appearance.host(), dst.appearance.host(), app_fields);
    }
    if (copy_moments) {
        if (src.packed_moments.get()) {
            copy_soa(src.packed_moments.host(), dst.packed_moments.host(), fields);
        } else {
            copy_soa(src.first.host(), dst.first.host(), fields);
            copy_soa(src.second.host(), dst.second.host(), fields);
        }
    }
}

size_t grow_recycled_population(std::unique_ptr<Population>& live, size_t added, int iteration,
                              std::vector<unsigned char>& reasons, const std::vector<unsigned>& dead,
                              size_t& geometry_recycled, RecyclingGrowth& stats) {
    stats.morton_ordered = false;
    stats.time_ordered = false;
    const auto old = live->count;

    const auto limit = std::min(std::max(old/20,added),added+dead.size());
    std::vector<unsigned> parents;
    const auto selection_started = Clock::now();
    if (limit && stats.device_sampler) {
        parents = stats.device_sampler->select(live->screen_gradients.get(),reasons,limit,unsigned(iteration));
    } else if (limit) {
        std::vector<std::pair<double,unsigned>> ranked;
        const auto gradients = live->screen_gradients.download();
        std::mt19937 sampler{unsigned(iteration)};
        std::exponential_distribution<double> race;
        for (unsigned i = 0; i < old; ++i) {
            const float magnitude = gradients[i].magnitude/std::max(1u,gradients[i].views);
            if (reasons[i] == keep_row && std::isfinite(magnitude) && magnitude > 0.f)
                ranked.emplace_back(-race(sampler)/magnitude,i);
        }
        if (limit < ranked.size()) {
            std::nth_element(ranked.begin(),ranked.begin()+limit,ranked.end(),std::greater<>());
            ranked.resize(limit);
        }
        std::sort(ranked.begin(),ranked.end(),std::greater<>());
        parents.reserve(ranked.size());
        for (const auto& entry : ranked)
            parents.push_back(entry.second);
    }
    stats.selection_seconds += seconds(selection_started);
    const auto selected = parents.size();
    if (!selected && (dead.empty() || dead.size() == old))
        return 0;

    const auto recycled = std::min(selected,dead.size());
    const auto appended = selected-recycled;
    const auto retired = dead.size()-recycled;
    std::vector<GaussianSplit> splits;
    splits.reserve(selected);
    for (size_t i = 0; i < recycled; ++i) {
        const auto child = dead[i];
        splits.push_back({parents[i],child});
        geometry_recycled += reasons[child] == oversized;
        reasons[child] = keep_row;
    }
    for (size_t i = 0; i < appended; ++i)
        splits.push_back({parents[recycled+i],unsigned(old+i)});

    std::unique_ptr<Population> replacement;
    DeviceBuffer<unsigned> gather(0);
    if (appended || retired) {
        std::vector<unsigned> mapping;
        mapping.reserve(old+appended-retired);
        if ((!live->host_gaussians && old >= 4096) || (live->host_gaussians && old >= 2)) {
            std::vector<unsigned> order;
            if (!live->host_gaussians) {
                DeviceBuffer<unsigned> morton_dev(old);
                cuda_check(morton_4d_order(live->values.get(), old, morton_dev.get()));
                order = morton_dev.download();
                stats.morton_ordered = true;
            } else {
                const float* times = live->values.host() + time * old;
                const float* widths = live->values.host() + log_width * old;
                order = compute_time_sort_order(times, widths, old, true);
                stats.time_ordered = true;
            }
            std::vector<int> appended_child(old, -1);
            for (size_t i = 0; i < appended; ++i)
                appended_child[parents[recycled+i]] = int(i);
            std::vector<unsigned> reindex(old);
            std::vector<unsigned> appended_reindex(appended);
            for (const unsigned row : order) {
                if (reasons[row] == keep_row) {
                    reindex[row] = unsigned(mapping.size());
                    mapping.push_back(row);
                    if (const int child_idx = appended_child[row]; child_idx >= 0) {
                        appended_reindex[child_idx] = unsigned(mapping.size());
                        mapping.push_back(unsigned(old + child_idx));
                    }
                }
            }
            for (size_t i = 0; i < recycled; ++i) {
                splits[i].parent = reindex[splits[i].parent];
                splits[i].child = reindex[splits[i].child];
            }
            for (size_t i = 0; i < appended; ++i) {
                splits[recycled+i].parent = reindex[splits[recycled+i].parent];
                splits[recycled+i].child = appended_reindex[i];
            }
        } else if (retired) {
            std::vector<unsigned> reindex(old);
            for (unsigned i = 0; i < old; ++i) {
                if (reasons[i] == keep_row) {
                    reindex[i] = unsigned(mapping.size());
                    mapping.push_back(i);
                }
            }
            for (auto& split : splits) {
                split.parent = reindex[split.parent];
                split.child = reindex[split.child];
            }
        } else {
            mapping.resize(old);
            std::iota(mapping.begin(),mapping.end(),0u);
            mapping.insert(mapping.end(),appended,unsigned(old));
        }
        const auto t_alloc = Clock::now();
        const bool packed_adam = live->packed_moments.get() != nullptr;
        const bool compact_sh = live->appearance.get() != nullptr;
        if (live->host_gaussians || live->host_moments)
            release_raster_scratch();
        auto staged = StagedHostBuffers::detach(*live, live->host_gaussians, live->host_moments);
        replacement = empty_replacement_with_flags(*live, mapping.size(), packed_adam, compact_sh,
                                                   live->host_moments, live->host_gaussians, false);
        if (replacement->online_sensitivity.get() && mapping.size() > old)
            replacement->online_sensitivity.clear();
        const auto t_host = Clock::now();
        staged.scatter_into(*replacement, mapping);
        staged = {};
        const auto t_gpu = Clock::now();
        gather = DeviceBuffer<unsigned>(mapping.size());
        gather.upload(mapping.data(),mapping.size());
        auto state = replacement->adam();
        state.iteration = unsigned(iteration);
        cuda_check(remap_population(live->adam(),old,state,mapping.size(),gather.get(),nullptr,
                                    !live->host_gaussians,!live->host_moments));
        const auto t_split = Clock::now();
        if (live->host_gaussians || live->host_moments || seconds(t_alloc) > 0.25) {
            std::cout << "[grow " << iteration << "] prep=" << seconds(selection_started) - seconds(t_alloc)
                      << "s alloc=" << seconds(t_alloc) - seconds(t_host)
                      << "s host_remap=" << seconds(t_host) - seconds(t_gpu)
                      << "s gpu_remap=" << seconds(t_gpu) - seconds(t_split) << "s" << std::endl;
        }
    }
    auto& target = replacement ? *replacement : *live;
    DeviceBuffer<GaussianSplit> pairs(splits.size());
    const auto t_split_start = Clock::now();
    if (selected) {
        pairs.upload(splits.data(),splits.size());
        auto state = target.adam();
        state.iteration = unsigned(iteration);
        cuda_check(split_population_rows(state,target.count,pairs.get(),splits.size()));
    }
    cuda_check(cudaStreamSynchronize(nullptr));
    const auto t_free_start = Clock::now();
    if (replacement)
        live = std::move(replacement);
    else
        stats.inplace_splits += selected;
    if (seconds(t_split_start) > 0.25)
        std::cout << "[grow " << iteration << "] split=" << seconds(t_split_start) - seconds(t_free_start)
                  << "s free=" << seconds(t_free_start) << "s" << std::endl;
    stats.recycled += recycled;
    stats.retired += retired;
    return selected;
}

size_t modify_population(std::unique_ptr<Population>& live, size_t cap,
                       const std::vector<Gaussian>* spawning, float growth, float prune_logit,
                       const TrainingCameraPosition* cameras, size_t camera_count, int iteration, bool validated_pruning,
                       DepthGeometryGuard geometry, size_t& geometry_recycled, RecyclingGrowth* recycling = nullptr,
                       const std::function<std::vector<Gaussian>(size_t, size_t)>& allocate_spawning = {},
                       bool use_target_budget = false) {
    const auto old = live->count;
    std::vector<unsigned char> reasons;
    std::vector<float> opacity;
    if (!validated_pruning && (recycling || camera_count || live->activity.get() || geometry.sorted_cells)) {
        reasons = pruning_reasons(*live,prune_logit,cameras,camera_count,live->activity.get(),
                                  unsigned(iteration),geometry);
    } else {
        opacity.resize(old);
        cuda_check(cudaMemcpy(opacity.data(),live->values.get()+old*opacity_logit,
                              old*sizeof(float),cudaMemcpyDeviceToHost));
        reasons.resize(old);
        const float cutoff = validated_pruning ? invisible_logit : prune_logit;
        for (size_t i = 0; i < old; ++i)
            reasons[i] = opacity[i] < cutoff ? faint_or_degenerate : keep_row;
    }
    std::vector<unsigned> destination;
    for (const auto reason : {near_camera, oversized, faint_or_degenerate, stale_observation})
        for (size_t i = 0; i < old; ++i)
            if (reasons[i] == reason)
                destination.push_back(unsigned(i));
    if ((allocate_spawning || spawning) && destination.size() > 1) {
        if (opacity.empty()) {
            opacity.resize(old);
            cuda_check(cudaMemcpy(opacity.data(),live->values.get()+old*opacity_logit,
                                  old*sizeof(float),cudaMemcpyDeviceToHost));
        }
        std::stable_sort(destination.begin(),destination.end(),[&](unsigned a,unsigned b) {
            return opacity[a] < opacity[b];
        });
    }
    const auto room = cap > old ? cap-old : 0;
    const auto allowance = use_target_budget ? room : std::min(room, growth > 0
        ? std::max<size_t>(1,size_t(old*double(growth))) : size_t(0));
    if (recycling)
        return grow_recycled_population(live,allowance,iteration,reasons,destination,geometry_recycled,*recycling);
    const bool screen_densification = live->screen_gradients.get() != nullptr;
    std::vector<Gaussian> rows, additions;
    std::vector<unsigned> reset_rows;
    if (allocate_spawning) {
        additions = allocate_spawning(room, destination.size());
    } else if (spawning) {
        additions.assign(spawning->begin(), spawning->begin()+std::min(spawning->size(), room+destination.size()));
    } else if (room || !destination.empty()) {
        const auto gradients = live->gradient.download();
        const auto screen = live->screen_gradients.download();
        std::vector<std::pair<float, size_t>> scores;
        for (size_t i = 0; i < old; ++i) {
            float magnitude = 0;
            if (screen_densification) {
                magnitude = screen[i].magnitude/std::max(1u,screen[i].views);
            } else {
                for (int axis = 0; axis < 3; ++axis) {
                    const float g = gradients[axis*old+i];
                    magnitude += g*g;
                }
            }
            if (std::isfinite(magnitude) && magnitude > 0 && reasons[i] == keep_row)
                scores.emplace_back(magnitude,i);
        }
        const auto limit = allowance + destination.size();
        const auto count = std::min(limit,scores.size());
        if (!count)
            return 0;
        std::partial_sort(scores.begin(),scores.begin()+count,scores.end(),std::greater<>());
        rows = live->download();
        for (size_t j = 0; j < count; ++j) {
            const auto index = scores[j].second;
            auto& parent = rows[index];
            if (screen_densification) {
                additions.push_back(split_major_axis(parent,iteration));
                reset_rows.push_back(unsigned(index));
                continue;
            }
            auto child = parent;
            auto& a = parent.values;
            auto& b = child.values;
            const float alpha = 1/(1+std::exp(-a[opacity_logit]));
            const auto divided = std::clamp(1-std::sqrt(1-alpha), .000001f, .999999f);
            a[opacity_logit] = b[opacity_logit] = std::log(divided/(1-divided));
            for (int axis = 0; axis < 3; ++axis) {
                const float offset = .3f * std::exp(std::clamp(a[log_scale_x+axis], -12.f, 8.f)) *
                    gradients[axis*old+scores[j].second] / float(std::sqrt(scores[j].first));
                a[x+axis] -= offset;
                b[x+axis] += offset;
            }
            additions.push_back(child);
        }
    }
    if (additions.empty())
        return 0;
    if (rows.empty())
        rows = live->download();
    const auto replace = std::min(destination.size(), additions.size());
    size_t near_camera_recycled = 0, stale_recycled = 0;
    for (size_t i = 0; i < replace; ++i) {
        near_camera_recycled += reasons[destination[i]] == near_camera;
        stale_recycled += reasons[destination[i]] == stale_observation;
        geometry_recycled += reasons[destination[i]] == oversized;
        rows[destination[i]] = additions[i];
    }
    rows.insert(rows.end(), additions.begin()+replace, additions.end());
    reset_rows.insert(reset_rows.end(),destination.begin(),destination.begin()+replace);
    auto next = live->empty_replacement(rows.size(), false);
    next->upload(rows);
    if (screen_densification && (spawning || allocate_spawning))
        cuda_check(cudaMemcpyAsync(next->screen_gradients.get(),live->screen_gradients.get(),
                                   old*sizeof(ScreenGradient),cudaMemcpyDeviceToDevice));
    DeviceBuffer<unsigned> changed(reset_rows.size());
    changed.upload(reset_rows.data(),reset_rows.size());
    auto next_adam = next->adam();
    next_adam.iteration = unsigned(iteration);
    cuda_check(grow_adam_state(live->adam(),old,next_adam,rows.size(),changed.get(),reset_rows.size()));
    cuda_check(cudaStreamSynchronize(nullptr));
    live = std::move(next);
    if (near_camera_recycled)
        std::cout << "Recycled " << near_camera_recycled << " near-camera Gaussians" << std::endl;
    if (stale_recycled)
        std::cout << "Recycled " << stale_recycled << " stale Gaussians" << std::endl;
    return additions.size();
}

void compact_population(std::unique_ptr<Population>& live, std::vector<Gaussian>& rows,
                        const std::vector<unsigned>& removed) {
    std::vector<bool> dead(live->count);
    for (const auto row : removed)
        dead[row] = true;
    std::vector<unsigned> survivors;
    survivors.reserve(live->count-removed.size());
    for (unsigned old = 0; old < live->count; ++old) {
        if (!dead[old]) {
            rows[survivors.size()] = rows[old];
            survivors.push_back(old);
        }
    }
    if (survivors.size() == live->count || survivors.empty())
        return;
    rows.resize(survivors.size());
    const bool packed_adam = live->packed_moments.get() != nullptr;
    const bool compact_sh = live->appearance.get() != nullptr;
    if (live->host_gaussians || live->host_moments)
        release_raster_scratch();
    // Values are already in `rows`; release host-mapped values/appearance and stage host moments
    // before allocating `next` so peak WDDM pinned memory stays 1x.
    if (live->host_gaussians) {
        live->values = DeviceBuffer<float>(0);
        live->appearance = DeviceBuffer<unsigned short>(0);
    }
    auto staged_moments = StagedHostBuffers::detach(*live, false, live->host_moments);
    auto next = empty_replacement_with_flags(*live, rows.size(), packed_adam, compact_sh,
                                             live->host_moments, live->host_gaussians, false);
    next->upload(rows);
    staged_moments.scatter_into(*next, survivors);
    staged_moments = {};
    DeviceBuffer<unsigned> indices(survivors.size());
    indices.upload(survivors.data(),survivors.size());
    cuda_check(remap_population(live->adam(), live->count, next->adam(), next->count, indices.get(), nullptr,
                                false, !live->host_moments));
    cuda_check(cudaStreamSynchronize(nullptr));
    live = std::move(next);
}

void migrate_population_by_time(std::unique_ptr<Population>& live, bool offload_adam, bool offload_gaussians) {
    if (!live->count)
        return;
    std::vector<float> downloaded_times, downloaded_widths;
    const float* times = nullptr;
    const float* widths = nullptr;
    if (live->host_gaussians) {
        times = live->values.host() + time*live->count;
        widths = live->values.host() + log_width*live->count;
    } else {
        downloaded_times.resize(live->count);
        downloaded_widths.resize(live->count);
        cuda_check(cudaMemcpy(downloaded_times.data(),live->values.get()+time*live->count,
                              live->count*sizeof(float),cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(downloaded_widths.data(),live->values.get()+log_width*live->count,
                              live->count*sizeof(float),cudaMemcpyDeviceToHost));
        times = downloaded_times.data();
        widths = downloaded_widths.data();
    }
    const std::vector<unsigned> order = compute_time_sort_order(times, widths, live->count, live->host_gaussians);
    const bool mode_changed = offload_adam != live->host_moments || offload_gaussians != live->host_gaussians;
    if (!mode_changed && std::is_sorted(order.begin(),order.end()))
        return;
    const bool packed_adam = live->packed_moments.get() != nullptr;
    const bool compact_sh = live->appearance.get() != nullptr;
    if (live->host_gaussians || live->host_moments || offload_gaussians || offload_adam)
        release_raster_scratch();
    auto staged = StagedHostBuffers::detach(*live, live->host_gaussians && offload_gaussians,
                                            live->host_moments && offload_adam);
    auto next = empty_replacement_with_flags(*live, live->count, packed_adam, compact_sh,
                                             offload_adam, offload_gaussians, false);
    staged.scatter_into(*next, order);
    staged = {};
    DeviceBuffer<unsigned> mapping(order.size());
    mapping.upload(order.data(),order.size());
    cuda_check(remap_population(live->adam(),live->count,next->adam(),next->count,mapping.get(),nullptr,
                                !(live->host_gaussians && offload_gaussians),
                                !(live->host_moments && offload_adam)));
    cuda_check(remap_population_auxiliary(live->scale_floors.get(),next->scale_floors.get(),
        live->screen_gradients.get(),next->screen_gradients.get(),live->gradient.get(),next->gradient.get(),
        live->count,mapping.get()));
    cuda_check(cudaStreamSynchronize(nullptr));
    live = std::move(next);
}

void sort_population_by_time(std::unique_ptr<Population>& live) {
    if (live->count < 2)
        return;
    migrate_population_by_time(live, live->host_moments, live->host_gaussians);
}

void sort_population_morton_4d(std::unique_ptr<Population>& live) {
    const size_t n = live->count;
    if (n < 4096 || live->host_gaussians)
        return;
    DeviceBuffer<unsigned> mapping(n);
    cuda_check(morton_4d_order(live->values.get(), n, mapping.get()));
    auto next = live->empty_replacement(n, false);
    cuda_check(remap_population(live->adam(), n, next->adam(), n, mapping.get()));
    cuda_check(remap_population_auxiliary(live->scale_floors.get(), next->scale_floors.get(),
        live->screen_gradients.get(), next->screen_gradients.get(), live->gradient.get(), next->gradient.get(),
        n, mapping.get()));
    cuda_check(cudaStreamSynchronize(nullptr));
    live = std::move(next);
}

Camera resize_camera(Camera camera, int width, int height) {
    const float sx = float(width)/camera.width, sy = float(height)/camera.height;
    camera.fx *= sx;
    camera.cx *= sx;
    camera.fy *= sy;
    camera.cy *= sy;
    camera.width = width;
    camera.height = height;
    return camera;
}

Camera scaled_camera(Camera camera, int divisor) {
    return resize_camera(camera,std::max(1,camera.width/divisor),std::max(1,camera.height/divisor));
}

Camera rounded_scaled_camera(Camera camera, int divisor) {
    return resize_camera(camera,std::max(1,round_divide(camera.width,divisor)),
                         std::max(1,round_divide(camera.height,divisor)));
}

Camera ramp_camera(Camera camera, double scale, int stages) {
    const double width = scale >= 1. ? 1. : std::max(1.,std::floor(scale*stages))/stages;
    return resize_camera(camera,std::max(1,int(camera.width*width)),std::max(1,int(camera.height*width)));
}

template<class OnPause>
bool await_control(const std::filesystem::path& path, OnPause&& on_pause) {
    if (path.empty())
        return true;
    for (;;) {
        // The desktop publishes commands by replacing the file atomically.
        // Share deletion with the writer, and close the handle before waiting.
        const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return true;
        char bytes[32];
        DWORD count{};
        const bool read = ReadFile(file, bytes, sizeof(bytes), &count, nullptr) != FALSE;
        CloseHandle(file);
        if (!read) return true;
        const std::string_view contents(bytes, count);
        const auto first = contents.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos) return true;
        const auto command = contents.substr(first, contents.find_first_of(" \t\r\n", first) - first);
        if (command != "pause")
            return command != "stop";
        on_pause();
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
}

std::uint64_t training_fingerprint(const Dataset& dataset, const TrainingOptions& options) {
    std::uint64_t hash = 14695981039346656037ull;
    auto bytes = [&](const void* data, std::size_t size) {
        const auto* input = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            hash ^= input[i];
            hash *= 1099511628211ull;
        }
    };
    const auto views = std::uint64_t(dataset.views.size());
    const auto seeds = std::uint64_t(dataset.seeds.size());
    bytes(&views, sizeof(views));
    bytes(&seeds, sizeof(seeds));
    ValidityCache mask_source;
    const bool use_depth = options.depth_supervision || options.visibility_supervision || options.normal_supervision;
    if (use_depth) {
        constexpr char tag[] = "depth-supervision-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.depth_supervision,sizeof(options.depth_supervision));
        bytes(&options.visibility_supervision,sizeof(options.visibility_supervision));
        if (options.normal_supervision) {
            constexpr char normals_tag[] = "depth-normal-supervision-v1";
            bytes(normals_tag,sizeof(normals_tag));
            bytes(&options.normal_supervision,sizeof(options.normal_supervision));
            if (options.gaussian_normal_supervision) {
                constexpr char orientation_tag[] = "gaussian-normal-supervision";
                bytes(orientation_tag,sizeof(orientation_tag));
            }
        }
    }
    for (const auto& view : dataset.views) {
        const auto& camera = view.camera;
        bytes(camera.world_to_camera, sizeof(camera.world_to_camera));
        bytes(&camera.fx, sizeof(camera.fx)); bytes(&camera.fy, sizeof(camera.fy));
        bytes(&camera.cx, sizeof(camera.cx)); bytes(&camera.cy, sizeof(camera.cy));
        bytes(&camera.width, sizeof(camera.width)); bytes(&camera.height, sizeof(camera.height));
        bytes(&view.time, sizeof(view.time));
        const std::uint8_t held = view.held_out ? 1 : 0;
        bytes(&held, sizeof(held));
        const auto rgb = read_rgb(view);
        bytes(rgb.data(), rgb.size());
        if (dataset.saved_camera_colors && view.training_colors) {
            constexpr char tag[] = "saved-training-camera-color-v1";
            bytes(tag,sizeof(tag));
            bytes(view.training_colors->data(),sizeof(ColorLut));
        }
        if (view.has_validity()) {
            constexpr char tag[] = "view-rgb-validity-v1";
            bytes(tag,sizeof(tag));
            const auto& mask = mask_source.original(view);
            bytes(mask.data(),mask.size());
        }
        if (use_depth) {
            const auto depth = view.depth_path.empty() ? DepthImage{} : read_depth_map(view);
            bytes(&depth.width,sizeof(depth.width));
            bytes(&depth.height,sizeof(depth.height));
            bytes(depth.pixels.data(),depth.pixels.size()*sizeof(float));
        }
    }
    for (const auto& seed : dataset.seeds) {
        bytes(seed.point.data(), sizeof(float)*seed.point.size());
        bytes(seed.rgb.data(), seed.rgb.size());
        if (seed.precise_rgb[0] >= 0) bytes(seed.precise_rgb.data(), sizeof(seed.precise_rgb));
        bytes(&seed.time, sizeof(seed.time));
        bytes(&seed.duration, sizeof(seed.duration));
        if (seed.reconstructed_trajectory) {
            constexpr char tag[] = "merged-trajectory-seed-v1";
            bytes(tag,sizeof(tag));
            bytes(seed.velocity.data(),sizeof(float)*seed.velocity.size());
        }
    }
    if (dataset.verified_depth_seeds) {
        constexpr char tag[] = "measured-depth-seed-v1";
        bytes(tag,sizeof(tag));
        for (const auto& seed : dataset.seeds)
            bytes(&seed.depth_scale,sizeof(seed.depth_scale));
    }
    if (dataset.verified_motion_tracks) {
        constexpr char tag[] = "verified-motion-v1";
        bytes(tag,sizeof(tag));
        for (const auto& seed : dataset.seeds)
            bytes(seed.velocity.data(),sizeof(float)*seed.velocity.size());
    }
    // Keep the original fingerprint tags so older checkpoints still resume.
    if (options.clamped_projection.value_or(false)) {
        constexpr char tag[] = "studio-projection-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.ramped_sh.value_or(false) || options.sh_start > 1) {
        constexpr char tag[] = "sh-schedule-v1";
        const bool ramped = options.ramped_sh.value_or(false);
        bytes(tag,sizeof(tag));
        bytes(&ramped,sizeof(ramped));
        bytes(&options.sh_start,sizeof(options.sh_start));
    }
    if (options.progressive_sh) {
        constexpr char tag[] = "progressive-sh-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.sh_degree > 1) {
        constexpr char tag[] = "sh-degree-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.sh_degree,sizeof(options.sh_degree));
    }
    const TrainingOptions defaults;
    if (options.resolution_stages != defaults.resolution_stages)
        bytes(&options.resolution_stages,sizeof(options.resolution_stages));
    if (options.ramp_start_divisor != defaults.ramp_start_divisor) {
        constexpr char tag[] = "ramp-start-divisor-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.ramp_start_divisor,sizeof(options.ramp_start_divisor));
    }
    if (options.uses_spectral_resolution()) {
        constexpr char tag[] = "studio-resolution-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.quadratic_growth.value_or(true)) {
        constexpr char tag[] = "quadratic-growth-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.densify_from != defaults.densify_from || options.densify_until != defaults.densify_until ||
        options.densify_growth != defaults.densify_growth || options.prune_opacity != defaults.prune_opacity) {
        bytes(&options.densify_from,sizeof(options.densify_from));
        bytes(&options.densify_until,sizeof(options.densify_until));
        bytes(&options.densify_growth,sizeof(options.densify_growth));
        bytes(&options.prune_opacity,sizeof(options.prune_opacity));
    }
    if (options.near_camera_pruning)
        bytes(&options.near_camera_pruning,sizeof(options.near_camera_pruning));
    if (options.uses_depth_geometry()) {
        constexpr char tag[] = "depth-geometry-pruning-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.validated_prune_interval) {
        constexpr char tag[] = "validated-retirement-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.validated_prune_interval,sizeof(options.validated_prune_interval));
    }
    if (options.pruning_mode() != PostGrowthPruning::disabled) {
        constexpr char tag[] = "post-growth-pruning-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.steps,sizeof(options.steps));
        if (options.pruning_mode() == PostGrowthPruning::online) {
            constexpr char online_tag[] = "online-sensitivity-v1";
            bytes(online_tag,sizeof(online_tag));
        }
    }
    if (options.gaussian_dropout || options.sh_dropout) {
        constexpr char tag[] = "sparse-dropout-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.gaussian_dropout,sizeof(options.gaussian_dropout));
        bytes(&options.sh_dropout,sizeof(options.sh_dropout));
        bytes(&options.dropout_steps,sizeof(options.dropout_steps));
    }
    if (options.renderer != RayRenderMode::splat) {
        constexpr char tag[] = "gaussian-ray-training-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.renderer,sizeof(options.renderer));
        const bool ramp = options.uses_ray_core_ramp();
        if (options.ray_core_size || ramp) {
            constexpr char core_tag[] = "ray-core-v1";
            bytes(core_tag,sizeof(core_tag));
            bytes(&options.ray_core_size,sizeof(options.ray_core_size));
            bytes(&ramp,sizeof(ramp));
        }
    }
    if (options.renderer == RayRenderMode::ellipsoid) {
        constexpr char tag[] = "epanechnikov-training-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.core_distortion,sizeof(options.core_distortion));
        bytes(&options.core_color_variance,sizeof(options.core_color_variance));
        bytes(&options.core_reg_interval,sizeof(options.core_reg_interval));
        bytes(&options.ellipsoid_opacity_regularizer,sizeof(options.ellipsoid_opacity_regularizer));
        bytes(&options.ellipsoid_scale_regularizer,sizeof(options.ellipsoid_scale_regularizer));
    }
    if (options.normal_thickness) {
        constexpr char tag[] = "depth-normal-initialization-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.normal_thickness,sizeof(options.normal_thickness));
        for (const auto& seed : dataset.seeds)
            bytes(seed.surface_normal.data(),sizeof(float)*seed.surface_normal.size());
    }
    if (options.extent_scaled_rates) {
        constexpr char tag[] = "studio-rates-v2";
        bytes(options.legacy_extent_schedule ? "studio-rates-v1" : tag,sizeof(tag));
    }
    if (options.uses_adaptive_init()) {
        constexpr char tag[] = "adaptive-init-v1";
        bytes(tag,sizeof(tag));
        bytes(&dataset.frame_interval,sizeof(dataset.frame_interval));
    }
    if (options.temporal_window) {
        constexpr char tag[] = "temporal-window-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.temporal_window,sizeof(options.temporal_window));
        if (options.temporal_capture_groups) {
            constexpr char grouping[] = "studio-capture-windows-v1";
            bytes(grouping,sizeof(grouping));
            for (const auto& view : dataset.views) {
                if (!view.held_out) {
                    const auto label = captured_frame_label(view);
                    bytes(label.c_str(),(label.size()+1)*sizeof(label[0]));
                }
            }
        }
    }
    if (options.opacity_prune_period) {
        constexpr char tag[] = "studio-periodic-pruning-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.opacity_prune_period,sizeof(options.opacity_prune_period));
    }
    if (options.velocity_constraints) {
        constexpr char tag[] = "studio-velocity-v1";
        bytes(tag,sizeof(tag));
        const float minimum_sigma = minimum_training_sigma(dataset,training_frame_interval(dataset));
        bytes(&minimum_sigma,sizeof(minimum_sigma));
    }
    if (options.temporal_nyquist) {
        constexpr char tag[] = "temporal-nyquist-v3";
        bytes(tag,sizeof(tag));
        bytes(&dataset.frame_interval,sizeof(dataset.frame_interval));
        if (options.temporal_nyquist_mode != TrainingOptions::TemporalNyquistMode::max_gap ||
            options.temporal_nyquist_scale != 1.f) {
            constexpr char extra[] = "temporal-nyquist-options-v1";
            bytes(extra,sizeof(extra));
            bytes(&options.temporal_nyquist_mode,sizeof(options.temporal_nyquist_mode));
            bytes(&options.temporal_nyquist_scale,sizeof(options.temporal_nyquist_scale));
        }
    }
    if (options.observation_clock) {
        constexpr char tag[] = "observation-clock-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.normal_distortion) {
        constexpr char tag[] = "normal-consistency-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.normal_distortion,sizeof(options.normal_distortion));
        bytes(&options.distortion_warmup,sizeof(options.distortion_warmup));
    }
    if (options.depth_distortion || options.rgb_distortion) {
        constexpr char tag[] = "surface-consistency-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.depth_distortion,sizeof(options.depth_distortion));
        bytes(&options.rgb_distortion,sizeof(options.rgb_distortion));
        bytes(&options.distortion_warmup,sizeof(options.distortion_warmup));
    }
    if (options.anisotropy_weight || options.effective_rank_weight) {
        constexpr char tag[] = "shape-regularization-v1";
        bytes(tag,sizeof(tag));
        bytes(&options.anisotropy_weight,sizeof(options.anisotropy_weight));
        bytes(&options.effective_rank_weight,sizeof(options.effective_rank_weight));
        bytes(&options.shape_warmup,sizeof(options.shape_warmup));
    }
    if (options.gpu_split_selection) {
        constexpr char tag[] = "studio-growth-device-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.population_recycling) {
        constexpr char tag[] = "studio-weighted-growth-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.screen_densification) {
        constexpr char tag[] = "screen-densification-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.ppisp) {
        constexpr char tag[] = "ppisp-rig-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.bf16_sh.value_or(true)) {
        constexpr char tag[] = "bf16-sh-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.spatial_antialiasing) {
        constexpr char tag[] = "spatial-antialiasing-v1";
        bytes(tag,sizeof(tag));
    }
    if (options.spatial_nyquist) {
        constexpr char tag[] = "spatial-nyquist-v1";
        bytes(tag,sizeof(tag));
        if (options.spatial_nyquist_scale != 1.f) {
            constexpr char extra[] = "spatial-nyquist-scale-v1";
            bytes(extra,sizeof(extra));
            bytes(&options.spatial_nyquist_scale,sizeof(options.spatial_nyquist_scale));
        }
    }
    if (options.color_correction) {
        constexpr char tag[] = "capture-color-correction-v1";
        bytes(tag,sizeof(tag));
        for (const auto& gain : dataset.color_fit.gains)
            bytes(gain.data(),gain.size()*sizeof(float));
    }
    if (options.motion_spawning) {
        constexpr char legacy[] = "match-motion-spawning-v1";
        constexpr char motion_tag[] = "match-motion-error-spawning-v1";
        if (options.neighbor_motion_score)
            bytes(motion_tag,sizeof(motion_tag));
        else
            bytes(legacy,sizeof(legacy));
        if (options.spawning_rounds > 1)
            bytes(&options.spawning_rounds,sizeof(options.spawning_rounds));
        if (!options.timed_seed_catalogue.empty()) {
            constexpr char tag[] = "timed-match-studio-spatial-budget-v2";
            bytes(tag,sizeof(tag));
            const auto archive = std::filesystem::weakly_canonical(options.timed_seed_catalogue).u8string();
            bytes(archive.data(),archive.size());
        }
        if (options.spawning_reserve)
            bytes(&options.spawning_reserve,sizeof(options.spawning_reserve));
        if (options.sensitivity_pruning) {
            constexpr char tag[] = "sensitivity-pruning-v1";
            bytes(tag,sizeof(tag));
        }
        for (const auto& match : dataset.seed_matches) {
            bytes(&match.seed,sizeof(match.seed));
            bytes(&match.first,sizeof(match.first));
            bytes(&match.second,sizeof(match.second));
            bytes(&match.x1,sizeof(match.x1)); bytes(&match.y1,sizeof(match.y1));
            bytes(&match.x2,sizeof(match.x2)); bytes(&match.y2,sizeof(match.y2));
        }
    }
    if (!options.learning_rates.empty()) {
        std::ifstream rates(options.learning_rates,std::ios::binary);
        if (!rates)
            throw std::runtime_error("Cannot read learning rate profile");
        std::array<char,4096> buffer;
        while (rates.read(buffer.data(),buffer.size()) || rates.gcount())
            bytes(buffer.data(),size_t(rates.gcount()));
        if (!rates.eof())
            throw std::runtime_error("Cannot read learning rate profile");
    }
    return hash;
}

std::uint64_t checkpoint_checksum(const std::filesystem::path& path, std::uintmax_t length) {
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::uint64_t hash = 14695981039346656037ull;
    std::array<char, 65536> buffer{};
    while (length) {
        const auto count = std::size_t(std::min<std::uintmax_t>(length, buffer.size()));
        file.read(buffer.data(), count);
        for (std::size_t i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ull;
        }
        length -= count;
    }
    return hash;
}

struct Checkpoint {
    int completed{};
    size_t growth_initial{};
    int growth_start{}, growth_stop{};
    std::uint64_t densified{}, spawned{}, reserve{};
    std::vector<Gaussian> rows, spawning;
    std::vector<float> first, second, scale_floors, seed_evidence;
    std::vector<std::uint8_t> depth_evidence;
    std::array<std::vector<float>,3> photometric;
    std::vector<ScreenGradient> screen_gradients;
    std::vector<ObservationActivity> activity;
    std::vector<OnlineSensitivity> online_sensitivity;
    unsigned online_pruning_rounds{};
    std::vector<unsigned> observations, packed_moments, scale_observations, sh_observations;
    bool packed_adam = false;
    std::vector<std::uint64_t> order;
    std::mt19937 rng;
};

struct HashedCheckpointWriter {
    std::vector<char> io_buffer;
    std::ofstream out;
    std::uint64_t hash = 14695981039346656037ull;

    explicit HashedCheckpointWriter(const std::filesystem::path& path)
        : io_buffer(4u << 20) {
        out.rdbuf()->pubsetbuf(io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));
        out.open(path, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
    }

    void write(const char* data, std::size_t size) {
        auto h = hash;
        for (std::size_t i = 0; i < size; ++i) {
            h ^= static_cast<unsigned char>(data[i]);
            h *= 1099511628211ull;
        }
        hash = h;
        out.write(data, static_cast<std::streamsize>(size));
    }

    void finish() {
        const auto checksum = hash;
        out.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
        out.close();
    }
};

template<class Stream, class T> void write_value(Stream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
template<class T> void read_value(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
}
template<class Stream, class T> void write_array(Stream& out, const std::vector<T>& values) {
    if (!values.empty())
        out.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(T));
}
template<class T> void read_array(std::istream& in, std::vector<T>& values) {
    if (!values.empty())
        in.read(reinterpret_cast<char*>(values.data()), values.size()*sizeof(T));
}

// Checkpoint rows are tightly packed at the selected degree, including legacy SH1.
template<class Stream>
void write_rows(Stream& out, const std::vector<Gaussian>& rows, int fields) {
    constexpr size_t batch_rows = 1024;
    const auto buffer = std::make_unique<float[]>(batch_rows*fields);
    for (size_t first = 0; first < rows.size(); first += batch_rows) {
        const auto count = std::min(batch_rows,rows.size()-first);
        for (size_t i = 0; i < count; ++i)
            std::copy_n(rows[first+i].values,fields,buffer.get()+i*fields);
        out.write(reinterpret_cast<const char*>(buffer.get()),count*fields*sizeof(float));
    }
}

void read_rows(std::istream& in, std::vector<Gaussian>& rows, int fields) {
    constexpr size_t batch_rows = 1024;
    const auto buffer = std::make_unique<float[]>(batch_rows*fields);
    for (size_t first = 0; first < rows.size(); first += batch_rows) {
        const auto count = std::min(batch_rows,rows.size()-first);
        in.read(reinterpret_cast<char*>(buffer.get()),count*fields*sizeof(float));
        for (size_t i = 0; i < count; ++i)
            std::copy_n(buffer.get()+i*fields,fields,rows[first+i].values);
    }
}

void save_checkpoint(const std::filesystem::path& output, const Dataset& dataset,
                     const TrainingOptions& options, const Population& model,
                     const std::vector<Gaussian>& spawning, const std::vector<const View*>& order,
                     const std::mt19937& rng, int completed, size_t densified, size_t spawned,
                     size_t reserve, std::uint64_t expected_fingerprint, const SpawningEvidence* evidence,
                     const PpispTraining* photometric, unsigned online_pruning_rounds, size_t growth_initial, int growth_start, int growth_stop) {
    const auto path = output / "training.ckpt";
    const auto pending = output / "training.ckpt.pending";
    HashedCheckpointWriter out(pending);
    const bool packed_adam = model.packed_moments.get() != nullptr;
    const auto pruning = unsigned(options.pruning_mode());
    const bool geometry = options.uses_depth_geometry(), exact_ramp = options.uses_spectral_resolution();
    const bool saved_pruning = pruning != 0 || geometry || exact_ramp;
    const auto fingerprint = training_fingerprint(dataset, options);
    if (fingerprint != expected_fingerprint)
        throw std::runtime_error("Dataset changed while training");
    const std::uint64_t dense_count = densified, spawned_count = spawned;
    const std::uint64_t rows = model.count, extra = spawning.size(), views = order.size();
    const std::uint64_t reserved_count = reserve;
    std::ostringstream random;
    random << rng;
    const auto random_text = random.str();

    json::Value hdr;
    hdr["format"] = "blitz_checkpoint";
    hdr["version"] = 1;
    hdr["fingerprint"] = std::to_string(fingerprint);
    hdr["steps"] = options.steps;
    hdr["cap"] = options.cap;
    hdr["resolution_divisor"] = options.resolution_divisor;
    hdr["ssim_weight"] = double(options.ssim_weight);
    hdr["completed"] = completed;
    if (options.quadratic_growth.value_or(true)) {
        hdr["quadratic_initial"] = int(growth_initial);
        hdr["growth_start"] = growth_start;
        hdr["growth_stop"] = growth_stop;
    }
    hdr["densified"] = std::to_string(dense_count);
    hdr["spawned"] = std::to_string(spawned_count);
    hdr["reserve"] = std::to_string(reserved_count);
    hdr["rows"] = std::to_string(rows);
    hdr["extra"] = std::to_string(extra);
    hdr["views"] = std::to_string(views);
    hdr["packed_adam"] = packed_adam;
    hdr["clamped_projection"] = model.clamped_projection;
    hdr["sh_degree"] = options.sh_degree;
    hdr["sh_start"] = options.sh_start;
    hdr["ramped_sh"] = options.ramped_sh.value_or(false);
    hdr["progressive_sh"] = options.progressive_sh;
    hdr["extent_scaled_rates"] = options.extent_scaled_rates;
    hdr["saved_pruning"] = saved_pruning;
    hdr["post_growth_pruning"] = int(pruning);
    hdr["saved_geometry"] = geometry;
    hdr["saved_ramp"] = exact_ramp;
    hdr["spectral_resolution_old_order"] = options.spectral_resolution_old_order;
    std::vector<std::uint8_t> depth_evidence_blob;
    if (evidence && evidence->depth_mode()) {
        depth_evidence_blob = evidence->serialize_depth_evidence();
        if (!depth_evidence_blob.empty())
            hdr["depth_evidence_bytes"] = std::to_string(depth_evidence_blob.size());
    }
    hdr["rng"] = random_text;
    std::ostringstream hdr_stream;
    json::dump(hdr_stream, hdr, 2);
    hdr_stream.write("\n\0", 2);
    const auto hdr_bytes = hdr_stream.str();
    out.write(hdr_bytes.data(), hdr_bytes.size());

    for (const auto* view : order) {
        const auto index = std::uint64_t(view - dataset.views.data());
        write_value(out, index);
    }
    write_rows(out,model.download(),model.fields());
    write_rows(out,spawning,model.fields());
    if (packed_adam) {
        write_array(out, model.packed_moments.download());
    } else {
        write_array(out, model.first.download());
        write_array(out, model.second.download());
    }
    write_array(out, model.observations.download());
    write_array(out,model.scale_observations.download());
    write_array(out,model.sh_observations.download());
    write_array(out,model.activity.download());
    if (options.screen_densification)
        write_array(out,model.screen_gradients.download());
    if (options.spatial_nyquist)
        write_array(out, model.scale_floors.download());
    if (evidence) {
        write_array(out,evidence->download());
        if (!depth_evidence_blob.empty())
            write_array(out,depth_evidence_blob);
    }
    if (photometric)
        for (const auto& values : photometric->save())
            write_array(out,values);
    if (options.pruning_mode() == PostGrowthPruning::online) {
        write_value(out,online_pruning_rounds);
        write_array(out,model.online_sensitivity.download());
    }
    out.finish();
    if (!MoveFileExW(pending.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::system_error(int(GetLastError()), std::system_category(), "Cannot publish checkpoint");
}

Checkpoint load_checkpoint(const std::filesystem::path& path, const Dataset& dataset,
                           TrainingOptions& options, size_t photometric_size) {
    const auto size = std::filesystem::file_size(path);
    if (size < 16)
        throw std::runtime_error("Truncated training checkpoint");
    const auto checksum = checkpoint_checksum(path, size - sizeof(std::uint64_t));
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    in.seekg(size - sizeof(std::uint64_t));
    std::uint64_t saved_checksum{};
    read_value(in, saved_checksum);
    if (saved_checksum != checksum)
        throw std::runtime_error("Training checkpoint checksum mismatch");
    in.seekg(0);
    std::uint64_t fingerprint{}, rows{}, extra{}, views{}, random_size{};
    int steps{}, cap{}, resolution{};
    float ssim{};
    Checkpoint checkpoint;
    int sh_start = 1, degree = 1;
    bool ramped_sh = false;
    bool extent_scaled_rates = false;
    bool saved_ramp = false;
    bool saved_ramp_old_order = false;
    bool saved_geometry = false;
    bool saved_pruning = false;
    bool clamped = false;
    bool json_ckpt = json::starts_with_json(in);
    std::uint64_t depth_evidence_bytes = 0;
    std::string json_random_text;

    if (json_ckpt) {
        bool has_payload = false;
        const auto hdr = json::parse_stream(in, &has_payload);
        if (!has_payload || !hdr.is_object() ||
            hdr.find("format") == nullptr || hdr.at("format").as_string_or() != "blitz_checkpoint" ||
            hdr.at("version").as_int_or(0) != 1)
            throw std::runtime_error("Invalid training checkpoint");
        const auto* anchor = hdr.find("quadratic_initial");
        if (options.quadratic_growth.value_or(anchor != nullptr) != (anchor != nullptr))
            throw std::runtime_error("Checkpoint densification schedule differs");
        options.quadratic_growth = anchor != nullptr;
        if (anchor) {
            const int count = anchor->as_int();
            if (count < 1 || count > options.cap) throw std::runtime_error("Invalid quadratic population anchor");
            checkpoint.growth_initial = size_t(count);
            // Older quadratic checkpoints always used the paper window.
            checkpoint.growth_start = hdr.find("growth_start") ? hdr.at("growth_start").as_int() : 500;
            checkpoint.growth_stop = hdr.find("growth_stop") ? hdr.at("growth_stop").as_int() : 15000;
            if (checkpoint.growth_start < 1 || checkpoint.growth_stop < 1)
                throw std::runtime_error("Invalid checkpoint densification window");
        }
        fingerprint = hdr.at("fingerprint").as_u64();
        steps = hdr.at("steps").as_int();
        cap = hdr.at("cap").as_int();
        resolution = hdr.at("resolution_divisor").as_int();
        ssim = static_cast<float>(hdr.at("ssim_weight").as_number());
        checkpoint.completed = hdr.at("completed").as_int();
        checkpoint.densified = static_cast<std::size_t>(hdr.at("densified").as_u64());
        checkpoint.spawned = static_cast<std::size_t>(hdr.at("spawned").as_u64());
        checkpoint.reserve = static_cast<std::size_t>(hdr.at("reserve").as_u64());
        rows = hdr.at("rows").as_u64();
        extra = hdr.at("extra").as_u64();
        views = hdr.at("views").as_u64();
        checkpoint.packed_adam = hdr.at("packed_adam").as_bool();
        clamped = hdr.at("clamped_projection").as_bool();
        degree = hdr.at("sh_degree").as_int();
        sh_start = hdr.at("sh_start").as_int();
        ramped_sh = hdr.at("ramped_sh").as_bool();
        options.progressive_sh = hdr.at("progressive_sh").as_bool();
        extent_scaled_rates = hdr.at("extent_scaled_rates").as_bool();
        saved_pruning = hdr.at("saved_pruning").as_bool();
        const unsigned pruning = static_cast<unsigned>(hdr.at("post_growth_pruning").as_int());
        saved_geometry = hdr.at("saved_geometry").as_bool();
        saved_ramp = hdr.at("saved_ramp").as_bool();
        saved_ramp_old_order = hdr.at("spectral_resolution_old_order").as_bool();
        if (const auto* deb = hdr.find("depth_evidence_bytes"))
            depth_evidence_bytes = deb->as_u64();
        json_random_text = hdr.at("rng").as_string();
        random_size = json_random_text.size();
        if (degree < 1 || degree > max_sh_degree || sh_start < 0 || sh_start > 100'000'000 || pruning > 2)
            throw std::runtime_error("Invalid settings in training checkpoint");
        if (saved_pruning) {
            if (options.post_growth_pruning && pruning != unsigned(*options.post_growth_pruning))
                throw std::runtime_error("Checkpoint does not match the selected post-growth pruning mode");
            options.post_growth_pruning = PostGrowthPruning(pruning);
        }
    } else {
        char magic[8]{};
        in.read(magic, sizeof(magic));
        const std::string_view version(magic, sizeof(magic));
        extent_scaled_rates = version == "BLITZCK6";
        saved_ramp = version == "BLITZCK9" || version == "BLITZCKA";
        saved_ramp_old_order = version == "BLITZCK9";
        saved_geometry = version == "BLITZCK8";
        saved_pruning = saved_ramp || saved_geometry || version == "BLITZCK7";
        const bool sh_schedule = saved_pruning || extent_scaled_rates || version == "BLITZCK5";
        clamped = version == "BLITZCK3" || version == "BLITZCK4";
        if (!sh_schedule && !clamped && version != "BLITZCK1" && version != "BLITZCK2")
            throw std::runtime_error("Invalid training checkpoint");
        checkpoint.packed_adam = version == "BLITZCK2" || version == "BLITZCK4";
        read_value(in, fingerprint);
        read_value(in, steps); read_value(in, cap); read_value(in, resolution); read_value(in, ssim);
        read_value(in, checkpoint.completed);
        read_value(in, checkpoint.densified); read_value(in, checkpoint.spawned);
        read_value(in, checkpoint.reserve);
        read_value(in, rows); read_value(in, extra); read_value(in, views); read_value(in, random_size);
        if (sh_schedule) {
            std::uint32_t flags{};
            read_value(in,flags);
            read_value(in,sh_start);
            options.progressive_sh = (flags&progressive_sh_flag) != 0;
            degree = checkpoint_sh_degree(flags);
            if (degree < 1) throw std::runtime_error("Invalid SH schedule in training checkpoint");
            flags &= 127u;
            const auto pruning = saved_ramp ? (flags>>4)&3u : flags>>4;
            if ((saved_pruning ? (pruning > 2 || (!saved_ramp && !saved_geometry && pruning == 0) ||
                                 (saved_ramp && flags > 127)) : flags > 7) ||
                sh_start < 0 || sh_start > 100'000'000)
                throw std::runtime_error("Invalid settings in training checkpoint");
            if (saved_pruning) {
                if (options.post_growth_pruning && pruning != unsigned(*options.post_growth_pruning))
                    throw std::runtime_error("Checkpoint does not match the selected post-growth pruning mode");
                options.post_growth_pruning = PostGrowthPruning(pruning);
                extent_scaled_rates = (flags&8) != 0;
                if (saved_ramp)
                    saved_geometry = (flags&64) != 0;
            }
            checkpoint.packed_adam = flags&1;
            clamped = flags&2;
            ramped_sh = flags&4;
        }
    }
    if (!saved_pruning) {
        if (options.post_growth_pruning.value_or(PostGrowthPruning::disabled) != PostGrowthPruning::disabled)
            throw std::runtime_error("Checkpoint does not match the selected post-growth pruning mode");
        options.post_growth_pruning = PostGrowthPruning::disabled;
    }
    if (saved_ramp) {
        if (!options.spectral_resolution_ramp.value_or(true) || options.resolution_divisor || options.resolution_stages)
            throw std::runtime_error("Checkpoint does not match the selected Spectral resolution ramp");
        options.spectral_resolution_ramp = true;
        options.spectral_resolution_old_order = saved_ramp_old_order;
    }
    if (saved_geometry) {
        if (!options.depth_geometry_pruning.value_or(true))
            throw std::runtime_error("Checkpoint does not match the selected depth geometry pruning mode");
        options.depth_geometry_pruning = true;
    }
    if (options.clamped_projection.value_or(clamped) != clamped)
        throw std::runtime_error("Checkpoint does not match the selected projection mode");
    if (options.dc_only && sh_start != 0)
        throw std::runtime_error("Checkpoint uses directional SH");
    if (sh_start == 0 && options.sh_degree > 0)
        throw std::runtime_error("Checkpoint uses SH0");
    options.dc_only = sh_start == 0;
    if (options.ramped_sh.value_or(ramped_sh) != ramped_sh ||
        (options.sh_start >= 0 && std::max(1,options.sh_start) != sh_start))
        throw std::runtime_error("Checkpoint does not match the selected SH schedule");
    if ((options.extent_scaled_rates && !extent_scaled_rates) || (extent_scaled_rates && !options.learning_rates.empty()))
        throw std::runtime_error("Checkpoint does not match the selected learning rates");
    options.extent_scaled_rates = extent_scaled_rates;
    options.clamped_projection = clamped;
    options.ramped_sh = ramped_sh;
    options.sh_start = sh_start;
    if (options.sh_degree && options.sh_degree != degree)
        throw std::runtime_error("Checkpoint does not match the selected SH degree");
    options.sh_degree = degree;
    const auto fields = parameters_for_sh(degree);
    const auto matches_rates = [&] {
        options.legacy_extent_schedule = false;
        if (fingerprint == training_fingerprint(dataset,options)) return true;
        if (!options.extent_scaled_rates) return false;
        options.legacy_extent_schedule = true;
        return fingerprint == training_fingerprint(dataset,options);
    };
    if (!matches_rates()) {
        const auto requested_init = options.adaptive_init;
        if (!requested_init.has_value()) options.adaptive_init = false;
        if (!options.bf16_sh.has_value() && !matches_rates()) {
            options.bf16_sh = false;
            options.adaptive_init = requested_init;
            if (!requested_init.has_value() && !matches_rates())
                options.adaptive_init = false;
        }
    }
    if (steps != options.steps || cap != options.cap || resolution != options.resolution_divisor ||
        ssim != options.ssim_weight || checkpoint.completed < 0 || checkpoint.completed >= steps ||
        rows < 1 || rows > std::uint64_t(cap) || extra > std::uint64_t(cap) ||
        (!options.motion_spawning && checkpoint.reserve > extra) || checkpoint.reserve > std::uint64_t(cap) ||
        views != std::count_if(dataset.views.begin(), dataset.views.end(),
                               [](const auto& view) { return !view.held_out; }) ||
        random_size > 100000 || !matches_rates())
        throw std::runtime_error("Checkpoint does not match this dataset or training settings");
    if (depth_evidence_bytes > size)
        throw std::runtime_error("Invalid training checkpoint length");
    const auto remaining = (json_ckpt ? std::uint64_t(0) : random_size) + views*sizeof(std::uint64_t) +
        (rows+extra)*fields*sizeof(float) +
        rows*fields*(checkpoint.packed_adam ? sizeof(unsigned) : 2*sizeof(float)) +
        rows*(sizeof(unsigned)+(options.spatial_nyquist ? sizeof(float) : 0)) +
        (options.motion_spawning ? 2*dataset.seed_matches.size()*sizeof(float) : 0) +
        depth_evidence_bytes +
        3*photometric_size*sizeof(float) + sizeof(std::uint64_t) +
        (options.screen_densification ? rows*sizeof(ScreenGradient) : 0) +
        (options.observation_clock ? rows*sizeof(ObservationActivity) : 0) +
        ((options.anisotropy_weight || options.effective_rank_weight) ? rows*sizeof(unsigned) : 0) +
        (options.sh_start > 1 ? rows*sizeof(unsigned) : 0) +
        (options.pruning_mode() == PostGrowthPruning::online
            ? sizeof(unsigned)+rows*sizeof(OnlineSensitivity) : 0);
    if (std::uintmax_t(in.tellg()) + remaining != size)
        throw std::runtime_error("Invalid training checkpoint length");
    std::string random_text;
    if (json_ckpt) {
        random_text = std::move(json_random_text);
    } else {
        random_text.resize(random_size, '\0');
        in.read(random_text.data(), random_text.size());
    }
    std::istringstream random(random_text);
    if (!(random >> checkpoint.rng))
        throw std::runtime_error("Invalid checkpoint random state");
    checkpoint.order.resize(views);
    read_array(in, checkpoint.order);
    std::vector<bool> seen(dataset.views.size());
    for (const auto index : checkpoint.order) {
        if (index >= dataset.views.size() || dataset.views[index].held_out || seen[index])
            throw std::runtime_error("Invalid checkpoint view order");
        seen[index] = true;
    }
    checkpoint.rows.resize(rows);
    checkpoint.spawning.resize(extra);
    read_rows(in,checkpoint.rows,fields);
    read_rows(in,checkpoint.spawning,fields);
    if (checkpoint.packed_adam) {
        checkpoint.packed_moments.resize(rows*fields);
        read_array(in, checkpoint.packed_moments);
    } else {
        checkpoint.first.resize(rows*fields);
        checkpoint.second.resize(rows*fields);
        read_array(in, checkpoint.first); read_array(in, checkpoint.second);
    }
    checkpoint.observations.resize(rows);
    read_array(in, checkpoint.observations);
    if (options.anisotropy_weight || options.effective_rank_weight) {
        checkpoint.scale_observations.resize(rows);
        read_array(in,checkpoint.scale_observations);
    }
    if (options.sh_start > 1) {
        checkpoint.sh_observations.resize(rows);
        read_array(in,checkpoint.sh_observations);
    }
    if (options.observation_clock) {
        checkpoint.activity.resize(rows);
        read_array(in,checkpoint.activity);
    }
    if (options.screen_densification) {
        checkpoint.screen_gradients.resize(rows);
        read_array(in,checkpoint.screen_gradients);
    }
    if (options.spatial_nyquist) {
        checkpoint.scale_floors.resize(rows);
        read_array(in,checkpoint.scale_floors);
    }
    if (options.motion_spawning) {
        checkpoint.seed_evidence.resize(2*dataset.seed_matches.size());
        read_array(in,checkpoint.seed_evidence);
    }
    if (depth_evidence_bytes) {
        checkpoint.depth_evidence.resize(depth_evidence_bytes);
        read_array(in,checkpoint.depth_evidence);
    }
    for (auto& values : checkpoint.photometric) {
        values.resize(photometric_size);
        read_array(in,values);
    }
    if (options.pruning_mode() == PostGrowthPruning::online) {
        read_value(in,checkpoint.online_pruning_rounds);
        if (checkpoint.online_pruning_rounds > online_pruning_round_limit)
            throw std::runtime_error("Invalid online pruning rounds in training checkpoint");
        checkpoint.online_sensitivity.resize(rows);
        read_array(in,checkpoint.online_sensitivity);
    }
    if (std::uintmax_t(in.tellg()) != size - sizeof(std::uint64_t))
        throw std::runtime_error("Unexpected data after checkpoint");
    return checkpoint;
}

constexpr float export_validation_budget = 12.f;
constexpr double per_view_psnr_tolerance = -.25, mean_psnr_tolerance = -.05;
struct PruneValidation {
    std::vector<unsigned> retired;
    size_t candidates{}, trials{}, views{};
    double seconds{}, mean_delta{}, worst_delta{};
};

PruneValidation validate_prune_candidates(DeviceScene& model,
        const std::vector<unsigned char>& reasons, const std::vector<const View*>& training_views,
        TargetCache& targets, ValidityCache& validity, const PpispTraining* photo,
        float* rgb, float* calibrated, DeviceBuffer<float>& loss, int phase = -1,
        const std::vector<unsigned>* ranked = nullptr) {
    constexpr size_t max_candidates = 4096, samples_per_camera = 3;
    const auto started = Clock::now();
    PruneValidation result;
    auto* gpu_opacity = model.values.get()+opacity_logit*model.count;
    std::vector<float> original_opacity(model.count);
    cuda_check(cudaMemcpy(original_opacity.data(),gpu_opacity,model.count*sizeof(float),cudaMemcpyDeviceToHost));
    std::vector<unsigned> candidates;
    size_t visible = 0;
    for (unsigned i = 0; i < model.count; ++i) {
        if (!(original_opacity[i] >= invisible_logit))
            continue;
        ++visible;
        if (!ranked && reasons[i] != keep_row)
            candidates.push_back(i);
    }
    if (ranked)
        candidates = *ranked;
    if (candidates.empty() || visible <= 1)
        return result;
    const auto limit = std::min({candidates.size(),ranked ? visible-1 : max_candidates,visible-1});
    if (!ranked) {
        // Prioritize near-camera coverage, then the largest remaining supports.
        std::vector<float> scales(3*model.count);
        cuda_check(cudaMemcpy(scales.data(),model.values.get()+log_scale_x*model.count,
                              scales.size()*sizeof(float),cudaMemcpyDeviceToHost));
        const auto score = [&](unsigned i) {
            const auto largest = std::fmax(scales[i],std::fmax(scales[i+model.count],scales[i+2*model.count]));
            return std::isfinite(largest) ? largest : -std::numeric_limits<float>::infinity();
        };
        std::partial_sort(candidates.begin(),candidates.begin()+limit,candidates.end(),[&](unsigned a, unsigned b) {
            const auto key = [&](unsigned i) { return std::tuple{reasons[i] == near_camera,score(i),i}; };
            return key(a) > key(b);
        });
    }
    candidates.resize(limit);
    result.candidates = limit;

    std::map<std::array<float,12>,std::vector<const View*>> groups;
    for (const auto* view : training_views) {
        std::array<float,12> pose;
        std::copy_n(view->camera.world_to_camera,pose.size(),pose.begin());
        groups[pose].push_back(view);
    }
    if (groups.empty() || (!ranked && groups.size() < 2))
        return result;
    std::vector<const View*> probes;
    const double sample_phase = phase < 0 ? 0. : std::fmod(phase*.38196601125,1.);
    for (auto& entry : groups) {
        auto& views = entry.second;
        std::stable_sort(views.begin(),views.end(),[](const View* a, const View* b) { return a->time < b->time; });
        const auto count = std::min(views.size(),samples_per_camera);
        for (size_t i = 0; i < count; ++i) {
            const auto index = phase >= 0 ? std::min(views.size()-1,size_t((i+sample_phase)*views.size()/count))
                : (count == 1 ? 0 : i*(views.size()-1)/(count-1));
            probes.push_back(views[index]);
        }
    }
    const auto in_budget = [&] { return seconds(started) < export_validation_budget; };
    const auto measure = [&](const View& view) {
        const auto camera = model.camera_for(view.camera);
        const auto* target = targets.get(view);
        const auto mask = validity.get(view,camera);
        if (mask.pixels && !(mask.inverse_rgb > 0.f))
            return std::numeric_limits<double>::quiet_NaN();
        cuda_check(raster_forward(model.values.get(),model.count,camera,view.time,rgb,nullptr,
                                  model.spatial_antialiasing,model.appearance.get(),model.directional_sh(),model.render_degree()));
        if (photo)
            cuda_check(ppisp_apply(photo->view_step(view),rgb,calibrated,camera.width,camera.height,nullptr));
        const auto channels = camera.width*camera.height*3;
        cuda_check(score_pruning_view(photo ? calibrated : rgb,target,channels,mask,loss.get()));
        const auto error = loss.download()[0];
        return double(error)*(mask.pixels ? mask.inverse_rgb : 1./channels);
    };

    std::vector<double> baseline;
    for (const auto* view : probes) {
        if (!in_budget())
            break;
        const auto mse = measure(*view);
        if (!std::isfinite(mse))
            break;
        baseline.push_back(mse);
    }
    result.views = baseline.size();
    if (baseline.size() == probes.size()) {
        auto opacity = original_opacity;
        const auto upload = [&] {
            cuda_check(cudaMemcpy(gpu_opacity,opacity.data(),opacity.size()*sizeof(float),cudaMemcpyHostToDevice));
        };
        size_t active = 0;
        for (size_t batch = limit; batch && in_budget(); batch /= 2) {
            ++result.trials;
            for (size_t i = batch; i < active; ++i)
                opacity[candidates[i]] = original_opacity[candidates[i]];
            for (size_t i = active; i < batch; ++i)
                opacity[candidates[i]] = -30.f;
            active = batch;
            upload();
            double total = 0, worst = std::numeric_limits<double>::infinity();
            size_t passed = 0;
            for (size_t i = 0; i < probes.size() && in_budget(); ++i) {
                const auto mse = measure(*probes[i]);
                if (!std::isfinite(mse))
                    break;
                const auto delta = 10*std::log10(std::max(1e-12,baseline[i])/std::max(1e-12,mse));
                if (delta < per_view_psnr_tolerance)
                    break;
                worst = std::min(worst,delta);
                total += delta;
                ++passed;
            }
            if (passed == probes.size() && total/passed >= mean_psnr_tolerance) {
                result.retired.assign(candidates.begin(),candidates.begin()+batch);
                result.mean_delta = total/passed;
                result.worst_delta = worst;
                break;
            }
        }
        if (active) {
            for (size_t i = 0; i < active; ++i)
                opacity[candidates[i]] = original_opacity[candidates[i]];
            upload();
        }
    }
    result.seconds = seconds(started);
    return result;
}

void initialize_rows(const Dataset& dataset, const SeedInitializer& initializer, int cap, float velocity_minimum_sigma,
                     bool has_evidence, std::vector<Gaussian>& rows, std::vector<Gaussian>& spawning) {
    const bool only_moving = (has_evidence || velocity_minimum_sigma > 0.f) &&
        std::all_of(dataset.seeds.begin(),dataset.seeds.end(),[](const Seed& seed) { return seed.duration < .5f && !seed.reconstructed_trajectory; });
    const bool bootstrap = has_evidence && only_moving;
    std::vector<std::size_t> row_candidates, spawning_candidates;
    row_candidates.reserve(dataset.seeds.size());
    for (std::size_t i = 0; i < dataset.seeds.size(); ++i) {
        const auto& seed = dataset.seeds[i];
        const bool moving = seed.duration < .5f && !seed.reconstructed_trajectory;
        if (has_evidence && moving && (!bootstrap || i%2 != 0))
            continue;
        if (moving && !has_evidence)
            spawning_candidates.push_back(i);
        else
            row_candidates.push_back(i);
    }
    const bool swapped = row_candidates.empty();
    if (swapped)
        row_candidates.swap(spawning_candidates);

    const std::size_t limit = std::size_t(std::max(1, cap));
    if (row_candidates.size() > limit) {
        // Stratify across moving, clip-long static, and short-lived static sorted by time
        // so uncapped reconstructions conserve dynamic motion across the full clip.
        std::vector<std::size_t> moving_idx, clip_static_idx, short_static_idx;
        for (const std::size_t idx : row_candidates) {
            const auto& s = dataset.seeds[idx];
            const bool is_moving = (s.velocity[0] != 0.f || s.velocity[1] != 0.f || s.velocity[2] != 0.f) ||
                                   (s.duration < .5f && !s.reconstructed_trajectory);
            if (is_moving)
                moving_idx.push_back(idx);
            else if (s.duration >= 2.5f)
                clip_static_idx.push_back(idx);
            else
                short_static_idx.push_back(idx);
        }
        auto by_time = [&](std::size_t a, std::size_t b) {
            return dataset.seeds[a].time < dataset.seeds[b].time;
        };
        std::stable_sort(moving_idx.begin(), moving_idx.end(), by_time);
        std::stable_sort(clip_static_idx.begin(), clip_static_idx.end(), by_time);
        std::stable_sort(short_static_idx.begin(), short_static_idx.end(), by_time);

        const std::size_t static_floor = clip_static_idx.empty()
            ? 0 : std::min(clip_static_idx.size(), std::max<std::size_t>(1, limit / 2));
        std::size_t moving_q = std::min(moving_idx.size(), limit - static_floor);
        std::size_t rem = limit - moving_q;
        std::size_t clip_q = 0, short_q = 0;
        if (!clip_static_idx.empty() && !short_static_idx.empty()) {
            const std::size_t target_clip = std::max(static_floor, rem - rem / 3);
            clip_q = std::min(clip_static_idx.size(), target_clip);
            short_q = std::min(short_static_idx.size(), rem - clip_q);
            if (clip_q + short_q < rem)
                clip_q = std::min(clip_static_idx.size(), rem - short_q);
        } else if (!clip_static_idx.empty()) {
            clip_q = std::min(clip_static_idx.size(), rem);
        } else {
            short_q = std::min(short_static_idx.size(), rem);
        }
        if (moving_q + clip_q + short_q < limit)
            moving_q = std::min(moving_idx.size(), limit - clip_q - short_q);

        std::vector<std::size_t> selected;
        selected.reserve(limit);
        auto take_strided = [&](const std::vector<std::size_t>& src, std::size_t q) {
            for (std::size_t k = 0; k < q; ++k)
                selected.push_back(src[(k * src.size()) / q]);
        };
        take_strided(moving_idx, moving_q);
        take_strided(clip_static_idx, clip_q);
        take_strided(short_static_idx, short_q);
        std::sort(selected.begin(), selected.end());
        row_candidates.swap(selected);
    }

    rows.reserve(row_candidates.size());
    const float row_floor = (!swapped || only_moving) ? velocity_minimum_sigma : 0.f;
    for (const std::size_t i : row_candidates)
        rows.push_back(initializer.make(i, row_floor));

    const std::size_t inj_count = std::min(spawning_candidates.size(), limit);
    spawning.reserve(inj_count);
    for (std::size_t k = 0; k < inj_count; ++k) {
        const std::size_t i = spawning_candidates[(k * spawning_candidates.size()) / inj_count];
        spawning.push_back(initializer.make(i, only_moving ? velocity_minimum_sigma : 0.f));
    }
}

float temporal_log_floor(const Dataset& dataset,
                         TrainingOptions::TemporalNyquistMode mode = TrainingOptions::TemporalNyquistMode::max_gap,
                         float scale = 1.f) {
    float gap = 0.f;
    if (mode == TrainingOptions::TemporalNyquistMode::median_interval) {
        gap = training_frame_interval(dataset);
    } else if (mode == TrainingOptions::TemporalNyquistMode::one_frame) {
        gap = dataset.frame_interval > 0.f ? dataset.frame_interval : training_frame_interval(dataset);
    } else {
        std::vector<float> times;
        times.reserve(dataset.views.size());
        for (const auto& view : dataset.views)
            if (!view.held_out)
                times.push_back(view.time);
        std::sort(times.begin(), times.end());
        if (mode == TrainingOptions::TemporalNyquistMode::min_gap) {
            float best = std::numeric_limits<float>::infinity();
            for (size_t i = 1; i < times.size(); ++i) {
                const float dt = times[i] - times[i-1];
                if (dt > 0.f)
                    best = std::min(best, dt);
            }
            if (std::isfinite(best))
                gap = best;
        } else {
            for (size_t i = 1; i < times.size(); ++i)
                gap = std::max(gap, times[i] - times[i-1]);
        }
    }
    if (gap <= 0.f)
        gap = dataset.frame_interval > 0.f ? dataset.frame_interval : 1.f;
    gap *= std::max(.01f, scale);
    // A full cutoff diameter of two gaps has a semi-axis of one gap (at scale = 1).
    const float floor = std::max(-16.f, std::log(gap / std::sqrt(2.f * std::log(255.f))));
    return __half2float(__float2half_ru(floor));
}

std::vector<float> render_device(const DeviceScene& model, const View& view, RayRenderMode mode = RayRenderMode::splat,
                                 int core_size = 0) {
    DeviceBuffer<float> rgb(size_t(view.camera.width)*view.camera.height*3);
    const auto camera = model.camera_for(view.camera);
    if (mode == RayRenderMode::splat)
        cuda_check(raster_forward(model.values.get(),model.count,camera,view.time,rgb.get(),nullptr,
                                  model.spatial_antialiasing,model.appearance.get(),model.directional_sh(),model.render_degree()));
    else
        render_gaussian_rays(model.values.get(),model.count,camera,view.time,model.render_degree(),mode,rgb.get(),
                             model.spatial_antialiasing,model.appearance.get(),model.directional_sh(),core_size);
    return rgb.download();
}
}

std::vector<float> render_view(const std::vector<Gaussian>& rows, const View& view,
                               bool spatial_antialiasing, bool clamped_projection, int sh_degree, RayRenderMode mode) {
    return render_device(DeviceScene(rows,spatial_antialiasing,false,clamped_projection,sh_degree),view,mode);
}

void render_interactive(const std::vector<Gaussian>& rows, const std::vector<CameraSample>& cameras,
                        bool spatial_antialiasing, bool clamped_projection, int sh_degree,
                        std::istream& commands, std::ostream& frames) {
    if (cameras.empty()) throw std::invalid_argument("Interactive render needs cameras");
    const auto down = rig_down_axis(cameras);
    const DeviceScene model(rows,spatial_antialiasing,false,clamped_projection,sh_degree);
    frames << "READY " << cameras.size() << '\n' << std::flush;
    std::string line;
    while (std::getline(commands,line)) {
        if (line == "Q" || line == "Q\r") break;
        std::istringstream request(line);
        char kind{};
        std::uint64_t id{};
        std::size_t selected{};
        double time{}, yaw{}, pitch{}, distance{}, pan_x{}, pan_y{}, dolly{}, roll{}, fov{};
        int renderer{};
        std::string extra;
        bool invalid = !(request >> kind >> id >> selected >> time >> yaw >> pitch >> distance >>
                         pan_x >> pan_y >> dolly >> renderer) || kind != 'R' ||
            selected >= cameras.size() || !std::isfinite(time) || time < 0 || time > 1 ||
            !std::isfinite(yaw) || !std::isfinite(pitch) || !std::isfinite(distance) ||
            distance < 0 || !std::isfinite(pan_x) || !std::isfinite(pan_y) ||
            !std::isfinite(dolly) || renderer < 0 || renderer > int(RayRenderMode::ellipsoid);
        if (!invalid && (request >> extra)) {
            std::size_t used{};
            try { roll = std::stod(extra,&used); }
            catch (...) { invalid = true; }
            if (used != extra.size() || !std::isfinite(roll)) invalid = true;
            if (request >> extra) {
                try { fov = std::stod(extra,&used); } catch (...) { invalid = true; }
                if (used != extra.size() || !(fov == 0. || (fov >= 10. && fov <= 150.)) || (request >> extra))
                    invalid = true;
            }
        }
        if (invalid) {
            frames << "ERROR " << id << " Invalid render request\n" << std::flush;
            continue;
        }
        View view{};
        view.camera = move_camera(roll_camera(orbit_camera(cameras[selected].camera,yaw,pitch,distance,down),roll),
                                  pan_x,pan_y,dolly);
        set_vertical_fov(view.camera,fov);
        view.time = float(time);
        const auto rgb = render_device(model,view,RayRenderMode(renderer));
        std::vector<unsigned char> bytes(rgb.size());
        std::transform(rgb.begin(),rgb.end(),bytes.begin(),[](float value) {
            return std::isfinite(value) ? static_cast<unsigned char>(
                std::lround(255*std::clamp(value,0.f,1.f))) : 0;
        });
        frames << "FRAME " << id << ' ' << view.camera.width << ' ' << view.camera.height << ' '
               << bytes.size() << '\n';
        frames.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
        frames.flush();
        if (!frames) throw std::runtime_error("Cannot send interactive render frame");
    }
}

void preview_initial(const Dataset& dataset, const View& view, const std::filesystem::path& output,
                     const TrainingOptions& settings) {
    if (settings.cap < 1 ||
        !(settings.normal_thickness >= 0.f && settings.normal_thickness <= 1.f))
        throw std::invalid_argument("Invalid initialization preview settings");
    std::vector<Gaussian> rows, spawning;
    const float interval = settings.velocity_constraints
        ? training_frame_interval(dataset) : 0.f;
    const float minimum = settings.velocity_constraints ? minimum_training_sigma(dataset,interval) : 0.f;
    const SeedInitializer initializer(dataset,settings.uses_adaptive_init(),settings.normal_thickness);
    initialize_rows(dataset,initializer,settings.cap,minimum,settings.motion_spawning,rows,spawning);
    if (rows.empty())
        throw std::invalid_argument("No Gaussian seeds");
    if (const char* audit = std::getenv("BLITZ_INIT_AUDIT"); audit && *audit == '1') {
        std::vector<float> scales;
        scales.reserve(rows.size());
        for (const auto& row : rows) {
            const float width = std::exp(row.values[log_width]);
            if (std::abs(view.time-row.values[time]) <= 3.329043f*width)
                scales.push_back(std::exp(row.values[log_scale_x]));
        }
        std::sort(scales.begin(),scales.end());
        if (!scales.empty())
            std::cout << "Initial audit: time=" << view.time << " active=" << scales.size()
                      << " scale_p10=" << scales[scales.size()/10]
                      << " scale_p50=" << scales[scales.size()/2]
                      << " scale_p90=" << scales[scales.size()*9/10]
                      << " scale_max=" << scales.back() << std::endl;
    }
    if (settings.temporal_nyquist) {
        const auto floor = temporal_log_floor(dataset, settings.temporal_nyquist_mode, settings.temporal_nyquist_scale);
        for (auto& row : rows)
            row.values[log_width] = std::max(row.values[log_width],floor);
    }
    const bool clamped = settings.clamped_projection.value_or(true);
    const auto count = rows.size();
    DeviceScene model(rows,settings.spatial_antialiasing,false,clamped,1);
    std::vector<Gaussian>().swap(rows);
    std::vector<Gaussian>().swap(spawning);
    if (settings.spatial_nyquist) {
        std::vector<const View*> training_views;
        for (const auto& v : dataset.views)
            if (!v.held_out)
                training_views.push_back(&v);
        TrainingFootprints footprints(training_views,clamped);
        DeviceBuffer<float> floors(count);
        footprints.refresh(model,floors.get(),settings.spatial_nyquist_scale);
    }
    write_ppm(output,view.camera.width,view.camera.height,render_device(model,view));
    std::cout << "Initialized " << count << " Gaussians ("
              << (settings.uses_adaptive_init() ? "adaptive" : "fixed") << ")" << std::endl;
}

void render_sequence(const std::vector<Gaussian>& rows, const std::vector<CameraSample>& cameras,
                     const std::filesystem::path& folder, bool spatial_antialiasing, bool float_output,
                     bool clamped_projection, std::ostream* stream, int sh_degree, RayRenderMode mode) {
    const DeviceScene model(rows,spatial_antialiasing,false,clamped_projection,sh_degree);
    for (size_t i = 0; i < cameras.size(); ++i) {
        View view{};
        view.camera = cameras[i].camera;
        view.time = cameras[i].time;
        const auto rgb = render_device(model,view,mode);
        if (stream) {
            write_pfm(*stream,view.camera.width,view.camera.height,rgb);
            continue;
        }
        std::ostringstream filename;
        filename << "frame_" << std::setfill('0') << std::setw(6) << i << (float_output ? ".pfm" : ".ppm");
        const auto path = folder/filename.str();
        if (float_output)
            write_pfm(path,view.camera.width,view.camera.height,rgb);
        else
            write_ppm(path,view.camera.width,view.camera.height,rgb);
    }
}

TrainingResult train(const Dataset& dataset, const std::filesystem::path& output, const TrainingOptions& settings) {
    const bool has_depth_scales = dataset.verified_depth_seeds > 0 ||
        std::any_of(dataset.seeds.begin(), dataset.seeds.end(), [](const Seed& seed) {
            return seed.depth_scale > 0.f && std::isfinite(seed.depth_scale);
        });
    if (settings.uses_depth_geometry() && !has_depth_scales)
        throw std::invalid_argument("Depth geometry pruning requires verified depth seeds");
    auto options = settings;
    if (options.resume_checkpoint.empty() && !options.ramped_sh.has_value() && options.sh_start < 0 && !options.dc_only)
        options.ramped_sh = true;
    options.population_recycling |= options.gpu_split_selection;
    options.screen_densification |= options.population_recycling;
    const bool rays = options.renderer != RayRenderMode::splat;
    const bool use_depth = options.depth_supervision || options.visibility_supervision || options.normal_supervision;
    if (rays && (use_depth || options.normal_distortion ||
                 options.gaussian_dropout || options.sh_dropout || options.validated_prune_interval ||
                 options.validated_export_pruning || options.sensitivity_export_pruning ||
                 options.pruning_mode() == PostGrowthPruning::sweep))
        throw std::invalid_argument("Gaussian ray training currently supports geometric, distortion, and online post-growth pruning with RGB supervision. "
                                    "Depth/normal supervision, normal distortion, dropout and sensitivity sweeps require the splat trainer.");
    if (!(options.core_distortion >= 0.f && options.core_distortion <= 1.f) ||
        !(options.core_color_variance >= 0.f && options.core_color_variance <= 1.f) ||
        !(options.ellipsoid_opacity_regularizer >= 0.f && options.ellipsoid_opacity_regularizer <= 1.f) ||
        !(options.ellipsoid_scale_regularizer >= 0.f && options.ellipsoid_scale_regularizer <= 1.f) ||
        ((options.core_distortion || options.core_color_variance || options.ellipsoid_opacity_regularizer ||
          options.ellipsoid_scale_regularizer) && options.renderer != RayRenderMode::ellipsoid))
        throw std::invalid_argument("Ellipsoid regularization weights must be in [0,1] and require the ellipsoid renderer");
    if (options.core_reg_interval < 1 || options.core_reg_interval > 1024)
        throw std::invalid_argument("Core regularization interval must be in [1,1024]");
    if (options.ray_core_size != 0 && options.ray_core_size != 4 &&
        options.ray_core_size != 8 && options.ray_core_size != 16)
        throw std::invalid_argument("Ray core size must be 0 (auto), 4, 8, or 16");
    if (!(options.gaussian_dropout >= 0 && options.gaussian_dropout < 1) ||
        !(options.sh_dropout >= 0 && options.sh_dropout < 1) || options.dropout_steps < 0)
        throw std::invalid_argument("Dropout probabilities must be in [0,1) and the ramp length must be nonnegative");
    if (options.sh_degree < 0 || options.sh_degree > max_sh_degree)
        throw std::invalid_argument("SH degree must be 1, 2, or 3");
    if (options.sh_start < -1 || options.sh_start > 100'000'000)
        throw std::invalid_argument("SH start must be in [0,100000000] or automatic");
    if (!(options.normal_thickness >= 0.f && options.normal_thickness <= 1.f))
        throw std::invalid_argument("Normal-axis thickness must be in [0, 1]");
    if (options.validated_prune_interval < 0)
        throw std::invalid_argument("Source-validated pruning interval must be nonnegative");
    if (!(options.sensitivity_export_pruning >= 0 && options.sensitivity_export_pruning <= 1))
        throw std::invalid_argument("Sensitivity export pruning fraction must be in [0, 1]");
    if (int(options.aggressive_export_pruning)+int(options.validated_export_pruning)+
        int(options.sensitivity_export_pruning > 0) > 1)
        throw std::invalid_argument("Choose one adaptive export pruning mode");
    if (!(options.anisotropy_weight >= 0 && options.anisotropy_weight <= 1) ||
        !(options.effective_rank_weight >= 0 && options.effective_rank_weight <= 1) || options.shape_warmup < 0)
        throw std::invalid_argument("Shape weights must be in [0,1] and warmup nonnegative");
    if (!(options.depth_distortion >= 0 && options.depth_distortion <= 1) ||
        !(options.rgb_distortion >= 0 && options.rgb_distortion <= 1) ||
        !(options.normal_distortion >= 0 && options.normal_distortion <= 1) || options.distortion_warmup < 0)
        throw std::invalid_argument("Distortion weights must be in [0,1] and warmup nonnegative");
    if (!(options.depth_supervision >= 0.f && options.depth_supervision <= 1.f) ||
        !(options.visibility_supervision >= 0.f && options.visibility_supervision <= 1.f) ||
        !(options.normal_supervision >= 0.f && options.normal_supervision <= 1.f))
        throw std::invalid_argument("Depth, visibility and normal supervision weights must be in [0,1]");

    if (options.steps < 1 || options.cap < 1 || options.report < 1 || options.resolution_divisor < 0 ||
        !(options.ssim_weight >= 0 && options.ssim_weight <= 1) ||
        (options.resolution_stages && (options.resolution_divisor || options.resolution_stages < 2 ||
                                      options.resolution_stages > 64)) ||
        (options.ramp_start_divisor && (options.ramp_start_divisor < 2 || options.ramp_start_divisor > 64)) ||
        options.temporal_window < 0 || options.temporal_window > 1'000'000 ||
        (options.temporal_capture_groups && !options.temporal_window) ||
        (options.offload_gaussians && !options.temporal_window) ||
        options.spawning_rounds < 1 || options.spawning_rounds > 64 ||
        ((options.spawning_rounds > 1 || options.neighbor_motion_score) && !options.motion_spawning) ||
        options.opacity_prune_period < 0 ||
        options.adam_cache_mib < 0 || options.adam_cache_mib > 65536 ||
        options.gaussian_cache_mib < 0 || options.gaussian_cache_mib > 65536 ||
        (options.adam_cache_mib && (!options.offload_adam || !options.temporal_window)) ||
        options.densify_from < 1 || options.densify_until < 0 ||
        !(options.densify_growth >= 0 && options.densify_growth <= 1) ||
        !(options.prune_opacity > 0 && options.prune_opacity < 1) ||
        !std::isfinite(options.preview_interval) || options.preview_interval < 0 ||
        !std::isfinite(options.checkpoint_interval) || options.checkpoint_interval < 0 ||
        (options.checkpoint_interval > 0 && !options.write_checkpoint) ||
        (!options.resume_checkpoint.empty() && !options.initial_model.empty()))
        throw std::invalid_argument("Invalid training budget");
    const auto started = Clock::now();
    if (dataset.saved_camera_colors)
        std::cout << "Camera color correction: using gains saved by reconstruction" << std::endl;
    else if (options.color_correction) {
        const auto& fit = dataset.color_fit;
        const auto adjusted = std::count_if(fit.gains.begin(),fit.gains.end(),
                                            [](const Color& gain) { return gain != Color{1,1,1}; });
        std::cout << "Camera color correction: " << fit.fitted << " fit samples, "
                  << fit.validated << " validation samples, " << adjusted << " adjusted cameras" << std::endl;
    }
    std::vector<const View*> train_views;
    std::vector<const View*> held_out;
    size_t max_pixels{};
    for (const auto& view : dataset.views) {
        (view.held_out ? held_out : train_views).push_back(&view);
        max_pixels = std::max(max_pixels, size_t(view.camera.width)*view.camera.height*3);
    }
    if (train_views.empty())
        throw std::invalid_argument("Dataset needs at least one training view");
    if (use_depth && std::none_of(train_views.begin(),train_views.end(),
            [](const View* view) { return !view->depth_path.empty(); }))
        throw std::invalid_argument("Depth supervision requires saved depth maps. Reconstruct with --save-depth 1.");
    DepthTargetCache depth_targets;
    std::size_t depth_target_updates = 0;
    std::optional<PpispTraining> photometric;
    if (options.ppisp)
        photometric.emplace(dataset);
    Checkpoint checkpoint;
    const auto checkpoint_started = Clock::now();
    if (!options.resume_checkpoint.empty())
        checkpoint = load_checkpoint(options.resume_checkpoint,dataset,options,photometric ? photometric->size() : 0);
    const double checkpoint_setup_seconds = options.resume_checkpoint.empty() ? 0. : seconds(checkpoint_started);
    if (options.uses_spectral_resolution() && (options.resolution_divisor || options.resolution_stages))
        throw std::invalid_argument("Choose the Spectral resolution ramp, fixed resolution, or custom ramp stages");
    const auto& native_grid = train_views.front()->camera;
    const bool spectral_ramp = options.uses_spectral_resolution() && std::all_of(train_views.begin(),train_views.end(),
        [&](const View* view) {
            return view->camera.width == native_grid.width && view->camera.height == native_grid.height;
        });
    if (options.uses_spectral_resolution() && !spectral_ramp)
        std::cout << "Using the sampled resolution ramp for mixed training image sizes" << std::endl;
    const Schedule schedule = spectral_ramp
        ? Schedule::spectral(options.steps,train_views,options.spectral_resolution_old_order,options.ramp_fraction,
                             options.ramp_start_divisor)
        : Schedule(options.steps,options.resolution_divisor ? std::vector<std::vector<double>>{{0.}}
                                                            : sample_spectra(dataset), options.ramp_fraction,
                   options.ramp_start_divisor);
    std::optional<SpawningEvidence> evidence;
    if (options.sensitivity_pruning) {
        if (!options.timed_seed_catalogue.empty() && !std::filesystem::is_regular_file(options.timed_seed_catalogue/"studio-support.bin"))
            throw std::invalid_argument("Sensitivity pruning requires a timed catalogue with exported Studio geometry");
        if (!options.opacity_prune_period)
            throw std::invalid_argument("Sensitivity pruning requires periodic opacity pruning");
        options.post_growth_pruning = PostGrowthPruning::sweep;
    }
    if (!options.motion_spawning && !options.timed_seed_catalogue.empty())
        throw std::invalid_argument("A timed seed catalogue requires motion-error spawning");
    if (options.motion_spawning)
        evidence.emplace(dataset,options.neighbor_motion_score,options.timed_seed_catalogue,output,
                         options.resume_checkpoint.parent_path(),
                         options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp);
    if (evidence && evidence->timed_catalogue())
        std::cout << "Using timed matches and online spawning error maps" << std::endl;
    else if (evidence && evidence->timed_pool())
        std::cout << "Using packed timed multi-view tracks and online spawning error maps" << std::endl;
    const bool has_evidence = evidence && evidence->candidates() > 0;
    if (options.spawning_reserve && !has_evidence)
        throw std::invalid_argument("An spawning reserve requires spawning evidence");
    const auto per_round_cap = std::max<std::size_t>(
        1, std::size_t(options.cap) / (5 * std::max<std::size_t>(1, std::size_t(options.spawning_rounds))));
    const auto evidence_reserve_budget = has_evidence
        ? (evidence->verified_pool() ? per_round_cap : std::min(evidence->candidates(), per_round_cap))
        : 0;
    const auto evidence_budget = has_evidence
        ? (evidence->depth_mode() ? std::size_t(options.cap) : evidence_reserve_budget) : 0;
    const bool quadratic = options.quadratic_growth.value_or(true);
    const int grow_interval = quadratic ? quadratic_growth_interval : 100;
    const int grow_start = checkpoint.growth_start ? checkpoint.growth_start : options.densify_from;
    const int densify_until = checkpoint.growth_stop ? checkpoint.growth_stop : options.densify_until
        ? options.densify_until
        : std::clamp(int(std::lround(options.densify_fraction * options.steps)), 1, options.steps);
    const int evidence_step = std::clamp(int(std::lround(options.spawning_fraction * options.steps)), 1, options.steps);
    // Each round refreshes evidence over a separate complete shuffled pass.
    const int evidence_epoch = int(std::min(train_views.size(),std::size_t(evidence_step)));
    const int evidence_end = evidence_step-evidence_step%evidence_epoch;
    std::vector<int> spawning_steps;
    if (has_evidence) {
        if (options.spawning_rounds > evidence_end/evidence_epoch)
            throw std::invalid_argument("Spawning needs one training-view pass per round before the cutoff");
        for (int rounds_left = options.spawning_rounds-1; rounds_left > 0; --rounds_left)
            spawning_steps.push_back(evidence_end-rounds_left*evidence_epoch);
        spawning_steps.push_back(evidence_step);
    }
    const auto setup_start = Clock::now();
    const bool from_seeds = options.initial_model.empty() && options.resume_checkpoint.empty();
    const float frame_interval = options.velocity_constraints
        ? training_frame_interval(dataset) : 0.f;
    const float velocity_minimum_sigma = options.velocity_constraints
        ? minimum_training_sigma(dataset,frame_interval) : 0.f;
    std::optional<SeedInitializer> initializer;
    if (from_seeds || has_evidence)
        initializer.emplace(dataset,options.uses_adaptive_init(),options.normal_thickness);
    std::vector<Gaussian> rows, spawning;
    if (!options.resume_checkpoint.empty()) {
        if (photometric)
            photometric->restore(checkpoint.photometric);
        rows = std::move(checkpoint.rows);
        spawning = std::move(checkpoint.spawning);
        if (evidence) {
            evidence->restore(checkpoint.seed_evidence);
            std::vector<float>().swap(checkpoint.seed_evidence);
            if (!checkpoint.depth_evidence.empty()) {
                evidence->restore_depth_evidence(checkpoint.depth_evidence);
                std::vector<std::uint8_t>().swap(checkpoint.depth_evidence);
            }
        }
        train_views.clear();
        for (const auto index : checkpoint.order)
            train_views.push_back(&dataset.views[index]);
    } else if (options.initial_model.empty()) {
        options.clamped_projection = options.clamped_projection.value_or(true);
        const std::size_t planned_reserve = has_evidence
            ? (options.spawning_reserve ? options.spawning_reserve : evidence_reserve_budget*spawning_steps.size())
            : 0;
        int initial_cap = planned_reserve < std::size_t(options.cap)
            ? std::max(1, int(std::size_t(options.cap) - planned_reserve))
            : 1;
        if (quadratic && options.cap >= 100000)
            initial_cap = std::min(initial_cap, std::max(1, int(std::size_t(options.cap) * 55 / 100)));
        initialize_rows(dataset,*initializer,initial_cap,velocity_minimum_sigma,has_evidence,rows,spawning);
    } else {
        bool inherited_projection{};
        int inherited_degree{};
        rows = load_scene(options.initial_model,nullptr,nullptr,nullptr,&inherited_projection,&inherited_degree);
        if (!options.dc_only && !options.sh_degree) {
            options.sh_degree = inherited_degree;
            options.dc_only = inherited_degree == 0;
        }
        options.clamped_projection = options.clamped_projection.value_or(inherited_projection);
        if (rows.size() > size_t(options.cap))
            throw std::invalid_argument("Initial scene exceeds the Gaussian cap");
    }
    if (rows.empty())
        throw std::invalid_argument("No Gaussian seeds");
    if (options.renderer == RayRenderMode::ellipsoid && options.initial_model.empty() &&
        options.resume_checkpoint.empty()) {
        // Epanechnikov support uses radius = 3.33 * sigma with (1 - r^2) falloff,
        // whose FWHM is 2.355 * sigma vs 1.177 * sigma for a Gaussian; halve initial
        // spatial scales so ellipsoids start with matched spatial footprint.
        const float half_log = std::log(0.5f);
        for (auto* batch : {&rows, &spawning})
            for (auto& row : *batch) {
                row.values[log_scale_x] += half_log;
                row.values[log_scale_y] += half_log;
                row.values[log_scale_z] += half_log;
            }
    }
    if (!options.sh_degree)
        options.sh_degree = options.renderer == RayRenderMode::ellipsoid ? 2 : 1;
    options.sh_degree = std::max(1,options.sh_degree);
    const auto initial_rows = rows.size();
    const auto growth_initial = checkpoint.growth_initial ? checkpoint.growth_initial : initial_rows;
    if (!has_evidence)
        initializer.reset();
    if (options.sh_start < 0) {
        const bool existing_sh = !options.initial_model.empty() &&
            std::any_of(rows.begin(),rows.end(),[&](const Gaussian& row) {
                return std::any_of(row.values+sh_dc+3,row.values+parameters_for_sh(options.sh_degree),[](float x) { return x != 0.f; });
            });
        options.sh_start = 1;
        if (options.ramped_sh.value_or(false) && !existing_sh) {
            options.progressive_sh = options.sh_degree > 1;
            const int half = options.resolution_divisor ? 0 : spectral_ramp
                ? schedule.first_divisor_at_most(2) : schedule.first_width_at_least(.5);
            options.sh_start = half+ramped_sh_interval;
        }
    }
    options.sh_start = options.dc_only ? 0 : std::max(1,options.sh_start);
    if (options.dc_only) options.progressive_sh = false;
    std::array<int,max_sh_degree> sh_steps;
    sh_steps.fill(options.sh_start);
    if (options.progressive_sh) {
        const int native = options.resolution_divisor ? 0 : spectral_ramp
            ? schedule.first_divisor_at_most(1) : schedule.first_width_at_least(1.);
        if (options.resolution_divisor) {
            sh_steps[1] = std::max(native,sh_steps[0])+ramped_sh_interval;
            for (int band = 2; band < options.sh_degree; ++band)
                sh_steps[band] = sh_steps[band-1]+ramped_sh_interval;
        } else {
            const int ramp_end = std::max(std::max(native,sh_steps[0])+(options.sh_degree-1)*ramped_sh_interval,
                                          int(std::lround(double(options.steps)*std::clamp(options.ramp_fraction,0.05f,1.f))));
            for (int band = 1; band < options.sh_degree; ++band)
                sh_steps[band] = sh_steps[0]+int(std::lround(double(band)*double(ramp_end-sh_steps[0])/double(options.sh_degree-1)));
        }
    }
    const auto active_sh_at = [&](int step) {
        if (options.dc_only) return 0;
        return int(std::upper_bound(sh_steps.begin(),sh_steps.begin()+options.sh_degree,step)-sh_steps.begin());
    };
    const auto setup_seconds = checkpoint_setup_seconds+seconds(setup_start);
    const auto fingerprint = options.write_checkpoint ? training_fingerprint(dataset, options) : std::uint64_t{};
    const bool clamped_projection = options.clamped_projection.value();
    const auto requested_reserve = options.spawning_reserve ? options.spawning_reserve
        : has_evidence ? evidence_reserve_budget*spawning_steps.size() : spawning.size();
    const auto reserve = options.resume_checkpoint.empty()
        ? std::min(requested_reserve,size_t(options.cap)-rows.size())
        : size_t(checkpoint.reserve);
    if (options.spawning_reserve)
        std::cout << "Reserved " << reserve << " Gaussian slots for spawning" << std::endl;
    const char* packed_override = std::getenv("BLITZ_PACKED_ADAM");
    const bool fresh = options.resume_checkpoint.empty();
    const bool packed_adam = fresh ? (!packed_override || std::string_view(packed_override) != "0")
                                  : checkpoint.packed_adam;
    if (options.adam_cache_mib && !packed_adam)
        throw std::invalid_argument("Adam page caching requires packed Adam");
    const float scene_extent = options.extent_scaled_rates || options.velocity_constraints ||
        options.renderer == RayRenderMode::ellipsoid ? camera_extent(train_views) : 1.f;
    const VelocityConstraints velocity_constraints = options.velocity_constraints
        ? VelocityConstraints{.15f*scene_extent,2.f*scene_extent,velocity_minimum_sigma}
        : VelocityConstraints{};
    float minimum_width = -std::numeric_limits<float>::infinity();
    if (options.temporal_nyquist) {
        minimum_width = temporal_log_floor(dataset, options.temporal_nyquist_mode, options.temporal_nyquist_scale);
        for (auto* batch : {&rows, &spawning})
            for (auto& row : *batch)
                row.values[log_width] = std::max(row.values[log_width],minimum_width);
        std::cout << "Temporal Nyquist minimum sigma " << std::exp(minimum_width)
                  << " (normalized clip time)" << std::endl;
    }
    if (fresh && options.offload_gaussians && options.temporal_window)
        std::stable_sort(rows.begin(),rows.end(),[](const Gaussian& a, const Gaussian& b) {
            const int ta = temporal_hierarchy_tier(a.values[log_width]);
            const int tb = temporal_hierarchy_tier(b.values[log_width]);
            if (ta != tb)
                return ta < tb;
            return a.values[time] < b.values[time];
        });
    const bool online_pruning = options.pruning_mode() == PostGrowthPruning::online;
    unsigned online_pruning_rounds = checkpoint.online_pruning_rounds;
    auto model = std::make_unique<Population>(rows,packed_adam,minimum_width,options.spatial_antialiasing,
                                              options.spatial_nyquist,options.offload_adam,options.bf16_sh.value_or(true),
                                              options.screen_densification,options.anisotropy_weight || options.effective_rank_weight,
                                              options.observation_clock,clamped_projection,options.sh_start > 1,online_pruning,options.sh_degree,
                                              options.offload_gaussians);
    if (!fresh) {
        model->online_sensitivity.upload(checkpoint.online_sensitivity.data(),checkpoint.online_sensitivity.size());
        std::vector<OnlineSensitivity>().swap(checkpoint.online_sensitivity);
        if (packed_adam) {
            model->packed_moments.upload(checkpoint.packed_moments.data(),checkpoint.packed_moments.size());
            std::vector<unsigned>().swap(checkpoint.packed_moments);
        } else {
            model->first.upload(checkpoint.first.data(),checkpoint.first.size());
            model->second.upload(checkpoint.second.data(),checkpoint.second.size());
        }
        model->observations.upload(checkpoint.observations.data(), checkpoint.observations.size());
        model->scale_observations.upload(checkpoint.scale_observations.data(),checkpoint.scale_observations.size());
        std::vector<unsigned>().swap(checkpoint.scale_observations);
        model->sh_observations.upload(checkpoint.sh_observations.data(),checkpoint.sh_observations.size());
        std::vector<unsigned>().swap(checkpoint.sh_observations);
        model->activity.upload(checkpoint.activity.data(),checkpoint.activity.size());
        std::vector<ObservationActivity>().swap(checkpoint.activity);
        model->screen_gradients.upload(checkpoint.screen_gradients.data(),checkpoint.screen_gradients.size());
        std::vector<ScreenGradient>().swap(checkpoint.screen_gradients);
        if (options.spatial_nyquist) {
            model->scale_floors.upload(checkpoint.scale_floors.data(),checkpoint.scale_floors.size());
            std::vector<float>().swap(checkpoint.scale_floors);
        }
        std::vector<float>().swap(checkpoint.first);
        std::vector<float>().swap(checkpoint.second);
        std::vector<unsigned>().swap(checkpoint.observations);
    }
    if (!fresh && options.offload_gaussians)
        sort_population_by_time(model);
    std::vector<Gaussian>().swap(rows);
    std::optional<AdamPages> pages;
    std::optional<GaussianPages> gaussian_pages;
    std::optional<TemporalWindows> windows;
    if (options.temporal_window)
        windows.emplace(dataset,options.temporal_window,options.temporal_capture_groups);
    const auto init_adam_pages = [&]() {
        size_t free_bytes{}, total_bytes{};
        cuda_check(cudaMemGetInfo(&free_bytes,&total_bytes));
        if (!options.offload_gaussians) {
            const std::size_t est_bytes = std::size_t(options.cap) * 140;
            if (total_bytes > 0 && est_bytes > (free_bytes * 9) / 10) {
                std::cerr << "Warning: Gaussian cap (" << options.cap << ", ~"
                          << (est_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB est. without Gaussian offloading) may OOM with "
                          << (free_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB free VRAM ("
                          << (total_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB total)." << std::endl;
            }
        }
        const size_t headroom = 1024ull * 1024 * 1024;
        const size_t share = model->host_gaussians ? 3 : 2;
        const size_t dynamic_vram = free_bytes > headroom
            ? std::min(free_bytes - headroom, free_bytes / share) : free_bytes / 4;
        const size_t max_needed = size_t(options.cap) * size_t(model->fields()) * sizeof(unsigned);
        const size_t budget = options.adam_cache_mib > 0
            ? size_t(options.adam_cache_mib) * 1024 * 1024
            : std::min(dynamic_vram, max_needed);
        if (budget)
            pages.emplace(options.cap,budget,model->fields());
    };
    const auto init_gaussian_pages = [&]() {
        size_t free_bytes{}, total_bytes{};
        cuda_check(cudaMemGetInfo(&free_bytes,&total_bytes));
        if (!options.offload_adam) {
            const std::size_t est_bytes = std::size_t(options.cap) * 220;
            if (total_bytes > 0 && est_bytes > (free_bytes * 9) / 10) {
                std::cerr << "Warning: Gaussian cap (" << options.cap << ", ~"
                          << (est_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB est. without Adam offloading) may OOM with "
                          << (free_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB free VRAM ("
                          << (total_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB total)." << std::endl;
            }
        }
        const size_t count = model->count;
        std::vector<float> centers(count), widths(count);
        if (count) {
            cuda_check(cudaMemcpy(centers.data(),model->values.get()+time*count,count*sizeof(float),cudaMemcpyDeviceToHost));
            cuda_check(cudaMemcpy(widths.data(),model->values.get()+log_width*count,count*sizeof(float),cudaMemcpyDeviceToHost));
        }
        float maximum_width = 0.f;
        for (const float width : widths)
            maximum_width = std::max(maximum_width,std::exp(std::clamp(width,-16.f,8.f)));
        const float cutoff_radius = std::sqrt(2.f*std::log(255.f/std::max(.001f,1.f-options.gaussian_dropout)));
        const float radius = cutoff_radius*maximum_width;
        size_t maximum_active = 0;
        for (size_t i = 0; i < windows->count(); ++i) {
            const auto& span = windows->at(int(i));
            const auto first = std::lower_bound(centers.begin(),centers.end(),span.start()-radius);
            const auto last = std::upper_bound(centers.begin(),centers.end(),span.end()+radius);
            maximum_active = std::max(maximum_active,size_t(last-first));
        }
        const int value_fields = model->appearance.get() ? int(sh_dc) : model->fields();
        const int appearance_fields = model->appearance.get() ? model->fields()-sh_dc : 0;
        const size_t row_bytes = size_t(value_fields)*sizeof(float)+size_t(appearance_fields)*sizeof(unsigned short);
        const size_t planned_rows = count ? std::min<size_t>(options.cap,
            (maximum_active+2*adam_page_rows)*size_t(options.cap)/count+adam_page_rows) : 0;
        const size_t planned_pages = (planned_rows+adam_page_rows-1)/adam_page_rows;
        const size_t headroom = 1024ull * 1024 * 1024;
        const size_t dynamic_vram = free_bytes > headroom
            ? std::min(free_bytes - headroom, free_bytes / 2) : free_bytes / 4;
        const size_t user_cap = options.gaussian_cache_mib > 0
            ? size_t(options.gaussian_cache_mib) * 1024 * 1024 : dynamic_vram;
        const size_t budget = std::min({user_cap, dynamic_vram, planned_pages * adam_page_rows * row_bytes});
        gaussian_pages.emplace(options.cap,budget,value_fields,appearance_fields);
    };
    if (options.adam_cache_mib || (options.offload_adam && options.temporal_window && packed_adam))
        init_adam_pages();
    if (options.offload_gaussians)
        init_gaussian_pages();
    const size_t distinct_timestamps = [&] {
        std::vector<float> ts;
        ts.reserve(train_views.size());
        for (const auto* v : train_views)
            ts.push_back(v->time);
        std::sort(ts.begin(), ts.end());
        ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
        return ts.size();
    }();
    const auto* auto_offload_env = std::getenv("BLITZ_AUTO_OFFLOAD");
    const bool auto_offload_allowed = !options.offload_gaussians && !options.offload_adam &&
        packed_adam && distinct_timestamps >= 16 &&
        (auto_offload_env && std::string_view(auto_offload_env) == "1");
    const auto maybe_promote_offload = [&](int at_step, size_t next_view_index, bool before_growth = false) {
        if (!auto_offload_allowed || model->host_gaussians || model->host_moments || gaussian_pages || pages)
            return;
        size_t free_bytes{}, total_bytes{};
        if (cudaMemGetInfo(&free_bytes,&total_bytes) != cudaSuccess)
            return;
        const size_t resident_bytes = model->gaussian_bytes() + model->adam_moment_bytes();
        const bool vram_pressure = model->count >= 500'000 &&
            (free_bytes < 1536ull * 1024 * 1024 || resident_bytes > free_bytes ||
             (before_growth && free_bytes < resident_bytes + 1024ull * 1024 * 1024));
        if (!vram_pressure)
            return;
        cuda_check(cudaDeviceSynchronize());
        migrate_population_by_time(model, /*offload_adam=*/true, /*offload_gaussians=*/true);
        const int auto_window = options.temporal_window
            ? options.temporal_window
            : std::clamp(int(distinct_timestamps / 16), 24, 48);
        if (!windows)
            windows.emplace(dataset, auto_window, options.temporal_capture_groups);
        init_adam_pages();
        init_gaussian_pages();
        if (at_step > 0 && next_view_index < train_views.size()) {
            std::stable_sort(train_views.begin() + std::ptrdiff_t(next_view_index), train_views.end(),
                [&](const View* a, const View* b) { return windows->for_view(*a) < windows->for_view(*b); });
        }
        std::cout << "Auto-promoted to paged temporal offload"
                  << (at_step > 0 ? " at step " + std::to_string(at_step) : "")
                  << " (" << model->count << " Gaussians, window=" << auto_window
                  << " frames, gaussian_cache=" << (gaussian_pages ? gaussian_pages->bytes() / (1024*1024) : 0)
                  << " MiB, adam_cache=" << (pages ? pages->bytes() / (1024*1024) : 0)
                  << " MiB)" << std::endl;
    };
    maybe_promote_offload(0, 0);
    DeviceBuffer<ClusterBounds> cluster_bounds(0);
    const auto refresh_clusters = [&](bool reorder_morton) {
        if (model->count < 4096) {
            if (cluster_bounds.size())
                cluster_bounds = DeviceBuffer<ClusterBounds>(0);
            return;
        }
        if (reorder_morton && !model->host_gaussians)
            sort_population_morton_4d(model);
        const size_t needed = (model->count + cluster_size - 1) / cluster_size;
        if (cluster_bounds.size() < needed)
            cluster_bounds = DeviceBuffer<ClusterBounds>(needed);
        const float spatial_margin = (model->host_gaussians ? 0.08f : 0.05f) * scene_extent;
        const float temporal_margin = model->host_gaussians ? 0.04f : 0.02f;
        const int* row_order = (model->host_gaussians && gaussian_pages) ? gaussian_pages->row_indices() : nullptr;
        cuda_check(build_cluster_bounds(model->values.get(), model->count, cluster_bounds.get(),
                                        spatial_margin, temporal_margin, nullptr, row_order));
    };
    refresh_clusters(true);
    DeviceBuffer<float> rates(model->fields()), rgb(max_pixels), truth(0), loss(1);
    std::optional<GaussianRayTrainer> ray_trainer;
    if (rays)
        ray_trainer.emplace();
    const auto float_scratch = [&] {
        if (!truth.get())
            truth = DeviceBuffer<float>(max_pixels);
        return truth.get();
    };
    DeviceBuffer<float> evidence_rgb(photometric && has_evidence ? max_pixels : 0);
    TargetCache targets(train_views);
    ValidityCache validity_cache;
    std::optional<DepthGeometrySupport> depth_support;
    if (options.sensitivity_pruning)
        depth_support.emplace(dataset,options.timed_seed_catalogue.empty()
            ? std::filesystem::path{} : options.timed_seed_catalogue/"studio-support.bin");
    else if (options.uses_depth_geometry())
        depth_support.emplace(dataset);
    const auto geometry = depth_support ? depth_support->guard() : DepthGeometryGuard{};
    size_t geometry_recycled = 0, geometry_retired = 0, export_oversized = 0;
    const auto geometry_reasons = [&] {
        return geometry.sorted_cells
            ? pruning_reasons(*model,invisible_logit,nullptr,0,nullptr,0,geometry)
            : std::vector<unsigned char>{};
    };
    const bool validated_training = options.validated_prune_interval > 0;
    const int first_prune_step = std::max(grow_start,std::min(1000,options.validated_prune_interval));
    DeviceBuffer<float> pruning_loss(validated_training ? 1 : 0);
    size_t training_pruning_events = 0, training_pruned = 0;
    DeviceBuffer<unsigned> opacity_pruning_counts(options.opacity_prune_period ? 2 : 0);
    size_t opacity_pruning_events = 0, opacity_pruned = 0, opacity_pruning_compactions = 0;
    double opacity_pruning_seconds = 0.;
    size_t sweep_events = 0, sweep_pruned = 0;
    double training_pruning_seconds = 0., sweep_seconds = 0.;
    const int post_start = std::max(densify_until,
        spawning_steps.empty() ? (spawning.empty() ? 0 : schedule.cutoff()+1) : spawning_steps.back());
    const auto sweep_schedule = options.pruning_mode() == PostGrowthPruning::sweep
        ? post_growth_sweeps(post_start,options.steps,options.sensitivity_pruning ? options.opacity_prune_period : 100)
        : std::map<int,float>{};
    std::map<int,float> online_schedule;
    if (online_pruning) {
        for (const auto& [s,f] : post_growth_sweeps(post_start,options.steps,
                options.opacity_prune_period > 0 ? options.opacity_prune_period : 100))
            if (f > 0.f && s > post_start && s < options.steps)
                online_schedule.emplace(s,f);
        if (online_schedule.empty()) {
            for (int r = 1; r <= int(online_pruning_round_limit); ++r) {
                const int s = post_start + r*online_pruning_period;
                if (s < options.steps)
                    online_schedule.emplace(s, r == 1 ? .10f : .08f);
            }
        }
    }
    if (options.sensitivity_pruning) {
        std::cout << "Sensitivity pruning: opacity " << options.prune_opacity << " every "
                  << options.opacity_prune_period << " steps, geometry support and full-view sweeps";
        for (const auto& [step,fraction] : sweep_schedule)
            std::cout << " (" << step << ": " << 100*fraction << "%)";
        std::cout << std::endl;
    }
    const auto sensitivity_sweep = [&](const std::vector<Gaussian>& rows, float fraction, size_t& views) {
        DeviceBuffer<PruningSensitivity> scores(model->count);
        scores.clear();
        for (const auto* view : train_views) {
            const auto mask = options.sensitivity_pruning ? RgbValidity{} : validity_cache.get(*view,view->camera);
            if (mask.pixels && !(mask.inverse_rgb > 0.f))
                continue;
            cuda_check(raster_pruning_sensitivity(model->values.get(),model->count,model->camera_for(view->camera),
                view->time,rgb.get(),scores.get(),mask,model->spatial_antialiasing,model->appearance.get(),
                model->directional_sh(),model->render_degree()));
            ++views;
        }
        if (!views)
            return SensitivityRanking{};
        if (options.sensitivity_pruning) {
            DeviceBuffer<unsigned char> support(model->count);
            cuda_check(classify_geometry_support(model->values.get(),model->count,geometry,support.get()));
            const auto supported = support.download();
            const float opacity_cutoff = std::log(options.prune_opacity/(1.f-options.prune_opacity));
            return rank_sensitivity(dataset,rows,scores.download(),fraction,opacity_cutoff,geometry_reasons(),&supported);
        }
        return rank_sensitivity(dataset,rows,scores.download(),fraction,invisible_logit,geometry_reasons());
    };
    const auto camera_positions = options.near_camera_pruning || validated_training ||
                                  options.aggressive_export_pruning || options.validated_export_pruning
        ? training_camera_positions(train_views,clamped_projection) : std::vector<TrainingCameraPosition>{};
    const auto growth_camera_count = options.near_camera_pruning ? camera_positions.size() : 0;
    DeviceBuffer<TrainingCameraPosition> prune_cameras(camera_positions.size());
    if (!camera_positions.empty())
        prune_cameras.upload(camera_positions.data(),camera_positions.size());
    std::optional<LearningRateProfile> learning_rates;
    if (!options.learning_rates.empty())
        learning_rates.emplace(options.learning_rates);
    ParameterRates lr;
    lr.fill(.002f);
    lr[x] = lr[y] = lr[z] = .00016f;
    lr[vx] = lr[vy] = lr[vz] = .00016f;
    lr[time] = .000016f;
    lr[opacity_logit] = .025f;
    if ((options.extent_scaled_rates && !options.legacy_extent_schedule) || options.ramped_sh.value_or(false)) {
        std::fill_n(lr.begin()+sh_dc,3,.0025f);
        std::fill(lr.begin()+sh_dc+3,lr.end(),.000125f);
    }
    const bool ramp_rates = options.extent_scaled_rates && !options.resolution_divisor;
    const int rate_hold = ramp_rates
        ? std::max(spectral_ramp ? schedule.first_divisor_at_most(1)
                   : schedule.at(1).width < 1 ? schedule.cutoff() : 0,
                   spawning_steps.empty() ? 0 : spawning_steps.back())
        : 0;
    const int rate_decay_steps = options.legacy_extent_schedule ? 5000 : std::max(5000, options.steps - rate_hold);
    const auto rate_step = [rate_hold](int step) {
        return rate_hold ? std::max(1,step-rate_hold+1) : step;
    };
    if (options.extent_scaled_rates)
        apply_extent_scaled_rates(lr,rate_step(checkpoint.completed),scene_extent,rate_decay_steps);
    rates.upload(lr.data(),model->fields());
    std::mt19937 rng = options.resume_checkpoint.empty() ? std::mt19937(0) : checkpoint.rng;
    int completed = checkpoint.completed;
    model->active_sh_degree = active_sh_at(std::max(1,completed));
    size_t densified = checkpoint.densified, spawned = checkpoint.spawned;
    const float prune_opacity = options.population_recycling && options.prune_opacity == TrainingOptions{}.prune_opacity
        ? 1.f/255.f : options.prune_opacity;
    const float prune_logit = std::log(prune_opacity/(1.f-prune_opacity));
    RecyclingGrowth recycling_growth;
    if (options.gpu_split_selection)
        recycling_growth.device_sampler.emplace();
    auto spawning_round = std::size_t(std::upper_bound(spawning_steps.begin(),spawning_steps.end(),completed)
                                      -spawning_steps.begin());
    const auto optimization = Clock::now();
    std::optional<TrainingFootprints> footprints;
    if (options.spatial_nyquist) {
        footprints.emplace(train_views,clamped_projection);
        if (fresh)
            footprints->refresh(*model, options.spatial_nyquist_scale);
    }
    auto interval = optimization;
    int interval_steps = 0;
    auto last_preview = optimization;
    auto last_checkpoint = optimization;
    auto publish_checkpoint = [&] {
        try {
            if (gaussian_pages)
                gaussian_pages->flush(model->values.get(),model->appearance.get());
            if (pages)
                pages->flush(model->packed_moments.get());
            std::cout << "Saving training checkpoint" << std::endl;
            save_checkpoint(output, dataset, options, *model, spawning, train_views, rng, completed,
                            densified,spawned,reserve,fingerprint,evidence ? &*evidence : nullptr,
                            photometric ? &*photometric : nullptr,online_pruning_rounds,growth_initial,grow_start,densify_until);
            std::cout << "Checkpoint saved at iteration " << completed << std::endl;
        } catch (const std::exception& error) {
            std::cerr << "Training checkpoint unavailable: " << error.what() << std::endl;
            std::error_code ignored;
            std::filesystem::remove(output / "training.ckpt.pending", ignored);
        }
        last_checkpoint = Clock::now();
    };
    const View* preview_source = train_views.front();
    auto preview_request = options.control;
    if (!preview_request.empty())
        preview_request += L".view";
    const int dropout_steps = options.dropout_steps ? options.dropout_steps : options.steps;
    const auto dropout_threshold = [](float probability) {
        return unsigned(std::ldexp(double(probability),32));
    };
    std::vector<std::array<int,4>> resolution_events;
    if (spectral_ramp)
        for (int divisor = schedule.at(1).divisor; divisor >= 1; --divisor) {
            const int iteration = schedule.first_divisor_at_most(divisor);
            if (schedule.at(iteration).divisor == divisor) {
                const auto camera = rounded_scaled_camera(native_grid,divisor);
                resolution_events.push_back({iteration,divisor,camera.width,camera.height});
            }
        }
    int observed_divisor = 0;
    int core_regularized_updates = 0;
    auto last_view_poll = Clock::now() - std::chrono::seconds(1);
    std::filesystem::file_time_type last_request_time{};
    const auto preview_down = options.preview_interval > 0 ? rig_down_axis(dataset.views) : CameraAxis{};
    auto service_preview = [&](bool force, bool refresh_model) {
        if (options.preview_interval <= 0 || (!force && seconds(last_view_poll) < .033)) return;
        last_view_poll = Clock::now();
        std::error_code error;
        const auto stamp = preview_request.empty() ? last_request_time :
            std::filesystem::last_write_time(preview_request, error);
        const bool changed = !error && stamp != last_request_time;
        if (!force && !changed && !(refresh_model && seconds(last_preview) >= options.preview_interval)) return;
        if (changed) last_request_time = stamp;
        View preview_view;
        preview_view.camera = preview_source->camera;
        preview_view.time = preview_source->time;
        if (!preview_request.empty()) {
            std::size_t index{};
            std::ifstream request(preview_request);
            if (request >> index && index < dataset.views.size()) {
                preview_view.camera = dataset.views[index].camera;
                preview_view.time = dataset.views[index].time;
                double time, yaw, pitch, distance, roll, x, y, z;
                if (request >> time >> yaw >> pitch >> distance >> roll >> x >> y >> z && distance >= 0) {
                    preview_view.time = float(std::clamp(time,0.,1.));
                    preview_view.camera = move_camera(roll_camera(orbit_camera(preview_view.camera,
                        yaw,pitch,distance,preview_down),roll),x,y,z);
                    double fov{};
                    if (request >> fov && fov >= 10. && fov <= 150.) set_vertical_fov(preview_view.camera,fov);
                }
            }
        }
        const int divisor = std::max(1, (std::max(preview_view.camera.width,preview_view.camera.height)+959)/960);
        preview_view.camera = scaled_camera(preview_view.camera,divisor);
        if (gaussian_pages)
            gaussian_pages->flush(model->values.get(),model->appearance.get());
        const auto pending = output / "live-preview.pending";
        const auto published = output / "live-preview.ppm";
        const auto preview_started = Clock::now();
        try {
            write_ppm(pending, preview_view.camera.width, preview_view.camera.height,
                      render_device(*model, preview_view, options.renderer));
            if (!MoveFileExW(pending.c_str(), published.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                std::error_code ignored;
                std::filesystem::remove(pending, ignored);
            }
        } catch (const std::exception& error) {
            std::cerr << "Live preview unavailable: " << error.what() << std::endl;
            std::error_code ignored;
            std::filesystem::remove(pending, ignored);
        }
        if (seconds(preview_started) > 0.5)
            std::cout << "[preview] " << seconds(preview_started) << "s" << std::endl;
        last_preview = Clock::now();
    };
    const int first_update = completed + 1;
    for (int step = first_update; step <= options.steps && await_control(options.control, [&] { service_preview(false,false); }); ++step) {
        const auto index = (step-1)%train_views.size();
        if (!index) {
            if (windows)
                windows->shuffle(train_views,rng);
            else
                std::shuffle(train_views.begin(),train_views.end(),rng);
        }
        const auto& view = *train_views[index];
        const auto phase = schedule.at(step);
        const int divisor = options.resolution_divisor ? options.resolution_divisor : phase.divisor;
        auto camera = spectral_ramp ? rounded_scaled_camera(view.camera,divisor)
            : options.resolution_stages ? ramp_camera(view.camera,phase.width,options.resolution_stages)
                                         : scaled_camera(view.camera,divisor);
        if (spectral_ramp && observed_divisor != divisor) {
            observed_divisor = divisor;
            std::cout << "Spectral ramp at " << step << " divisor " << divisor << " ("
                      << camera.width << 'x' << camera.height << ')' << std::endl;
        }
        camera.clamped_projection = clamped_projection;
        const int next_spawning = spawning_round < spawning_steps.size() ? spawning_steps[spawning_round] : 0;
        const auto evidence_neighbors_at = [&](int s, const View& candidate) {
            if (!has_evidence)
                return MotionNeighbors{};
            const auto it = std::lower_bound(spawning_steps.begin() + std::ptrdiff_t(spawning_round),
                                             spawning_steps.end(), s);
            if (it == spawning_steps.end())
                return MotionNeighbors{};
            const int round_target = *it;
            const int round_sample_end = round_target - round_target % evidence_epoch;
            const int round_observe_end = evidence->depth_mode() ? round_target : round_sample_end;
            return (s > round_sample_end - evidence_epoch && s <= round_observe_end)
                ? evidence->neighbors(candidate) : MotionNeighbors{};
        };
        const auto adjacent = evidence_neighbors_at(step, view);
        const bool insert = step == next_spawning;
        if (adjacent.previous)
            targets.prefetch(*adjacent.previous);
        if (adjacent.following)
            targets.prefetch(*adjacent.following);
        const auto* pixels = targets.get(view, adjacent.previous, adjacent.following);
        const auto validity = validity_cache.get(view,camera);
        const auto next_end = std::min(train_views.size(),index+1+targets.lookahead());
        for (auto next = index+1; next < next_end && step+int(next-index) <= options.steps; ++next) {
            const int future_step = step+int(next-index);
            targets.prefetch(*train_views[next]);
            if (const auto future_adjacent = evidence_neighbors_at(future_step, *train_views[next])) {
                if (future_adjacent.previous)
                    targets.prefetch(*future_adjacent.previous);
                if (future_adjacent.following)
                    targets.prefetch(*future_adjacent.following);
            }
        }
        if (learning_rates) {
            cuda_check(set_adam_rates(rates.get(),learning_rates->at(step),model->fields()));
        } else if (options.extent_scaled_rates) {
            const int decay_step = rate_step(step);
            if (decay_step > rate_step(step-1) && decay_step <= rate_decay_steps) {
                apply_extent_scaled_rates(lr,decay_step,scene_extent,rate_decay_steps);
                cuda_check(set_adam_rates(rates.get(),lr,model->fields()));
            }
        } else if (phase.decay_step) {
            const float progress = float(phase.decay_step)/std::max(1, options.steps-schedule.cutoff()-1);
            const float scale = std::pow(.01f, progress);
            lr[x] = lr[y] = lr[z] = .00016f*scale;
            lr[time] = .000016f*scale;
            cuda_check(set_adam_rates(rates.get(),lr,model->fields()));
        }
        const auto online_step = online_schedule.find(step);
        const bool online_round = online_pruning && online_step != online_schedule.end() &&
            online_pruning_rounds < online_pruning_round_limit;
        const bool grow = step >= grow_start && step <= densify_until &&
            (quadratic ? ((step-grow_start)%grow_interval == 0 || step == densify_until) : step%grow_interval == 0) &&
            (quadratic || !(online_round && step == densify_until));
        const bool report = step == 1 || step%options.report == 0 || step == options.steps;
        const bool use_bytes = options.ssim_weight > 0 && camera.width == view.camera.width &&
                               camera.height == view.camera.height;
        if (!use_bytes)
            cuda_check(rgb_target(pixels,view.camera,float_scratch(),camera,nullptr,spectral_ramp));
        model->active_sh_degree = active_sh_at(step);
        auto adam = model->adam();
        adam.cluster_bounds = (cluster_bounds.size() >= (model->count + cluster_size - 1) / cluster_size)
            ? cluster_bounds.get() : nullptr;
        adam.velocity_constraints = velocity_constraints;
        adam.velocity_constraints.full_resolution = camera.width == view.camera.width && camera.height == view.camera.height;
        if (options.velocity_constraints) {
            // Apply a global first-moment correction for damping, even on unobserved rows.
            adam.velocity_constraints.damping_rate_scale = float(1./(30.*(1.-std::pow(.9,step))));
        }
        if (options.gaussian_dropout || options.sh_dropout) {
            const float progress = std::min(1.f,float(step)/dropout_steps);
            const float gaussian = options.gaussian_dropout*progress;
            adam.dropout = {dropout_threshold(gaussian),
                            step < dropout_steps ? dropout_threshold(options.sh_dropout) : 0u,
                            unsigned(step),1.f/(1.f-gaussian)};
        }
        if (adam.activity) {
            adam.iteration = unsigned(step);
            adam.activity_bias = float(-std::expm1(double(step)*std::log(.99)));
        }
        adam.shape_phase = unsigned(step)&7;
        if (adam.scale_observations) {
            constexpr size_t slice = 1024, tile = 8*slice;
            const auto tail = model->count%tile;
            const auto start = adam.shape_phase*slice;
            const auto sampled = model->count/tile*slice +
                (tail > start ? std::min(slice,tail-start) : 0);
            const float ramp = std::min(1.f,float(step)/std::max(1,options.shape_warmup));
            const float factor = ramp/std::max<size_t>(1,sampled);
            adam.anisotropy = options.anisotropy_weight*factor;
            adam.effective_rank = options.effective_rank_weight*factor;
        }
        if (step < grow_start-grow_interval+1 || step > densify_until)
            adam.screen_gradients = nullptr;
        if (step <= post_start || online_pruning_rounds >= online_pruning_round_limit)
            adam.online_sensitivity = nullptr;
        if (gaussian_pages) {
            const int window = windows->for_view(view);
            const auto& span = windows->at(window);
            gaussian_pages->use(adam,model->count,window,span.start(),span.end());
        }
        if (pages) {
            const int window = windows->for_view(view);
            const auto& span = windows->at(window);
            pages->use(adam,model->count,window,span.start(),span.end());
        }
        if ((gaussian_pages || pages) && windows && index + 1 < train_views.size()) {
            const int current_window = windows->for_view(view);
            const int next_window = windows->for_view(*train_views[index + 1]);
            if (next_window != current_window) {
                const auto& next_span = windows->at(next_window);
                if (gaussian_pages)
                    gaussian_pages->prefetch_scores(adam, model->count, next_window, next_span.start(), next_span.end());
                if (pages)
                    pages->prefetch_scores(adam, model->count, next_window, next_span.start(), next_span.end());
            }
        }
        const auto photo = photometric ? photometric->begin(view) : PpispStep{};
        const float distortion_ramp = std::min(1.f,float(step)/std::max(1,options.distortion_warmup));
        const DistortionWeights distortion{options.depth_distortion*distortion_ramp,
                                            options.rgb_distortion*distortion_ramp,options.normal_distortion*distortion_ramp};
        DepthSupervision depth_supervision;
        if (use_depth && !view.depth_path.empty()) {
            depth_supervision = {depth_targets.get(view,camera),options.depth_supervision,options.visibility_supervision,
                                 options.normal_supervision,options.gaussian_normal_supervision};
            ++depth_target_updates;
        }
        const bool sync_train = ray_trainer || report || grow || model->host_moments || model->host_gaussians || photometric;
        NeighborTargets neighbor_targets{};
        if (adjacent && sync_train)
            neighbor_targets = targets.stage_neighbors(adjacent.previous, adjacent.following, &view);
        if (ray_trainer) {
            const bool core_reg_step = (step-1)%options.core_reg_interval == 0;
            const float core_distortion = core_reg_step
                ? options.core_distortion*options.core_reg_interval/scene_extent : 0.f;
            const float core_variance = core_reg_step && step >= 2*options.steps/3
                ? options.core_color_variance*options.core_reg_interval : 0.f;
            if (core_distortion || core_variance)
                ++core_regularized_updates;
            const int step_core_size = step_ray_core_size(
                step, options.steps, options.resolved_ray_core_size(), options.uses_ray_core_ramp(), options.ramp_fraction);
            ray_trainer->step(adam,rates.get(),model->count,camera,view.time,options.renderer,
                use_bytes ? nullptr : truth.get(),use_bytes ? pixels : nullptr,options.ssim_weight,validity,
                photometric ? &photo : nullptr,options.spatial_antialiasing,rgb.get(),
                grow ? model->gradient.get() : nullptr,report ? loss.get() : nullptr,
                core_distortion,core_variance,
                options.ellipsoid_opacity_regularizer,
                step < densify_until ? options.ellipsoid_scale_regularizer/scene_extent : 0.f,
                step_core_size,distortion);
        } else {
            cuda_check(raster_train(adam,rates.get(),model->count,camera,view.time,
                use_bytes ? nullptr : truth.get(), rgb.get(), grow ? model->gradient.get() : nullptr, report ? loss.get() : nullptr,
                nullptr,options.ssim_weight,options.spatial_antialiasing,GradientOutput::position,
                photometric ? &photo : nullptr,
                sync_train ? TrainingSubmit::synchronous : TrainingSubmit::queued,
                distortion,validity,use_bytes ? pixels : nullptr,depth_supervision));
        }
        if (adjacent) {
            if (!sync_train)
                neighbor_targets = targets.stage_neighbors(adjacent.previous, adjacent.following, &view);
            const float* observed_rgb = rgb.get();
            if (photometric) {
                cuda_check(ppisp_apply(photo,rgb.get(),evidence_rgb.get(),camera.width,camera.height,nullptr));
                observed_rgb = evidence_rgb.get();
            }
            targets.wait_neighbors();
            evidence->observe(view,camera,neighbor_targets,use_bytes ? nullptr : truth.get(),observed_rgb,
                              validity.pixels,spectral_ramp,next_spawning,use_bytes ? pixels : nullptr);
            targets.record_neighbors_used();
        }
        if (photometric)
            photometric->update(photo,step);
        const auto topology_before = densified + spawned;
        const bool validate_removal = validated_training && step >= first_prune_step && step <= densify_until &&
            (step-first_prune_step)%options.validated_prune_interval == 0;
        const auto sweep_step = sweep_schedule.find(step);
        bool pages_flushed = false;
        const auto flush_pages = [&] {
            if (!pages_flushed) {
                if (gaussian_pages)
                    gaussian_pages->flush(model->values.get(),model->appearance.get());
                if (pages)
                    pages->flush(model->packed_moments.get());
                pages_flushed = true;
            }
        };
        if (grow || insert || validate_removal || online_round || sweep_step != sweep_schedule.end() ||
            (!has_evidence && phase.spawn && !spawning.empty()))
            flush_pages();
        size_t retired_this_step = 0;
        if (validate_removal) {
            const auto pruning_started = Clock::now();
            const auto reasons = pruning_reasons(*model,prune_logit,prune_cameras.get(),camera_positions.size(),
                                                model->activity.get(),unsigned(step),geometry);
            const auto validation = validate_prune_candidates(*model,reasons,train_views,targets,validity_cache,
                photometric ? &*photometric : nullptr,rgb.get(),photometric ? float_scratch() : nullptr,pruning_loss,
                (step-first_prune_step)/options.validated_prune_interval);
            ++training_pruning_events;
            retired_this_step = validation.retired.size();
            if (retired_this_step) {
                DeviceBuffer<unsigned> retired(retired_this_step);
                retired.upload(validation.retired.data(),retired_this_step);
                cuda_check(retire_pruned_rows(model->adam(),model->count,retired.get(),retired_this_step));
                cuda_check(cudaStreamSynchronize(nullptr));
                training_pruned += retired_this_step;
            }
            training_pruning_seconds += seconds(pruning_started);
            std::cout << "Source-validated training pruning at " << step << " retired " << retired_this_step
                      << " of " << validation.candidates << " candidates in " << validation.trials
                      << " trials" << std::endl;
        }
        if (grow) {
            maybe_promote_offload(step, index + 1, true);
            const auto before = model->count;
            const size_t remaining_reserve = (has_evidence && spawning_round < spawning_steps.size())
                ? reserve * (spawning_steps.size() - spawning_round) / spawning_steps.size()
                : 0;
            const size_t grow_cap = size_t(options.cap) > remaining_reserve
                ? size_t(options.cap) - remaining_reserve
                : 0;
            const size_t target = quadratic ? quadratic_population_target(growth_initial, grow_cap,
                quadratic_growth_progress(step,grow_start,densify_until)) : grow_cap;
            densified += modify_population(model, target, nullptr, options.densify_growth, prune_logit,
                                            prune_cameras.get(), growth_camera_count,step,validated_training,geometry,
                                            geometry_recycled,options.population_recycling ? &recycling_growth : nullptr, {}, quadratic);
            if (model->count < before)
                retired_this_step += before-model->count;
            model->screen_gradients.clear();
        }
        if (insert) {
            std::vector<Gaussian> additions;
            if (evidence->depth_mode()) {
                auto prepare = [&](std::size_t budget) {
                    const auto seeds = evidence->choose_depth_seeds(
                        budget, frame_interval, velocity_minimum_sigma, step,
                        options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp,
                        options.spawning_timestamp_fraction);
                    std::vector<Gaussian> result;
                    result.reserve(seeds.size());
                    const float half_log = std::log(0.5f);
                    for (const auto& seed : seeds) {
                        auto row = initializer->make(seed, velocity_minimum_sigma);
                        row.values[log_width] = std::max(row.values[log_width], minimum_width);
                        if (options.renderer == RayRenderMode::ellipsoid) {
                            row.values[log_scale_x] += half_log;
                            row.values[log_scale_y] += half_log;
                            row.values[log_scale_z] += half_log;
                        }
                        result.push_back(row);
                    }
                    return result;
                };
                ++spawning_round;
                const auto remaining = reserve*(spawning_steps.size()-spawning_round)/spawning_steps.size();
                const auto usable_cap = options.cap - remaining;
                std::size_t inserted = 0;
                if (evidence->verified_pool()) {
                    inserted = modify_population(model, usable_cap, nullptr, options.densify_growth, prune_logit,
                        prune_cameras.get(), growth_camera_count, step, validated_training, geometry, geometry_recycled,
                        nullptr, [&](std::size_t room, std::size_t recyclable) {
                            return prepare(recyclable + room);
                        });
                } else {
                    additions = prepare(evidence_budget);
                    if (!additions.empty())
                        inserted = modify_population(model, usable_cap, &additions, options.densify_growth, prune_logit,
                            prune_cameras.get(), growth_camera_count, step, validated_training, geometry, geometry_recycled);
                }
                spawned += inserted;
                std::cout << "Spawning round " << spawning_round << '/' << spawning_steps.size()
                          << " at iteration " << step << " inserted " << inserted << " Gaussians" << std::endl;
                if (spawning_round < spawning_steps.size())
                    evidence->next_depth_round(inserted);
                else
                    initializer.reset();
            } else {
                auto scores = evidence->download();
                auto selected = evidence->choose(scores,evidence_budget);
                additions.reserve(selected.size());
                for (const auto index : selected) {
                    auto row = initializer->make(evidence->seed(index));
                    row.values[log_width] = std::max(row.values[log_width],minimum_width);
                    additions.push_back(row);
                }
                ++spawning_round;
                const auto remaining = reserve*(spawning_steps.size()-spawning_round)/spawning_steps.size();
                const auto inserted = additions.empty() ? 0 :
                    modify_population(model,options.cap-remaining,&additions,options.densify_growth,prune_logit,
                                      prune_cameras.get(),growth_camera_count,step,validated_training,geometry,geometry_recycled);
                spawned += inserted;
                std::cout << "Spawning round " << spawning_round << '/' << spawning_steps.size()
                          << " at iteration " << step << " inserted " << inserted << " Gaussians" << std::endl;
                if (spawning_round < spawning_steps.size()) {
                    selected.resize(inserted);
                    evidence->next_round(scores,selected);
                } else {
                    initializer.reset();
                }
            }
        }
        if (!has_evidence && phase.spawn && !spawning.empty())
            spawned += modify_population(model, options.cap, &spawning, options.densify_growth, prune_logit,
                                          prune_cameras.get(),growth_camera_count,step,validated_training,geometry,geometry_recycled);
        if (online_pruning && (insert || (!has_evidence && phase.spawn && !spawning.empty())))
            model->online_sensitivity.clear();
        if (geometry.sorted_cells && !validated_training && (grow || densified+spawned != topology_before))
            cuda_check(clamp_geometry_scales(model->values.get(),model->count,geometry));
        const auto before_sweep = model->count;
        const bool geometry_round = geometry.sorted_cells && !validated_training &&
            step >= post_start && step%100 == 0 && !grow && sweep_step == sweep_schedule.end();
        if (online_round || geometry_round) {
            flush_pages();
            const auto sweep_started = Clock::now();
            const auto reasons = pruning_reasons(*model,prune_logit,nullptr,0,nullptr,0,geometry);
            std::vector<Gaussian> rows;
            std::vector<unsigned> removed;
            if (online_round) {
                rows = model->download();
                removed = rank_online_sensitivity(rows,model->online_sensitivity.download(),reasons,online_step->second);
            }
            const bool ranked = !removed.empty();
            size_t geometry_candidates = 0;
            for (unsigned i = 0; i < reasons.size(); ++i) {
                if ((ranked && reasons[i] != keep_row) || (geometry_round && reasons[i] == oversized)) {
                    removed.push_back(i);
                    geometry_candidates += reasons[i] == oversized;
                }
            }
            if (!removed.empty()) {
                flush_pages();
                if (rows.empty())
                    rows = model->download();
                compact_population(model,rows,removed);
                const auto retired = before_sweep-model->count;
                retired_this_step += retired;
                if (retired)
                    geometry_retired += geometry_candidates;
                if (ranked) {
                    ++online_pruning_rounds;
                    ++sweep_events;
                    sweep_pruned += retired;
                    model->online_sensitivity.clear();
                    std::cout << "Post-growth online pruning at " << step << " retired " << retired
                              << " Gaussians" << std::endl;
                }
            }
            if (online_round)
                sweep_seconds += seconds(sweep_started);
        }
        if (sweep_step != sweep_schedule.end()) {
            const auto sweep_started = Clock::now();
            auto rows = model->download();
            size_t views = 0;
            auto ranking = sensitivity_sweep(rows,sweep_step->second,views);
            if (options.sensitivity_pruning) {
                const auto reasons = pruning_reasons(*model,prune_logit,nullptr,0,nullptr,0,geometry);
                for (unsigned i = 0; i < reasons.size(); ++i)
                    if (reasons[i] != keep_row)
                        ranking.rows.push_back(i);
            } else {
                for (unsigned i = 0; i < rows.size(); ++i)
                    if (rows[i].values[opacity_logit] < invisible_logit)
                        ranking.rows.push_back(i);
            }
            compact_population(model,rows,ranking.rows);
            const auto retired = before_sweep-model->count;
            if (retired)
                geometry_retired += ranking.oversized;
            ++sweep_events;
            sweep_pruned += retired;
            retired_this_step += retired;
            sweep_seconds += seconds(sweep_started);
            std::cout << "Post-growth sensitivity sweep at " << step << " retired " << retired
                      << " Gaussians" << std::endl;
        }
        if (options.opacity_prune_period && step >= post_start && !grow &&
            step%options.opacity_prune_period == 0) {
            flush_pages();
            const auto pruning_started = Clock::now();
            cuda_check(retire_after_growth(model->values.get(),model->count,prune_logit,opacity_pruning_counts.get()));
            const auto counts = opacity_pruning_counts.download();
            ++opacity_pruning_events;
            opacity_pruned += counts[0];
            if (counts[1] >= std::max<size_t>(4096,model->count/100) && counts[1] < model->count) {
                flush_pages();
                auto rows = model->download();
                std::vector<unsigned> parked;
                parked.reserve(counts[1]);
                for (unsigned i = 0; i < rows.size(); ++i)
                    if (rows[i].values[opacity_logit] <= retired_opacity_logit)
                        parked.push_back(i);
                compact_population(model,rows,parked);
                retired_this_step += parked.size();
                ++opacity_pruning_compactions;
            }
            opacity_pruning_seconds += seconds(pruning_started);
        }
        const bool already_time_sorted = grow && options.population_recycling && recycling_growth.time_ordered &&
            !insert && !(!has_evidence && phase.spawn && !spawning.empty()) &&
            !validate_removal && !online_round && !geometry_round &&
            sweep_step == sweep_schedule.end() &&
            !(options.opacity_prune_period && step >= post_start && !grow && step%options.opacity_prune_period == 0);
        if (gaussian_pages && !already_time_sorted && (densified+spawned != topology_before || model->count != before_sweep))
            sort_population_by_time(model);
        if (gaussian_pages && (retired_this_step || densified+spawned != topology_before ||
            (options.opacity_prune_period && step >= post_start && !grow && step%options.opacity_prune_period == 0)))
            gaussian_pages->reset(model->count,model->values.get());
        if (pages && (retired_this_step || densified+spawned != topology_before))
            pages->reset(model->count);
        if (densified+spawned != topology_before)
            maybe_promote_offload(step, index + 1);
        const bool topology_changed = retired_this_step || densified+spawned != topology_before || model->count != before_sweep;
        const bool already_morton_sorted = grow && options.population_recycling && recycling_growth.morton_ordered &&
            !insert && !(!has_evidence && phase.spawn && !spawning.empty()) &&
            !validate_removal && !online_round && !geometry_round &&
            sweep_step == sweep_schedule.end() &&
            !(options.opacity_prune_period && step >= post_start && !grow && step%options.opacity_prune_period == 0);
        if (topology_changed || (model->host_gaussians ? (step % 500 == 0) : (step % 50 == 0))) {
            if (model->host_gaussians && !topology_changed)
                flush_pages();
            refresh_clusters(topology_changed && !already_morton_sorted);
        }
        if (footprints && (step%2000 == 0 || retired_this_step || model->count != before_sweep || densified+spawned != topology_before)) {
            flush_pages();
            footprints->refresh(*model, options.spatial_nyquist_scale);
        }
        completed = step;
        ++interval_steps;
        if (report) {
            const auto value = loss.download()[0];
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite training loss");
            std::cout << step << '/' << options.steps << "  " << camera.width << 'x' << camera.height
                      << "  " << model->count << " Gaussians  loss " << value
                      << "  " << interval_steps/seconds(interval) << " it/s" << std::endl;
            interval = Clock::now();
            interval_steps = 0;
        }
        if (options.write_checkpoint && options.checkpoint_interval > 0 && step < options.steps &&
            seconds(last_checkpoint) >= options.checkpoint_interval)
            publish_checkpoint();
        service_preview(step == first_update, true);
    }
    cuda_check(cudaDeviceSynchronize());
    if (gaussian_pages)
        gaussian_pages->flush(model->values.get(),model->appearance.get());
    if (options.write_checkpoint && completed < options.steps)
        publish_checkpoint();
    const auto optimization_seconds = seconds(optimization);
    const auto scene = output/"scene.ply";
    auto export_rows = model->download();
    if (model->active_sh_degree < model->sh_degree)
        for (auto& row : export_rows)
            std::fill(row.values+parameters_for_sh(model->active_sh_degree),row.values+model->fields(),0.f);
    size_t export_pruned = 0, export_near_camera = 0;
    PruneValidation export_validation;
    SensitivityRanking sensitivity;
    std::size_t sensitivity_views = 0;
    double sensitivity_seconds = 0.;
    if (completed > 0) {
        auto reasons = options.aggressive_export_pruning || options.validated_export_pruning
            ? pruning_reasons(*model,prune_logit,prune_cameras.get(),camera_positions.size(),nullptr,0,geometry)
            : geometry_reasons();
        if (!options.aggressive_export_pruning && !options.validated_export_pruning)
            for (auto& reason : reasons)
                if (reason != oversized)
                    reason = keep_row;
        if (options.validated_export_pruning) {
            export_validation = validate_prune_candidates(*model,reasons,train_views,
                                                          targets,validity_cache,photometric ? &*photometric : nullptr,
                                                          rgb.get(),photometric ? float_scratch() : nullptr,loss);
            std::vector<unsigned char> validated(reasons.size(),keep_row);
            for (const auto row : export_validation.retired)
                validated[row] = reasons[row];
            reasons = std::move(validated);
            std::cout << "Source-validated export pruning retired " << export_validation.retired.size()
                      << " of " << export_validation.candidates << " candidates in "
                      << export_validation.trials << " trials" << std::endl;
        }
        if (options.sensitivity_export_pruning > 0) {
            const auto sweep_started = Clock::now();
            sensitivity = sensitivity_sweep(export_rows,options.sensitivity_export_pruning,sensitivity_views);
            sensitivity_seconds = seconds(sweep_started);
            export_validation = validate_prune_candidates(*model,{},train_views,targets,validity_cache,
                photometric ? &*photometric : nullptr,rgb.get(),photometric ? float_scratch() : nullptr,loss,-1,&sensitivity.rows);
            const auto previously_classified = std::move(reasons);
            reasons.assign(model->count,keep_row);
            for (const auto row : export_validation.retired)
                reasons[row] = !previously_classified.empty() && previously_classified[row] == oversized
                    ? oversized : insignificant;
            std::cout << "Sensitivity sweep scored " << sensitivity_views << " views and retired "
                      << export_validation.retired.size() << " of " << export_validation.candidates
                      << " candidates after source validation" << std::endl;
        }
        // Alpha is at most 1/256 here, with room for rounding the stored logit to FP16.
        const auto keep = [&](size_t row) {
            if (!reasons.empty() && reasons[row] != keep_row)
                return false;
            return options.aggressive_export_pruning || export_rows[row].values[opacity_logit] >= invisible_logit;
        };
        const auto first = [&] {
            size_t row = 0;
            while (row < export_rows.size() && !keep(row))
                ++row;
            return row;
        }();
        if (first == export_rows.size()) {
            std::cerr << "Final pruning found no surviving Gaussians. Saving the current population." << std::endl;
        } else {
            size_t written = 0;
            for (size_t row = first; row < export_rows.size(); ++row)
                if (keep(row))
                    export_rows[written++] = export_rows[row];
            export_pruned = export_rows.size()-written;
            export_near_camera = std::count(reasons.begin(),reasons.end(),near_camera);
            export_oversized = std::count(reasons.begin(),reasons.end(),oversized);
            export_rows.resize(written);
        }
    }
    ray_trainer.reset();
    const auto write_started = Clock::now();
    save_scene(scene,export_rows,options.spatial_antialiasing,options.quantize_sh,options.compress_scene,
               clamped_projection,options.dc_only ? 0 : options.sh_degree,options.renderer == RayRenderMode::ellipsoid);
    const double model_write_seconds = seconds(write_started);
    std::vector<Gaussian>().swap(export_rows);
    std::vector<CameraSample> cameras;
    for (const auto& view : dataset.views)
        cameras.push_back({view.camera, view.time});
    const auto camera_file = output/"cameras.json";
    save_cameras(camera_file, cameras);
    const auto export_seconds = seconds(started) + options.preparation_seconds;
    const auto host_moment_bytes = model->host_moments ? model->adam_moment_bytes() : 0;
    const auto device_moment_bytes = model->host_moments ? 0 : model->adam_moment_bytes();
    const auto host_gaussian_bytes = model->host_gaussians ? model->gaussian_bytes() : 0;
    const auto device_gaussian_bytes = model->host_gaussians ? 0 : model->gaussian_bytes();
    const auto training_count = model->count;
    model.reset();
    const auto read_started = Clock::now();
    auto saved_rows = load_scene(scene);
    const double model_read_seconds = seconds(read_started);
    const DeviceScene saved(saved_rows,options.spatial_antialiasing,false,clamped_projection,options.sh_degree);
    std::vector<Gaussian>().swap(saved_rows);
    std::vector<HeldOutScore> held_out_scores;
    held_out_scores.reserve(held_out.size());
    double psnr = 0;
    double color_num[3]{}, color_den[3]{};
    const auto to_linear = [](float v) -> double {
        return v <= .04045f ? double(v) / 12.92 : std::pow((double(v) + .055) / 1.055, 2.4);
    };
    const auto to_srgb = [](double v) -> float {
        v = std::clamp(v, 0., 1.);
        return float(v <= .0031308 ? 12.92 * v : 1.055 * std::pow(v, 1. / 2.4) - .055);
    };
    const auto preview_path = output/"preview.ppm";
    for (const auto* view : held_out) {
        const auto rgb = render_device(saved, *view, options.renderer, options.resolved_ray_core_size());
        const auto pixels = read_rgb(*view);
        const auto& mask = validity_cache.original(*view);
        double square_error = 0;
        std::size_t valid_pixels = 0;
        for (std::size_t pixel = 0; pixel < rgb.size()/3; ++pixel) {
            if (!mask.empty() && !mask[pixel])
                continue;
            for (int channel = 0; channel < 3; ++channel) {
                const auto i = 3*pixel+channel;
                const float pr = std::clamp(rgb[i], 0.f, 1.f);
                const float gt = pixels[i]/255.f;
                const auto error = rgb[i]-gt;
                square_error += error*error;
                const double pl = to_linear(pr), gl = to_linear(gt);
                color_num[channel] += pl * gl;
                color_den[channel] += pl * pl;
            }
            ++valid_pixels;
        }
        const auto score = -10*std::log10(std::max(1e-12,square_error/(3*valid_pixels)));
        if (held_out_scores.empty())
            write_ppm(preview_path, view->camera.width, view->camera.height, rgb);
        held_out_scores.push_back({std::size_t(view-dataset.views.data()),valid_pixels,view->time,score});
        psnr += score;
    }
    double held_out_gain[3]{1., 1., 1.};
    double psnr_color_aligned = psnr;
    if (!held_out.empty()) {
        bool apply_reverse_gain = false;
        for (int c = 0; c < 3; ++c) {
            if (color_den[c] > 1e-9)
                held_out_gain[c] = std::clamp(color_num[c] / color_den[c], .7, 1.4);
            if (std::abs(held_out_gain[c] - 1.) > 1e-3)
                apply_reverse_gain = true;
        }
        if (apply_reverse_gain) {
            psnr_color_aligned = 0;
            for (const auto* view : held_out) {
                const auto rgb = render_device(saved, *view, options.renderer, options.resolved_ray_core_size());
                const auto pixels = read_rgb(*view);
                const auto& mask = validity_cache.original(*view);
                double square_error = 0;
                std::size_t valid_pixels = 0;
                for (std::size_t pixel = 0; pixel < rgb.size()/3; ++pixel) {
                    if (!mask.empty() && !mask[pixel])
                        continue;
                    for (int channel = 0; channel < 3; ++channel) {
                        const auto i = 3*pixel+channel;
                        const float pr = to_srgb(to_linear(std::clamp(rgb[i], 0.f, 1.f)) * held_out_gain[channel]);
                        const auto error = pr - pixels[i]/255.f;
                        square_error += error*error;
                    }
                    ++valid_pixels;
                }
                psnr_color_aligned += -10*std::log10(std::max(1e-12,square_error/(3*valid_pixels)));
            }
        }
    }
    if (held_out_scores.empty()) {
        const auto& preview = *train_views.front();
        write_ppm(preview_path, preview.camera.width, preview.camera.height, render_device(saved,preview,options.renderer));
    }
    const auto worst_held_out = std::min_element(held_out_scores.begin(),held_out_scores.end(),
        [](const HeldOutScore& a, const HeldOutScore& b) { return a.psnr < b.psnr; });
    std::ofstream metrics(output/"metrics.json");
    metrics.exceptions(std::ios::failbit | std::ios::badbit);
    constexpr const char* renderer_names[]{"splat","ray-global","ray-sorted","ellipsoid"};
    metrics << "{\n  \"steps\": " << completed << ",\n  \"gaussians\": " << saved.count
            << ",\n  \"training_renderer\": \"" << renderer_names[int(options.renderer)] << '"'
            << ",\n  \"ray_core_size\": " << options.resolved_ray_core_size()
            << ",\n  \"ray_core_ramp\": " << (options.uses_ray_core_ramp() ? "true" : "false")
            << ",\n  \"temporal_window_count\": " << (windows ? windows->count() : 0)
            << ",\n  \"temporal_window_grouping\": \""
            << (!windows ? "uniform" : windows->by_capture() ? "exposure" : "timestamp") << '"'
            << ",\n  \"adam_cache_bytes\": " << (pages ? pages->bytes() : 0)
            << ",\n  \"adam_page_uploads\": " << (pages ? pages->uploads() : 0)
            << ",\n  \"adam_page_writebacks\": " << (pages ? pages->writebacks() : 0)
            << ",\n  \"adam_host_bytes\": " << host_moment_bytes
            << ",\n  \"adam_device_bytes\": " << device_moment_bytes
            << ",\n  \"gaussian_host_bytes\": " << host_gaussian_bytes
            << ",\n  \"gaussian_device_bytes\": " << device_gaussian_bytes
            << ",\n  \"gaussian_cache_bytes\": " << (gaussian_pages ? gaussian_pages->bytes() : 0)
            << ",\n  \"gaussian_metadata_bytes\": " << (gaussian_pages ? gaussian_pages->metadata_bytes() : 0)
            << ",\n  \"gaussian_auxiliary_bytes\": " << (gaussian_pages ? gaussian_pages->auxiliary_bytes() : 0)
            << ",\n  \"gaussian_page_uploads\": " << (gaussian_pages ? gaussian_pages->uploads() : 0)
            << ",\n  \"gaussian_page_writebacks\": " << (gaussian_pages ? gaussian_pages->writebacks() : 0)
            << ",\n  \"densified_rows\": " << densified
            << ",\n  \"spawned_rows\": " << spawned
            << ",\n  \"clamped_projection\": " << (clamped_projection ? "true" : "false")
            << ",\n  \"export_pruned_rows\": " << export_pruned
            << ",\n  \"export_near_camera_rows\": " << export_near_camera
            << ",\n  \"sensitivity_sweep_views\": " << sensitivity_views
            << ",\n  \"sensitivity_sweep_seconds\": " << sensitivity_seconds
            << ",\n  \"sensitivity_unsupported_candidates\": " << sensitivity.unsupported
            << ",\n  \"sensitivity_supported_hidden\": " << sensitivity.supported
            << ",\n  \"sensitivity_low_candidates\": " << sensitivity.low
            << ",\n  \"gaussian_dropout\": " << options.gaussian_dropout
            << ",\n  \"ramped_sh_schedule\": " << (options.ramped_sh.value_or(false) ? "true" : "false")
            << ",\n  \"sh_start_step\": " << options.sh_start
            << ",\n  \"resolution_schedule\": \"" << (spectral_ramp ? "spectral" : options.resolution_divisor ? "fixed" : "sampled") << '"'
            << ",\n  \"first_full_resolution_update\": " << (spectral_ramp ? schedule.first_divisor_at_most(1) : 0)
            << ",\n  \"training_resolution_stages\": [";
    for (size_t stage = 0; stage < resolution_events.size(); ++stage) {
        const auto& [iteration,divisor,width,height] = resolution_events[stage];
        metrics << (stage ? "," : "") << "{\"iteration\":" << iteration << ",\"divisor\":" << divisor
                << ",\"width\":" << width << ",\"height\":" << height << '}';
    }
    metrics << ']'
            << ",\n  \"sh_degree\": " << (options.dc_only ? 0 : options.sh_degree)
            << ",\n  \"active_sh_degree\": " << active_sh_at(completed)
            << ",\n  \"sh_activation_steps\": [";
    for (int band = 0; band < options.sh_degree; ++band)
        metrics << (band ? "," : "") << sh_steps[band];
    metrics << ']'
            << ",\n  \"sh_dropout\": " << options.sh_dropout
            << ",\n  \"dropout_steps\": " << dropout_steps
            << ",\n  \"post_growth_sweep_events\": " << sweep_events
            << ",\n  \"post_growth_sweep_pruned_rows\": " << sweep_pruned
            << ",\n  \"post_growth_sweep_seconds\": " << sweep_seconds
            << ",\n  \"training_pruning_events\": " << training_pruning_events
            << ",\n  \"training_pruned_rows\": " << training_pruned
            << ",\n  \"opacity_periodic_pruning_events\": " << opacity_pruning_events
            << ",\n  \"opacity_periodic_pruned_rows\": " << opacity_pruned
            << ",\n  \"opacity_periodic_pruning_compactions\": " << opacity_pruning_compactions
            << ",\n  \"opacity_periodic_pruning_seconds\": " << opacity_pruning_seconds
            << ",\n  \"training_pruning_seconds\": " << training_pruning_seconds
            << ",\n  \"export_validation_candidates\": " << export_validation.candidates
            << ",\n  \"export_validation_retired\": " << export_validation.retired.size()
            << ",\n  \"export_validation_views\": " << export_validation.views
            << ",\n  \"export_validation_trials\": " << export_validation.trials
            << ",\n  \"export_validation_seconds\": " << export_validation.seconds
            << ",\n  \"export_validation_mean_psnr_delta\": " << export_validation.mean_delta
            << ",\n  \"export_validation_worst_psnr_delta\": " << export_validation.worst_delta
            << ",\n  \"ssim_weight\": " << options.ssim_weight
            << ",\n  \"decoded_target_reads\": " << targets.decoded_reads()
            << ",\n  \"target_prefetch_lookahead\": " << targets.lookahead()
            << ",\n  \"prefetched_target_reads\": " << targets.prefetched_reads()
            << ",\n  \"target_decode_wait_seconds\": " << targets.decode_wait_seconds()
            << ",\n  \"depth_supervision_weight\": " << options.depth_supervision
            << ",\n  \"visibility_supervision_weight\": " << options.visibility_supervision
            << ",\n  \"normal_supervision_weight\": " << options.normal_supervision
            << ",\n  \"normal_supervision_mode\": \"" << (options.gaussian_normal_supervision ? "gaussian" : "depth") << '"'
            << ",\n  \"depth_target_updates\": " << depth_target_updates
            << ",\n  \"host_target_cache_hits\": " << targets.host_hits()
            << ",\n  \"depth_distortion_weight\": " << options.depth_distortion
            << ",\n  \"rgb_distortion_weight\": " << options.rgb_distortion
            << ",\n  \"core_distortion_weight\": " << options.core_distortion
            << ",\n  \"core_color_variance_weight\": " << options.core_color_variance
            << ",\n  \"core_reg_interval\": " << options.core_reg_interval
            << ",\n  \"core_regularized_updates\": " << core_regularized_updates
            << ",\n  \"ellipsoid_opacity_regularizer_weight\": " << options.ellipsoid_opacity_regularizer
            << ",\n  \"ellipsoid_scale_regularizer_weight\": " << options.ellipsoid_scale_regularizer
            << ",\n  \"observation_clock\": " << (options.observation_clock ? "true" : "false")
            << ",\n  \"normal_consistency_weight\": " << options.normal_distortion
            << ",\n  \"anisotropy_weight\": " << options.anisotropy_weight
            << ",\n  \"effective_rank_weight\": " << options.effective_rank_weight
            << ",\n  \"screen_densification\": " << (options.screen_densification ? "true" : "false")
            << ",\n  \"velocity_constraints\": " << (options.velocity_constraints ? "true" : "false")
            << ",\n  \"velocity_constraints_minimum_sigma\": " << velocity_constraints.minimum_sigma
            << ",\n  \"population_recycling\": " << (options.population_recycling ? "true" : "false")
            << ",\n  \"gpu_split_selection\": " << (options.gpu_split_selection ? "true" : "false")
            << ",\n  \"recycling_growth_selection_seconds\": " << recycling_growth.selection_seconds
            << ",\n  \"recycling_growth_workspace_bytes\": "
            << (recycling_growth.device_sampler ? recycling_growth.device_sampler->workspace_bytes() : 0)
            << ",\n  \"recycling_growth_recycled\": " << recycling_growth.recycled
            << ",\n  \"recycling_growth_retired\": " << recycling_growth.retired
            << ",\n  \"recycling_growth_inplace_splits\": " << recycling_growth.inplace_splits
            << ",\n  \"ppisp_cameras\": " << (photometric ? photometric->cameras() : 0)
            << ",\n  \"ppisp_frames\": " << (photometric ? photometric->frames() : 0)
            << ",\n  \"depth_geometry_cells\": " << geometry.cell_count
            << ",\n  \"depth_geometry_recycled_rows\": " << geometry_recycled
            << ",\n  \"depth_geometry_retired_rows\": " << geometry_retired
            << ",\n  \"depth_geometry_export_pruned_rows\": " << export_oversized
            << ",\n  \"verified_depth_seeds\": " << dataset.verified_depth_seeds
            << ",\n  \"verified_depth_normals\": " << dataset.verified_depth_normals
            << ",\n  \"normal_thickness\": " << options.normal_thickness
            << ",\n  \"verified_motion_tracks\": " << dataset.verified_motion_tracks
            << ",\n  \"subframe_motion_tracks\": " << dataset.subframe_motion_tracks
            << ",\n  \"fused_seeds\": " << dataset.fused_seeds
            << ",\n  \"fused_observations\": " << dataset.fused_observations
            << ",\n  \"population_setup_seconds\": " << setup_seconds
            << ",\n  \"optimization_seconds\": " << optimization_seconds
            << ",\n  \"prepared_input_to_model_seconds\": " << export_seconds
            << ",\n  \"learning_rate_schedule\": \"" << (learning_rates ? "custom" : options.extent_scaled_rates ? "extent-scaled" : "legacy") << '"'
            << ",\n  \"float_target_scratch_bytes\": " << (truth.get() ? max_pixels*sizeof(float) : 0)
            << ",\n  \"training_sh_bits\": " << (options.bf16_sh.value_or(true) ? 16 : 32)
            << ",\n  \"post_growth_pruning\": \""
            << (options.pruning_mode() == PostGrowthPruning::online ? "online" :
                options.pruning_mode() == PostGrowthPruning::sweep ? "sweep" : "off") << '\"'
            << ",\n  \"adaptive_initialization\": " << (options.uses_adaptive_init() ? "true" : "false")
            << ",\n  \"densify_start_step\": " << grow_start
            << ",\n  \"densify_stop_step\": " << densify_until
            << ",\n  \"densify_schedule\": \"" << (quadratic ? "quadratic" : "fixed") << '"'
            << ",\n  \"initial_gaussians\": " << initial_rows
            << ",\n  \"training_gaussians\": " << training_count
            << ",\n  \"training_sh_device_bytes\": " << training_count*(parameters_for_sh(options.sh_degree)-sh_dc)*
                                                       (options.bf16_sh.value_or(true) ? sizeof(unsigned short) : sizeof(float))
            << ",\n  \"appearance_bits\": " << (options.quantize_sh ? 8 : 16)
            << ",\n  \"lossless_scene_compression\": " << (options.compress_scene ? "true" : "false")
            << ",\n  \"model_write_seconds\": " << model_write_seconds
            << ",\n  \"model_read_seconds\": " << model_read_seconds
            << ",\n  \"model_bytes\": " << std::filesystem::file_size(scene)
            << ",\n  \"scene_bytes\": " << std::filesystem::file_size(scene)+std::filesystem::file_size(camera_file)
            << ",\n  \"held_out_views\": " << held_out.size()
            << ",\n  \"masked_training_views\": "
            << std::count_if(train_views.begin(),train_views.end(),[](const View* v) { return v->has_validity(); })
            << ",\n  \"held_out_psnr\": ";
    if (held_out_scores.empty()) {
        metrics << "null,\n  \"held_out_psnr_color_aligned\": null,\n  \"held_out_color_gain\": null,\n  \"held_out_worst_view\": null";
    } else {
        metrics << psnr/held_out_scores.size()
                << ",\n  \"held_out_psnr_color_aligned\": " << psnr_color_aligned/held_out_scores.size()
                << ",\n  \"held_out_color_gain\": [" << held_out_gain[0] << ", " << held_out_gain[1] << ", " << held_out_gain[2] << "]"
                << ",\n  \"held_out_worst_view\": " << worst_held_out->index;
    }
    metrics << ",\n  \"held_out_per_view\": [";
    for (const auto& score : held_out_scores) {
        if (&score != held_out_scores.data())
            metrics << ',';
        metrics << "\n    {\"view\": " << score.index << ", \"time\": " << score.time
                << ", \"valid_pixels\": " << score.valid_pixels << ", \"psnr\": " << score.psnr << '}';
    }
    metrics << (held_out_scores.empty() ? "]" : "\n  ]");
    if (evidence) {
        const auto scores = evidence->download();
        const auto observed = std::count_if(scores.begin(),scores.end(),[](float score) { return score != 0.f && score != used_match_score; });
        std::size_t eligible = 0;
        for (std::size_t i = 0; i < scores.size(); i += 2)
            eligible += scores[i] > 0.f && scores[i+1] > 0.f;
        const auto observed_count = evidence->depth_mode() ? evidence->depth_observed_tiles() : observed;
        const auto eligible_count = evidence->depth_mode() ? evidence->depth_qualified_tiles() : eligible;
        metrics << ",\n  \"spawning_motion\": \"" << (options.neighbor_motion_score ? "neighbor-frames" : "nearest") << '"';
        if (evidence->timed_catalogue())
            metrics << ",\n  \"spawning_geometry\": \"timed-match-catalogue\",\n"
                    << "  \"spawning_error_maps\": \"frozen-per-view\",\n"
                    << "  \"spawning_seed_budget_fraction\": 0.2,\n"
                    << "  \"spawning_seed_ranking\": \"verified-surface-spatial-budget-v2\",\n"
                    << "  \"spawning_reserved_rows\": " << reserve << ",\n"
                    << "  \"sensitivity_pruning\": " << (options.sensitivity_pruning ? "true" : "false");
        else if (evidence->timed_pool())
            metrics << ",\n  \"spawning_geometry\": \"timed-multi-view-tracks\",\n"
                    << "  \"spawning_error_maps\": \"online-per-view\",\n"
                    << "  \"spawning_budget_mode\": \""
                    << (options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp ? "per-timestamp" : "divided") << "\",\n"
                    << "  \"spawning_seed_budget_fraction\": "
                    << (options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp ? options.spawning_timestamp_fraction : 1.f) << ",\n"
                    << "  \"spawning_seed_ranking\": \"verified-surface-spatial-budget-v2\",\n"
                    << "  \"spawning_reserved_rows\": " << reserve;
        else if (evidence->verified_pool())
            metrics << ",\n  \"spawning_geometry\": \"verified-packed-points\",\n"
                    << "  \"spawning_budget_mode\": \""
                    << (options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp ? "per-timestamp" : "divided") << "\",\n"
                    << "  \"spawning_seed_budget_fraction\": "
                    << (options.spawning_budget_mode == TrainingOptions::SpawningBudgetMode::per_timestamp ? options.spawning_timestamp_fraction : 1.f) << ",\n"
                    << "  \"spawning_seed_ranking\": \"verified-surface-spatial-budget-v2\",\n"
                    << "  \"spawning_reserved_rows\": " << reserve;
        metrics << ",\n  \"spawning_evidence\": {\"candidates\": " << evidence->candidates()
                << ", \"observed_endpoints\": " << observed_count
                << ", \"qualified_pairs\": " << eligible_count << ", \"selection_step\": " << evidence_step;
        if (spawning_steps.size() > 1) {
            metrics << ", \"selection_steps\": [";
            for (std::size_t i = 0; i < spawning_steps.size(); ++i)
                metrics << (i ? ", " : "") << spawning_steps[i];
            metrics << ']';
        }
        metrics << '}';
    }
    if (options.color_correction || dataset.saved_camera_colors) {
        const auto& fit = dataset.color_fit;
        const auto triplet = [&](const auto& values) {
            metrics << '[' << values[0] << ',' << values[1] << ',' << values[2] << ']';
        };
        metrics << ",\n  \"color_correction\": {\"fitted_samples\": " << fit.fitted
                << ", \"validation_samples\": " << fit.validated << ", \"before_mae\": ";
        triplet(fit.before_mae);
        metrics << ", \"after_mae\": ";
        triplet(fit.after_mae);
        metrics << ", \"gains\": [";
        for (std::size_t i = 0; i < fit.gains.size(); ++i) {
            if (i)
                metrics << ',';
            triplet(fit.gains[i]);
        }
        metrics << "]}";
    }
    metrics << "\n}\n";
    metrics.close();
    return {completed,std::move(held_out_scores)};
}
}
