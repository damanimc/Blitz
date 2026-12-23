#include "training/spawning.hpp"
#include "training/depth_target.hpp"
#include "training/seed_budget.hpp"
#include "cuda/raster.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <fstream>
#include <cstring>
#include <iterator>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>

namespace blitz {
namespace {
constexpr std::uint64_t verified_point_key = std::uint64_t{1} << 63;
constexpr double timestamp_seed_fraction = .03;

struct CatalogueHeader {
    std::uint32_t width, height, cameras, points;
};

CatalogueHeader catalogue_header(std::istream& stream) {
    char magic[8];
    CatalogueHeader header{};
    if (!stream.read(magic, sizeof(magic)) || std::memcmp(magic, "BLTZTSC1", sizeof(magic)) ||
        !stream.read(reinterpret_cast<char*>(&header), sizeof(header)) ||
        !header.width || !header.height || header.width > 16384 || header.height > 16384 ||
        header.cameras < 2 || header.cameras > 64)
        throw std::runtime_error("Invalid timed-match catalogue header");
    return header;
}

template<class T>
void read_timed_data(std::istream& stream, T* data, std::size_t count) {
    if (!stream.read(reinterpret_cast<char*>(data), count*sizeof(T)))
        throw std::runtime_error("Truncated timed spawning data");
}

std::array<float, 4> compute_pixel_normal_quat(const DepthImage& depth, const Camera& cam,
                                               int gx, int gy, int grid_w, int grid_h) {
    const int dw = depth.width, dh = depth.height;
    if (dw < 3 || dh < 3 || grid_w <= 0 || grid_h <= 0 || cam.width <= 0 || cam.height <= 0 ||
        depth.pixels.size() < std::size_t(dw) * std::size_t(dh))
        return {0.f, 0.f, 0.f, 0.f};
    const int x = (dw == grid_w && dh == grid_h)
        ? gx
        : std::clamp(int(((float(gx) + 0.5f) * float(dw)) / float(grid_w)), 0, dw - 1);
    const int y = (dw == grid_w && dh == grid_h)
        ? gy
        : std::clamp(int(((float(gy) + 0.5f) * float(dh)) / float(grid_h)), 0, dh - 1);
    if (x < 1 || x >= dw - 1 || y < 1 || y >= dh - 1)
        return {0.f, 0.f, 0.f, 0.f};

    const std::size_t row = std::size_t(y) * dw;
    const float* z = depth.pixels.data();
    const float zc = z[row + x];
    const float zr = z[row + x + 1];
    const float zl = z[row + x - 1];
    const float zd = z[row + dw + x];
    const float zu = z[row - dw + x];
    if (!(zc > 0.f && zr > 0.f && zl > 0.f && zd > 0.f && zu > 0.f) ||
        !std::isfinite(zc) || !std::isfinite(zr) || !std::isfinite(zl) ||
        !std::isfinite(zd) || !std::isfinite(zu))
        return {0.f, 0.f, 0.f, 0.f};
    const float zmax = std::max({zc, zr, zl, zd, zu});
    const float zmin = std::min({zc, zr, zl, zd, zu});
    if (zmax - zmin > 0.05f * zc)
        return {0.f, 0.f, 0.f, 0.f};

    const float sx = float(dw) / float(cam.width);
    const float sy = float(dh) / float(cam.height);
    const float fx = cam.fx * sx, fy = cam.fy * sy;
    if (!(fx > 1e-6f && fy > 1e-6f))
        return {0.f, 0.f, 0.f, 0.f};
    const float inv_fx = 1.f / fx, inv_fy = 1.f / fy;
    const float cx = cam.cx * sx, cy = cam.cy * sy;

    const float xc_u = (float(x) + 0.5f - cx) * inv_fx;
    const float xl_u = (float(x - 1) + 0.5f - cx) * inv_fx;
    const float xr_u = (float(x + 1) + 0.5f - cx) * inv_fx;
    const float yc_u = (float(y) + 0.5f - cy) * inv_fy;
    const float yu_u = (float(y - 1) + 0.5f - cy) * inv_fy;
    const float yd_u = (float(y + 1) + 0.5f - cy) * inv_fy;

    const float dx_x = xr_u * zr - xl_u * zl;
    const float dx_y = yc_u * (zr - zl);
    const float dx_z = zr - zl;

    const float dy_x = xc_u * (zd - zu);
    const float dy_y = yd_u * zd - yu_u * zu;
    const float dy_z = zd - zu;

    float rx = dx_y * dy_z - dx_z * dy_y;
    float ry = dx_z * dy_x - dx_x * dy_z;
    float rz = dx_x * dy_y - dx_y * dy_x;
    const float rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (!(rlen > 1e-8f) || !std::isfinite(rlen))
        return {0.f, 0.f, 0.f, 0.f};
    const float dot_view = rx * (xc_u * zc) + ry * (yc_u * zc) + rz * zc;
    const float inv_r = (dot_view > 0.f ? -1.f : 1.f) / rlen;
    rx *= inv_r; ry *= inv_r; rz *= inv_r;

    const auto& m = cam.world_to_camera;
    float nx = rx * m[0] + ry * m[4] + rz * m[8];
    float ny = rx * m[1] + ry * m[5] + rz * m[9];
    float nz = rx * m[2] + ry * m[6] + rz * m[10];
    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(nlen > 1e-8f) || !std::isfinite(nlen))
        return {0.f, 0.f, 0.f, 0.f};
    const float ns = (nz < 0.f ? -1.f : 1.f) / nlen;
    nx *= ns; ny *= ns; nz *= ns;

    const float qw = 1.f + nz, qx = -ny, qy = nx;
    const float qlen = std::sqrt(qw * qw + qx * qx + qy * qy);
    if (!(qlen > 1e-8f) || !std::isfinite(qlen))
        return {0.f, 0.f, 0.f, 0.f};
    return {qw / qlen, qx / qlen, qy / qlen, 0.f};
}

template<class Work>
void parallel_seed_groups(std::size_t count, Work work) {
    const auto workers = std::min(count, std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8));
    std::atomic<std::size_t> next{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    std::vector<std::thread> threads;
    for (std::size_t w = 0; w < workers; ++w) {
        threads.emplace_back([&] {
            for (;;) {
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= count)
                    return;
                try {
                    work(index);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                        error = std::current_exception();
                    next.store(count, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (auto& thread : threads)
        thread.join();
    if (error)
        std::rethrow_exception(error);
}
}

SpawningEvidence::SpawningEvidence(const Dataset& dataset, bool motion_normalized,
                                     const std::filesystem::path& timed_catalogue,
                                     const std::filesystem::path& output,
                                     const std::filesystem::path& previous_output,
                                     bool strict_thresholds)
    : dataset_(dataset), motion_normalized_(motion_normalized), strict_thresholds_(strict_thresholds),
      views_(dataset.views.size()), scores_(0),
      timed_catalogue_(timed_catalogue), frozen_root_(output/"timed-evidence"),
      previous_frozen_root_(previous_output.empty() ? frozen_root_ : previous_output/"timed-evidence") {
    std::map<std::array<float,18>,std::vector<unsigned>> cameras;
    for (unsigned i = 0; i < dataset.views.size(); ++i) {
        const auto& view = dataset.views[i];
        if (view.held_out)
            continue;
        std::array<float,18> key;
        std::copy_n(view.camera.world_to_camera,12,key.begin());
        key[12] = view.camera.fx; key[13] = view.camera.fy;
        key[14] = view.camera.cx; key[15] = view.camera.cy;
        key[16] = float(view.camera.width);
        key[17] = float(view.camera.height);
        cameras[key].push_back(i);
    }
    const float interval = training_frame_interval(dataset);
    for (auto& group : cameras) {
        auto& ids = group.second;
        std::sort(ids.begin(),ids.end(),[&](unsigned a,unsigned b) {
            return dataset.views[a].time < dataset.views[b].time;
        });
        for (std::size_t j = 0; j < ids.size(); ++j) {
            const unsigned i = ids[j];
            const float time = dataset.views[i].time;
            const auto distinct = [](float a, float b) { return std::abs(a - b) > 1e-6f; };
            const View* previous = nullptr;
            for (std::size_t p = j; p-- > 0;) {
                if (distinct(dataset.views[ids[p]].time, time)) {
                    previous = &dataset.views[ids[p]];
                    break;
                }
            }
            const View* next = nullptr;
            for (std::size_t n = j + 1; n < ids.size(); ++n) {
                if (distinct(dataset.views[ids[n]].time, time)) {
                    next = &dataset.views[ids[n]];
                    break;
                }
            }
            const auto eligible = [time,interval,distinct](const View* candidate) {
                return candidate && distinct(candidate->time, time) &&
                       (interval <= 0.f || std::abs(candidate->time-time) <= 2.5f*interval);
            };
            previous = eligible(previous) ? previous : nullptr;
            next = eligible(next) ? next : nullptr;
            if (motion_normalized_) {
                views_[i].neighbors = {previous,next};
            } else {
                const auto* nearest = previous && next
                    ? (time-previous->time <= next->time-time ? previous : next) : (previous ? previous : next);
                views_[i].neighbors.previous = nearest;
            }
        }
    }
    timed_grid_sizes_.assign(dataset.views.size(), {0, 0});
    if (this->timed_catalogue()) {
        if (!motion_normalized_)
            throw std::invalid_argument("The timed catalogue requires neighbor-frame motion scoring");
        std::unordered_set<std::filesystem::path::string_type> frames;
        for (const auto& view : dataset.views) {
            if (view.held_out)
                continue;
            const auto frame = captured_frame_label(view);
            if (frame.empty())
                throw std::runtime_error("Timed spawning requires numbered capture frames");
            if (!frames.insert(frame).second)
                continue;
            std::ifstream stream(timed_catalogue_/(frame+L".bin"), std::ios::binary);
            const auto header = catalogue_header(stream);
            for (std::uint32_t c = 0; c < header.cameras; ++c) {
                std::uint32_t index{};
                float timestamp{};
                read_timed_data(stream, &index, 1);
                read_timed_data(stream, &timestamp, 1);
                if (index >= dataset.views.size() || dataset.views[index].held_out ||
                    captured_frame_label(dataset.views[index]) != frame || timed_grid_sizes_[index][0] ||
                    !std::isfinite(timestamp) || std::abs(timestamp-dataset.views[index].time) > 1e-5f)
                    throw std::runtime_error("Timed seed catalogue belongs to a different set of views");
                timed_grid_sizes_[index] = {int(header.width), int(header.height)};
                stream.seekg(3LL*header.width*header.height, std::ios::cur);
            }
        }
        for (std::size_t i = 0; i < dataset.views.size(); ++i)
            if (!dataset.views[i].held_out && !timed_grid_sizes_[i][0])
                throw std::runtime_error("Timed seed catalogue is missing a training camera");
    }
    std::unordered_set<std::filesystem::path> checked;
    for (std::size_t i = 0; i < dataset.views.size(); ++i) {
        const auto& view = dataset.views[i];
        if (this->timed_catalogue() || view.held_out || !views_[i].neighbors || view.depth_path.empty() ||
            !checked.insert(view.depth_path).second)
            continue;
        std::vector<PackedDenseFrame> fallback_dense;
        if (view.depth_slice.size) {
            auto frames = read_packed_dense_index(view.depth_path);
            const bool has_moving = std::any_of(frames.begin(), frames.end(), [](const auto& f) {
                return f.moving_count > 0;
            });
            if (!frames.empty() && has_moving) {
                dense_pool_ = view.depth_path;
                dense_frames_ = std::move(frames);
                for (std::size_t vi = 0; vi < dataset.views.size(); ++vi) {
                    const auto& dv = dataset.views[vi];
                    if (!dv.held_out && dv.depth_slice.width > 0 && dv.depth_slice.height > 0)
                        timed_grid_sizes_[vi] = {dv.depth_slice.width, dv.depth_slice.height};
                }
                break;
            }
            fallback_dense = std::move(frames);
        }
        auto tframes = read_packed_timed_index(view.depth_path);
        if (!tframes.empty()) {
            timed_pool_ = view.depth_path;
            timed_frames_ = std::move(tframes);
            for (std::size_t fi = 0; fi < timed_frames_.size(); ++fi) {
                const auto& tf = timed_frames_[fi];
                for (const auto vi : tf.views) {
                    if (vi < dataset.views.size() && !dataset.views[vi].held_out) {
                        timed_grid_sizes_[vi] = {tf.grid_width, tf.grid_height};
                        timed_frame_by_view_[vi] = fi;
                    }
                }
            }
            break;
        }
        if (!fallback_dense.empty()) {
            dense_pool_ = view.depth_path;
            dense_frames_ = std::move(fallback_dense);
            for (std::size_t vi = 0; vi < dataset.views.size(); ++vi) {
                const auto& dv = dataset.views[vi];
                if (!dv.held_out && dv.depth_slice.width > 0 && dv.depth_slice.height > 0)
                    timed_grid_sizes_[vi] = {dv.depth_slice.width, dv.depth_slice.height};
            }
            break;
        }
    }
    const bool bootstrap = std::all_of(dataset.seeds.begin(),dataset.seeds.end(),
                                       [](const Seed& seed) { return seed.duration < .5f; });
    std::vector<std::vector<MatchPixel>> pending(dataset.views.size());
    const auto match_count = verified_pool() ? 0 : dataset.seed_matches.size();
    for (std::size_t i = 0; i < match_count; ++i) {
        const auto& m = dataset.seed_matches[i];
        if ((bootstrap && m.seed%2 == 0) || !views_[m.first].neighbors || !views_[m.second].neighbors)
            continue;
        pending[m.first].push_back({m.x1,m.y1,2*i});
        pending[m.second].push_back({m.x2,m.y2,2*i+1});
        ++candidates_;
    }
    std::vector<MatchPixel> flat;
    flat.reserve(2*candidates_);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        views_[i].offset = flat.size();
        views_[i].count = pending[i].size();
        flat.insert(flat.end(),pending[i].begin(),pending[i].end());
    }
    pixels_ = DeviceBuffer<MatchPixel>(flat.size());
    if (!flat.empty())
        pixels_.upload(flat.data(),flat.size());
    scores_ = DeviceBuffer<float>(2*match_count);
    if (scores_.get())
        scores_.clear();
    if (candidates_ == 0) {
        for (std::size_t i = 0; i < dataset.views.size(); ++i) {
            const auto& view = dataset.views[i];
            if (view.held_out || (!this->timed_catalogue() && !this->timed_pool() && view.depth_path.empty()))
                continue;
            const long long tkey = std::llround(double(view.time) * 1e5);
            same_time_groups_[tkey].push_back(i);
            if (const auto label = captured_frame_label(view); !label.empty())
                capture_groups_[label].push_back(i);
            if (views_[i].neighbors)
                ++depth_views_;
        }
        if (depth_views_ > 0) {
            depth_mode_ = true;
            depth_view_candidates_.resize(dataset.views.size());
            grid_view_scores_.resize(dataset.views.size());
            grid_view_observed_.assign(dataset.views.size(), 0);
            score_grid_sizes_.resize(dataset.views.size());
            used_tile_keys_.resize(dataset.views.size());
            if (timed_pool()) {
                std::size_t total_tracks = 0;
                for (const auto& tf : timed_frames_)
                    total_tracks += tf.track_count;
                candidates_ = std::max<std::size_t>(total_tracks, depth_views_ * 256);
            } else {
                candidates_ = depth_views_ * 256;
            }
        }
    }
}

SpawningEvidence::~SpawningEvidence() {
    try {
        flush_async_observations();
    } catch (...) {
    }
    if (d2h_stream_)
        cudaStreamSynchronize(d2h_stream_);
    for (auto& slot : async_slots_) {
        if (slot.count_ready)
            cudaEventDestroy(slot.count_ready);
        if (slot.copy_ready)
            cudaEventDestroy(slot.copy_ready);
        if (slot.pinned_grid)
            cudaFreeHost(slot.pinned_grid);
        if (slot.pinned_depth)
            cudaFreeHost(slot.pinned_depth);
    }
    if (pinned_counts_)
        cudaFreeHost(pinned_counts_);
    if (d2h_stream_)
        cudaStreamDestroy(d2h_stream_);
}

SpawningEvidence::AsyncObservationSlot& SpawningEvidence::acquire_async_slot(std::size_t view_index) const {
    for (const auto& active : async_slots_) {
        if (active.state != AsyncSlotState::idle && active.view_index == view_index) {
            flush_async_observations();
            break;
        }
    }
    if (!pinned_counts_)
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_counts_),
                                 kAsyncSlots * sizeof(unsigned int), cudaHostAllocDefault));
    const std::size_t idx = async_cursor_++ % kAsyncSlots;
    const std::size_t mid = (idx + kAsyncSlots / 2) % kAsyncSlots;
    if (async_slots_[mid].state == AsyncSlotState::count_pending)
        advance_async_slot(async_slots_[mid]);
    auto& slot = async_slots_[idx];
    if (slot.state != AsyncSlotState::idle)
        retire_async_slot(slot);
    slot.pinned_count = pinned_counts_ + idx;
    if (!slot.device_count.size())
        slot.device_count = DeviceBuffer<unsigned int>(1);
    if (!slot.count_ready)
        cuda_check(cudaEventCreateWithFlags(&slot.count_ready, cudaEventDisableTiming));
    if (!slot.copy_ready)
        cuda_check(cudaEventCreateWithFlags(&slot.copy_ready, cudaEventDisableTiming));
    return slot;
}

void SpawningEvidence::advance_async_slot(AsyncObservationSlot& slot) const {
    if (slot.state != AsyncSlotState::count_pending)
        return;
    cuda_check(cudaEventSynchronize(slot.count_ready));
    slot.actual_items = std::min<unsigned int>(*slot.pinned_count, slot.max_items);
    score_grid_sizes_[slot.view_index] = {slot.width, slot.height};
    if (slot.grid_mode) {
        grid_view_observed_[slot.view_index] = 1;
        auto& out = grid_view_scores_[slot.view_index];
        out.resize(slot.actual_items);
        if (!slot.actual_items) {
            slot.state = AsyncSlotState::idle;
            return;
        }
        if (slot.pinned_grid_capacity < slot.actual_items) {
            const std::size_t old_cap = slot.pinned_grid_capacity;
            if (slot.pinned_grid) {
                cudaFreeHost(slot.pinned_grid);
                slot.pinned_grid = nullptr;
                slot.pinned_grid_capacity = 0;
            }
            const std::size_t next_cap = std::max<std::size_t>(slot.actual_items, std::max<std::size_t>(4096, old_cap * 2));
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&slot.pinned_grid),
                                     next_cap * sizeof(GridPixelScore), cudaHostAllocDefault));
            slot.pinned_grid_capacity = next_cap;
        }
        if (!d2h_stream_)
            cuda_check(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
        cuda_check(cudaMemcpyAsync(slot.pinned_grid, slot.device_grid.get(),
                                   std::size_t(slot.actual_items) * sizeof(GridPixelScore),
                                   cudaMemcpyDeviceToHost, d2h_stream_));
        cuda_check(cudaEventRecord(slot.copy_ready, d2h_stream_));
        slot.state = AsyncSlotState::copy_pending;
    } else {
        auto& out = depth_view_candidates_[slot.view_index];
        out.resize(slot.actual_items);
        if (!slot.actual_items) {
            slot.state = AsyncSlotState::idle;
            return;
        }
        if (slot.pinned_depth_capacity < slot.actual_items) {
            const std::size_t old_cap = slot.pinned_depth_capacity;
            if (slot.pinned_depth) {
                cudaFreeHost(slot.pinned_depth);
                slot.pinned_depth = nullptr;
                slot.pinned_depth_capacity = 0;
            }
            const std::size_t next_cap = std::max<std::size_t>(slot.actual_items, std::max<std::size_t>(4096, old_cap * 2));
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&slot.pinned_depth),
                                     next_cap * sizeof(DepthCandidate), cudaHostAllocDefault));
            slot.pinned_depth_capacity = next_cap;
        }
        if (!d2h_stream_)
            cuda_check(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
        cuda_check(cudaMemcpyAsync(slot.pinned_depth, slot.device_depth.get(),
                                   std::size_t(slot.actual_items) * sizeof(DepthCandidate),
                                   cudaMemcpyDeviceToHost, d2h_stream_));
        cuda_check(cudaEventRecord(slot.copy_ready, d2h_stream_));
        slot.state = AsyncSlotState::copy_pending;
    }
}

void SpawningEvidence::retire_async_slot(AsyncObservationSlot& slot) const {
    if (slot.state == AsyncSlotState::count_pending)
        advance_async_slot(slot);
    if (slot.state == AsyncSlotState::copy_pending) {
        cuda_check(cudaEventSynchronize(slot.copy_ready));
        if (slot.grid_mode) {
            std::memcpy(grid_view_scores_[slot.view_index].data(), slot.pinned_grid,
                        std::size_t(slot.actual_items) * sizeof(GridPixelScore));
        } else {
            std::memcpy(depth_view_candidates_[slot.view_index].data(), slot.pinned_depth,
                        std::size_t(slot.actual_items) * sizeof(DepthCandidate));
        }
        slot.state = AsyncSlotState::idle;
    }
}

void SpawningEvidence::flush_async_observations() const {
    const std::size_t base = async_cursor_ % kAsyncSlots;
    for (std::size_t i = 0; i < kAsyncSlots; ++i) {
        auto& slot = async_slots_[(base + i) % kAsyncSlots];
        if (slot.state == AsyncSlotState::count_pending)
            advance_async_slot(slot);
    }
    for (std::size_t i = 0; i < kAsyncSlots; ++i) {
        auto& slot = async_slots_[(base + i) % kAsyncSlots];
        if (slot.state != AsyncSlotState::idle)
            retire_async_slot(slot);
    }
}

MotionNeighbors SpawningEvidence::neighbors(const View& view) const {
    const auto vi = std::size_t(&view - dataset_.views.data());
    const auto& evidence = views_[vi];
    return (evidence.count || (depth_mode_ && (timed_catalogue() || timed_pool() || !view.depth_path.empty())))
        ? evidence.neighbors : MotionNeighbors{};
}

std::filesystem::path SpawningEvidence::frozen_map_path(const std::filesystem::path& root,
                                                        std::size_t view, int step) const {
    return root / std::to_string(step) / (std::to_string(view)+".bin");
}

void SpawningEvidence::observe_grid(std::size_t index, const Camera& camera, NeighborTargets neighbors,
                                     const float* target, const unsigned char* target_bytes,
                                     const float* rgb, const unsigned char* validity,
                                     int grid_w, int grid_h, bool antialias) const {
    if (grid_w <= 0 || grid_h <= 0)
        return;
    const std::size_t pixels = std::size_t(grid_w) * std::size_t(grid_h);
    const unsigned int max_scores = static_cast<unsigned int>(pixels);
    auto& slot = acquire_async_slot(index);
    if (slot.device_grid.size() < max_scores)
        slot.device_grid = DeviceBuffer<GridPixelScore>(max_scores);
    slot.grid_mode = true;
    slot.view_index = index;
    slot.width = grid_w;
    slot.height = grid_h;
    slot.max_items = max_scores;
    slot.actual_items = 0;
    cuda_check(observe_grid_scores(dataset_.views[index].camera, camera, neighbors, target, rgb, validity,
                                   grid_w, grid_h, slot.device_grid.get(), slot.device_count.get(), max_scores,
                                   nullptr, antialias, motion_normalized_, target_bytes, strict_thresholds_));
    cuda_check(cudaMemcpyAsync(slot.pinned_count, slot.device_count.get(),
                               sizeof(unsigned int), cudaMemcpyDeviceToHost, nullptr));
    cuda_check(cudaEventRecord(slot.count_ready, nullptr));
    slot.state = AsyncSlotState::count_pending;
    depth_observed_tiles_ += pixels;
}

void SpawningEvidence::observe(const View& view, const Camera& camera, NeighborTargets neighbors,
                                const float* target, const float* rgb, const unsigned char* validity, bool antialias,
                                int round_step, const unsigned char* target_bytes) const {
    (void)round_step;
    const std::size_t view_idx = std::size_t(&view - dataset_.views.data());
    const auto& evidence = views_[view_idx];
    if (depth_mode_ && view_idx < timed_grid_sizes_.size() && timed_grid_sizes_[view_idx][0] > 0) {
        if (!evidence.neighbors)
            return;
        const auto [gw, gh] = timed_grid_sizes_[view_idx];
        observe_grid(view_idx, camera, neighbors, target, target_bytes, rgb, validity, gw, gh, antialias);
        return;
    }
    if (depth_mode_) {
        if (view.depth_path.empty() || !evidence.neighbors)
            return;
        const std::size_t pixels = std::size_t(camera.width) * std::size_t(camera.height);
        if (!pixels)
            return;
        const unsigned int max_candidates = static_cast<unsigned int>(pixels);
        auto& slot = acquire_async_slot(view_idx);
        if (slot.device_depth.size() < max_candidates)
            slot.device_depth = DeviceBuffer<DepthCandidate>(max_candidates);
        slot.grid_mode = false;
        slot.view_index = view_idx;
        slot.width = camera.width;
        slot.height = camera.height;
        slot.max_items = max_candidates;
        slot.actual_items = 0;
        cuda_check(observe_depth_pixels(view.camera, camera, neighbors, target, rgb,
                                        slot.device_depth.get(), slot.device_count.get(), max_candidates,
                                        nullptr, validity, antialias, motion_normalized_, target_bytes));
        cuda_check(cudaMemcpyAsync(slot.pinned_count, slot.device_count.get(),
                                   sizeof(unsigned int), cudaMemcpyDeviceToHost, nullptr));
        cuda_check(cudaEventRecord(slot.count_ready, nullptr));
        slot.state = AsyncSlotState::count_pending;
        depth_observed_tiles_ += pixels;
        return;
    }
    cuda_check(observe_match_pixels(pixels_.get()+evidence.offset,evidence.count,view.camera,camera,
                                    neighbors,target,rgb,scores_.get(),nullptr,validity,antialias,motion_normalized_,target_bytes));
}

std::size_t SpawningEvidence::depth_qualified_tiles() const {
    flush_async_observations();
    std::size_t count = 0;
    for (const auto& list : grid_view_scores_)
        count += list.size();
    for (const auto& list : depth_view_candidates_)
        count += list.size();
    return count;
}

void SpawningEvidence::next_depth_round(std::size_t inserted) {
    flush_async_observations();
    if (!verified_pool()) {
        const std::size_t n = std::min(inserted, last_selected_keys_.size());
        for (std::size_t i = 0; i < n; ++i)
            used_tile_keys_[last_selected_keys_[i].first].insert(last_selected_keys_[i].second);
    }
    last_selected_keys_.clear();
    for (auto& list : depth_view_candidates_)
        list.clear();
    for (auto& list : grid_view_scores_)
        list.clear();
    std::fill(grid_view_observed_.begin(), grid_view_observed_.end(), std::uint8_t{0});
}

std::vector<std::uint8_t> SpawningEvidence::serialize_depth_evidence() const {
    if (!depth_mode_)
        return {};
    flush_async_observations();
    std::vector<std::uint8_t> buf;
    const auto append = [&](const void* data, std::size_t bytes) {
        const auto* ptr = static_cast<const std::uint8_t*>(data);
        buf.insert(buf.end(), ptr, ptr + bytes);
    };
    append("BLZDEV01", 8);
    const std::uint64_t n_views = dataset_.views.size();
    const std::uint64_t obs_tiles = depth_observed_tiles_;
    append(&n_views, sizeof(n_views));
    append(&obs_tiles, sizeof(obs_tiles));
    for (std::size_t i = 0; i < dataset_.views.size(); ++i) {
        const std::uint8_t obs_flag = i < grid_view_observed_.size() ? grid_view_observed_[i] : 0;
        const std::int32_t sw = i < score_grid_sizes_.size() ? score_grid_sizes_[i][0] : 0;
        const std::int32_t sh = i < score_grid_sizes_.size() ? score_grid_sizes_[i][1] : 0;
        append(&obs_flag, sizeof(obs_flag));
        append(&sw, sizeof(sw));
        append(&sh, sizeof(sh));

        const auto& gscores = grid_view_scores_[i];
        const std::uint32_t ng = static_cast<std::uint32_t>(gscores.size());
        append(&ng, sizeof(ng));
        if (ng)
            append(gscores.data(), std::size_t(ng) * sizeof(GridPixelScore));

        const auto& dcands = depth_view_candidates_[i];
        const std::uint32_t nc = static_cast<std::uint32_t>(dcands.size());
        append(&nc, sizeof(nc));
        if (nc)
            append(dcands.data(), std::size_t(nc) * sizeof(DepthCandidate));

        std::vector<std::uint64_t> keys(used_tile_keys_[i].begin(), used_tile_keys_[i].end());
        std::sort(keys.begin(), keys.end());
        const std::uint32_t nu = static_cast<std::uint32_t>(keys.size());
        append(&nu, sizeof(nu));
        if (nu)
            append(keys.data(), std::size_t(nu) * sizeof(std::uint64_t));
    }
    return buf;
}

void SpawningEvidence::restore_depth_evidence(const std::vector<std::uint8_t>& blob) {
    if (blob.empty() || !depth_mode_)
        return;
    flush_async_observations();
    if (blob.size() < 24 || std::memcmp(blob.data(), "BLZDEV01", 8) != 0)
        throw std::runtime_error("Invalid saved depth spawning evidence");
    std::size_t pos = 8;
    const auto read_raw = [&](void* dst, std::size_t bytes) {
        if (pos + bytes > blob.size())
            throw std::runtime_error("Truncated saved depth spawning evidence");
        std::memcpy(dst, blob.data() + pos, bytes);
        pos += bytes;
    };
    std::uint64_t n_views{}, obs_tiles{};
    read_raw(&n_views, sizeof(n_views));
    read_raw(&obs_tiles, sizeof(obs_tiles));
    if (n_views != dataset_.views.size())
        throw std::runtime_error("Saved depth spawning evidence view count mismatch");
    depth_observed_tiles_ = static_cast<std::size_t>(obs_tiles);
    for (std::size_t i = 0; i < dataset_.views.size(); ++i) {
        std::uint8_t obs_flag{};
        std::int32_t sw{}, sh{};
        read_raw(&obs_flag, sizeof(obs_flag));
        read_raw(&sw, sizeof(sw));
        read_raw(&sh, sizeof(sh));
        grid_view_observed_[i] = obs_flag;
        score_grid_sizes_[i] = {int(sw), int(sh)};

        std::uint32_t ng{};
        read_raw(&ng, sizeof(ng));
        grid_view_scores_[i].resize(ng);
        if (ng)
            read_raw(grid_view_scores_[i].data(), std::size_t(ng) * sizeof(GridPixelScore));

        std::uint32_t nc{};
        read_raw(&nc, sizeof(nc));
        depth_view_candidates_[i].resize(nc);
        if (nc)
            read_raw(depth_view_candidates_[i].data(), std::size_t(nc) * sizeof(DepthCandidate));

        std::uint32_t nu{};
        read_raw(&nu, sizeof(nu));
        used_tile_keys_[i].clear();
        for (std::uint32_t k = 0; k < nu; ++k) {
            std::uint64_t key{};
            read_raw(&key, sizeof(key));
            used_tile_keys_[i].insert(key);
        }
    }
    if (pos != blob.size())
        throw std::runtime_error("Unexpected trailing bytes in saved depth spawning evidence");
}

std::vector<float> SpawningEvidence::load_view_scores(std::size_t vi, int width, int height,
                                                       int round_step) const {
    flush_async_observations();
    const std::size_t area = std::size_t(std::max(0, width)) * std::size_t(std::max(0, height));
    std::vector<float> scores(area, 0.f);
    if (!area || vi >= dataset_.views.size() || !views_[vi].neighbors)
        return scores;
    if (vi < grid_view_observed_.size() && grid_view_observed_[vi]) {
        const auto [sw, sh] = score_grid_sizes_[vi];
        if (sw == width && sh == height) {
            for (const auto& entry : grid_view_scores_[vi]) {
                if (entry.pixel < area && entry.score > scores[entry.pixel])
                    scores[entry.pixel] = entry.score;
            }
        } else if (sw > 0 && sh > 0) {
            for (const auto& entry : grid_view_scores_[vi]) {
                const int sx = int(entry.pixel % std::uint32_t(sw));
                const int sy = int(entry.pixel / std::uint32_t(sw));
                const int dx = std::clamp(int(((float(sx) + 0.5f) * float(width)) / float(sw)), 0, width - 1);
                const int dy = std::clamp(int(((float(sy) + 0.5f) * float(height)) / float(sh)), 0, height - 1);
                auto& cell = scores[std::size_t(dy) * width + dx];
                if (entry.score > cell)
                    cell = entry.score;
            }
        }
        return scores;
    }
    if (timed_catalogue()) {
        std::ifstream frozen(frozen_map_path(frozen_root_, vi, round_step), std::ios::binary);
        if (!frozen && frozen_root_ != previous_frozen_root_)
            frozen = std::ifstream(frozen_map_path(previous_frozen_root_, vi, round_step), std::ios::binary);
        if (!frozen)
            throw std::runtime_error("Missing timed spawning error map for a training camera");
        read_timed_data(frozen, scores.data(), scores.size());
        return scores;
    }
    if (vi < depth_view_candidates_.size() && !depth_view_candidates_[vi].empty()) {
        for (const auto& c : depth_view_candidates_[vi]) {
            const int x = std::clamp(int(c.u * float(width)), 0, width - 1);
            const int y = std::clamp(int(c.v * float(height)), 0, height - 1);
            auto& val = scores[std::size_t(y) * width + x];
            if (c.score > val)
                val = c.score;
        }
    }
    return scores;
}

const std::vector<std::size_t>& SpawningEvidence::peers_for(std::size_t vi) const {
    const auto& view = dataset_.views[vi];
    const auto group = capture_groups_.find(captured_frame_label(view));
    if (group != capture_groups_.end() && group->second.size() >= 2)
        return group->second;
    const long long key = std::llround(double(view.time) * 1e5);
    return same_time_groups_.at(key);
}

std::vector<Seed> SpawningEvidence::choose_verified_seeds(std::size_t limit, float frame_interval, float minimum_sigma,
                                                          int round_step, bool per_timestamp_budget, float timestamp_fraction) {
    flush_async_observations();
    last_selected_keys_.clear();
    if (!limit)
        return {};
    const float interval = frame_interval > 0.f ? frame_interval : training_frame_interval(dataset_);
    if (!(interval > 0.f))
        return {};
    const float sigma = std::max(minimum_sigma, .6f * interval);
    std::map<std::size_t, const std::vector<std::size_t>*> active;
    for (std::size_t i = 0; i < dataset_.views.size(); ++i) {
        if (dataset_.views[i].held_out)
            continue;
        const bool has_scores = (i < grid_view_scores_.size() && !grid_view_scores_[i].empty()) ||
                                (i < depth_view_candidates_.size() && !depth_view_candidates_[i].empty()) ||
                                (timed_catalogue() && i < timed_grid_sizes_.size() && timed_grid_sizes_[i][0] > 0 &&
                                 !(i < grid_view_observed_.size() && grid_view_observed_[i]));
        if (has_scores) {
            const auto& peers = peers_for(i);
            if (peers.size() >= 2)
                active.try_emplace(peers.front(), &peers);
        }
    }
    std::vector<const std::vector<std::size_t>*> groups;
    for (const auto& [_, peers] : active)
        groups.push_back(peers);
    struct Ranked {
        Seed seed;
        float score{};
        std::size_t point{};
        StudioBudgetPoint budget{};
    };
    const auto emit_verified_candidate = [&](std::vector<Ranked>& result,
                                             std::size_t source_slot,
                                             std::uint32_t pixel,
                                             int grid_w, int grid_h,
                                             const Camera& cam,
                                             const std::array<float, 3>& point,
                                             const std::array<float, 3>& velocity,
                                             std::array<std::uint8_t, 3> rgb,
                                             float score,
                                             double center_time,
                                             float seed_time,
                                             const std::array<float, 4>& quat,
                                             std::size_t key) {
        (void)center_time;
        const auto& m = cam.world_to_camera;
        const float z = m[8] * point[0] + m[9] * point[1] + m[10] * point[2] + m[11];
        if (!(z > 0.f) || !std::isfinite(z))
            return;
        Seed seed;
        seed.point = point;
        seed.velocity = velocity;
        seed.rgb = rgb;
        seed.time = seed_time;
        seed.duration = sigma;
        seed.depth_scale = z / std::sqrt(cam.fx * cam.fy * float(grid_w) * float(grid_h) /
                                         (float(cam.width) * float(cam.height)));
        seed.reconstructed_trajectory = true;
        seed.depth_scale = std::max(seed.depth_scale, 1e-7f);
        if (quat[0] > 0.f) {
            seed.spawning_rotation = quat;
            seed.spawning_normal_scale = seed.depth_scale;
        }
        const double x = (double(pixel % std::uint32_t(grid_w)) + .5) * cam.width / grid_w;
        const double y = (double(pixel / std::uint32_t(grid_w)) + .5) * cam.height / grid_h;
        const std::array<int, 4> stratum{
            int(source_slot),
            int(y) / 32,
            int(x) / 32,
            int(std::floor(std::log(double(z)) / std::log1p(.02)))
        };
        auto hash = std::uint64_t{1469598103934665603ULL};
        const auto mix = [&](std::uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
        const auto mix_float = [&](float value) {
            std::uint32_t bits{};
            std::memcpy(&bits, &value, sizeof(bits));
            mix(bits);
        };
        mix(source_slot);
        mix(pixel);
        for (float value : point)
            mix_float(value);
        for (auto value : seed.rgb)
            mix_float(value / 255.f);
        mix_float(seed.depth_scale);
        const bool normal_valid = seed.spawning_normal_scale > 0.f;
        for (float value : normal_valid ? seed.spawning_rotation : std::array<float, 4>{1.f, 0.f, 0.f, 0.f})
            mix_float(value);
        mix_float(normal_valid ? 1.f : 0.f);
        mix_float(score);
        const double pitch = std::sqrt((double(cam.width) / grid_w) * (double(cam.height) / grid_h));
        result.push_back({seed, score, key, {stratum, x, y, pitch, score, pixel, hash}});
    };

    std::vector<std::vector<Ranked>> accepted(groups.size());
    std::vector<double> weights(groups.size());
    parallel_seed_groups(groups.size(), [&](std::size_t g) {
        const auto& peers = *groups[g];
        double center_time = 0.;
        std::size_t native_pixels = 0;
        for (const auto vi : peers) {
            const auto& view = dataset_.views[vi];
            center_time += view.time;
            native_pixels = std::max(native_pixels, std::size_t(view.camera.width) * view.camera.height);
        }
        center_time /= peers.size();
        auto& result = accepted[g];

        if (timed_catalogue()) {
            const auto label = captured_frame_label(dataset_.views[peers.front()]);
            std::ifstream file(timed_catalogue_ / (label + L".bin"), std::ios::binary);
            const auto normals_path = timed_catalogue_ / (label + L".normals");
            std::ifstream normals(normals_path, std::ios::binary);
            if (!normals && std::filesystem::exists(timed_catalogue_ / "studio-support.bin"))
                throw std::runtime_error("Studio timed catalogue is missing a depth-normal map");
            const auto header = catalogue_header(file);
            const auto area = std::size_t(header.width) * header.height;
            struct CameraEvidence {
                const View* view{};
                const Camera* camera{};
                std::vector<std::uint8_t> rgb;
                std::vector<float> scores;
                std::vector<std::array<float, 4>> orientations;
                DepthImage depth;
                bool depth_loaded{};
            };
            std::vector<CameraEvidence> evidence(header.cameras);
            for (auto& entry : evidence) {
                std::uint32_t index{};
                float timestamp{};
                read_timed_data(file, &index, 1);
                read_timed_data(file, &timestamp, 1);
                if (index >= dataset_.views.size() || captured_frame_label(dataset_.views[index]) != label ||
                    std::abs(timestamp - dataset_.views[index].time) > 1e-5f ||
                    timed_grid_sizes_[index] != std::array<int, 2>{int(header.width), int(header.height)})
                    throw std::runtime_error("Timed spawning camera metadata changed after loading");
                entry.view = &dataset_.views[index];
                entry.camera = &entry.view->camera;
                entry.rgb.resize(3 * area);
                read_timed_data(file, entry.rgb.data(), entry.rgb.size());
                if (normals.is_open()) {
                    entry.orientations.resize(area);
                    read_timed_data(normals, entry.orientations.data(), entry.orientations.size());
                }
                entry.scores = load_view_scores(index, int(header.width), int(header.height), round_step);
            }
            const auto stride = 3 + header.cameras;
            const auto remaining = std::filesystem::file_size(timed_catalogue_ / (label + L".bin")) -
                                   std::uint64_t(file.tellg());
            if (remaining != std::uint64_t(header.points) * stride * sizeof(std::uint32_t))
                throw std::runtime_error("Timed catalogue point count disagrees with the file size");
            std::vector<std::uint32_t> rows(std::size_t(header.points) * stride);
            read_timed_data(file, rows.data(), rows.size());
            for (std::size_t pi = 0; pi < header.points; ++pi) {
                const auto* packed = rows.data() + pi * stride;
                std::array<float, 3> point;
                std::memcpy(point.data(), packed, sizeof(point));
                const auto* pixels = packed + 3;
                for (std::size_t source = 0; source < evidence.size(); ++source) {
                    const auto& owner = evidence[source];
                    const auto pixel = pixels[source];
                    const auto key = pi * evidence.size() + source;
                    if (pixel >= area || key >= verified_point_key)
                        continue;
                    const float score = owner.scores[pixel];
                    if (!(score > 0.f))
                        continue;
                    const auto* rgb = owner.rgb.data() + 3 * pixel;
                    bool supported = false, blocked = false;
                    for (std::size_t other = 0; other < evidence.size(); ++other) {
                        const auto partner_pixel = pixels[other];
                        if (other == source || partner_pixel >= area)
                            continue;
                        const auto* partner = evidence[other].rgb.data() + 3 * partner_pixel;
                        const int difference = std::abs(int(rgb[0]) - partner[0]) +
                            std::abs(int(rgb[1]) - partner[1]) + std::abs(int(rgb[2]) - partner[2]);
                        if (difference <= 91) {
                            supported = true;
                            blocked |= other < source && evidence[other].scores[partner_pixel] > 0.f;
                        }
                    }
                    if (!supported || blocked)
                        continue;
                    auto& owner_mut = evidence[source];
                    std::array<float, 4> quat{0.f, 0.f, 0.f, 0.f};
                    if (!owner_mut.orientations.empty()) {
                        quat = owner_mut.orientations[pixel];
                    } else if (owner_mut.view && !owner_mut.view->depth_path.empty()) {
                        if (!owner_mut.depth_loaded) {
                            owner_mut.depth_loaded = true;
                            try { owner_mut.depth = read_depth_map(*owner_mut.view); } catch (...) {}
                        }
                        const int gx = int(pixel % header.width), gy = int(pixel / header.width);
                        quat = compute_pixel_normal_quat(owner_mut.depth, *owner_mut.camera,
                                                         gx, gy, int(header.width), int(header.height));
                    }
                    emit_verified_candidate(result, source, pixel, int(header.width), int(header.height),
                                            *owner.camera, point, {0.f, 0.f, 0.f}, {rgb[0], rgb[1], rgb[2]},
                                            score, center_time, float(center_time), quat, key);
                }
            }
        } else if (timed_pool()) {
            const PackedTimedFrame* tf_ptr = nullptr;
            for (const auto vi : peers) {
                const auto it = timed_frame_by_view_.find(vi);
                if (it != timed_frame_by_view_.end()) {
                    tf_ptr = &timed_frames_[it->second];
                    break;
                }
            }
            if (!tf_ptr) {
                auto best_it = timed_frames_.end();
                double best_dt = .5 * double(interval);
                for (auto it = timed_frames_.begin(); it != timed_frames_.end(); ++it) {
                    const double dt = std::abs(double(it->time) - center_time);
                    if (dt <= best_dt) {
                        best_dt = dt;
                        best_it = it;
                    }
                }
                if (best_it != timed_frames_.end())
                    tf_ptr = &*best_it;
            }
            if (!tf_ptr)
                return;
            const auto& tf = *tf_ptr;
            const int gw = tf.grid_width, gh = tf.grid_height;
            const std::size_t area = std::size_t(gw) * std::size_t(gh);
            struct CameraEvidence {
                const View* view{};
                const Camera* camera{};
                std::vector<float> scores;
                DepthImage depth;
                bool depth_loaded{};
            };
            std::vector<CameraEvidence> evidence(tf.views.size());
            bool any_positive = false;
            for (std::size_t c = 0; c < tf.views.size(); ++c) {
                const auto vi = tf.views[c];
                if (vi >= dataset_.views.size() || dataset_.views[vi].held_out)
                    continue;
                auto& entry = evidence[c];
                entry.view = &dataset_.views[vi];
                entry.camera = &entry.view->camera;
                entry.scores = load_view_scores(vi, gw, gh, round_step);
                if (!any_positive) {
                    any_positive = std::any_of(entry.scores.begin(), entry.scores.end(),
                                               [](float s) { return s > 0.f; });
                }
            }
            if (!any_positive)
                return;
            const auto tracks = read_packed_timed_frame(timed_pool_, tf.offset, tf.size,
                                                        tf.track_count, tf.obs_count);
            std::size_t obs_pos = 0;
            for (std::size_t pi = 0; pi < tracks.xyz.size(); ++pi) {
                const std::size_t deg = tracks.obs_deg[pi];
                const auto* span = tracks.obs.data() + obs_pos;
                obs_pos += deg;
                const auto& point = tracks.xyz[pi];
                for (std::size_t a = 0; a < deg; ++a) {
                    const auto& o_src = span[a];
                    const std::size_t source = o_src.cam_slot;
                    if (source >= evidence.size() || !evidence[source].camera ||
                        o_src.gx >= gw || o_src.gy >= gh)
                        continue;
                    const std::uint32_t pixel = std::uint32_t(o_src.gy) * std::uint32_t(gw) + o_src.gx;
                    if (pixel >= area)
                        continue;
                    const float score = evidence[source].scores[pixel];
                    if (!(score > 0.f))
                        continue;
                    const std::size_t key = pi * evidence.size() + source;
                    if (key >= verified_point_key)
                        continue;
                    bool supported = false, blocked = false;
                    for (std::size_t b = 0; b < deg; ++b) {
                        if (b == a)
                            continue;
                        const auto& o_oth = span[b];
                        const std::size_t other = o_oth.cam_slot;
                        if (other >= evidence.size() || !evidence[other].camera ||
                            o_oth.gx >= gw || o_oth.gy >= gh)
                            continue;
                        const int diff = std::abs(int(o_src.r) - int(o_oth.r)) +
                                         std::abs(int(o_src.g) - int(o_oth.g)) +
                                         std::abs(int(o_src.b) - int(o_oth.b));
                        if (diff <= 91) {
                            supported = true;
                            const std::uint32_t partner_pixel =
                                std::uint32_t(o_oth.gy) * std::uint32_t(gw) + o_oth.gx;
                            blocked |= other < source && partner_pixel < evidence[other].scores.size() &&
                                       evidence[other].scores[partner_pixel] > 0.f;
                        }
                    }
                    if (!supported || blocked)
                        continue;
                    auto& owner = evidence[source];
                    std::array<float, 4> quat{0.f, 0.f, 0.f, 0.f};
                    if (owner.view && !owner.view->depth_path.empty()) {
                        if (!owner.depth_loaded) {
                            owner.depth_loaded = true;
                            try { owner.depth = read_depth_map(*owner.view); } catch (...) {}
                        }
                        quat = compute_pixel_normal_quat(owner.depth, *owner.camera,
                                                         int(o_src.gx), int(o_src.gy), gw, gh);
                    }
                    emit_verified_candidate(result, source, pixel, gw, gh, *owner.camera,
                                            point, {0.f, 0.f, 0.f}, {o_src.r, o_src.g, o_src.b},
                                            score, center_time, float(center_time), quat, key);
                }
            }
        } else {
            struct Observation {
                const View* view{};
                DepthImage depth;
                std::array<float, 3> center{};
                std::array<int, 2> grid{};
                std::vector<float> scores;
            };
            std::vector<Observation> observations;
            observations.reserve(peers.size());
            for (const auto vi : peers) {
                const auto& view = dataset_.views[vi];
                const auto& cam = view.camera;
                auto& observation = observations.emplace_back();
                observation.view = &view;
                const auto& m = cam.world_to_camera;
                for (int axis = 0; axis < 3; ++axis)
                    observation.center[axis] = -(m[axis] * m[3] + m[axis + 4] * m[7] + m[axis + 8] * m[11]);
                observation.depth = read_depth_map(view);
                if (observation.depth.width > 0 && observation.depth.height > 0) {
                    observation.grid = {observation.depth.width, observation.depth.height};
                    observation.scores = load_view_scores(vi, observation.depth.width, observation.depth.height, round_step);
                }
            }
            auto frame = std::lower_bound(dense_frames_.begin(), dense_frames_.end(), center_time,
                                          [](const auto& a, double t) { return a.time < t; });
            if (frame != dense_frames_.begin() && (frame == dense_frames_.end() ||
                center_time - std::prev(frame)->time < frame->time - center_time))
                --frame;
            if (frame == dense_frames_.end() || std::abs(frame->time - center_time) > .5f * interval)
                return;
            const auto points = read_packed_dense_frame(dense_pool_, frame->offset, frame->size,
                                                       frame->static_count, frame->moving_count);
            struct Hit {
                std::size_t slot;
                int dx, dy;
                std::uint32_t pixel;
                float score;
                std::array<float, 3> ray;
            };
            std::vector<Hit> hits;
            hits.reserve(observations.size());
            const float maximum_cosine = std::cos(3.14159265358979323846f / 180.f);
            for (std::size_t pi = 0; pi < points.size(); ++pi) {
                const auto& point = points[pi];
                hits.clear();
                for (std::size_t slot = 0; slot < observations.size(); ++slot) {
                    const auto& observation = observations[slot];
                    const auto& depth = observation.depth;
                    if (depth.width <= 0 || depth.height <= 0)
                        continue;
                    const auto& view = *observation.view;
                    const auto& cam = view.camera;
                    const auto& m = cam.world_to_camera;
                    const float dt = view.time - frame->time;
                    const float x = point.x + point.vx * dt;
                    const float y = point.y + point.vy * dt;
                    const float z = point.z + point.vz * dt;
                    const float cz = m[8] * x + m[9] * y + m[10] * z + m[11];
                    if (!(cz > 0.f) || !std::isfinite(cz))
                        continue;
                    const float px = (m[0] * x + m[1] * y + m[2] * z + m[3]) / cz * cam.fx + cam.cx;
                    const float py = (m[4] * x + m[5] * y + m[6] * z + m[7]) / cz * cam.fy + cam.cy;
                    if (!(px >= 0.f && py >= 0.f && px < float(cam.width) && py < float(cam.height)))
                        continue;
                    const float u = px / float(cam.width), v = py / float(cam.height);
                    const int dx = std::min(depth.width - 1, int(u * depth.width));
                    const int dy = std::min(depth.height - 1, int(v * depth.height));
                    const std::uint32_t pixel = std::uint32_t(dy) * std::uint32_t(depth.width) + std::uint32_t(dx);
                    const float measured = depth.pixels[pixel];
                    if (!(measured > 0.f) || std::abs(measured - cz) > .02f * std::max(measured, cz))
                        continue;
                    std::array<float, 3> ray{
                        x - observation.center[0],
                        y - observation.center[1],
                        z - observation.center[2]
                    };
                    const float length = std::hypot(ray[0], ray[1], ray[2]);
                    if (length <= 1e-6f)
                        continue;
                    for (auto& component : ray)
                        component /= length;
                    const float score = pixel < observation.scores.size() ? observation.scores[pixel] : 0.f;
                    hits.push_back({slot, dx, dy, pixel, score, ray});
                }
                if (hits.size() < 2)
                    continue;
                bool separated = false;
                for (std::size_t i = 0; i < hits.size() && !separated; ++i)
                    for (std::size_t j = i + 1; j < hits.size(); ++j)
                        if (std::abs(hits[i].ray[0] * hits[j].ray[0] +
                                     hits[i].ray[1] * hits[j].ray[1] +
                                     hits[i].ray[2] * hits[j].ray[2]) <= maximum_cosine) {
                            separated = true;
                            break;
                        }
                if (!separated)
                    continue;
                for (std::size_t a = 0; a < hits.size(); ++a) {
                    const auto& h_src = hits[a];
                    if (!(h_src.score > 0.f))
                        continue;
                    bool blocked = false;
                    for (std::size_t b = 0; b < hits.size(); ++b) {
                        if (b != a && hits[b].slot < h_src.slot && hits[b].score > 0.f) {
                            blocked = true;
                            break;
                        }
                    }
                    if (blocked)
                        continue;
                    const auto& obs = observations[h_src.slot];
                    const std::size_t key = pi * observations.size() + h_src.slot;
                    if (key >= verified_point_key)
                        continue;
                    const auto quat = compute_pixel_normal_quat(obs.depth, obs.view->camera,
                                                                h_src.dx, h_src.dy, obs.depth.width, obs.depth.height);
                    emit_verified_candidate(result, h_src.slot, h_src.pixel, obs.depth.width, obs.depth.height,
                                            obs.view->camera, {point.x, point.y, point.z},
                                            {point.vx, point.vy, point.vz},
                                            {point.r, point.g, point.b}, h_src.score,
                                            center_time, frame->time, quat, key);
                }
            }
        }

        if (per_timestamp_budget) {
            std::vector<StudioBudgetPoint> points;
            points.reserve(result.size());
            for (const auto& row : result)
                points.push_back(row.budget);
            const double frac = timestamp_fraction > 0.f ? double(timestamp_fraction) : timestamp_seed_fraction;
            const auto selected = studio_spatial_budget(points, std::size_t(native_pixels * frac));
            std::vector<Ranked> budgeted;
            budgeted.reserve(selected.size());
            for (const auto& choice : selected) {
                auto row = result[choice.index];
                row.seed.depth_scale *= choice.footprint;
                weights[g] += row.score;
                budgeted.push_back(row);
            }
            result = std::move(budgeted);
        } else {
            for (const auto& row : result)
                weights[g] += row.score;
            // Bound per-group retention before quota allocation so divided-budget mode
            // never holds tens of millions of unbudgeted candidates across all frames at once.
            const std::size_t max_per_group = std::min<std::size_t>(
                limit, std::max<std::size_t>(4096, (limit * 3) / std::max<std::size_t>(1, groups.size())));
            if (result.size() > max_per_group) {
                std::nth_element(result.begin(), result.begin() + max_per_group, result.end(),
                                 [](const Ranked& a, const Ranked& b) {
                                     return a.score != b.score ? a.score > b.score : a.budget.identity < b.budget.identity;
                                 });
                result.resize(max_per_group);
                result.shrink_to_fit();
            }
        }
    });

    std::vector<std::size_t> counts;
    counts.reserve(accepted.size());
    for (const auto& group : accepted)
        counts.push_back(group.size());
    const auto quotas = studio_round_quotas(counts, weights, limit);
    if (!per_timestamp_budget) {
        parallel_seed_groups(accepted.size(), [&](std::size_t g) {
            auto& rows = accepted[g];
            const std::size_t q = quotas[g];
            if (!q || q >= rows.size())
                return;
            std::vector<StudioBudgetPoint> points;
            points.reserve(rows.size());
            for (const auto& row : rows)
                points.push_back(row.budget);
            const auto selected = studio_spatial_budget(points, q);
            std::vector<Ranked> budgeted;
            budgeted.reserve(selected.size());
            for (const auto& choice : selected) {
                auto row = rows[choice.index];
                row.seed.depth_scale *= choice.footprint;
                budgeted.push_back(row);
            }
            rows = std::move(budgeted);
        });
    }
    std::vector<Seed> result;
    result.reserve(std::accumulate(quotas.begin(), quotas.end(), std::size_t{}));
    float largest_footprint = 1.f;
    std::size_t resized = 0;
    for (std::size_t g = 0; g < accepted.size(); ++g) {
        auto& rows = accepted[g];
        if (per_timestamp_budget && quotas[g] < rows.size())
            std::partial_sort(rows.begin(), rows.begin() + quotas[g], rows.end(), [](const Ranked& a, const Ranked& b) {
                return a.score != b.score ? a.score > b.score : a.budget.identity < b.budget.identity;
            });
        const std::size_t take = std::min(quotas[g], rows.size());
        for (std::size_t i = 0; i < take; ++i) {
            const auto& row = rows[i];
            result.push_back(row.seed);
            last_selected_keys_.emplace_back(groups[g]->front(), verified_point_key | row.point);
            const auto normal = row.seed.spawning_normal_scale;
            if (normal > 0.f && row.seed.depth_scale > normal) {
                ++resized;
                largest_footprint = std::max(largest_footprint, row.seed.depth_scale / normal);
            }
        }
        std::vector<Ranked>().swap(rows);
    }
    std::cout << "Studio seed budget: " << std::accumulate(counts.begin(), counts.end(), std::size_t{})
              << " per-timestamp survivors, " << result.size() << " round selections, " << resized
              << " enlarged normal-aligned footprints (max " << largest_footprint << "x)" << std::endl;
    return result;
}

std::vector<Seed> SpawningEvidence::choose_depth_seeds(std::size_t limit, float frame_interval, float minimum_sigma,
                                                       int round_step, bool per_timestamp_budget, float timestamp_fraction) {
    flush_async_observations();
    if (verified_pool())
        return choose_verified_seeds(limit, frame_interval, minimum_sigma, round_step,
                                     per_timestamp_budget, timestamp_fraction);
    last_selected_keys_.clear();
    if (!limit)
        return {};
    const float interval = frame_interval > 0.f ? frame_interval : training_frame_interval(dataset_);
    const float default_duration = std::max(minimum_sigma, interval > 0.f ? 0.6f * interval : 0.012f);
    const float cos_min_angle = std::cos(1.0f * 3.14159265358979323846f / 180.f);
    constexpr float depth_relative = 0.02f;
    constexpr float max_reproj_sq = 1.5f * 1.5f;
    constexpr float max_rgb_l1 = 0.12f * 3.f * 255.f;

    std::map<std::size_t, const std::vector<std::size_t>*> active_groups_map;
    for (std::size_t v = 0; v < depth_view_candidates_.size(); ++v) {
        if (depth_view_candidates_[v].empty())
            continue;
        const auto& peers = peers_for(v);
        active_groups_map.try_emplace(peers.front(), &peers);
    }
    if (active_groups_map.empty())
        return {};

    std::vector<const std::vector<std::size_t>*> group_list;
    group_list.reserve(active_groups_map.size());
    for (const auto& [_, peers_ptr] : active_groups_map)
        group_list.push_back(peers_ptr);

    struct AcceptedSeed {
        float score;
        std::size_t view_idx;
        std::uint64_t tile_key;
        Seed seed;
    };
    std::vector<std::vector<AcceptedSeed>> per_group_accepted(group_list.size());
    std::atomic<std::size_t> next_group{0};
    std::mutex error_mutex;
    std::exception_ptr worker_error;

    auto process_group = [&](std::size_t g) {
        const auto& peers = *group_list[g];
        const std::size_t n_peers = peers.size();
        auto& out = per_group_accepted[g];

        std::unordered_map<std::size_t, DepthImage> depth_cache;
        auto get_depth = [&](std::size_t vi) -> const DepthImage* {
            auto it = depth_cache.find(vi);
            if (it != depth_cache.end())
                return it->second.width > 0 ? &it->second : nullptr;
            try {
                auto img = read_depth_map(dataset_.views[vi]);
                auto [ins, _] = depth_cache.emplace(vi, std::move(img));
                return &ins->second;
            } catch (...) {
                depth_cache.emplace(vi, DepthImage{});
                return nullptr;
            }
        };
        using RgbBuffer = decltype(read_training_rgb(dataset_.views[0]));
        std::unordered_map<std::size_t, RgbBuffer> rgb_cache;
        auto get_rgb = [&](std::size_t vi) -> const RgbBuffer& {
            auto it = rgb_cache.find(vi);
            if (it != rgb_cache.end())
                return it->second;
            auto [ins, _] = rgb_cache.emplace(vi, read_training_rgb(dataset_.views[vi]));
            return ins->second;
        };

        std::vector<std::vector<std::uint8_t>> accepted_bitmap(n_peers);
        std::vector<float> cell_score;
        std::vector<int> active_cells;

        for (std::size_t slot = 0; slot < n_peers; ++slot) {
            const std::size_t vi = peers[slot];
            const auto& cands = depth_view_candidates_[vi];
            if (cands.empty())
                continue;
            const auto* depth = get_depth(vi);
            if (!depth)
                continue;
            const int dw = depth->width, dh = depth->height;
            const std::size_t grid_size = std::size_t(dw) * dh;
            cell_score.assign(grid_size, 0.f);
            active_cells.clear();
            const auto& used = used_tile_keys_[vi];
            for (const auto& c : cands) {
                if (!(c.score > 0.f))
                    continue;
                const int dx = std::clamp(int(c.u * dw), 0, dw - 1);
                const int dy = std::clamp(int(c.v * dh), 0, dh - 1);
                const std::uint64_t pkey = (std::uint64_t(std::uint32_t(dy)) << 32) | std::uint32_t(dx);
                if (used.find(pkey) != used.end())
                    continue;
                const std::size_t idx = std::size_t(dy) * dw + dx;
                const float z = depth->pixels[idx];
                if (!(z > 0.f && std::isfinite(z)))
                    continue;
                if (cell_score[idx] == 0.f)
                    active_cells.push_back(int(idx));
                if (c.score > cell_score[idx])
                    cell_score[idx] = c.score;
            }
            if (active_cells.empty())
                continue;

            const auto& view = dataset_.views[vi];
            const auto& cam = view.camera;
            const float sx = float(dw) / float(cam.width);
            const float sy = float(dh) / float(cam.height);
            const float fx_d = cam.fx * sx, fy_d = cam.fy * sy;
            const float cx_d = cam.cx * sx, cy_d = cam.cy * sy;
            const float inv_focal_d = 1.f / std::sqrt(fx_d * fy_d);
            const auto& m = cam.world_to_camera;
            const std::array<float, 3> center{
                -(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]),
                -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11])
            };
            const auto& src_img = get_rgb(vi);

            for (const int idx_i : active_cells) {
                const std::size_t idx = std::size_t(idx_i);
                const int dy = idx_i / dw, dx = idx_i % dw;
                const float z = depth->pixels[idx];
                const float u_d = float(dx) + 0.5f, v_d = float(dy) + 0.5f;
                const float cx = (u_d - cx_d) * z / fx_d;
                const float cy = (v_d - cy_d) * z / fy_d;
                const float tx = cx - m[3], ty = cy - m[7], tz = z - m[11];
                const std::array<float, 3> xyz{
                    m[0] * tx + m[4] * ty + m[8] * tz,
                    m[1] * tx + m[5] * ty + m[9] * tz,
                    m[2] * tx + m[6] * ty + m[10] * tz
                };

                const int rx = std::clamp(int((u_d / float(dw)) * cam.width), 0, cam.width - 1);
                const int ry = std::clamp(int((v_d / float(dh)) * cam.height), 0, cam.height - 1);
                const std::size_t rbase = (std::size_t(ry) * cam.width + rx) * 3;
                const float sr = float(src_img[rbase]);
                const float sg = float(src_img[rbase + 1]);
                const float sb = float(src_img[rbase + 2]);

                int support = 1;
                float sum_r = sr, sum_g = sg, sum_b = sb;
                bool owned = true;

                if (n_peers >= 2) {
                    float d0[3]{xyz[0] - center[0], xyz[1] - center[1], xyz[2] - center[2]};
                    const float l0 = std::sqrt(d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]);
                    if (l0 > 1e-6f) { d0[0] /= l0; d0[1] /= l0; d0[2] /= l0; }

                    for (std::size_t other_slot = 0; other_slot < n_peers; ++other_slot) {
                        if (other_slot == slot)
                            continue;
                        const std::size_t other_vi = peers[other_slot];
                        const auto* odepth = get_depth(other_vi);
                        if (!odepth)
                            continue;
                        const auto& ocam = dataset_.views[other_vi].camera;
                        const int odw = odepth->width, odh = odepth->height;
                        const float osx = float(odw) / float(ocam.width);
                        const float osy = float(odh) / float(ocam.height);
                        const float ofx_d = ocam.fx * osx, ofy_d = ocam.fy * osy;
                        const float ocx_d = ocam.cx * osx, ocy_d = ocam.cy * osy;
                        const auto& om = ocam.world_to_camera;
                        const float ox = om[0] * xyz[0] + om[1] * xyz[1] + om[2] * xyz[2] + om[3];
                        const float oy = om[4] * xyz[0] + om[5] * xyz[1] + om[6] * xyz[2] + om[7];
                        const float oz = om[8] * xyz[0] + om[9] * xyz[1] + om[10] * xyz[2] + om[11];
                        if (!(oz > 0.f && std::isfinite(oz)))
                            continue;
                        const float ou_d = ox / oz * ofx_d + ocx_d;
                        const float ov_d = oy / oz * ofy_d + ocy_d;
                        if (!std::isfinite(ou_d) || !std::isfinite(ov_d))
                            continue;
                        const int odx = int(std::floor(ou_d));
                        const int ody = int(std::floor(ov_d));
                        if (odx < 0 || odx >= odw || ody < 0 || ody >= odh)
                            continue;
                        const std::size_t oidx = std::size_t(ody) * odw + odx;
                        const float z_other = odepth->pixels[oidx];
                        if (!(z_other > 0.f && std::isfinite(z_other)))
                            continue;
                        if (std::abs(z_other - oz) > depth_relative * std::max(z_other, oz))
                            continue;

                        const float ou_center = float(odx) + 0.5f, ov_center = float(ody) + 0.5f;
                        const float bcx = (ou_center - ocx_d) * z_other / ofx_d;
                        const float bcy = (ov_center - ocy_d) * z_other / ofy_d;
                        const float btx = bcx - om[3], bty = bcy - om[7], btz = z_other - om[11];
                        const float bwx = om[0] * btx + om[4] * bty + om[8] * btz;
                        const float bwy = om[1] * btx + om[5] * bty + om[9] * btz;
                        const float bwz = om[2] * btx + om[6] * bty + om[10] * btz;
                        const float bz = m[8] * bwx + m[9] * bwy + m[10] * bwz + m[11];
                        if (!(bz > 0.f && std::isfinite(bz)))
                            continue;
                        const float bx = m[0] * bwx + m[1] * bwy + m[2] * bwz + m[3];
                        const float by = m[4] * bwx + m[5] * bwy + m[6] * bwz + m[7];
                        const float bu_d = bx / bz * fx_d + cx_d;
                        const float bv_d = by / bz * fy_d + cy_d;
                        const float du = bu_d - u_d, dv = bv_d - v_d;
                        if (!(std::isfinite(du) && std::isfinite(dv)) || du * du + dv * dv > max_reproj_sq)
                            continue;

                        const std::array<float, 3> ocenter{
                            -(om[0] * om[3] + om[4] * om[7] + om[8] * om[11]),
                            -(om[1] * om[3] + om[5] * om[7] + om[9] * om[11]),
                            -(om[2] * om[3] + om[6] * om[7] + om[10] * om[11])
                        };
                        float d1[3]{xyz[0] - ocenter[0], xyz[1] - ocenter[1], xyz[2] - ocenter[2]};
                        const float l1 = std::sqrt(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]);
                        if (l1 > 1e-6f) { d1[0] /= l1; d1[1] /= l1; d1[2] /= l1; }
                        const float dot = std::abs(d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2]);
                        if (dot > cos_min_angle)
                            continue;

                        const auto& other_img = get_rgb(other_vi);
                        const int orx = std::clamp(int((ou_center / float(odw)) * ocam.width), 0, ocam.width - 1);
                        const int ory = std::clamp(int((ov_center / float(odh)) * ocam.height), 0, ocam.height - 1);
                        const std::size_t orbase = (std::size_t(ory) * ocam.width + orx) * 3;
                        const float or_c = float(other_img[orbase]);
                        const float og_c = float(other_img[orbase + 1]);
                        const float ob_c = float(other_img[orbase + 2]);
                        if (std::abs(sr - or_c) + std::abs(sg - og_c) + std::abs(sb - ob_c) > max_rgb_l1)
                            continue;

                        ++support;
                        sum_r += or_c;
                        sum_g += og_c;
                        sum_b += ob_c;
                        if (other_slot < slot && !accepted_bitmap[other_slot].empty() &&
                            accepted_bitmap[other_slot][oidx]) {
                            owned = false;
                        }
                    }
                    if (support < 2)
                        continue;
                }

                if (accepted_bitmap[slot].empty())
                    accepted_bitmap[slot].assign(grid_size, 0);
                accepted_bitmap[slot][idx] = 1;
                if (!owned)
                    continue;

                const float inv_sup = 1.f / float(support);
                Seed s;
                s.point = xyz;
                s.rgb = {
                    static_cast<std::uint8_t>(std::clamp(int(std::lround(sum_r * inv_sup)), 0, 255)),
                    static_cast<std::uint8_t>(std::clamp(int(std::lround(sum_g * inv_sup)), 0, 255)),
                    static_cast<std::uint8_t>(std::clamp(int(std::lround(sum_b * inv_sup)), 0, 255))
                };
                s.time = view.time;
                s.duration = default_duration;
                s.depth_scale = std::max(1e-7f, z * inv_focal_d);
                s.reconstructed_trajectory = true;
                const std::uint64_t pkey = (std::uint64_t(std::uint32_t(dy)) << 32) | std::uint32_t(dx);
                out.push_back({cell_score[idx], vi, pkey, s});
            }
        }
    };

    const std::size_t worker_count = std::min<std::size_t>(
        group_list.size(), std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8));
    auto worker_fn = [&]() {
        for (;;) {
            const std::size_t g = next_group.fetch_add(1, std::memory_order_relaxed);
            if (g >= group_list.size())
                break;
            try {
                process_group(g);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!worker_error)
                    worker_error = std::current_exception();
                return;
            }
        }
    };
    if (worker_count <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(worker_count);
        for (std::size_t w = 0; w < worker_count; ++w)
            workers.emplace_back(worker_fn);
        for (auto& t : workers)
            t.join();
    }
    if (worker_error)
        std::rethrow_exception(worker_error);

    std::size_t total_accepted = 0;
    for (const auto& vec : per_group_accepted)
        total_accepted += vec.size();
    if (!total_accepted)
        return {};

    std::vector<AcceptedSeed> accepted;
    accepted.reserve(total_accepted);
    for (auto& vec : per_group_accepted) {
        accepted.insert(accepted.end(), vec.begin(), vec.end());
        std::vector<AcceptedSeed>().swap(vec);
    }

    auto higher_priority = [](const AcceptedSeed& a, const AcceptedSeed& b) {
        if (a.score != b.score)
            return a.score > b.score;
        if (a.view_idx != b.view_idx)
            return a.view_idx < b.view_idx;
        return a.tile_key < b.tile_key;
    };
    const std::size_t keep = std::min(accepted.size(), limit);
    if (keep < accepted.size()) {
        std::partial_sort(accepted.begin(), accepted.begin() + keep, accepted.end(), higher_priority);
        accepted.resize(keep);
    } else {
        std::sort(accepted.begin(), accepted.end(), higher_priority);
    }

    std::vector<Seed> result;
    result.reserve(accepted.size());
    last_selected_keys_.reserve(accepted.size());
    for (const auto& item : accepted) {
        result.push_back(item.seed);
        last_selected_keys_.emplace_back(item.view_idx, item.tile_key);
    }
    return result;
}

std::vector<std::size_t> SpawningEvidence::choose(const std::vector<float>& scores, std::size_t limit) const {
    std::vector<std::pair<float,std::size_t>> ranked;
    for (std::size_t i = 0; i < dataset_.seed_matches.size(); ++i) {
        const float paired = std::min(scores[2*i],scores[2*i+1]);
        if (paired > 0.f)
            ranked.emplace_back(paired,i);
    }
    limit = std::min(limit,ranked.size());
    std::partial_sort(ranked.begin(),ranked.begin()+limit,ranked.end(),std::greater<>());
    std::vector<std::size_t> matches;
    matches.reserve(limit);
    for (std::size_t i = 0; i < limit; ++i)
        matches.push_back(ranked[i].second);
    return matches;
}

void SpawningEvidence::next_round(std::vector<float>& scores, const std::vector<std::size_t>& inserted) {
    for (auto& score : scores)
        if (score != used_match_score)
            score = 0.f;
    for (const auto match : inserted)
        scores[2*match] = scores[2*match+1] = used_match_score;
    restore(scores);
}
}
