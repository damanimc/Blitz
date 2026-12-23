#pragma once
#include "capture/dataset.hpp"
#include "capture/binary_archive.hpp"
#include "cuda/buffer.hpp"
#include "cuda/target.hpp"
#include <array>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace blitz {
struct MotionNeighbors {
    const View* previous{};
    const View* following{};
    explicit operator bool() const { return previous || following; }
};

class SpawningEvidence {
public:
    SpawningEvidence(const Dataset& dataset, bool motion_normalized,
                      const std::filesystem::path& timed_catalogue = {},
                      const std::filesystem::path& output = {},
                      const std::filesystem::path& previous_output = {},
                      bool strict_thresholds = false);
    ~SpawningEvidence();
    SpawningEvidence(const SpawningEvidence&) = delete;
    SpawningEvidence& operator=(const SpawningEvidence&) = delete;
    MotionNeighbors neighbors(const View& view) const;
    void observe(const View& view, const Camera& camera, NeighborTargets neighbors,
                 const float* target, const float* rgb, const unsigned char* validity, bool antialias,
                 int round_step = 0, const unsigned char* target_bytes = nullptr) const;
    std::vector<std::size_t> choose(const std::vector<float>& scores, std::size_t limit) const;
    std::vector<Seed> choose_depth_seeds(std::size_t limit, float frame_interval, float minimum_sigma,
                                         int round_step = 0, bool per_timestamp_budget = false,
                                         float timestamp_fraction = 0.03f);
    std::vector<float> download() const { return scores_.get() ? scores_.download() : std::vector<float>{}; }
    void restore(const std::vector<float>& scores) {
        if (!scores.empty() && scores_.get())
            scores_.upload(scores.data(),scores.size());
    }
    std::vector<std::uint8_t> serialize_depth_evidence() const;
    void restore_depth_evidence(const std::vector<std::uint8_t>& blob);
    std::size_t seed(std::size_t match) const { return dataset_.seed_matches[match].seed; }
    void next_round(std::vector<float>& scores, const std::vector<std::size_t>& inserted);
    void next_depth_round(std::size_t inserted);
    std::size_t candidates() const { return candidates_; }
    bool depth_mode() const { return depth_mode_; }
    bool verified_pool() const { return timed_catalogue() || timed_pool() || !dense_frames_.empty(); }
    bool timed_pool() const { return !timed_frames_.empty(); }
    bool timed_catalogue() const { return !timed_catalogue_.empty(); }
    std::size_t depth_observed_tiles() const { return depth_observed_tiles_; }
    std::size_t depth_qualified_tiles() const;

private:
    enum class AsyncSlotState : std::uint8_t { idle, count_pending, copy_pending };
    struct AsyncObservationSlot {
        AsyncSlotState state = AsyncSlotState::idle;
        bool grid_mode = false;
        std::size_t view_index = 0;
        int width = 0, height = 0;
        unsigned int max_items = 0;
        unsigned int actual_items = 0;
        unsigned int* pinned_count = nullptr;
        DeviceBuffer<unsigned int> device_count{0};
        DeviceBuffer<GridPixelScore> device_grid{0};
        DeviceBuffer<DepthCandidate> device_depth{0};
        GridPixelScore* pinned_grid = nullptr;
        std::size_t pinned_grid_capacity = 0;
        DepthCandidate* pinned_depth = nullptr;
        std::size_t pinned_depth_capacity = 0;
        cudaEvent_t count_ready = nullptr;
        cudaEvent_t copy_ready = nullptr;
    };
    static constexpr std::size_t kAsyncSlots = 6;

    AsyncObservationSlot& acquire_async_slot(std::size_t view_index) const;
    void advance_async_slot(AsyncObservationSlot& slot) const;
    void retire_async_slot(AsyncObservationSlot& slot) const;
    void flush_async_observations() const;

    std::vector<Seed> choose_verified_seeds(std::size_t limit, float frame_interval, float minimum_sigma,
                                            int round_step, bool per_timestamp_budget, float timestamp_fraction);
    std::filesystem::path frozen_map_path(const std::filesystem::path& root, std::size_t view, int step) const;
    void observe_grid(std::size_t index, const Camera& camera, NeighborTargets neighbors,
                      const float* target, const unsigned char* target_bytes,
                      const float* rgb, const unsigned char* validity,
                      int grid_w, int grid_h, bool antialias) const;
    std::vector<float> load_view_scores(std::size_t view_index, int width, int height, int round_step) const;
    const std::vector<std::size_t>& peers_for(std::size_t view_index) const;
    struct Observations {
        std::size_t offset{}, count{};
        MotionNeighbors neighbors;
    };
    const Dataset& dataset_;
    const bool motion_normalized_;
    const bool strict_thresholds_;
    bool depth_mode_{};
    std::vector<Observations> views_;
    DeviceBuffer<MatchPixel> pixels_{0};
    DeviceBuffer<float> scores_;
    std::size_t candidates_{};
    std::size_t depth_views_{};
    mutable std::size_t depth_observed_tiles_{};
    mutable cudaStream_t d2h_stream_{};
    mutable unsigned int* pinned_counts_{};
    mutable std::array<AsyncObservationSlot, kAsyncSlots> async_slots_{};
    mutable std::size_t async_cursor_{};
    mutable std::vector<std::vector<DepthCandidate>> depth_view_candidates_;
    mutable std::vector<std::vector<GridPixelScore>> grid_view_scores_;
    mutable std::vector<std::uint8_t> grid_view_observed_;
    mutable std::vector<std::array<int, 2>> score_grid_sizes_;
    std::vector<std::unordered_set<std::uint64_t>> used_tile_keys_;
    std::vector<std::pair<std::size_t, std::uint64_t>> last_selected_keys_;
    std::map<long long, std::vector<std::size_t>> same_time_groups_;
    std::map<std::filesystem::path::string_type, std::vector<std::size_t>> capture_groups_;
    std::filesystem::path dense_pool_;
    std::vector<PackedDenseFrame> dense_frames_;
    std::filesystem::path timed_pool_;
    std::vector<PackedTimedFrame> timed_frames_;
    std::unordered_map<std::size_t, std::size_t> timed_frame_by_view_;
    std::filesystem::path timed_catalogue_, frozen_root_, previous_frozen_root_;
    std::vector<std::array<int,2>> timed_grid_sizes_;
};
}
