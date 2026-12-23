// Intelligent scissors (Mortensen & Barrett 1995) livewire path finder for Blitz.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace blitz {

inline constexpr int kLivewireMaxEdge = 4096;

struct LivewireWeights {
    float zero_cross = 0.43f;
    float direction = 0.43f;
    float magnitude = 0.14f;
};

class Livewire {
public:
    void build(const uint8_t* rgb, int fw, int fh, int max_edge = kLivewireMaxEdge,
               const LivewireWeights& w = LivewireWeights{},
               const std::atomic<bool>* cancel = nullptr);
    void clear();
    bool ready() const { return gw_ > 0 && gh_ > 0; }
    int width() const { return gw_; }
    int height() const { return gh_; }
    int step() const { return step_; }
    int frame_width() const { return fw_; }
    int frame_height() const { return fh_; }
    int builds() const { return builds_; }
    size_t bytes() const;

    void to_grid(float fx, float fy, int& gx, int& gy) const;
    void to_frame(int gx, int gy, float& fx, float& fy) const;

    uint8_t magnitude_cost(int gx, int gy) const;
    bool zero_crossing(int gx, int gy) const;
    void direction(int gx, int gy, float& dx, float& dy) const;
    float direction_cost(int px, int py, int qx, int qy) const;
    float link_cost(int px, int py, int qx, int qy) const;

    void set_anchor(int gx, int gy);
    bool has_anchor() const { return anchor_ >= 0; }
    bool path_to(int gx, int gy, std::vector<int>& out_xy);
    double path_cost(int gx, int gy);
    size_t pops() const { return pops_; }

private:
    struct QueueEntry {
        float cost;
        uint32_t index;
        bool operator>(const QueueEntry& other) const { return cost > other.cost; }
    };

    bool in_grid(int x, int y) const { return x >= 0 && y >= 0 && x < gw_ && y < gh_; }
    int neighbor_slot(int dx, int dy) const;
    float edge_direction_cost(size_t p, size_t q, int k) const;
    float edge_cost(size_t p, size_t q, int k) const;
    void expand_until(size_t target);

    int fw_ = 0;
    int fh_ = 0;
    int gw_ = 0;
    int gh_ = 0;
    int step_ = 1;
    int builds_ = 0;
    LivewireWeights weights_{};

    std::vector<uint8_t> mag_cost_;   // 0 (strong edge) .. 255 (flat)
    std::vector<uint8_t> zc_;         // 1 on Laplacian zero crossing
    std::vector<float> tx_;           // unit edge tangent x (rotated gradient)
    std::vector<float> ty_;           // unit edge tangent y
    std::vector<uint8_t> has_dir_;    // 1 where gradient magnitude > 0

    std::vector<float> dist_;
    std::vector<uint8_t> parent_;     // low 4 bits: back-link 0..7, 8=anchor, 15=unseen; 0x80=settled
    std::vector<QueueEntry> heap_;
    int64_t anchor_ = -1;
    size_t pops_ = 0;
};

}  // namespace blitz
