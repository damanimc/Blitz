// Intelligent scissors (Mortensen & Barrett 1995) livewire implementation for Blitz.
#include "livewire.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace blitz {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 1.0f / kPi;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kSqrt2 = 1.41421356237309504880f;

constexpr int kDx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int kDy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
constexpr float kLinkLen[8] = {
    1.0f, kInvSqrt2, 1.0f, kInvSqrt2, 1.0f, kInvSqrt2, 1.0f, kInvSqrt2,
};
constexpr float kStepScale[8] = {
    1.0f, kSqrt2, 1.0f, kSqrt2, 1.0f, kSqrt2, 1.0f, kSqrt2,
};
constexpr uint8_t kAnchorMark = 8;
constexpr uint8_t kUnseenMark = 15;
constexpr uint8_t kSettledBit = 0x80;

inline float rgb_luma(const uint8_t* p) {
    return 0.299f * static_cast<float>(p[0]) +
           0.587f * static_cast<float>(p[1]) +
           0.114f * static_cast<float>(p[2]);
}

inline bool is_cancelled(const std::atomic<bool>* cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

inline bool is_zero_crossing_at(const std::vector<float>& lap, int w, int h, int x, int y) {
    const float c = lap[static_cast<size_t>(y) * w + x];
    if (std::fabs(c) < 1e-3f) {
        return true;
    }
    const int x0 = std::max(0, x - 1);
    const int x1 = std::min(w - 1, x + 1);
    const int y0 = std::max(0, y - 1);
    const int y1 = std::min(h - 1, y + 1);
    for (int ny = y0; ny <= y1; ++ny) {
        for (int nx = x0; nx <= x1; ++nx) {
            if (nx == x && ny == y) {
                continue;
            }
            const float n = lap[static_cast<size_t>(ny) * w + nx];
            if ((c > 0.0f && n < 0.0f) || (c < 0.0f && n > 0.0f)) {
                if (std::fabs(c) <= std::fabs(n)) {
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace

void Livewire::clear() {
    fw_ = fh_ = gw_ = gh_ = 0;
    step_ = 1;
    mag_cost_.clear();
    zc_.clear();
    tx_.clear();
    ty_.clear();
    has_dir_.clear();
    dist_.clear();
    parent_.clear();
    heap_.clear();
    anchor_ = -1;
    pops_ = 0;
}

size_t Livewire::bytes() const {
    return mag_cost_.capacity() + zc_.capacity() +
           (tx_.capacity() + ty_.capacity() + dist_.capacity()) * sizeof(float) +
           has_dir_.capacity() + parent_.capacity() +
           heap_.capacity() * sizeof(QueueEntry);
}

void Livewire::build(const uint8_t* rgb, int fw, int fh, int max_edge,
                     const LivewireWeights& w,
                     const std::atomic<bool>* cancel) {
    if (!rgb || fw <= 0 || fh <= 0 || max_edge <= 0) {
        clear();
        return;
    }
    if (is_cancelled(cancel)) {
        clear();
        return;
    }

    const int long_side = std::max(fw, fh);
    const int step = std::max(1, (long_side + max_edge - 1) / max_edge);
    const int gw = (fw + step - 1) / step;
    const int gh = (fh + step - 1) / step;
    const size_t total = static_cast<size_t>(gw) * static_cast<size_t>(gh);

    // 1. Box-downsample RGB frame to grayscale working grid.
    std::vector<float> gray(total, 0.0f);
    for (int gy = 0; gy < gh; ++gy) {
        if ((gy & 31) == 0 && is_cancelled(cancel)) {
            clear();
            return;
        }
        const int fy0 = gy * step;
        const int fy1 = std::min(fh, fy0 + step);
        for (int gx = 0; gx < gw; ++gx) {
            const int fx0 = gx * step;
            const int fx1 = std::min(fw, fx0 + step);
            float sum = 0.0f;
            int count = 0;
            for (int fy = fy0; fy < fy1; ++fy) {
                const uint8_t* row = rgb + (static_cast<size_t>(fy) * fw + fx0) * 3;
                for (int fx = fx0; fx < fx1; ++fx, row += 3) {
                    sum += rgb_luma(row);
                    ++count;
                }
            }
            gray[static_cast<size_t>(gy) * gw + gx] = count > 0 ? sum / static_cast<float>(count) : 0.0f;
        }
    }

    // 2. Sobel gradient magnitude + rotated unit edge tangent, and 3x3 Laplacian.
    std::vector<float> mag(total, 0.0f);
    std::vector<float> lap(total, 0.0f);
    std::vector<float> tx(total, 0.0f);
    std::vector<float> ty(total, 0.0f);
    std::vector<uint8_t> has_dir(total, 0);
    float max_mag = 0.0f;

    auto sample = [&](int x, int y) -> float {
        const int cx = std::clamp(x, 0, gw - 1);
        const int cy = std::clamp(y, 0, gh - 1);
        return gray[static_cast<size_t>(cy) * gw + cx];
    };

    for (int y = 0; y < gh; ++y) {
        if ((y & 31) == 0 && is_cancelled(cancel)) {
            clear();
            return;
        }
        for (int x = 0; x < gw; ++x) {
            const float tl = sample(x - 1, y - 1);
            const float tc = sample(x,     y - 1);
            const float tr = sample(x + 1, y - 1);
            const float ml = sample(x - 1, y);
            const float mc = sample(x,     y);
            const float mr = sample(x + 1, y);
            const float bl = sample(x - 1, y + 1);
            const float bc = sample(x,     y + 1);
            const float br = sample(x + 1, y + 1);

            const float gx_val = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
            const float gy_val = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
            const float m = std::hypot(gx_val, gy_val);

            const size_t idx = static_cast<size_t>(y) * gw + x;
            mag[idx] = m;
            if (m > max_mag) {
                max_mag = m;
            }
            if (m > 1e-4f) {
                // Tangent D'(p) is gradient rotated 90 degrees: (gy, -gx) / |G|.
                tx[idx] = gy_val / m;
                ty[idx] = -gx_val / m;
                has_dir[idx] = 1;
            }
            lap[idx] = tc + ml + mr + bc - 4.0f * mc;
        }
    }

    if (is_cancelled(cancel)) {
        clear();
        return;
    }

    // 3. Quantize gradient cost and detect Laplacian zero crossings.
    std::vector<uint8_t> mag_cost(total, 255);
    std::vector<uint8_t> zc(total, 0);
    const float inv_max = max_mag > 1e-6f ? 1.0f / max_mag : 0.0f;
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            const size_t idx = static_cast<size_t>(y) * gw + x;
            const float norm = inv_max > 0.0f ? std::clamp(mag[idx] * inv_max, 0.0f, 1.0f) : 0.0f;
            mag_cost[idx] = static_cast<uint8_t>(std::lround((1.0f - norm) * 255.0f));
            zc[idx] = is_zero_crossing_at(lap, gw, gh, x, y) ? 1 : 0;
        }
    }

    fw_ = fw;
    fh_ = fh;
    gw_ = gw;
    gh_ = gh;
    step_ = step;
    weights_ = w;
    mag_cost_.swap(mag_cost);
    zc_.swap(zc);
    tx_.swap(tx);
    ty_.swap(ty);
    has_dir_.swap(has_dir);

    dist_.assign(total, std::numeric_limits<float>::infinity());
    parent_.assign(total, kUnseenMark);
    heap_.clear();
    anchor_ = -1;
    pops_ = 0;
    ++builds_;
}

void Livewire::to_grid(float fx, float fy, int& gx, int& gy) const {
    if (!ready()) {
        gx = gy = 0;
        return;
    }
    gx = std::clamp(static_cast<int>(std::floor(fx / static_cast<float>(step_))), 0, gw_ - 1);
    gy = std::clamp(static_cast<int>(std::floor(fy / static_cast<float>(step_))), 0, gh_ - 1);
}

void Livewire::to_frame(int gx, int gy, float& fx, float& fy) const {
    if (!ready()) {
        fx = fy = 0.0f;
        return;
    }
    const int cx = std::clamp(gx, 0, gw_ - 1);
    const int cy = std::clamp(gy, 0, gh_ - 1);
    fx = std::clamp((static_cast<float>(cx) + 0.5f) * static_cast<float>(step_), 0.0f, static_cast<float>(fw_ - 1));
    fy = std::clamp((static_cast<float>(cy) + 0.5f) * static_cast<float>(step_), 0.0f, static_cast<float>(fh_ - 1));
}

uint8_t Livewire::magnitude_cost(int gx, int gy) const {
    if (!in_grid(gx, gy)) {
        return 255;
    }
    return mag_cost_[static_cast<size_t>(gy) * gw_ + gx];
}

bool Livewire::zero_crossing(int gx, int gy) const {
    if (!in_grid(gx, gy)) {
        return false;
    }
    return zc_[static_cast<size_t>(gy) * gw_ + gx] != 0;
}

void Livewire::direction(int gx, int gy, float& dx, float& dy) const {
    if (!in_grid(gx, gy)) {
        dx = dy = 0.0f;
        return;
    }
    const size_t idx = static_cast<size_t>(gy) * gw_ + gx;
    dx = tx_[idx];
    dy = ty_[idx];
}

int Livewire::neighbor_slot(int dx, int dy) const {
    for (int k = 0; k < 8; ++k) {
        if (kDx[k] == dx && kDy[k] == dy) {
            return k;
        }
    }
    return -1;
}

float Livewire::edge_direction_cost(size_t p, size_t q, int k) const {
    if (!has_dir_[p] && !has_dir_[q]) {
        return 1.0f;
    }
    const float lx = static_cast<float>(kDx[k]) * kLinkLen[k];
    const float ly = static_cast<float>(kDy[k]) * kLinkLen[k];

    const float p_dot = tx_[p] * lx + ty_[p] * ly;
    const float s = p_dot >= 0.0f ? 1.0f : -1.0f;
    const float slx = s * lx;
    const float sly = s * ly;

    const float dp = std::clamp(tx_[p] * slx + ty_[p] * sly, -1.0f, 1.0f);
    const float dq = std::clamp(tx_[q] * slx + ty_[q] * sly, -1.0f, 1.0f);
    const float ap = has_dir_[p] ? std::acos(dp) : (0.5f * kPi);
    const float aq = has_dir_[q] ? std::acos(dq) : (0.5f * kPi);
    return (ap + aq) * (kInvPi * 0.5f);
}

float Livewire::direction_cost(int px, int py, int qx, int qy) const {
    if (!in_grid(px, py) || !in_grid(qx, qy)) {
        return -1.0f;
    }
    const int k = neighbor_slot(qx - px, qy - py);
    if (k < 0) {
        return -1.0f;
    }
    return edge_direction_cost(static_cast<size_t>(py) * gw_ + px,
                               static_cast<size_t>(qy) * gw_ + qx, k);
}

float Livewire::edge_cost(size_t p, size_t q, int k) const {
    const float fz = zc_[q] ? 0.0f : 1.0f;
    const float fd = edge_direction_cost(p, q, k);
    const float fg = (static_cast<float>(mag_cost_[q]) / 255.0f) * kStepScale[k];
    return std::max(0.0f, weights_.zero_cross * fz + weights_.direction * fd + weights_.magnitude * fg);
}

float Livewire::link_cost(int px, int py, int qx, int qy) const {
    if (!in_grid(px, py) || !in_grid(qx, qy)) {
        return -1.0f;
    }
    const int k = neighbor_slot(qx - px, qy - py);
    if (k < 0) {
        return -1.0f;
    }
    return edge_cost(static_cast<size_t>(py) * gw_ + px,
                     static_cast<size_t>(qy) * gw_ + qx, k);
}

void Livewire::set_anchor(int gx, int gy) {
    if (!ready()) {
        anchor_ = -1;
        return;
    }
    const int cx = std::clamp(gx, 0, gw_ - 1);
    const int cy = std::clamp(gy, 0, gh_ - 1);
    const size_t total = static_cast<size_t>(gw_) * static_cast<size_t>(gh_);
    std::fill(dist_.begin(), dist_.end(), std::numeric_limits<float>::infinity());
    std::fill(parent_.begin(), parent_.end(), kUnseenMark);
    heap_.clear();
    pops_ = 0;

    anchor_ = static_cast<int64_t>(cy) * gw_ + cx;
    if (static_cast<size_t>(anchor_) < total) {
        dist_[static_cast<size_t>(anchor_)] = 0.0f;
        parent_[static_cast<size_t>(anchor_)] = kAnchorMark;
        heap_.push_back(QueueEntry{0.0f, static_cast<uint32_t>(anchor_)});
    }
}

void Livewire::expand_until(size_t target) {
    if (parent_[target] & kSettledBit) {
        return;
    }
    auto cmp = [](const QueueEntry& a, const QueueEntry& b) { return a.cost > b.cost; };
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), cmp);
        const QueueEntry cur = heap_.back();
        heap_.pop_back();

        const size_t p = cur.index;
        if (parent_[p] & kSettledBit) {
            continue;
        }
        parent_[p] |= kSettledBit;
        ++pops_;
        if (p == target) {
            break;
        }

        const int px = static_cast<int>(p % static_cast<size_t>(gw_));
        const int py = static_cast<int>(p / static_cast<size_t>(gw_));
        for (int k = 0; k < 8; ++k) {
            const int qx = px + kDx[k];
            const int qy = py + kDy[k];
            if (!in_grid(qx, qy)) {
                continue;
            }
            const size_t q = static_cast<size_t>(qy) * gw_ + qx;
            if (parent_[q] & kSettledBit) {
                continue;
            }
            const float next_cost = cur.cost + edge_cost(p, q, k);
            if (next_cost < dist_[q]) {
                dist_[q] = next_cost;
                parent_[q] = static_cast<uint8_t>(k);
                heap_.push_back(QueueEntry{next_cost, static_cast<uint32_t>(q)});
                std::push_heap(heap_.begin(), heap_.end(), cmp);
            }
        }
    }
}

bool Livewire::path_to(int gx, int gy, std::vector<int>& out_xy) {
    out_xy.clear();
    if (!ready() || anchor_ < 0 || !in_grid(gx, gy)) {
        return false;
    }
    const size_t target = static_cast<size_t>(gy) * gw_ + gx;
    expand_until(target);
    if ((parent_[target] & 0x0F) == kUnseenMark) {
        return false;
    }

    std::vector<int> rev;
    size_t cur = target;
    const size_t max_steps = static_cast<size_t>(gw_) * static_cast<size_t>(gh_) + 1;
    for (size_t step = 0; step < max_steps; ++step) {
        rev.push_back(static_cast<int>(cur / static_cast<size_t>(gw_)));
        rev.push_back(static_cast<int>(cur % static_cast<size_t>(gw_)));
        const uint8_t link = parent_[cur] & 0x0F;
        if (link == kAnchorMark) {
            break;
        }
        if (link >= 8) {
            return false;
        }
        const int x = static_cast<int>(cur % static_cast<size_t>(gw_)) - kDx[link];
        const int y = static_cast<int>(cur / static_cast<size_t>(gw_)) - kDy[link];
        if (!in_grid(x, y)) {
            return false;
        }
        cur = static_cast<size_t>(y) * gw_ + x;
    }

    out_xy.reserve(rev.size());
    for (size_t i = rev.size(); i >= 2; i -= 2) {
        out_xy.push_back(rev[i - 1]);
        out_xy.push_back(rev[i - 2]);
    }
    return true;
}

double Livewire::path_cost(int gx, int gy) {
    if (!ready() || anchor_ < 0 || !in_grid(gx, gy)) {
        return -1.0;
    }
    const size_t target = static_cast<size_t>(gy) * gw_ + gx;
    expand_until(target);
    if ((parent_[target] & 0x0F) == kUnseenMark) {
        return -1.0;
    }
    return static_cast<double>(dist_[target]);
}

}  // namespace blitz
