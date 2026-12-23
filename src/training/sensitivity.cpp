#include "training/sensitivity.hpp"
#include "cuda/pruning.hpp"

#include "capture/dataset.hpp"
#include "core/gaussians.hpp"
#include "cuda/raster.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <unordered_set>

namespace blitz {
namespace {

using Point = std::array<float,3>;
constexpr float reference_time = .5f;

// Seed support is in the capture's world units. Use a relative voxel size
// because Blitz loads both normalized scenes and metric reconstructions.
class SeedSupport {
public:
    explicit SeedSupport(const Dataset& dataset) {
        if (dataset.seeds.empty())
            return;
        origin_.fill(std::numeric_limits<float>::infinity());
        Point high{-origin_[0],-origin_[1],-origin_[2]};
        std::vector<float> footprints;
        for (const auto& seed : dataset.seeds) {
            const auto p = at_reference(seed);
            if (!std::all_of(p.begin(),p.end(),[](float value) { return std::isfinite(value); }))
                continue;
            for (int k = 0; k < 3; ++k) {
                origin_[k] = std::min(origin_[k],p[k]);
                high[k] = std::max(high[k],p[k]);
            }
            if (seed.depth_scale > 0)
                footprints.push_back(seed.depth_scale);
        }
        if (!std::isfinite(origin_[0]))
            return;
        cell_ = float(.005*std::max({double(high[0])-origin_[0],double(high[1])-origin_[1],
                                     double(high[2])-origin_[2]}));
        if (!footprints.empty()) {
            const auto mid = footprints.begin()+footprints.size()/2;
            std::nth_element(footprints.begin(),mid,footprints.end());
            cell_ = std::max(cell_,2.f * *mid);
        }
        cell_ = std::max(cell_,1e-7f);
        keys_.reserve(dataset.seeds.size());
        for (const auto& seed : dataset.seeds) {
            std::array<int,3> q{};
            if (coordinates(at_reference(seed),q))
                keys_.insert(key(q[0],q[1],q[2]));
        }
    }

    bool contains(const Point& p) const {
        std::array<int,3> q{};
        if (keys_.empty() || !coordinates(p,q))
            return false;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (keys_.count(key(q[0]+dx,q[1]+dy,q[2]+dz)))
                        return true;
        return false;
    }
private:
    static Point at_reference(const Seed& seed) {
        Point p{};
        for (int k = 0; k < 3; ++k)
            p[k] = seed.point[k]+(reference_time-seed.time)*seed.velocity[k];
        return p;
    }
    static constexpr int bias = 1<<20;
    static std::uint64_t key(int a, int b, int c) {
        return (std::uint64_t(a+bias)<<42)|(std::uint64_t(b+bias)<<21)|std::uint64_t(c+bias);
    }
    bool coordinates(const Point& p, std::array<int,3>& q) const {
        for (int k = 0; k < 3; ++k) {
            const float v = std::floor((p[k]-origin_[k])/cell_);
            if (!(v > -bias && v < bias-1))
                return false;
            q[k] = int(v);
        }
        return true;
    }
    Point origin_{};
    float cell_ = 1.f;
    std::unordered_set<std::uint64_t> keys_;
};

} // namespace

DepthGeometrySupport::DepthGeometrySupport(const Dataset& dataset, const std::filesystem::path& studio_support) {
    constexpr int bias = 1<<20;
    std::vector<float> scales;
    const float minimum = std::exp(-12.f), maximum = std::exp(8.f);
    std::vector<std::array<float,4>> source_points;
    if (!studio_support.empty()) {
        std::ifstream input(studio_support,std::ios::binary);
        char magic[8];
        std::uint32_t rows{};
        if (!input.read(magic,sizeof(magic)) || std::memcmp(magic,"BLTZSUP1",sizeof(magic)) ||
            !input.read(reinterpret_cast<char*>(&rows),sizeof(rows)) || !rows ||
            std::filesystem::file_size(studio_support) != 12+std::uint64_t(rows)*sizeof(source_points.front()))
            throw std::runtime_error("Invalid initialization support");
        source_points.resize(rows);
        if (!input.read(reinterpret_cast<char*>(source_points.data()),source_points.size()*sizeof(source_points.front())))
            throw std::runtime_error("Truncated initialization support");
        for (const auto& row : source_points)
            if (row[3] > 0.f && std::isfinite(row[3]))
                scales.push_back(row[3]);
    } else {
        for (const auto& seed : dataset.seeds)
            if (seed.depth_scale > 0.f && std::isfinite(seed.depth_scale))
                scales.push_back(std::clamp(seed.depth_scale,minimum,maximum));
    }
    if (scales.empty())
        throw std::invalid_argument("Depth geometry pruning requires verified depth seeds");
    std::sort(scales.begin(),scales.end());
    const auto quantile = [&](double f) {
        const double index = f*(scales.size()-1);
        const auto low = std::size_t(index), high = std::min(low+1,scales.size()-1);
        return float(scales[low]+(scales[high]-scales[low])*(index-low));
    };
    const auto p50 = quantile(.5), p99 = quantile(.99);
    guard_.cell_size = std::max(1.5f,2.f*p50);
    guard_.candidate_log_scale = std::log(2.f);
    guard_.unsupported_log_scale = std::log(std::max(2.f,1.5f*p99));
    guard_.maximum_log_scale = std::log(std::max(15.f,6.f*p99));
    std::vector<std::uint64_t> cells;
    cells.reserve(scales.size());
    const auto add = [&](const auto& point) {
        std::uint64_t key = 0;
        bool valid = true;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto cell = std::floor(double(point[axis])/guard_.cell_size);
            if (!(cell > -bias && cell < bias-1)) {
                valid = false;
                break;
            }
            key = (key<<21) | std::uint64_t(int(cell)+bias);
        }
        if (valid)
            cells.push_back(key);
    };
    if (source_points.empty()) {
        for (const auto& seed : dataset.seeds)
            if (seed.depth_scale > 0.f && std::isfinite(seed.depth_scale))
                add(seed.point);
    } else {
        for (const auto& point : source_points)
            add(point);
    }
    std::sort(cells.begin(),cells.end());
    cells.erase(std::unique(cells.begin(),cells.end()),cells.end());
    if (cells.empty())
        throw std::invalid_argument("Verified depth seeds are outside the geometry-pruning voxel range");
    cells_ = DeviceBuffer<std::uint64_t>(cells.size());
    cells_.upload(cells.data(),cells.size());
    guard_.sorted_cells = cells_.get();
    guard_.cell_count = cells.size();
}

std::map<int,float> post_growth_sweeps(int growth_stop, int steps, int interval) {
    const int remaining = steps-growth_stop;
    if (remaining < 4000)
        return {};
    const auto round_step = [=](double target) {
        const auto bin = target/interval;
        auto rounded = int(std::floor(bin));
        const auto rest = bin-rounded;
        if (rest > .5 || (rest == .5 && rounded%2))
            ++rounded;
        return std::min(steps-1,std::max(growth_stop+interval,rounded*interval));
    };
    return {{round_step(growth_stop+.28*remaining),.10f},
            {round_step(growth_stop+.65*remaining),.08f},
            {round_step(steps-std::max(interval,500)),0.f}};
}

std::vector<unsigned> rank_online_sensitivity(const std::vector<Gaussian>& model,
    const std::vector<OnlineSensitivity>& scores, const std::vector<unsigned char>& reasons,
    float fraction) {
    std::vector<std::pair<float,unsigned>> active;
    for (unsigned i = 0; i < model.size(); ++i) {
        const auto score = scores[i];
        if (reasons[i] != keep_row || score.views < 2 || !std::isfinite(score.squared))
            continue;
        const float alpha = 1.f/(1.f+std::exp(-model[i].values[opacity_logit]));
        active.emplace_back(alpha*(std::sqrt(score.squared/score.views)+1.e-8f),i);
    }
    const auto count = std::size_t(std::lround(double(active.size())*std::clamp(fraction,0.f,1.f)));
    if (!count)
        return {};
    std::nth_element(active.begin(),active.begin()+count,active.end());
    std::vector<unsigned> removed;
    removed.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        removed.push_back(active[i].second);
    return removed;
}

SensitivityRanking rank_sensitivity(const Dataset& dataset, const std::vector<Gaussian>& model,
                                    const std::vector<PruningSensitivity>& scores,
                                    float fraction, float invisible_logit,
                                    const std::vector<unsigned char>& geometry_reasons,
                                    const std::vector<unsigned char>* studio_supported) {
    constexpr float zero_contribution = .001f;
    SensitivityRanking ranking;
    std::optional<SeedSupport> support;
    if (!studio_supported)
        support.emplace(dataset);
    std::vector<std::pair<float,unsigned>> active;
    for (unsigned i = 0; i < model.size(); ++i) {
        const auto& v = model[i].values;
        const auto score = scores[i];
        if (!(v[opacity_logit] >= invisible_logit) ||
            !std::isfinite(score.contribution) || !std::isfinite(score.squared))
            continue;
        if (!geometry_reasons.empty() && geometry_reasons[i] == oversized) {
            ++ranking.oversized;
            ranking.rows.push_back(i);
        } else if (score.views && score.contribution >= zero_contribution) {
            const float alpha = 1.f/(1.f+std::exp(-v[opacity_logit]));
            active.emplace_back(alpha*std::sqrt(score.squared/score.views),i);
        } else {
            const float dt = reference_time-v[time];
            const bool supported = studio_supported ? (*studio_supported)[i] != 0
                : support->contains({v[x]+dt*v[vx],v[y]+dt*v[vy],v[z]+dt*v[vz]});
            if (supported)
                ++ranking.supported;
            else
                ranking.rows.push_back(i);
        }
    }
    ranking.unsupported = ranking.rows.size()-ranking.oversized;
    ranking.low = std::size_t(fraction*active.size());
    std::partial_sort(active.begin(),active.begin()+ranking.low,active.end());
    for (std::size_t i = 0; i < ranking.low; ++i)
        ranking.rows.push_back(active[i].second);
    return ranking;
}

} // namespace blitz
