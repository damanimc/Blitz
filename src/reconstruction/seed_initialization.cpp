#include "reconstruction/seed_initialization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace blitz {
namespace {
constexpr float default_logit = -2.2f;
constexpr float default_scale = .025f;

// For a unit-alpha Gaussian, the renderer culls beyond sqrt(2 log(255)) sigma.
constexpr float cutoff_sigma = 3.32904297f;
constexpr float fwhm_sigma = 2.35482005f;

float width(const Seed& seed) { return std::max(.001f,seed.duration); }

float support(const Seed& seed) { return cutoff_sigma*width(seed); }
}

SeedInitializer::SeedInitializer(const Dataset& dataset, bool adaptive, float normal_thickness)
    : seeds_(dataset.seeds), adaptive_(adaptive),
      frame_interval_(adaptive ? training_frame_interval(dataset) : 0.f),
      normal_thickness_(normal_thickness) {
    if (!adaptive_ || seeds_.empty())
        return;
    if (std::all_of(seeds_.begin(),seeds_.end(),[](const Seed& seed) { return seed.depth_scale > 0.f; }))
        return;
    scale_variance_.assign(seeds_.size(),std::numeric_limits<double>::quiet_NaN());
    const auto [first,last] = std::minmax_element(seeds_.begin(),seeds_.end(),
        [](const Seed& a,const Seed& b) { return a.time < b.time; });
    const float low = first->time, high = last->time;
    const int buckets = std::min(8,std::max(1,int(std::ceil((high-low)/std::max(frame_interval_,1.e-4f)))));
    const float span = std::max(high-low,1.e-6f);
    const float width = span/buckets;
    std::vector<std::vector<size_t>> queries(buckets);
    for (size_t i = 0; i < seeds_.size(); ++i) {
        const int bucket = std::min(buckets-1,int((seeds_[i].time-low)/width));
        queries[bucket].push_back(i);
    }
    for (int bucket = 0; bucket < buckets; ++bucket) {
        if (queries[bucket].empty())
            continue;
        const float begin = low+bucket*width, end = low+(bucket+1)*width;
        reference_time_ = (begin+end)*.5f;
        nodes_.clear();
        for (size_t i = 0; i < seeds_.size(); ++i) {
            const auto& seed = seeds_[i];
            if (seed.time+support(seed) < begin || seed.time-support(seed) > end)
                continue;
            std::array<float,3> position;
            for (int k = 0; k < 3; ++k)
                position[k] = seed.point[k]+seed.velocity[k]*(reference_time_-seed.time);
            nodes_.push_back({i,seed.time-support(seed),seed.time+support(seed),
                              position,position,position,seed.velocity,seed.velocity});
        }
        build(0,nodes_.size(),0);
        for (const size_t query : queries[bucket]) {
            const double inf = std::numeric_limits<double>::infinity();
            std::array<double,3> best{inf,inf,inf};
            nearest(0,nodes_.size(),query,best);
            const auto stop = std::find(best.begin(),best.end(),inf);
            if (stop != best.begin())
                scale_variance_[query] = std::accumulate(best.begin(),stop,0.)/(stop-best.begin());
        }
    }
    nodes_.clear();
    nodes_.shrink_to_fit();
}

void SeedInitializer::build(size_t first, size_t last, int axis) {
    if (last-first < 2)
        return;
    const auto middle = first+(last-first)/2;
    std::nth_element(nodes_.begin()+first,nodes_.begin()+middle,nodes_.begin()+last,[&](const Node& a,const Node& b) {
        return a.position[axis] < b.position[axis];
    });
    auto& node = nodes_[middle];
    const int next = (axis+1)%3;
    build(first,middle,next);
    build(middle+1,last,next);
    const auto merge = [&](size_t child) {
        const auto& other = nodes_[child];
        node.start = std::min(node.start,other.start);
        node.end = std::max(node.end,other.end);
        for (int k = 0; k < 3; ++k) {
            node.origin_min[k] = std::min(node.origin_min[k],other.origin_min[k]);
            node.origin_max[k] = std::max(node.origin_max[k],other.origin_max[k]);
            node.velocity_min[k] = std::min(node.velocity_min[k],other.velocity_min[k]);
            node.velocity_max[k] = std::max(node.velocity_max[k],other.velocity_max[k]);
        }
    };
    if (first != middle)
        merge(first+(middle-first)/2);
    if (middle+1 != last)
        merge(middle+1+(last-middle-1)/2);
}

void SeedInitializer::nearest(size_t first, size_t last, size_t query,
                              std::array<double,3>& best) const {
    if (first == last || best.back() == 0.)
        return;
    const auto middle = first+(last-first)/2;
    const auto& node = nodes_[middle];
    const auto& source = seeds_[query];
    const double time = source.time;
    const auto lower_bound = [&](const Node& box) {
        if (time < box.start || time > box.end)
            return std::numeric_limits<double>::infinity();
        double distance = 0.;
        for (int k = 0; k < 3; ++k) {
            const double offset = time-reference_time_;
            const double low = box.origin_min[k] + offset*(offset >= 0 ? box.velocity_min[k] : box.velocity_max[k]);
            const double high = box.origin_max[k] + offset*(offset >= 0 ? box.velocity_max[k] : box.velocity_min[k]);
            const double delta = std::max({low-double(source.point[k]),
                                           double(source.point[k])-high,0.});
            distance += delta*delta;
        }
        return distance;
    };
    if (lower_bound(node) >= best.back())
        return;
    const auto& candidate = seeds_[node.seed];
    if (node.seed != query && std::abs(source.time-candidate.time) <= support(candidate)) {
        double distance = 0.;
        for (int k = 0; k < 3; ++k) {
            const double projected = double(candidate.point[k]) +
                                     double(candidate.velocity[k])*(time-candidate.time);
            const double delta = double(source.point[k])-projected;
            distance += delta*delta;
        }
        if (distance < best.back()) {
            auto slot = best.end()-1;
            while (slot != best.begin() && distance < *(slot-1)) {
                *slot = *(slot-1);
                --slot;
            }
            *slot = distance;
        }
    }
    const auto left = first != middle ? first+(middle-first)/2 : middle;
    const auto right = middle+1 != last ? middle+1+(last-middle-1)/2 : middle;
    const double left_bound = first != middle ? lower_bound(nodes_[left]) : std::numeric_limits<double>::infinity();
    const double right_bound = middle+1 != last ? lower_bound(nodes_[right]) : std::numeric_limits<double>::infinity();
    if (left_bound <= right_bound) {
        if (left_bound < best.back()) nearest(first,middle,query,best);
        if (right_bound < best.back()) nearest(middle+1,last,query,best);
    } else {
        if (right_bound < best.back()) nearest(middle+1,last,query,best);
        if (left_bound < best.back()) nearest(first,middle,query,best);
    }
}

Gaussian SeedInitializer::make(size_t index, float minimum_sigma) const {
    const auto& seed = seeds_[index];
    const double variance = scale_variance_.empty() ? 0. : scale_variance_[index];
    return make_seed(seed, minimum_sigma, variance, false);
}

Gaussian SeedInitializer::make(const Seed& seed, float minimum_sigma) const {
    return make_seed(seed, minimum_sigma, 0., true);
}

Gaussian SeedInitializer::make_seed(const Seed& seed, float minimum_sigma, double variance, bool spawning) const {
    float log_scale = std::log(default_scale);
    float logit = default_logit;
    const auto sigma = std::max(width(seed),minimum_sigma);
    if (adaptive_) {
        const auto alpha = frame_interval_ > 0
            ? std::clamp(frame_interval_/(fwhm_sigma*sigma),.1f,.5f) : .5f;
        logit = std::log(alpha/(1.f-alpha));
    }
    if (seed.depth_scale <= 0 && std::isfinite(variance) && variance >= 0. && !spawning && !scale_variance_.empty())
        log_scale = float(std::clamp(.5*std::log(std::max(1e-7,variance)),-12.,8.));
    if (seed.depth_scale > 0)
        log_scale = std::clamp(std::log(seed.depth_scale),-12.f,8.f);
    Gaussian result;
    auto& p = result.values;
    for (int i = 0; i < 3; ++i) {
        p[x+i] = seed.point[i];
        p[vx+i] = seed.velocity[i];
        p[sh_dc+i] = (seed.color(i)-.5f)/.2820948f;
        p[log_scale_x+i] = log_scale;
    }
    p[qw] = 1;
    const auto& normal = seed.surface_normal;
    if (normal_thickness_ > 0 && (normal[0] || normal[1] || normal[2])) {
        const float sign = normal[2] < 0 ? -1.f : 1.f;
        const float w = 1.f+sign*normal[2], i = -sign*normal[1], j = sign*normal[0];
        const float length = std::hypot(w,i,j);
        p[qw] = w/length;
        p[qx] = i/length;
        p[qy] = j/length;
        p[log_scale_z] = std::max(-16.f,log_scale+std::log(normal_thickness_));
    }
    if (spawning && seed.spawning_normal_scale > 0.f) {
        std::copy(seed.spawning_rotation.begin(),seed.spawning_rotation.end(),p+qw);
        p[log_scale_z] = std::log(seed.spawning_normal_scale);
        if (normal_thickness_ > 0.f)
            p[log_scale_z] = std::max(-16.f, p[log_scale_z] + std::log(normal_thickness_));
    }
    p[time] = seed.time;
    p[log_width] = std::log(sigma);
    p[opacity_logit] = logit;
    return result;
}
}
