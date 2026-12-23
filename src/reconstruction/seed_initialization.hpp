#pragma once

#include "capture/dataset.hpp"
#include "core/gaussians.hpp"

namespace blitz {
class SeedInitializer {
public:
    SeedInitializer(const Dataset& dataset, bool adaptive, float normal_thickness = 0.f);
    Gaussian make(size_t index, float minimum_sigma = 0.f) const;
    Gaussian make(const Seed& seed, float minimum_sigma = 0.f) const;

private:
    Gaussian make_seed(const Seed& seed, float minimum_sigma, double variance, bool spawning) const;
    struct Node {
        size_t seed;
        float start, end;
        std::array<float,3> position{}, origin_min{}, origin_max{}, velocity_min{}, velocity_max{};
    };
    void build(size_t first, size_t last, int axis);
    void nearest(size_t first, size_t last, size_t query, std::array<double,3>& best) const;

    const std::vector<Seed>& seeds_;
    std::vector<Node> nodes_;
    std::vector<double> scale_variance_;
    bool adaptive_;
    float frame_interval_, normal_thickness_, reference_time_{};
};
}
