#pragma once

#include "core/gaussians.hpp"
#include <array>
#include <filesystem>
#include <vector>

namespace blitz {

using ParameterRates = std::array<float,max_parameter_count>;

struct Dataset;
struct View;
inline constexpr int quadratic_growth_interval = 500;
// The first event advances one interval. A partial last interval ends at the cutoff.
inline double quadratic_growth_progress(int step, int start, int stop) {
    return (double(step) - start + quadratic_growth_interval) /
           (double(stop) - start + quadratic_growth_interval);
}
std::size_t quadratic_population_target(std::size_t initial, std::size_t cap, double progress);
int round_divide(long long numerator, int denominator);
float camera_extent(const std::vector<const View*>& views);
float minimum_training_sigma(const Dataset& dataset, float frame_interval);
void apply_extent_scaled_rates(ParameterRates& rates, int step, float extent, int decay_steps = 5000);

class LearningRateProfile {
public:
    explicit LearningRateProfile(const std::filesystem::path& file);
    ParameterRates at(int step) const;

private:
    ParameterRates initial_{}, final_{};
    int decay_steps_{};
};

struct Phase {
    int divisor;
    double width;
    bool densify;
    bool spawn;
    int decay_step;
};

class Schedule {
public:
    // Each spectrum contains cumulative magnitude in centered rectangles of width
    // (i + 1) / size, normalized to the original width and height.
    Schedule(int steps, const std::vector<std::vector<double>>& spectra, double cutoff_fraction = .75,
             int start_divisor = 0);
    static Schedule spectral(int steps, std::vector<const View*> views, bool old_order, double cutoff_fraction = .75,
                             int start_divisor = 0);
    Phase at(int step) const;
    int first_divisor_at_most(int divisor) const;
    int first_width_at_least(double target) const;
    int cutoff() const { return cutoff_; }

private:
    explicit Schedule(int steps, double cutoff_fraction = .75);
    double width(int step) const;
    int steps_;
    int cutoff_;
    int decay_start_;
    std::vector<double> boundaries_;
    std::vector<double> areas_;
};
}
