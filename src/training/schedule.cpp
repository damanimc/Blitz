#include "training/schedule.hpp"
#include "capture/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <utility>
#include <fstream>
#include <string>
#include <stdexcept>

namespace blitz {
namespace {
double width_at(const std::vector<double>& curve, double energy) {
    const auto index = std::lower_bound(curve.begin(), curve.end(), energy) - curve.begin();
    return double(index < curve.size() ? index + 1 : curve.size()) / curve.size();
}
}

std::size_t quadratic_population_target(std::size_t initial, std::size_t cap, double progress) {
    const double p = std::clamp(progress, 0., 1.);
    return initial + std::size_t(std::llround(double(cap - initial) * p * (2. - p)));
}

float camera_extent(const std::vector<const View*>& views) {
    std::vector<std::array<double,3>> centers;
    centers.reserve(views.size());
    std::array<double,3> mean{};
    for (const auto* view : views) {
        const auto* pose = view->camera.world_to_camera;
        auto& center = centers.emplace_back();
        for (int i = 0; i < 3; ++i) {
            center[i] = -(double(pose[i])*pose[3]+double(pose[i+4])*pose[7]+double(pose[i+8])*pose[11]);
            mean[i] += center[i]/views.size();
        }
    }
    double radius = 0;
    for (const auto& center : centers)
        radius = std::max(radius,std::hypot(center[0]-mean[0],center[1]-mean[1],center[2]-mean[2]));
    return radius > 1e-6 ? float(1.1*radius) : 1.f;
}

float minimum_training_sigma(const Dataset& dataset, float frame_interval) {
    std::map<std::filesystem::path::string_type,std::pair<float,float>> frame_times;
    std::vector<float> timestamps;
    timestamps.reserve(dataset.views.size());
    for (const auto& view : dataset.views) {
        if (view.held_out)
            continue;
        timestamps.push_back(view.time);
        const auto frame = captured_frame_label(view);
        if (frame.empty())
            continue;
        auto [group,inserted] = frame_times.try_emplace(frame,view.time,view.time);
        if (!inserted) {
            auto& [first,last] = group->second;
            first = std::min(first,view.time);
            last = std::max(last,view.time);
        }
    }
    float widest = 0.f;
    for (const auto& [frame,span] : frame_times)
        widest = std::max(widest,span.second-span.first);
    if (widest > 0.f)
        return widest/std::sqrt(2.f*std::log(2.f));
    std::sort(timestamps.begin(),timestamps.end());
    float smallest = std::numeric_limits<float>::infinity();
    for (size_t i = 1; i < timestamps.size(); ++i) {
        const float gap = timestamps[i]-timestamps[i-1];
        if (gap > 1.e-6f/3.f)
            smallest = std::min(smallest,gap);
    }
    return std::isfinite(smallest) ? std::min(smallest,.25f*frame_interval) : .05625f*frame_interval;
}

void apply_extent_scaled_rates(ParameterRates& rates, int step, float extent, int decay_steps) {
    const float phase = std::min(1.f,float(step)/decay_steps);
    const float position_decay = std::pow(.01f,phase);
    std::fill_n(rates.begin()+x,3,.00016f*extent*position_decay);
    // Reference schedule assumes a three-unit clip; Blitz stores normalized time in [0, 1].
    std::fill_n(rates.begin()+vx,3,.00016f*.25f*extent*position_decay*3.f);
    rates[time] = .000016f*position_decay/3.f;
    rates[log_width] = .005f;
    std::fill_n(rates.begin()+log_scale_x,3,.005f*std::pow(.1f,phase));
    const float rotation_decay = std::pow(.2f,phase);
    std::fill_n(rates.begin()+qw,4,.001f*rotation_decay);
    rates[opacity_logit] = .05f*rotation_decay;
}

LearningRateProfile::LearningRateProfile(const std::filesystem::path& file) {
    std::ifstream input(file);
    std::string label;
    int version;
    if (!(input >> label >> version >> decay_steps_) || label != "BLITZ_RATES" ||
        version != 1 || decay_steps_ < 1)
        throw std::invalid_argument("Expected BLITZ_RATES 1 and a positive decay budget");
    const struct { const char* name; int start, count; } groups[] = {
        {"position", x, 3}, {"velocity", vx, 3}, {"time", time, 1},
        {"temporal_width", log_width, 1}, {"scale", log_scale_x, 3},
        {"rotation", qw, 4}, {"opacity", opacity_logit, 1},
        {"color_dc", sh_dc, 3}, {"color_sh", sh_dc+3, max_parameter_count-sh_dc-3},
    };
    for (const auto& group : groups) {
        float initial, final;
        if (!(input >> label >> initial >> final) || label != group.name ||
            !std::isfinite(initial) || !std::isfinite(final) || initial <= 0 || final <= 0)
            throw std::invalid_argument(std::string("Expected positive learning rates for ")+group.name);
        std::fill_n(initial_.begin()+group.start,group.count,std::log(initial));
        std::fill_n(final_.begin()+group.start,group.count,std::log(final));
    }
    if (input >> label)
        throw std::invalid_argument("Unexpected learning rate profile data");
}

ParameterRates LearningRateProfile::at(int step) const {
    const float phase = std::min(1.f,float(step)/decay_steps_);
    ParameterRates result;
    for (int i = 0; i < max_parameter_count; ++i)
        result[i] = std::exp(initial_[i]+phase*(final_[i]-initial_[i]));
    return result;
}

Schedule::Schedule(int steps, double cutoff_fraction)
    : steps_(steps),
      cutoff_(std::clamp(int(std::lround(cutoff_fraction * steps)), 1, std::max(1, steps))),
      decay_start_(cutoff_ + 1) {}

Schedule::Schedule(int steps, const std::vector<std::vector<double>>& spectra, double cutoff_fraction,
                   int start_divisor)
    : Schedule(steps, cutoff_fraction) {
    if (steps < 1 || spectra.empty() || spectra.front().empty())
        throw std::invalid_argument("Expected a positive schedule and image spectra");
    const auto bins = spectra.front().size();
    std::vector<double> mean(bins);
    double start_width = start_divisor > 1 ? 1.0 / double(start_divisor) : .125;
    for (const auto& curve : spectra) {
        if (curve.size() != bins || !std::is_sorted(curve.begin(), curve.end()) ||
            !std::all_of(curve.begin(), curve.end(), [](double energy) {
                return std::isfinite(energy) && energy >= 0;
            }))
            throw std::invalid_argument("Invalid cumulative image spectrum");
        if (start_divisor <= 1)
            start_width = std::max(start_width, width_at(curve, curve.back() / 4));
        for (size_t i = 0; i < bins; ++i)
            mean[i] += curve[i] / spectra.size();
    }
    const auto start_bin = std::min(bins - 1, size_t(std::ceil(start_width * bins) - 1));
    const double low = mean[start_bin];
    const double high = mean.back();
    if (low == 0 || low >= high)
        return;
    for (int i = 0; i < 32; ++i) {
        const double energy = low + (high - low) * i / 31;
        const double width = i == 31 ? 1 : std::max(start_width, width_at(mean, energy));
        boundaries_.push_back(cutoff_ * std::log(energy / low) / std::log(high / low));
        areas_.push_back(width * width);
    }
}

double Schedule::width(int step) const {
    if (step >= cutoff_ || boundaries_.empty())
        return 1;
    const auto hi = std::upper_bound(boundaries_.begin(), boundaries_.end(), step) - boundaries_.begin();
    if (hi == 0)
        return std::sqrt(areas_.front());
    if (hi >= areas_.size())
        return 1;
    const double fraction = (step - boundaries_[hi - 1]) / (boundaries_[hi] - boundaries_[hi - 1]);
    const double area = areas_[hi - 1] + fraction * (areas_[hi] - areas_[hi - 1]);
    return std::sqrt(area);
}

int Schedule::first_divisor_at_most(int divisor) const {
    int first = 1, last = steps_;
    while (first < last) {
        const int step = first+(last-first)/2;
        if (at(step).divisor > divisor)
            first = step+1;
        else
            last = step;
    }
    return first;
}

int Schedule::first_width_at_least(double target) const {
    int first = 1, last = cutoff_;
    while (first < last) {
        const int step = first+(last-first)/2;
        if (width(step) < target)
            first = step+1;
        else
            last = step;
    }
    return first;
}

Phase Schedule::at(int step) const {
    if (step < 1 || step > steps_)
        throw std::out_of_range("Training step outside schedule");
    const auto scale = width(step);
    return {std::max(1,int(1/scale + 1e-9)), scale, step <= cutoff_, step == cutoff_ + 1,
            std::max(0,step-decay_start_)};
}
}
