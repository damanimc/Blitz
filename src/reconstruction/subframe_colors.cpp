#include "reconstruction/color.hpp"

#include <algorithm>

extern "C" __declspec(dllexport) void blitz_subframe_color_tables(
    unsigned cameras, const float* gains, std::uint8_t* tables) {
    for (unsigned i = 0; i < cameras; ++i) {
        const auto lut = blitz::color_lookup({gains[3*i],gains[3*i+1],gains[3*i+2]});
        for (int c = 0; c < 3; ++c)
            std::copy(lut[c].begin(),lut[c].end(),tables+(3*i+c)*256);
    }
}

extern "C" __declspec(dllexport) int blitz_fit_subframe_colors(
    unsigned cameras, unsigned count, const unsigned* pairs, const std::uint8_t* rgb,
    const std::uint8_t* held_out, float* gains, std::uint8_t* tables, double* audit) {
    try {
        std::vector<blitz::ColorObservation> samples;
        samples.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            const auto a = pairs[2*i], b = pairs[2*i+1];
            if (a >= cameras || b >= cameras || a == b)
                return 1;
            const auto* sample = rgb+6*i;
            if (std::any_of(sample,sample+6,[](unsigned value) { return value < 8 || value > 247; }))
                continue;
            blitz::ColorObservation match{a,b,{},{},held_out ? held_out[i] != 0 : samples.size()%5 == 0};
            for (int c = 0; c < 3; ++c) {
                match.first_rgb[c] = blitz::linear_rgb(sample[c]/255.f);
                match.second_rgb[c] = blitz::linear_rgb(sample[c+3]/255.f);
            }
            samples.push_back(match);
        }
        const auto fit = blitz::fit_color_gains(cameras,samples);
        for (unsigned i = 0; i < cameras; ++i)
            std::copy(fit.gains[i].begin(),fit.gains[i].end(),gains+3*i);
        blitz_subframe_color_tables(cameras,gains,tables);
        audit[0] = fit.fitted;
        audit[1] = fit.validated;
        std::copy(fit.before_mae.begin(),fit.before_mae.end(),audit+2);
        std::copy(fit.after_mae.begin(),fit.after_mae.end(),audit+5);
        return 0;
    } catch (...) {
        return 1;
    }
}
