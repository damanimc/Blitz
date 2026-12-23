#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace blitz {
using Color = std::array<float,3>;
using ColorLut = std::array<std::array<std::uint8_t,256>,3>;

struct ColorObservation {
    unsigned first, second;
    Color first_rgb, second_rgb; // Linear light, sampled at matched image locations.
    bool validation;
};

struct ColorFit {
    std::vector<Color> gains;
    std::array<double,3> before_mae{}, after_mae{};
    unsigned fitted{}, validated{};
};

float linear_rgb(float value);
ColorFit fit_color_gains(unsigned cameras, const std::vector<ColorObservation>& samples);
ColorLut color_lookup(const Color& gain);
}
