#pragma once

#include "capture/dataset.hpp"

namespace blitz {

struct SeedPreview {
    int width{};
    int height{};
    std::vector<float> rgb;
};

// Project sparse reconstruction seeds into a camera for pre-training review.
SeedPreview render_seed_preview(const std::vector<Seed>& seeds, const Camera& camera, float timestamp,
                                const std::vector<std::uint8_t>* background = nullptr);

}
