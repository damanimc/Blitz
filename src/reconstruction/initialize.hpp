#pragma once

#include "core/camera.hpp"

#include <array>
#include <optional>
#include <cstdint>
#include <vector>

namespace blitz {

float reprojection_error(const Camera& camera, const std::array<float,3>& point, float x, float y);
std::optional<std::array<float, 3>> triangulate(
    const Camera& first, float x1, float y1, const Camera& second, float x2, float y2);

struct TimedPixel {
    const Camera* camera;
    float time, x, y;
};

struct LinearTrack {
    std::array<float,3> point, velocity;
};

std::optional<LinearTrack> triangulate_motion(const std::array<TimedPixel,4>& observations, float reference);

struct FusionObservation {
    TimedPixel primary;
    std::optional<TimedPixel> secondary;
};

struct FusedTrack {
    LinearTrack model;
    std::uint64_t inliers;
    int support;
    bool moving;
};

std::optional<FusedTrack> fuse_observations(const std::vector<FusionObservation>& observations, float reference);

} // namespace blitz
