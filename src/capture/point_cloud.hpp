#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>

namespace blitz {
struct CloudPoint {
    std::array<double, 3> position{};
    std::array<std::uint8_t, 3> rgb{};
};

// Streams a bounded, evenly sampled set of colored PLY vertices.
std::size_t read_point_cloud(const std::filesystem::path& path,
                             const std::function<void(const CloudPoint&)>& accept,
                             std::size_t max_points = 1'000'000);
}
