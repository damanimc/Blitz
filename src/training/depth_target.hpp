#pragma once

#include "capture/dataset.hpp"
#include "cuda/buffer.hpp"

#include <list>

namespace blitz {

struct DepthImage {
    int width{}, height{};
    std::vector<float> pixels;
};

DepthImage read_depth_map(const std::filesystem::path& path);
DepthImage read_depth_map(const View& view);

class DepthTargetCache {
public:
    const float* get(const View& view, const Camera& camera);

private:
    struct Entry {
        std::filesystem::path path;
        std::uint64_t slice_offset{};
        int width, height;
        DeviceBuffer<float> pixels;
    };

    std::list<Entry> entries_;
    std::size_t bytes_{};
};

}
