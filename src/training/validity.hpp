#pragma once

#include "capture/dataset.hpp"
#include "cuda/buffer.hpp"
#include "cuda/raster.hpp"
#include <list>

namespace blitz {

class ValidityCache {
public:
    RgbValidity get(const View& view, const Camera& camera);
    const std::vector<unsigned char>& original(const View& view);

private:
    struct Entry {
        std::filesystem::path path, edits;
        int width, height, source_width, source_height;
        DeviceBuffer<unsigned char> pixels;
        float inverse_rgb, inverse_ssim;
        std::size_t bytes;
    };
    struct Source {
        std::filesystem::path path, edits;
        int width, height;
        std::vector<unsigned char> pixels;
    };
    std::size_t bytes_{}, host_bytes_{};
    std::list<Entry> entries_;
    std::list<Source> sources_;
};

}
