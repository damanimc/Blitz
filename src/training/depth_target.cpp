#include "training/depth_target.hpp"
#include "capture/binary_archive.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace blitz {
namespace {

std::vector<float> resize_depth(const DepthImage& source, int width, int height) {
    struct Sample { int first, second; float fraction; };
    const auto axis = [](int i, int dst, int src) {
        const float position = std::clamp((i+.5f)*src/dst-.5f,0.f,float(src-1));
        const int start = int(position);
        const float fraction = position-start;
        return Sample{start,fraction ? std::min(start+1,src-1) : start,fraction};
    };
    std::vector<float> output(std::size_t(width)*height);
    std::vector<Sample> columns;
    columns.reserve(width);
    for (int x = 0; x < width; ++x)
        columns.push_back(axis(x,width,source.width));
    for (int y = 0; y < height; ++y) {
        const auto row = axis(y,height,source.height);
        const auto* upper = source.pixels.data()+std::size_t(row.first)*source.width;
        const auto* lower = source.pixels.data()+std::size_t(row.second)*source.width;
        for (int x = 0; x < width; ++x) {
            const auto [left,right,fraction] = columns[x];
            if (upper[left] <= 0.f || upper[right] <= 0.f || lower[left] <= 0.f || lower[right] <= 0.f)
                continue;
            const float top = upper[left]+fraction*(upper[right]-upper[left]);
            const float bottom = lower[left]+fraction*(lower[right]-lower[left]);
            output[std::size_t(y)*width+x] = top+row.fraction*(bottom-top);
        }
    }
    return output;
}

}

DepthImage read_depth_map(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary);
    DepthImage image;
    std::string magic;
    float scale{};
    if (!(file >> magic >> image.width >> image.height >> scale) || magic != "Pf" ||
        image.width < 1 || image.height < 1 || image.width > 16384 || image.height > 16384 ||
        scale != -1.f)
        throw std::runtime_error("Expected a little-endian single-channel depth PFM at " + path.u8string());
    auto separator = file.get();
    if (separator == '\r')
        separator = file.get();
    if (separator != '\n')
        throw std::runtime_error("Invalid depth PFM payload separator at " + path.u8string());
    const auto start = file.tellg();
    const auto samples = std::size_t(image.width)*image.height;
    const auto bytes = std::streamoff(samples*sizeof(float));
    file.seekg(0,std::ios::end);
    if (!file || file.tellg()-start != bytes)
        throw std::runtime_error("Wrong depth PFM payload length at " + path.u8string());
    file.seekg(start);
    image.pixels.resize(samples);
    for (int y = image.height-1; y >= 0; --y) {
        auto* row = image.pixels.data()+std::size_t(y)*image.width;
        if (!file.read(reinterpret_cast<char*>(row),std::streamsize(image.width*sizeof(float))))
            throw std::runtime_error("Unable to read depth pixels at " + path.u8string());
        for (int x = 0; x < image.width; ++x)
            if (!(row[x] > 0.f && std::isfinite(row[x])))
                row[x] = 0.f;
    }
    return image;
}

DepthImage read_depth_map(const View& view) {
    if (view.depth_path.empty())
        return {};
    if (view.depth_slice.size > 0) {
        DepthImage image;
        image.width = view.depth_slice.width;
        image.height = view.depth_slice.height;
        read_packed_depth_block(view.depth_path, view.depth_slice.offset, view.depth_slice.size,
                                image.width, image.height, image.pixels);
        return image;
    }
    return read_depth_map(view.depth_path);
}

const float* DepthTargetCache::get(const View& view, const Camera& camera) {
    if (view.depth_path.empty())
        return nullptr;
    const auto entry = std::find_if(entries_.begin(),entries_.end(),[&](const Entry& candidate) {
        return candidate.path == view.depth_path &&
               candidate.slice_offset == view.depth_slice.offset &&
               candidate.width == camera.width && candidate.height == camera.height;
    });
    if (entry != entries_.end()) {
        entries_.splice(entries_.begin(),entries_,entry);
        return entry->pixels.get();
    }
    const auto image = read_depth_map(view);
    const auto samples = std::size_t(camera.width)*camera.height;
    const auto needed = samples*sizeof(float);
    constexpr std::size_t budget = 128*1024*1024;
    while (!entries_.empty() && bytes_+needed > budget) {
        bytes_ -= std::size_t(entries_.back().width)*entries_.back().height*sizeof(float);
        entries_.pop_back();
    }
    Entry target{view.depth_path,view.depth_slice.offset,camera.width,camera.height,DeviceBuffer<float>(samples)};
    if (image.width == camera.width && image.height == camera.height) {
        target.pixels.upload(image.pixels.data(),samples);
    } else {
        const auto resized = resize_depth(image,camera.width,camera.height);
        target.pixels.upload(resized.data(),samples);
    }
    entries_.push_front(std::move(target));
    bytes_ += needed;
    return entries_.front().pixels.get();
}

}
