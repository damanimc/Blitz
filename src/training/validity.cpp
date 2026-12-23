#include "training/validity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace blitz {
namespace {

// Summed invalid-pixel counts let each RGB or SSIM window be tested once.
class InvalidPixels {
public:
    InvalidPixels(const std::vector<unsigned char>& valid, int width, int height)
        : stride_(width+1), integral_(std::size_t(stride_)*(height+1)) {
        for (int y = 0; y < height; ++y) {
            unsigned count = 0;
            for (int x = 0; x < width; ++x) {
                count += !(valid[std::size_t(y)*width+x]&valid_rgb);
                integral_[std::size_t(y+1)*stride_+x+1] = integral_[std::size_t(y)*stride_+x+1]+count;
            }
        }
    }

    bool clear(int x0, int y0, int x1, int y1) const {
        const auto top = std::size_t(y0)*stride_, bottom = std::size_t(y1)*stride_;
        return integral_[bottom+x1]-integral_[bottom+x0] == integral_[top+x1]-integral_[top+x0];
    }

private:
    int stride_;
    std::vector<std::uint32_t> integral_;
};

std::vector<unsigned char> resize(const std::vector<unsigned char>& valid, int w, int h, int width, int height) {
    if (w == width && h == height)
        return valid;
    const InvalidPixels invalid(valid,w,h);
    const int radius = int(std::ceil(2*std::max(double(w)/width,double(h)/height)));
    std::vector<unsigned char> result(std::size_t(width)*height);
    for (int y = 0; y < height; ++y) {
        const int top = std::max(0,y*h/height-radius);
        const int bottom = std::min(h,((y+1)*h+height-1)/height+radius);
        for (int x = 0; x < width; ++x) {
            const int left = std::max(0,x*w/width-radius);
            const int right = std::min(w,((x+1)*w+width-1)/width+radius);
            result[std::size_t(y)*width+x] = invalid.clear(left,top,right,bottom);
        }
    }
    return result;
}

}

const std::vector<unsigned char>& ValidityCache::original(const View& view) {
    static const std::vector<unsigned char> unmasked;
    if (!view.has_validity())
        return unmasked;
    const int width = view.camera.width, height = view.camera.height;
    const auto found = std::find_if(sources_.begin(),sources_.end(),[&](const auto& source) {
        return source.path == view.validity_mask && source.edits == view.edit_mask && source.width == width && source.height == height;
    });
    if (found != sources_.end()) {
        sources_.splice(sources_.begin(),sources_,found);
    } else {
        auto pixels = read_rgb_validity(view);
        if (std::find(pixels.begin(),pixels.end(),0) == pixels.end())
            std::vector<unsigned char>().swap(pixels);
        constexpr std::size_t budget = 32*1024*1024;
        while (!sources_.empty() && (host_bytes_+pixels.size() > budget || sources_.size() >= 64)) {
            host_bytes_ -= sources_.back().pixels.size();
            sources_.pop_back();
        }
        host_bytes_ += pixels.size();
        sources_.push_front({view.validity_mask,view.edit_mask,width,height,std::move(pixels)});
    }
    return sources_.front().pixels;
}

RgbValidity ValidityCache::get(const View& view, const Camera& camera) {
    if (!view.has_validity())
        return {};
    const int width = camera.width, height = camera.height;
    const auto found = std::find_if(entries_.begin(),entries_.end(),[&](const auto& entry) {
        return entry.path == view.validity_mask && entry.edits == view.edit_mask && entry.width == width && entry.height == height &&
               entry.source_width == view.camera.width && entry.source_height == view.camera.height;
    });
    if (found != entries_.end()) {
        entries_.splice(entries_.begin(),entries_,found);
    } else {
        const auto& source = original(view);
        std::vector<unsigned char> valid;
        std::size_t size = 0;
        float inverse_rgb = 0.f, inverse_ssim = 0.f;
        // An all-valid source keeps the original unmasked objective and CUDA path.
        if (!source.empty()) {
            valid = resize(source,view.camera.width,view.camera.height,width,height);
            const auto count = std::count(valid.begin(),valid.end(),1);
            const InvalidPixels invalid(valid,width,height);
            std::size_t centers = 0;
            constexpr int radius = 5;
            for (int y = radius; y < height-radius; ++y)
                for (int x = radius; x < width-radius; ++x)
                    if (invalid.clear(x-radius,y-radius,x+radius+1,y+radius+1)) {
                        valid[std::size_t(y)*width+x] |= valid_ssim;
                        ++centers;
                    }
            size = valid.size();
            inverse_rgb = count ? 1.f/(3.f*count) : 0.f;
            inverse_ssim = centers ? 1.f/(3.f*centers) : 0.f;
        }
        constexpr std::size_t budget = 64*1024*1024;
        while (!entries_.empty() && (bytes_+size > budget || entries_.size() >= 96)) {
            bytes_ -= entries_.back().bytes;
            entries_.pop_back();
        }
        DeviceBuffer<unsigned char> pixels(size);
        pixels.upload(valid.data(),size);
        entries_.push_front({view.validity_mask,view.edit_mask,width,height,view.camera.width,view.camera.height,
                             std::move(pixels),inverse_rgb,inverse_ssim,size});
        bytes_ += size;
    }
    const auto& entry = entries_.front();
    return {entry.pixels.get(),entry.inverse_rgb,entry.inverse_ssim};
}

}
