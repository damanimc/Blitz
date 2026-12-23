#include "capture/lens_validity.hpp"
#include "capture/media.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

namespace blitz {

namespace {
constexpr auto invalid_offset = std::uint32_t(-1);

std::array<double,2> source_pixel(const Lens& source, const Lens& output, int x, int y) {
    const auto& d = source.distortion;
    const double ax = (x+.5-output.cx)/output.fx;
    const double ay = (y+.5-output.cy)/output.fy;
    const double r2 = ax*ax+ay*ay;
    double px,py;
    if (source.fisheye) {
        const double r = std::sqrt(r2), theta = std::atan(r), t2 = theta*theta;
        const double scale = r > 0 ? theta/r*(1+t2*(d[0]+t2*(d[1]+t2*(d[2]+t2*d[3])))) : 1.;
        px = ax*scale;
        py = ay*scale;
    } else {
        const double scale = (1+r2*(d[0]+r2*(d[1]+r2*d[4]))) /
             (1+r2*(d[5]+r2*(d[6]+r2*d[7])));
        px = ax*scale+2*d[2]*ax*ay+d[3]*(r2+2*ax*ax);
        py = ay*scale+d[2]*(r2+2*ay*ay)+2*d[3]*ax*ay;
    }
    const auto u = source.fx*px+source.cx, v = source.fy*py+source.cy;
    return {u-.5,v-.5};
}

bool inside_source(const Lens& source, const std::array<double,2>& xy) {
    constexpr double tolerance = 1e-7;
    return xy[0] >= -tolerance && xy[0] <= source.width-1+tolerance &&
           xy[1] >= -tolerance && xy[1] <= source.height-1+tolerance;
}

bool linear_lens(const Lens& lens) {
    return !lens.fisheye && std::all_of(lens.distortion.begin(),lens.distortion.end(),
                                      [](double coefficient) { return coefficient == 0.; });
}
}

bool valid_lens(const Lens& lens) {
    return lens.width > 0 && lens.height > 0 && lens.width <= 16384 && lens.height <= 16384 &&
           lens.fx > 0 && std::isfinite(lens.fx) && lens.fy > 0 && std::isfinite(lens.fy) &&
           std::isfinite(lens.cx) && std::isfinite(lens.cy) &&
           std::all_of(lens.distortion.begin(),lens.distortion.end(),[](double v) { return std::isfinite(v); });
}

bool same_pinhole_grid(const Lens& source, const Lens& target) {
    const auto close = [](double a, double b) { return std::abs(a-b) <= 1e-4; };
    return linear_lens(source) && source.width == target.width && source.height == target.height &&
           close(source.fx,target.fx) && close(source.fy,target.fy) &&
           close(source.cx,target.cx) && close(source.cy,target.cy);
}

std::vector<unsigned char> lens_validity(const Lens& source, const Lens& output) {
    if (linear_lens(source) && inside_source(source,source_pixel(source,output,0,0)) &&
        inside_source(source,source_pixel(source,output,output.width-1,output.height-1)))
        return {};
    std::vector<unsigned char> pixels(std::size_t(output.width)*output.height);
    std::size_t valid = 0;
    for (int y = 0; y < output.height; ++y) {
        for (int x = 0; x < output.width; ++x) {
            const bool inside = inside_source(source,source_pixel(source,output,x,y));
            pixels[std::size_t(y)*output.width+x] = inside ? 255 : 0;
            valid += inside;
        }
    }
    if (!valid)
        throw std::runtime_error("No valid source pixels in the rectified camera model");
    if (valid == pixels.size())
        return {};
    return pixels;
}

LensRemap::LensRemap(const Lens& source, const Lens& target)
    : stride_(source.width*3), samples_(std::size_t(target.width)*target.height),
      validity_(samples_.size()) {
    std::size_t valid = 0;
    for (int y = 0; y < target.height; ++y) {
        for (int x = 0; x < target.width; ++x) {
            const auto i = std::size_t(y)*target.width+x;
            const auto xy = source_pixel(source,target,x,y);
            if (!inside_source(source,xy)) {
                samples_[i] = {invalid_offset,0,0};
                continue;
            }
            const double u = std::clamp(xy[0],0.,double(source.width-1));
            const double v = std::clamp(xy[1],0.,double(source.height-1));
            const int ix = std::min(int(u),source.width-2), iy = std::min(int(v),source.height-2);
            samples_[i] = {std::uint32_t(iy*stride_+3*ix),
                           std::uint16_t(std::lround(256*(u-ix))),
                           std::uint16_t(std::lround(256*(v-iy)))};
            validity_[i] = 255;
            ++valid;
        }
    }
    if (!valid)
        throw std::runtime_error("No valid source pixels in the rectified video");
    if (valid == validity_.size())
        validity_.clear();
}

void LensRemap::apply(const unsigned char* source, std::vector<unsigned char>& target) const {
    target.resize(samples_.size()*3);
    for (std::size_t i = 0; i < samples_.size(); ++i) {
        const auto [offset,x,y] = samples_[i];
        auto* rgb = target.data()+3*i;
        if (offset == invalid_offset) {
            rgb[0] = rgb[1] = rgb[2] = 0;
            continue;
        }
        const auto* upper = source+offset;
        const auto* lower = upper+stride_;
        for (int c = 0; c < 3; ++c) {
            const int a = (256-x)*upper[c]+x*upper[c+3];
            const int b = (256-x)*lower[c]+x*lower[c+3];
            rgb[c] = static_cast<unsigned char>(((256-y)*a+y*b+32768) >> 16);
        }
    }
}

static IWICImagingFactory* thread_wic_factory() {
    struct ThreadWic {
        bool release = false;
        Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
        ThreadWic() {
            const auto initialized = CoInitializeEx(nullptr,COINIT_MULTITHREADED);
            if (FAILED(initialized) && initialized != RPC_E_CHANGED_MODE)
                throw std::runtime_error("Cannot initialize capture image encoder");
            release = SUCCEEDED(initialized);
            if (FAILED(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory)))) {
                if (release)
                    CoUninitialize();
                release = false;
                throw std::runtime_error("Cannot initialize capture image encoder");
            }
        }
        ~ThreadWic() {
            factory.Reset();
            if (release)
                CoUninitialize();
        }
    };
    thread_local ThreadWic wic;
    return wic.factory.Get();
}

static void write_encoded_frame(const std::filesystem::path& path, int width, int height,
                      const std::vector<unsigned char>& pixels, int channels, bool jpeg = false) {
    auto* factory = thread_wic_factory();
    Microsoft::WRL::ComPtr<IWICStream> stream;
    Microsoft::WRL::ComPtr<IWICBitmapEncoder> encoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameEncode> frame;
    Microsoft::WRL::ComPtr<IPropertyBag2> options;
    const GUID expected = channels == 1 ? GUID_WICPixelFormat8bppGray : GUID_WICPixelFormat24bppBGR;
    GUID format = expected;
    if (FAILED(factory->CreateStream(&stream)) ||
        FAILED(stream->InitializeFromFilename(path.c_str(),GENERIC_WRITE)) ||
        FAILED(factory->CreateEncoder(jpeg ? GUID_ContainerFormatJpeg : GUID_ContainerFormatPng,nullptr,&encoder)) ||
        FAILED(encoder->Initialize(stream.Get(),WICBitmapEncoderNoCache)) ||
        FAILED(encoder->CreateNewFrame(&frame,jpeg ? options.GetAddressOf() : nullptr)))
        throw std::runtime_error("Cannot open capture image "+path.string());
    if (jpeg) {
        wchar_t quality_name[] = L"ImageQuality";
        PROPBAG2 property{};
        property.pstrName = quality_name;
        VARIANT quality{};
        quality.vt = VT_R4;
        quality.fltVal = .95f;
        if (FAILED(options->Write(1,&property,&quality)))
            throw std::runtime_error("Cannot set JPEG quality");
    }
    if (FAILED(frame->Initialize(options.Get())) ||
        FAILED(frame->SetSize(width,height)) ||
        FAILED(frame->SetPixelFormat(&format)) || !IsEqualGUID(format,expected) ||
        FAILED(frame->WritePixels(height,width*channels,UINT(pixels.size()),const_cast<unsigned char*>(pixels.data()))) ||
        FAILED(frame->Commit()) || FAILED(encoder->Commit()))
        throw std::runtime_error("Cannot write capture image "+path.string());
}

void write_validity_png(const std::filesystem::path& path, int width, int height,
                        const std::vector<unsigned char>& pixels) {
    write_encoded_frame(path,width,height,pixels,1);
}

void write_rectified_frame(const std::filesystem::path& path, int width, int height,
                           const std::vector<unsigned char>& pixels, FrameFormat format) {
    if (format != FrameFormat::ppm) {
        write_encoded_frame(path,width,height,pixels,3,format == FrameFormat::jpeg);
        return;
    }
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(reinterpret_cast<const char*>(pixels.data()),pixels.size());
}

}
