#include "preview.hpp"

#include <wincodec.h>
#include <algorithm>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace blitz::desktop {
namespace {

bool upload(ID3D11Device* device, int w, int h, const std::vector<unsigned char>& rgba,
            Microsoft::WRL::ComPtr<ID3D11ShaderResourceView>& view) {
    if (!device)
        return false;
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = w;
    desc.Height = h;
    desc.MipLevels = desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    const D3D11_SUBRESOURCE_DATA pixels{rgba.data(), UINT(w * 4), 0};
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    return SUCCEEDED(device->CreateTexture2D(&desc, &pixels, &texture)) &&
           SUCCEEDED(device->CreateShaderResourceView(texture.Get(), nullptr, &view));
}

bool skip_header_space(std::istream& input) {
    for (;;) {
        input >> std::ws;
        if (input.peek() != '#')
            return bool(input);
        input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
}

}

bool Preview::load(ID3D11Device* device, const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::string magic;
    int w{}, h{}, max_value{};
    input >> magic;
    if (magic != "P6" || !skip_header_space(input) || !(input >> w) ||
        !skip_header_space(input) || !(input >> h) || !skip_header_space(input) ||
        !(input >> max_value) || max_value != 255 || w < 1 || h < 1 || w > 4096 || h > 4096)
        return false;
    auto delimiter = input.get();
    if (delimiter == '\r' && input.peek() == '\n')
        delimiter = input.get();
    if (delimiter != '\r' && delimiter != '\n' && delimiter != ' ' && delimiter != '\t')
        return false;

    std::vector<unsigned char> rgba(std::size_t(w) * h * 4);
    std::vector<unsigned char> row(std::size_t(w) * 3);
    for (int y = 0; y < h; ++y) {
        if (!input.read(reinterpret_cast<char*>(row.data()), row.size()))
            return false;
        auto* dest = rgba.data() + std::size_t(y) * w * 4;
        for (int x = 0; x < w; ++x) {
            dest[4*x] = row[3*x];
            dest[4*x+1] = row[3*x+1];
            dest[4*x+2] = row[3*x+2];
            dest[4*x+3] = 255;
        }
    }

    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> view;
    if (!upload(device, w, h, rgba, view))
        return false;

    image = std::move(view);
    width = w;
    height = h;
    return true;
}

bool Preview::load_rgba(ID3D11Device* device, int w, int h, const std::vector<unsigned char>& rgba) {
    if (w < 1 || h < 1 || rgba.size() != std::size_t(w)*h*4)
        return false;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> view;
    if (!upload(device,w,h,rgba,view))
        return false;
    image = std::move(view);
    width = w;
    height = h;
    return true;
}

bool Preview::load_photo(ID3D11Device* device, const std::filesystem::path& path) {
    Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
    UINT w{}, h{};
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                   WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&w, &h)) || !w || !h)
        return false;
    Microsoft::WRL::ComPtr<IWICBitmapSource> source = frame;
    Microsoft::WRL::ComPtr<IWICMetadataQueryReader> metadata;
    PROPVARIANT orientation;
    PropVariantInit(&orientation);
    if (SUCCEEDED(frame->GetMetadataQueryReader(&metadata)) &&
        SUCCEEDED(metadata->GetMetadataByName(L"/app1/ifd/{ushort=274}", &orientation)) &&
        orientation.vt == VT_UI2 && orientation.uiVal >= 2 && orientation.uiVal <= 8) {
        const WICBitmapTransformOptions transforms[] = {
            WICBitmapTransformRotate0, WICBitmapTransformRotate0, WICBitmapTransformFlipHorizontal,
            WICBitmapTransformRotate180, WICBitmapTransformFlipVertical,
            static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate90 | WICBitmapTransformFlipHorizontal),
            WICBitmapTransformRotate90,
            static_cast<WICBitmapTransformOptions>(WICBitmapTransformRotate90 | WICBitmapTransformFlipVertical),
            WICBitmapTransformRotate270
        };
        Microsoft::WRL::ComPtr<IWICBitmapFlipRotator> rotated;
        if (SUCCEEDED(factory->CreateBitmapFlipRotator(&rotated)) &&
            SUCCEEDED(rotated->Initialize(frame.Get(), transforms[orientation.uiVal]))) {
            source = rotated;
            if (FAILED(source->GetSize(&w, &h)) || !w || !h) {
                PropVariantClear(&orientation);
                return false;
            }
        }
    }
    PropVariantClear(&orientation);
    const double scale = std::min(1., 2048. / std::max(w, h));
    const UINT out_w = std::max(1u, UINT(w * scale));
    const UINT out_h = std::max(1u, UINT(h * scale));
    Microsoft::WRL::ComPtr<IWICBitmapScaler> scaler;
    Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
    if (FAILED(factory->CreateBitmapScaler(&scaler)) ||
        FAILED(scaler->Initialize(source.Get(), out_w, out_h, WICBitmapInterpolationModeFant)) ||
        FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(scaler.Get(), GUID_WICPixelFormat32bppRGBA,
                                     WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
        return false;
    std::vector<unsigned char> rgba(std::size_t(out_w) * out_h * 4);
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> view;
    if (FAILED(converter->CopyPixels(nullptr, out_w * 4, UINT(rgba.size()), rgba.data())) ||
        !upload(device, int(out_w), int(out_h), rgba, view))
        return false;
    image = std::move(view);
    width = int(out_w);
    height = int(out_h);
    return true;
}

}
