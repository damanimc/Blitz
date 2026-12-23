#include "effects/transitions_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#endif

namespace blitz::effects {
namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

struct MorphPairsParam {
    int count = 0;
    float ax[36]{};
    float ay[36]{};
    float vx[36]{};
    float vy[36]{};
};

__device__ __forceinline__ float clamp_f(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

// Bilinear sample from interleaved RGB image using normalized grid coordinates nx, ny in [-1, 1]
// matching PyTorch F.grid_sample(..., padding_mode='border', align_corners=False).
__device__ __forceinline__ void sample_rgb_grid(const float* __restrict__ img,
                                                int width,
                                                int height,
                                                float nx,
                                                float ny,
                                                float out_rgb[3]) {
    const float fx = clamp_f(((nx + 1.0f) * 0.5f) * float(width) - 0.5f, 0.0f, float(width - 1));
    const float fy = clamp_f(((ny + 1.0f) * 0.5f) * float(height) - 0.5f, 0.0f, float(height - 1));
    const int x0 = int(floorf(fx));
    const int y0 = int(floorf(fy));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const float ux = fx - float(x0);
    const float uy = fy - float(y0);

    const float w00 = (1.0f - ux) * (1.0f - uy);
    const float w10 = ux * (1.0f - uy);
    const float w01 = (1.0f - ux) * uy;
    const float w11 = ux * uy;

    const std::size_t i00 = (std::size_t(y0) * width + x0) * 3;
    const std::size_t i10 = (std::size_t(y0) * width + x1) * 3;
    const std::size_t i01 = (std::size_t(y1) * width + x0) * 3;
    const std::size_t i11 = (std::size_t(y1) * width + x1) * 3;

    for (int c = 0; c < 3; ++c) {
        out_rgb[c] = img[i00 + c] * w00 +
                     img[i10 + c] * w10 +
                     img[i01 + c] * w01 +
                     img[i11 + c] * w11;
    }
}

__global__ void transition_blend_kernel(const float* __restrict__ outgoing,
                                        const float* __restrict__ incoming,
                                        float* __restrict__ output,
                                        int width,
                                        int height,
                                        int kind,
                                        int direction,
                                        float u,
                                        const float* __restrict__ mask,
                                        MorphPairsParam morph) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = width * height;
    if (idx >= total)
        return;

    const int px = idx % width;
    const int py = idx / width;
    const std::size_t base = std::size_t(idx) * 3;

    if (kind == int(TransitionKind::crossfade)) {
        for (int c = 0; c < 3; ++c)
            output[base + c] = outgoing[base + c] + (incoming[base + c] - outgoing[base + c]) * u;
        return;
    }
    if (kind == int(TransitionKind::mask)) {
        const float m = mask ? mask[idx] : 0.5f;
        const float opacity = clamp_f((u * 1.08f - m) / 0.08f, 0.0f, 1.0f);
        for (int c = 0; c < 3; ++c)
            output[base + c] = outgoing[base + c] + (incoming[base + c] - outgoing[base + c]) * opacity;
        return;
    }

    const float x = (float(px) + 0.5f) * (2.0f / float(width)) - 1.0f;
    const float y = (float(py) + 0.5f) * (2.0f / float(height)) - 1.0f;

    if (kind == int(TransitionKind::wipe) || kind == int(TransitionKind::iris)) {
        float distance = 0.0f;
        if (kind == int(TransitionKind::wipe)) {
            float axis = x;
            if (direction == int(WipeDirection::left)) axis = -x;
            else if (direction == int(WipeDirection::down)) axis = y;
            else if (direction == int(WipeDirection::up)) axis = -y;
            distance = (axis + 1.0f) * 0.5f;
        } else {
            const float xw = x * float(width);
            const float yh = y * float(height);
            const float diag = hypotf(float(width), float(height));
            distance = sqrtf(xw * xw + yh * yh) / fmaxf(diag, 1e-6f);
        }
        const float opacity = clamp_f((u * 1.08f - 0.04f - distance) / 0.08f + 0.5f, 0.0f, 1.0f);
        for (int c = 0; c < 3; ++c)
            output[base + c] = outgoing[base + c] + (incoming[base + c] - outgoing[base + c]) * opacity;
        return;
    }

    if (kind == int(TransitionKind::morph)) {
        float weight = 0.0f;
        float dx = 0.0f;
        float dy = 0.0f;
        for (int k = 0; k < morph.count; ++k) {
            const float rx = x - morph.ax[k] - u * morph.vx[k];
            const float ry = y - morph.ay[k] - u * morph.vy[k];
            const float inf = 1.0f / (rx * rx + ry * ry + 1e-5f);
            weight += inf;
            dx += inf * morph.vx[k];
            dy += inf * morph.vy[k];
        }
        dx /= fmaxf(weight, 1e-12f);
        dy /= fmaxf(weight, 1e-12f);
        float out_rgb[3], in_rgb[3];
        sample_rgb_grid(outgoing, width, height, x - u * dx, y - u * dy, out_rgb);
        sample_rgb_grid(incoming, width, height, x + (1.0f - u) * dx, y + (1.0f - u) * dy, in_rgb);
        for (int c = 0; c < 3; ++c)
            output[base + c] = out_rgb[c] + (in_rgb[c] - out_rgb[c]) * u;
        return;
    }

    // Zoom or Warp
    const float r2 = x * x + y * y;
    const float amt_out = 0.35f * u;
    const float amt_in = 0.35f * (1.0f - u);
    const float scale_out = (kind == int(TransitionKind::warp)) ? (1.0f + amt_out * r2) : (1.0f + amt_out);
    const float scale_in = (kind == int(TransitionKind::warp)) ? (1.0f + amt_in * r2) : (1.0f + amt_in);
    float out_rgb[3], in_rgb[3];
    sample_rgb_grid(outgoing, width, height, x / scale_out, y / scale_out, out_rgb);
    sample_rgb_grid(incoming, width, height, x / scale_in, y / scale_in, in_rgb);
    for (int c = 0; c < 3; ++c)
        output[base + c] = out_rgb[c] + (in_rgb[c] - out_rgb[c]) * u;
}

std::vector<float> resize_bilinear_gray(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    if (sw == dw && sh == dh)
        return src;
    std::vector<float> dst(std::size_t(dw) * dh);
    for (int y = 0; y < dh; ++y) {
        const float fy = std::clamp(((float(y) + 0.5f) * float(sh) / float(dh)) - 0.5f, 0.0f, float(sh - 1));
        const int y0 = int(std::floor(fy));
        const int y1 = std::min(y0 + 1, sh - 1);
        const float wy = fy - float(y0);
        for (int x = 0; x < dw; ++x) {
            const float fx = std::clamp(((float(x) + 0.5f) * float(sw) / float(dw)) - 0.5f, 0.0f, float(sw - 1));
            const int x0 = int(std::floor(fx));
            const int x1 = std::min(x0 + 1, sw - 1);
            const float wx = fx - float(x0);
            const float v00 = src[std::size_t(y0) * sw + x0];
            const float v10 = src[std::size_t(y0) * sw + x1];
            const float v01 = src[std::size_t(y1) * sw + x0];
            const float v11 = src[std::size_t(y1) * sw + x1];
            dst[std::size_t(y) * dw + x] =
                v00 * (1.0f - wx) * (1.0f - wy) +
                v10 * wx * (1.0f - wy) +
                v01 * (1.0f - wx) * wy +
                v11 * wx * wy;
        }
    }
    return dst;
}

bool try_load_pnm_gray(const std::filesystem::path& path, std::vector<float>& gray, int& w, int& h) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    std::string magic;
    if (!(in >> magic) || (magic != "P5" && magic != "P6"))
        return false;
    auto skip_comments = [&]() {
        while (in >> std::ws && in.peek() == '#') {
            std::string comment;
            std::getline(in, comment);
        }
    };
    int maxv = 0;
    skip_comments(); in >> w;
    skip_comments(); in >> h;
    skip_comments(); in >> maxv;
    in.get();
    if (!in || w <= 0 || h <= 0 || maxv <= 0 || maxv > 65535)
        return false;
    const std::size_t count = std::size_t(w) * h;
    gray.resize(count);
    if (magic == "P5" && maxv == 255) {
        std::vector<unsigned char> buf(count);
        in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(count));
        if (std::size_t(in.gcount()) != count) return false;
        for (std::size_t i = 0; i < count; ++i) gray[i] = float(buf[i]) / 255.0f;
        return true;
    }
    if (magic == "P6" && maxv == 255) {
        std::vector<unsigned char> buf(count * 3);
        in.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
        if (std::size_t(in.gcount()) != buf.size()) return false;
        for (std::size_t i = 0; i < count; ++i)
            gray[i] = (0.299f * buf[3 * i] + 0.587f * buf[3 * i + 1] + 0.114f * buf[3 * i + 2]) / 255.0f;
        return true;
    }
    return false;
}

} // namespace

std::vector<float> load_grayscale_mask(const std::filesystem::path& path, int width, int height) {
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("Invalid mask target dimensions");
    std::vector<float> raw;
    int sw = 0, sh = 0;
    if (try_load_pnm_gray(path, raw, sw, sh))
        return resize_bilinear_gray(raw, sw, sh, width, height);

#ifdef _WIN32
    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninit = (co_hr == S_OK || co_hr == S_FALSE);
    IWICImagingFactory* factory = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* converter = nullptr;
    auto cleanup = [&]() {
        if (converter) converter->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (factory) factory->Release();
        if (uninit) CoUninitialize();
    };
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) ||
        FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame, GUID_WICPixelFormat8bppGray,
                                     WICBitmapDitherTypeNone, nullptr, 0.0,
                                     WICBitmapPaletteTypeCustom))) {
        cleanup();
        throw std::runtime_error("Cannot decode transition mask image: " + path.generic_u8string());
    }
    UINT uw = 0, uh = 0;
    if (FAILED(converter->GetSize(&uw, &uh)) || uw == 0 || uh == 0) {
        cleanup();
        throw std::runtime_error("Invalid transition mask image dimensions");
    }
    sw = static_cast<int>(uw);
    sh = static_cast<int>(uh);
    std::vector<BYTE> bytes(std::size_t(sw) * sh);
    if (FAILED(converter->CopyPixels(nullptr, uw, UINT(bytes.size()), bytes.data()))) {
        cleanup();
        throw std::runtime_error("Cannot read transition mask pixels");
    }
    cleanup();
    raw.resize(bytes.size());
    for (std::size_t i = 0; i < bytes.size(); ++i)
        raw[i] = static_cast<float>(bytes[i]) / 255.0f;
    return resize_bilinear_gray(raw, sw, sh, width, height);
#else
    throw std::runtime_error("Cannot decode transition mask image: " + path.generic_u8string());
#endif
}

void blend_transition_cuda(const float* d_outgoing,
                           const float* d_incoming,
                           float* d_output,
                           int width,
                           int height,
                           const TransitionSpec& spec,
                           double phase,
                           const float* d_mask,
                           cudaStream_t stream) {
    const std::size_t bytes = std::size_t(width) * height * 3 * sizeof(float);
    if (phase <= 0.0) {
        if (d_output != d_outgoing)
            check_cuda(cudaMemcpyAsync(d_output, d_outgoing, bytes, cudaMemcpyDeviceToDevice, stream),
                       "Copy outgoing transition frame");
        return;
    }
    if (phase >= 1.0 || spec.kind == TransitionKind::cut) {
        if (d_output != d_incoming)
            check_cuda(cudaMemcpyAsync(d_output, d_incoming, bytes, cudaMemcpyDeviceToDevice, stream),
                       "Copy incoming transition frame");
        return;
    }

    const float p = static_cast<float>(std::clamp(phase, 0.0, 1.0));
    const float u = p * p * (3.0f - 2.0f * p);

    MorphPairsParam morph{};
    if (spec.kind == TransitionKind::morph) {
        for (const auto& lm : spec.landmarks) {
            if (morph.count >= 32)
                break;
            const int i = morph.count++;
            morph.ax[i] = float(2.0 * lm.from[0] - 1.0);
            morph.ay[i] = float(2.0 * lm.from[1] - 1.0);
            morph.vx[i] = float(2.0 * lm.to[0] - 1.0) - morph.ax[i];
            morph.vy[i] = float(2.0 * lm.to[1] - 1.0) - morph.ay[i];
        }
        // Pin the four frame corners just like transitions.py
        for (int a : {0, 1}) {
            for (int b : {0, 1}) {
                const int i = morph.count++;
                morph.ax[i] = float(2 * a - 1);
                morph.ay[i] = float(2 * b - 1);
                morph.vx[i] = 0.0f;
                morph.vy[i] = 0.0f;
            }
        }
    }

    const int total = width * height;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    transition_blend_kernel<<<blocks, 256, 0, stream>>>(
        d_outgoing, d_incoming, d_output, width, height,
        int(spec.kind), int(spec.direction), u, d_mask, morph);
    check_cuda(cudaGetLastError(), "Launch transition_blend_kernel");
}

} // namespace blitz::effects
