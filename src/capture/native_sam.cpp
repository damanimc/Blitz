#include "capture/native_sam.hpp"
#include "capture/dataset.hpp"
#include "capture/lens_validity.hpp"
#include "inference/ort_session.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace blitz {
namespace fs = std::filesystem;

namespace {

struct RgbImage {
    int width{};
    int height{};
    std::vector<std::uint8_t> rgb; // width * height * 3
};

IWICImagingFactory* sam_wic_factory() {
    struct Holder {
        bool uninit{false};
        Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
        Holder() {
            const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            if (FAILED(hr) && hr != RPC_E_CHANGED_MODE)
                throw std::runtime_error("Cannot initialize COM for WIC");
            uninit = SUCCEEDED(hr);
            if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                        IID_PPV_ARGS(&factory)))) {
                if (uninit) CoUninitialize();
                uninit = false;
                throw std::runtime_error("Cannot create WIC imaging factory");
            }
        }
        ~Holder() {
            factory.Reset();
            if (uninit) CoUninitialize();
        }
    };
    thread_local Holder holder;
    return holder.factory.Get();
}

RgbImage load_image_rgb(const fs::path& path) {
    // Support binary P6 PPM directly as well as PNG/JPEG/BMP/TIFF via WIC.
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".ppm") {
        View view;
        view.image_path = path;
        probe_view_image(view);
        RgbImage img;
        img.width = view.camera.width;
        img.height = view.camera.height;
        img.rgb = read_rgb(view);
        return img;
    }

    auto* factory = sam_wic_factory();
    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame))) {
        throw std::runtime_error("Cannot decode image: " + path.string());
    }
    UINT w = 0, h = 0;
    if (FAILED(frame->GetSize(&w, &h)) || w == 0 || h == 0 || w > 16384 || h > 16384)
        throw std::runtime_error("Invalid image dimensions: " + path.string());

    Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
    if (FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
                                     WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
        throw std::runtime_error("Cannot convert image to RGB24: " + path.string());
    }

    RgbImage img;
    img.width = int(w);
    img.height = int(h);
    img.rgb.resize(std::size_t(w) * h * 3);
    if (FAILED(converter->CopyPixels(nullptr, UINT(w * 3), UINT(img.rgb.size()), img.rgb.data())))
        throw std::runtime_error("Cannot copy decoded pixels: " + path.string());
    return img;
}

std::vector<float> rgb_to_gray_f32(const RgbImage& img) {
    const std::size_t n = std::size_t(img.width) * img.height;
    std::vector<float> gray(n);
    for (std::size_t i = 0; i < n; ++i) {
        gray[i] = 0.299f * img.rgb[i * 3 + 0] +
                  0.587f * img.rgb[i * 3 + 1] +
                  0.114f * img.rgb[i * 3 + 2];
    }
    return gray;
}

std::vector<std::uint8_t> load_mask_gray(const fs::path& path, int expected_w, int expected_h) {
    const RgbImage img = load_image_rgb(path);
    if (img.width != expected_w || img.height != expected_h)
        throw std::invalid_argument("Source image and mask must have matching dimensions");
    const std::size_t n = std::size_t(expected_w) * expected_h;
    std::vector<std::uint8_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int lum = (int(img.rgb[i * 3 + 0]) + int(img.rgb[i * 3 + 1]) + int(img.rgb[i * 3 + 2])) / 3;
        out[i] = lum > 127 ? 255 : 0;
    }
    return out;
}

void write_ppm_mask(const fs::path& path, int width, int height, const std::vector<std::uint8_t>& mask) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("Cannot open output mask: " + path.string());
    out << "P6\n" << width << ' ' << height << "\n255\n";
    std::vector<std::uint8_t> rgb(std::size_t(width) * height * 3);
    for (std::size_t i = 0; i < mask.size(); ++i) {
        rgb[i * 3 + 0] = mask[i];
        rgb[i * 3 + 1] = mask[i];
        rgb[i * 3 + 2] = mask[i];
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    if (!out)
        throw std::runtime_error("Failed writing PPM mask: " + path.string());
}

float sample_bilinear_f32(const float* src, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, float(w - 1));
    y = std::clamp(y, 0.0f, float(h - 1));
    const int x0 = int(std::floor(x));
    const int y0 = int(std::floor(y));
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float fx = x - float(x0);
    const float fy = y - float(y0);
    const float v00 = src[std::size_t(y0) * w + x0];
    const float v10 = src[std::size_t(y0) * w + x1];
    const float v01 = src[std::size_t(y1) * w + x0];
    const float v11 = src[std::size_t(y1) * w + x1];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
           (v01 * (1.0f - fx) + v11 * fx) * fy;
}

fs::path trt_cache_dir_for(const std::string& subdir) {
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata)
        return fs::path(appdata) / "trt-cache" / subdir;
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local)
        return fs::path(local) / "Blitz" / "trt-cache" / subdir;
    return {};
}

// Downsample grayscale image by 2x (box filter).
void downsample_2x(const std::vector<float>& src, int w, int h,
                   std::vector<float>& dst, int& dw, int& dh) {
    dw = std::max(1, w / 2);
    dh = std::max(1, h / 2);
    dst.resize(std::size_t(dw) * dh);
    for (int y = 0; y < dh; ++y) {
        const int sy = std::min(y * 2, h - 1);
        const int sy1 = std::min(sy + 1, h - 1);
        for (int x = 0; x < dw; ++x) {
            const int sx = std::min(x * 2, w - 1);
            const int sx1 = std::min(sx + 1, w - 1);
            dst[std::size_t(y) * dw + x] = 0.25f * (
                src[std::size_t(sy) * w + sx] + src[std::size_t(sy) * w + sx1] +
                src[std::size_t(sy1) * w + sx] + src[std::size_t(sy1) * w + sx1]);
        }
    }
}

// Coarse-to-fine pyramidal Lucas-Kanade dense backward optical flow (from curr -> prev).
void compute_pyramidal_flow(const std::vector<float>& curr,
                            const std::vector<float>& prev,
                            int w, int h,
                            std::vector<float>& flow_x,
                            std::vector<float>& flow_y) {
    constexpr int kLevels = 4;
    std::vector<std::vector<float>> pyr_c(kLevels), pyr_p(kLevels);
    std::vector<int> pw(kLevels), ph(kLevels);
    pyr_c[0] = curr;
    pyr_p[0] = prev;
    pw[0] = w;
    ph[0] = h;
    for (int l = 1; l < kLevels; ++l) {
        downsample_2x(pyr_c[l - 1], pw[l - 1], ph[l - 1], pyr_c[l], pw[l], ph[l]);
        downsample_2x(pyr_p[l - 1], pw[l - 1], ph[l - 1], pyr_p[l], pw[l], ph[l]);
    }

    std::vector<float> fx, fy;
    for (int l = kLevels - 1; l >= 0; --l) {
        const int lw = pw[l], lh = ph[l];
        std::vector<float> nfx(std::size_t(lw) * lh, 0.0f);
        std::vector<float> nfy(std::size_t(lw) * lh, 0.0f);
        if (l < kLevels - 1) {
            const int cw = pw[l + 1], ch = ph[l + 1];
            for (int y = 0; y < lh; ++y) {
                const float sy = (y + 0.5f) * float(ch) / float(lh) - 0.5f;
                for (int x = 0; x < lw; ++x) {
                    const float sx = (x + 0.5f) * float(cw) / float(lw) - 0.5f;
                    nfx[std::size_t(y) * lw + x] = 2.0f * sample_bilinear_f32(fx.data(), cw, ch, sx, sy);
                    nfy[std::size_t(y) * lw + x] = 2.0f * sample_bilinear_f32(fy.data(), cw, ch, sx, sy);
                }
            }
        }
        fx.swap(nfx);
        fy.swap(nfy);

        // Compute spatial gradients of curr at level l.
        const auto& ic = pyr_c[l];
        const auto& ip = pyr_p[l];
        std::vector<float> gx(std::size_t(lw) * lh, 0.0f);
        std::vector<float> gy(std::size_t(lw) * lh, 0.0f);
        for (int y = 1; y < lh - 1; ++y) {
            for (int x = 1; x < lw - 1; ++x) {
                const std::size_t idx = std::size_t(y) * lw + x;
                gx[idx] = 0.5f * (ic[idx + 1] - ic[idx - 1]);
                gy[idx] = 0.5f * (ic[idx + lw] - ic[idx - lw]);
            }
        }

        // 3 Gauss-Newton iterations with 5x5 window (radius 2) + regularization.
        constexpr int kRad = 2;
        constexpr float kReg = 12.0f;
        std::vector<float> dfx(std::size_t(lw) * lh, 0.0f);
        std::vector<float> dfy(std::size_t(lw) * lh, 0.0f);
        for (int iter = 0; iter < 3; ++iter) {
            for (int y = kRad; y < lh - kRad; ++y) {
                for (int x = kRad; x < lw - kRad; ++x) {
                    const std::size_t cidx = std::size_t(y) * lw + x;
                    const float ux = fx[cidx];
                    const float uy = fy[cidx];
                    float a11 = kReg, a12 = 0.0f, a22 = kReg, b1 = 0.0f, b2 = 0.0f;
                    for (int dy = -kRad; dy <= kRad; ++dy) {
                        for (int dx = -kRad; dx <= kRad; ++dx) {
                            const int xx = x + dx;
                            const int yy = y + dy;
                            const std::size_t idx = std::size_t(yy) * lw + xx;
                            const float ix = gx[idx];
                            const float iy = gy[idx];
                            const float it = sample_bilinear_f32(ip.data(), lw, lh, float(xx) + ux, float(yy) + uy) - ic[idx];
                            a11 += ix * ix;
                            a12 += ix * iy;
                            a22 += iy * iy;
                            b1 += ix * it;
                            b2 += iy * it;
                        }
                    }
                    const float det = a11 * a22 - a12 * a12;
                    if (det > 1e-4f) {
                        const float inv = 1.0f / det;
                        dfx[cidx] = std::clamp((a22 * b1 - a12 * b2) * inv, -4.0f, 4.0f);
                        dfy[cidx] = std::clamp((-a12 * b1 + a11 * b2) * inv, -4.0f, 4.0f);
                    } else {
                        dfx[cidx] = 0.0f;
                        dfy[cidx] = 0.0f;
                    }
                }
            }
            for (std::size_t i = 0; i < fx.size(); ++i) {
                fx[i] += dfx[i];
                fy[i] += dfy[i];
            }
        }
    }

    flow_x = std::move(fx);
    flow_y = std::move(fy);
}

} // namespace

fs::path find_sam_onnx_dir(const fs::path& requested_model_dir) {
    auto has_files = [](const fs::path& dir) {
        return !dir.empty() &&
               fs::is_regular_file(dir / "vision_encoder.onnx") &&
               fs::is_regular_file(dir / "prompt_encoder_mask_decoder.onnx");
    };
    if (has_files(requested_model_dir))
        return requested_model_dir;
    if (!requested_model_dir.empty() && has_files(requested_model_dir / "onnx"))
        return requested_model_dir / "onnx";
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata) {
        const fs::path p = fs::path(appdata) / "models" / "sam-vit-base-onnx";
        if (has_files(p)) return p;
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        const fs::path p = fs::path(local) / "Blitz" / "models" / "sam-vit-base-onnx";
        if (has_files(p)) return p;
    }
    return {};
}

void segment_image_native(const fs::path& image_path,
                          const fs::path& sam_onnx_dir,
                          const fs::path& output_path,
                          const SamOptions& opts) {
    if (!inference::ort_available())
        throw std::runtime_error("Native ONNX Runtime support is not compiled into this binary");
    if (!opts.has_box) {
        bool has_fg = false;
        for (const auto& pt : opts.points)
            if (pt.label == 1) has_fg = true;
        if (!has_fg)
            throw std::invalid_argument("Supply a foreground point or a box");
    }
    if (fs::weakly_canonical(output_path) == fs::weakly_canonical(image_path))
        throw std::invalid_argument("The mask output must differ from the source image");

    const RgbImage img = load_image_rgb(image_path);
    const int W = img.width;
    const int H = img.height;

    for (const auto& pt : opts.points) {
        if (!(pt.x >= 0.0f && pt.x < float(W) && pt.y >= 0.0f && pt.y < float(H)))
            throw std::invalid_argument("A point is outside the image");
    }
    if (opts.has_box) {
        if (!(opts.box[0] >= 0.0f && opts.box[0] < opts.box[2] && opts.box[2] <= float(W) &&
              opts.box[1] >= 0.0f && opts.box[1] < opts.box[3] && opts.box[3] <= float(H))) {
            throw std::invalid_argument("Expected an ordered box inside the image");
        }
    }

    // 1. Preprocess image to [1, 3, 1024, 1024] (SAM ViT-B longest-side resize + ImageNet norm + zero pad).
    constexpr int kSamSize = 1024;
    const float scale = float(kSamSize) / float(std::max(W, H));
    const int new_w = std::min(kSamSize, std::max(1, int(std::lround(float(W) * scale))));
    const int new_h = std::min(kSamSize, std::max(1, int(std::lround(float(H) * scale))));

    constexpr float kMean[3] = {123.675f, 116.28f, 103.53f};
    constexpr float kStd[3] = {58.395f, 57.12f, 57.375f};

    std::vector<float> pixel_values(std::size_t(3) * kSamSize * kSamSize, 0.0f);
    const std::size_t plane = std::size_t(kSamSize) * kSamSize;
    for (int y = 0; y < new_h; ++y) {
        const float sy = std::clamp((float(y) + 0.5f) * float(H) / float(new_h) - 0.5f, 0.0f, float(H - 1));
        const int y0 = int(std::floor(sy));
        const int y1 = std::min(y0 + 1, H - 1);
        const float fy = sy - float(y0);
        for (int x = 0; x < new_w; ++x) {
            const float sx = std::clamp((float(x) + 0.5f) * float(W) / float(new_w) - 0.5f, 0.0f, float(W - 1));
            const int x0 = int(std::floor(sx));
            const int x1 = std::min(x0 + 1, W - 1);
            const float fx = sx - float(x0);
            const std::size_t o00 = (std::size_t(y0) * W + x0) * 3;
            const std::size_t o10 = (std::size_t(y0) * W + x1) * 3;
            const std::size_t o01 = (std::size_t(y1) * W + x0) * 3;
            const std::size_t o11 = (std::size_t(y1) * W + x1) * 3;
            const std::size_t dst_off = std::size_t(y) * kSamSize + x;
            for (int c = 0; c < 3; ++c) {
                const float v = (float(img.rgb[o00 + c]) * (1.0f - fx) + float(img.rgb[o10 + c]) * fx) * (1.0f - fy) +
                                (float(img.rgb[o01 + c]) * (1.0f - fx) + float(img.rgb[o11 + c]) * fx) * fy;
                pixel_values[std::size_t(c) * plane + dst_off] = (v - kMean[c]) / kStd[c];
            }
        }
    }

    // 2. Run SAM Vision Encoder via ONNX Runtime (CUDA/TRT EP).
    inference::SessionOptions s_opts;
    s_opts.use_trt = !opts.cpu_only;
    s_opts.use_cuda = !opts.cpu_only;
    s_opts.fp16 = true;
    s_opts.trt_cache_dir = trt_cache_dir_for("sam-vit-base");

    inference::OrtSession enc_session;
    if (!enc_session.load(sam_onnx_dir / "vision_encoder.onnx", s_opts))
        throw std::runtime_error("Failed to load SAM vision_encoder.onnx from " + sam_onnx_dir.string());

    std::vector<inference::NamedInput> enc_inputs;
    enc_inputs.push_back(inference::NamedInput::from_f32(
        "pixel_values", {1, 3, kSamSize, kSamSize}, std::move(pixel_values)));
    auto enc_outs = enc_session.run_f32(enc_inputs, {"image_embeddings", "image_positional_embeddings"});
    if (enc_outs.size() != 2)
        throw std::runtime_error("Unexpected SAM vision encoder output count");

    // 3. Build prompt tensors (input_points [1, 1, N, 2], input_labels [1, 1, N]).
    std::vector<float> pts;
    std::vector<int64_t> labels;
    const float sx_scale = float(new_w) / float(W);
    const float sy_scale = float(new_h) / float(H);
    for (const auto& pt : opts.points) {
        pts.push_back(pt.x * sx_scale);
        pts.push_back(pt.y * sy_scale);
        labels.push_back(pt.label);
    }
    if (opts.has_box) {
        pts.push_back(opts.box[0] * sx_scale);
        pts.push_back(opts.box[1] * sy_scale);
        labels.push_back(2); // top-left box corner
        pts.push_back(opts.box[2] * sx_scale);
        pts.push_back(opts.box[3] * sy_scale);
        labels.push_back(3); // bottom-right box corner
    }
    const int64_t n_pts = int64_t(labels.size());

    // 4. Run SAM Prompt Encoder + Mask Decoder.
    // Decoder has dynamic point count, so prefer CUDA EP directly (milliseconds, avoids TRT shape rebuild).
    inference::SessionOptions dec_opts = s_opts;
    dec_opts.use_trt = false;
    inference::OrtSession dec_session;
    if (!dec_session.load(sam_onnx_dir / "prompt_encoder_mask_decoder.onnx", dec_opts))
        throw std::runtime_error("Failed to load SAM prompt_encoder_mask_decoder.onnx");

    std::vector<inference::NamedInput> dec_inputs;
    dec_inputs.push_back(inference::NamedInput::from_f32("input_points", {1, 1, n_pts, 2}, std::move(pts)));
    dec_inputs.push_back(inference::NamedInput::from_i64("input_labels", {1, 1, n_pts}, std::move(labels)));
    dec_inputs.push_back(inference::NamedInput::from_f32("image_embeddings", enc_outs[0].shape, std::move(enc_outs[0].data)));
    dec_inputs.push_back(inference::NamedInput::from_f32("image_positional_embeddings", enc_outs[1].shape, std::move(enc_outs[1].data)));

    auto dec_outs = dec_session.run_f32(dec_inputs, {"iou_scores", "pred_masks"});
    if (dec_outs.size() != 2 || dec_outs[0].data.size() < 3)
        throw std::runtime_error("Unexpected SAM mask decoder outputs");

    // 5. Pick best mask by IoU score and upsample 256x256 logits -> 1024x1024 -> crop (new_w x new_h) -> W x H.
    int best = 0;
    for (int i = 1; i < 3; ++i) {
        if (dec_outs[0].data[i] > dec_outs[0].data[best])
            best = i;
    }
    constexpr int kMaskRes = 256;
    const float* best_logits = dec_outs[1].data.data() + std::size_t(best) * kMaskRes * kMaskRes;

    std::vector<std::uint8_t> mask(std::size_t(W) * H, 0);
    std::size_t fg_count = 0;
    for (int y = 0; y < H; ++y) {
        const float y_1024 = (float(y) + 0.5f) * float(new_h) / float(H);
        const float my = y_1024 * (float(kMaskRes) / float(kSamSize)) - 0.5f;
        for (int x = 0; x < W; ++x) {
            const float x_1024 = (float(x) + 0.5f) * float(new_w) / float(W);
            const float mx = x_1024 * (float(kMaskRes) / float(kSamSize)) - 0.5f;
            const float logit = sample_bilinear_f32(best_logits, kMaskRes, kMaskRes, mx, my);
            const std::uint8_t val = logit > 0.0f ? 255 : 0;
            mask[std::size_t(y) * W + x] = val;
            if (val) ++fg_count;
        }
    }

    if (fg_count == 0)
        throw std::runtime_error("SAM returned an empty mask. Try another foreground point.");
    if (opts.invert) {
        fg_count = 0;
        for (auto& v : mask) {
            v = std::uint8_t(255 - v);
            if (v) ++fg_count;
        }
        if (fg_count == 0)
            throw std::runtime_error("Inverting this SAM result would mask the entire frame");
    }

    if (output_path.has_parent_path())
        fs::create_directories(output_path.parent_path());
    if (opts.format == "ppm")
        write_ppm_mask(output_path, W, H, mask);
    else
        write_validity_png(output_path, W, H, mask);

    std::cout << "Saved " << W << "x" << H << " training mask (native " << enc_session.provider_name() << ")\n";
}

void propagate_mask_native(const fs::path& source_image,
                           const fs::path& source_mask,
                           const std::vector<fs::path>& targets,
                           const std::vector<fs::path>& outputs) {
    if (targets.size() != outputs.size() || targets.empty())
        throw std::invalid_argument("Expected matching target and output paths");

    const RgbImage src_rgb = load_image_rgb(source_image);
    const int W = src_rgb.width;
    const int H = src_rgb.height;
    std::vector<float> prev_gray = rgb_to_gray_f32(src_rgb);

    std::vector<std::uint8_t> valid;
    if (fs::is_regular_file(source_mask))
        valid = load_mask_gray(source_mask, W, H);
    else
        valid.assign(std::size_t(W) * H, 255);

    std::vector<float> flow_x, flow_y;
    std::vector<std::uint8_t> warped(std::size_t(W) * H);

    for (std::size_t i = 0; i < targets.size(); ++i) {
        const RgbImage tgt_rgb = load_image_rgb(targets[i]);
        if (tgt_rgb.width != W || tgt_rgb.height != H)
            throw std::invalid_argument("Frame size differs: " + targets[i].string());
        std::vector<float> curr_gray = rgb_to_gray_f32(tgt_rgb);

        compute_pyramidal_flow(curr_gray, prev_gray, W, H, flow_x, flow_y);

        bool any_valid = false;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const std::size_t idx = std::size_t(y) * W + x;
                const int sx = int(std::lround(float(x) + flow_x[idx]));
                const int sy = int(std::lround(float(y) + flow_y[idx]));
                std::uint8_t v = 255; // border constant = 255 (same as propagate_mask.py)
                if (sx >= 0 && sx < W && sy >= 0 && sy < H)
                    v = valid[std::size_t(sy) * W + sx];
                warped[idx] = v;
                if (v) any_valid = true;
            }
        }
        if (!any_valid)
            throw std::runtime_error("Propagation left no valid pixels at " + targets[i].string());

        if (outputs[i].has_parent_path())
            fs::create_directories(outputs[i].parent_path());
        write_validity_png(outputs[i], W, H, warped);

        valid.swap(warped);
        prev_gray.swap(curr_gray);
    }
}

} // namespace blitz
