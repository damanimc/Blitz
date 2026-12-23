#include "capture/native_pose.hpp"
#include "capture/colmap.hpp"
#include "capture/dataset.hpp"
#include "capture/media.hpp"
#include "inference/ort_session.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace blitz {
namespace fs = std::filesystem;

namespace {

struct PoseImageRgb {
    int width{};
    int height{};
    std::vector<std::uint8_t> rgb;
};

IWICImagingFactory* pose_wic_factory() {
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

PoseImageRgb decode_pose_rgb(const fs::path& path) {
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".ppm") {
        View view;
        view.image_path = path;
        probe_view_image(view);
        PoseImageRgb img;
        img.width = view.camera.width;
        img.height = view.camera.height;
        img.rgb = read_rgb(view);
        return img;
    }

    auto* factory = pose_wic_factory();
    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame))) {
        throw std::runtime_error("Cannot decode pose image: " + path.string());
    }
    UINT w = 0, h = 0;
    if (FAILED(frame->GetSize(&w, &h)) || w == 0 || h == 0)
        throw std::runtime_error("Invalid pose image size: " + path.string());
    Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
    if (FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
                                     WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
        throw std::runtime_error("Cannot convert pose image to RGB24: " + path.string());
    }
    PoseImageRgb img;
    img.width = int(w);
    img.height = int(h);
    img.rgb.resize(std::size_t(w) * h * 3);
    if (FAILED(converter->CopyPixels(nullptr, UINT(w * 3), UINT(img.rgb.size()), img.rgb.data())))
        throw std::runtime_error("Cannot read pose image pixels: " + path.string());
    return img;
}

// Bilinear resize RGB uint8 -> CHW float32, either [0, 1] or ImageNet-normalized.
std::vector<float> resize_chw_f32(const PoseImageRgb& img, int dst_w, int dst_h, bool imagenet_norm) {
    constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
    const int W = img.width;
    const int H = img.height;
    const std::size_t plane = std::size_t(dst_w) * dst_h;
    std::vector<float> out(plane * 3);
    for (int y = 0; y < dst_h; ++y) {
        const float sy = std::clamp((float(y) + 0.5f) * float(H) / float(dst_h) - 0.5f, 0.0f, float(H - 1));
        const int y0 = int(std::floor(sy));
        const int y1 = std::min(y0 + 1, H - 1);
        const float fy = sy - float(y0);
        for (int x = 0; x < dst_w; ++x) {
            const float sx = std::clamp((float(x) + 0.5f) * float(W) / float(dst_w) - 0.5f, 0.0f, float(W - 1));
            const int x0 = int(std::floor(sx));
            const int x1 = std::min(x0 + 1, W - 1);
            const float fx = sx - float(x0);
            const std::size_t o00 = (std::size_t(y0) * W + x0) * 3;
            const std::size_t o10 = (std::size_t(y0) * W + x1) * 3;
            const std::size_t o01 = (std::size_t(y1) * W + x0) * 3;
            const std::size_t o11 = (std::size_t(y1) * W + x1) * 3;
            const std::size_t dst_off = std::size_t(y) * dst_w + x;
            for (int c = 0; c < 3; ++c) {
                float v = (float(img.rgb[o00 + c]) * (1.0f - fx) + float(img.rgb[o10 + c]) * fx) * (1.0f - fy) +
                          (float(img.rgb[o01 + c]) * (1.0f - fx) + float(img.rgb[o11 + c]) * fx) * fy;
                v *= (1.0f / 255.0f);
                if (imagenet_norm)
                    v = (v - kMean[c]) / kStd[c];
                out[std::size_t(c) * plane + dst_off] = v;
            }
        }
    }
    return out;
}

bool is_image_ext(const fs::path& p) {
    auto ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".ppm" || ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

fs::path pose_trt_cache_dir() {
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata)
        return fs::path(appdata) / "trt-cache" / "loma-b128";
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local)
        return fs::path(local) / "Blitz" / "trt-cache" / "loma-b128";
    return {};
}

struct ImageFeatures {
    std::string rel_name;
    int width{};
    int height{};
    int num_kpts{};
    std::vector<float> norm_kpts; // [num_kpts * 2] in [-1, 1]
    std::vector<float> desc;      // [num_kpts * 128]
};

} // namespace

fs::path find_loma_onnx_dir(const fs::path& requested_dir) {
    auto has_all = [](const fs::path& d) {
        return !d.empty() &&
               fs::is_regular_file(d / "loma_detector.onnx") &&
               fs::is_regular_file(d / "loma_descriptor_dedode_b.onnx") &&
               fs::is_regular_file(d / "loma_matcher_B128.onnx");
    };
    if (has_all(requested_dir))
        return requested_dir;
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata) {
        const fs::path p = fs::path(appdata) / "models" / "LoMa";
        if (has_all(p)) return p;
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        const fs::path p = fs::path(local) / "Blitz" / "models" / "LoMa";
        if (has_all(p)) return p;
    }
    return {};
}

void extract_and_match_loma_native(const fs::path& images_dir,
                                   const fs::path& database_path,
                                   const fs::path& colmap_exe,
                                   const fs::path& loma_onnx_dir,
                                   const std::wstring& camera_model,
                                   int num_features,
                                   bool sequential) {
    if (!inference::ort_available())
        throw std::runtime_error("Native ONNX Runtime support is not compiled into this binary");

    std::vector<fs::path> image_paths;
    for (const auto& entry : fs::recursive_directory_iterator(images_dir)) {
        if (entry.is_regular_file() && is_image_ext(entry.path()))
            image_paths.push_back(entry.path());
    }
    std::sort(image_paths.begin(), image_paths.end());
    if (image_paths.size() < 2)
        throw std::runtime_error("Need at least two images in " + images_dir.string());

    const auto t0 = std::chrono::steady_clock::now();

    // Load ONNX Runtime sessions (CUDA EP for dynamic-shape detector/matcher, TRT/CUDA EP for fixed 784x784 descriptor).
    inference::SessionOptions cuda_opts;
    cuda_opts.use_trt = false;
    cuda_opts.use_cuda = true;
    cuda_opts.fp16 = true;

    inference::SessionOptions desc_opts;
    desc_opts.use_trt = false; // Fast on CUDA EP with dynamic nkpts
    desc_opts.use_cuda = true;
    desc_opts.fp16 = true;
    desc_opts.trt_cache_dir = pose_trt_cache_dir();

    inference::OrtSession detector, descriptor, matcher;
    if (!detector.load(loma_onnx_dir / "loma_detector.onnx", cuda_opts))
        throw std::runtime_error("Failed to load loma_detector.onnx");
    if (!descriptor.load(loma_onnx_dir / "loma_descriptor_dedode_b.onnx", desc_opts))
        throw std::runtime_error("Failed to load loma_descriptor_dedode_b.onnx");
    if (!matcher.load(loma_onnx_dir / "loma_matcher_B128.onnx", cuda_opts))
        throw std::runtime_error("Failed to load loma_matcher_B128.onnx");

    const fs::path work_dir = database_path.parent_path() / "_native_loma_tmp";
    const fs::path kpts_dir = work_dir / "features";
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    fs::create_directories(kpts_dir);

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(dir, ignored);
        }
    } cleanup{work_dir};

    // 1. Extract keypoints + descriptors for every image.
    std::vector<ImageFeatures> all_feats;
    all_feats.reserve(image_paths.size());

    for (const auto& img_path : image_paths) {
        const PoseImageRgb img = decode_pose_rgb(img_path);
        const float ratio = 784.0f / float(std::max(img.width, img.height));
        const int dw = std::max(8, (int(std::floor(float(img.width) * ratio)) / 8) * 8);
        const int dh = std::max(8, (int(std::floor(float(img.height) * ratio)) / 8) * 8);

        std::vector<float> det_in = resize_chw_f32(img, dw, dh, false);
        std::vector<inference::NamedInput> det_inputs;
        det_inputs.push_back(inference::NamedInput::from_f32("image", {1, 3, dh, dw}, std::move(det_in)));
        det_inputs.push_back(inference::NamedInput::from_i64("num_keypoints", {1}, {int64_t(num_features)}));

        auto det_outs = detector.run_f32(det_inputs, {"keypoints"});
        if (det_outs.empty() || det_outs[0].shape.size() != 3 || det_outs[0].shape[2] != 2)
            throw std::runtime_error("Unexpected loma_detector.onnx output shape");
        const int nkpts = int(det_outs[0].shape[1]);

        std::vector<float> desc_img = resize_chw_f32(img, 784, 784, true);
        std::vector<inference::NamedInput> desc_inputs;
        desc_inputs.push_back(inference::NamedInput::from_f32("image", {1, 3, 784, 784}, std::move(desc_img)));
        desc_inputs.push_back(inference::NamedInput::from_f32("keypoints", {1, nkpts, 2}, det_outs[0].data));

        auto desc_outs = descriptor.run_f32(desc_inputs, {"descriptions"});
        if (desc_outs.empty() || desc_outs[0].data.size() != std::size_t(nkpts) * 128)
            throw std::runtime_error("Unexpected loma_descriptor_dedode_b.onnx output shape");

        ImageFeatures feat;
        feat.rel_name = fs::relative(img_path, images_dir).generic_string();
        feat.width = img.width;
        feat.height = img.height;
        feat.num_kpts = nkpts;
        feat.norm_kpts = std::move(det_outs[0].data);
        feat.desc = std::move(desc_outs[0].data);

        // Write COLMAP feature_importer text file: <kpts_dir>/<rel_name>.txt
        const fs::path txt_path = kpts_dir / (feat.rel_name + ".txt");
        fs::create_directories(txt_path.parent_path());
        std::ofstream out(txt_path);
        if (!out)
            throw std::runtime_error("Cannot write keypoint file " + txt_path.string());
        out << nkpts << " 128\n";
        out << std::fixed << std::setprecision(4);
        for (int k = 0; k < nkpts; ++k) {
            const float nx = feat.norm_kpts[std::size_t(k) * 2 + 0];
            const float ny = feat.norm_kpts[std::size_t(k) * 2 + 1];
            const float px = (nx + 1.0f) * 0.5f * float(img.width);
            const float py = (ny + 1.0f) * 0.5f * float(img.height);
            out << px << ' ' << py << " 1.0 0.0";
            for (int d = 0; d < 128; ++d)
                out << " 0";
            out << '\n';
        }
        all_feats.push_back(std::move(feat));
    }

    const double feat_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Features (native " << detector.provider_name() << ") " << feat_sec << " s\n" << std::flush;

    // 2. Import features into COLMAP database.
    run_colmap(colmap_exe, {
        L"feature_importer",
        L"--database_path", database_path.wstring(),
        L"--image_path", images_dir.wstring(),
        L"--import_path", kpts_dir.wstring(),
        L"--ImageReader.camera_model", camera_model,
    });

    // 3. Match image pairs with loma_matcher_B128.onnx and write COLMAP matches.txt.
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    const std::size_t N = all_feats.size();
    if (sequential) {
        constexpr std::size_t kWindow = 10;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = i + 1; j < std::min(N, i + 1 + kWindow); ++j)
                pairs.emplace_back(i, j);
    } else {
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = i + 1; j < N; ++j)
                pairs.emplace_back(i, j);
    }

    const fs::path match_list_path = work_dir / "matches.txt";
    std::ofstream mout(match_list_path);
    if (!mout)
        throw std::runtime_error("Cannot write matches list " + match_list_path.string());

    std::size_t total_matches = 0;
    for (const auto& [i, j] : pairs) {
        const auto& a = all_feats[i];
        const auto& b = all_feats[j];
        std::vector<inference::NamedInput> m_inputs;
        m_inputs.push_back(inference::NamedInput::from_f32("kpts0", {1, a.num_kpts, 2}, a.norm_kpts));
        m_inputs.push_back(inference::NamedInput::from_f32("kpts1", {1, b.num_kpts, 2}, b.norm_kpts));
        m_inputs.push_back(inference::NamedInput::from_f32("desc0", {1, a.num_kpts, 128}, a.desc));
        m_inputs.push_back(inference::NamedInput::from_f32("desc1", {1, b.num_kpts, 128}, b.desc));

        auto m_outs = matcher.run_outputs(m_inputs, {"m0", "mscores0"});
        if (m_outs.size() != 2 || !m_outs[0].is_i64)
            throw std::runtime_error("Unexpected loma_matcher_B128.onnx outputs");

        const auto& m0 = m_outs[0].i64.data;
        const auto& sc0 = m_outs[1].f32.data;
        std::vector<std::pair<int, int>> good;
        good.reserve(m0.size());
        for (std::size_t k = 0; k < m0.size(); ++k) {
            const int64_t idx1 = m0[k];
            if (idx1 >= 0 && idx1 < b.num_kpts && k < sc0.size() && sc0[k] > 0.05f)
                good.emplace_back(int(k), int(idx1));
        }
        if (good.size() >= 15) {
            mout << a.rel_name << ' ' << b.rel_name << '\n';
            for (const auto& [k0, k1] : good)
                mout << k0 << ' ' << k1 << '\n';
            mout << '\n';
            total_matches += good.size();
        }
    }
    mout.close();

    // 4. Import raw matches into COLMAP database (COLMAP runs C++ RANSAC geometric verification).
    run_colmap(colmap_exe, {
        L"matches_importer",
        L"--database_path", database_path.wstring(),
        L"--match_list_path", match_list_path.wstring(),
        L"--match_type", L"raw",
    });

    const double match_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::cout << "Matching (native " << matcher.provider_name() << ", " << total_matches << " raw matches) "
              << match_sec << " s\n" << std::flush;
}

} // namespace blitz
