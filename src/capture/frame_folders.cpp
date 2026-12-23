#include "capture/frame_folders.hpp"
#include "capture/frame_import_control.hpp"
#include "capture/media.hpp"

#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cwctype>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace blitz {
namespace {
namespace fs = std::filesystem;


}

static void import_discovered(std::vector<FrameCameraFolder> cameras, const fs::path& output, double fps,
                              std::optional<FrameNumberRange> expected_range, FrameImportControl& control) {
    for (const auto& camera : cameras)
        if (camera.frames.empty())
            throw std::runtime_error("No supported frames in camera folder: " + camera.folder.filename().u8string());
    if (expected_range) {
        const auto actual = shared_frame_number_range(cameras, &control);
        if (actual.count < 2 || actual.first != expected_range->first || actual.count != expected_range->count)
            throw std::runtime_error("Shared frame range changed or is unavailable; scan the folders again");
        select_frame_number_range(cameras, actual, &control);
        std::cout << "Importing shared numbered frames " << actual.first << " through "
                  << actual.first + actual.count - 1 << std::endl;
    } else if (std::any_of(cameras.begin(), cameras.end(), [](const auto& camera) {
        return camera.has_gaps || camera.numbers_differ;
    }))
        std::cout << "Warning: frame numbering has gaps or differs between cameras; frames are paired by order." << std::endl;
    const auto initialized = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(initialized) && initialized != RPC_E_CHANGED_MODE)
        throw std::runtime_error("Cannot initialize frame decoder");
    struct Apartment {
        bool release;
        ~Apartment() { if (release) CoUninitialize(); }
    } apartment{SUCCEEDED(initialized)};
    Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))))
        throw std::runtime_error("Cannot initialize frame decoder");
    for (const auto& camera : cameras) {
        UINT expected_width{}, expected_height{};
        for (const auto& path : camera.frames) {
            control.check();
            Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
            Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
            UINT width{}, height{};
            if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                          WICDecodeMetadataCacheOnDemand, &decoder)) ||
                FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&width, &height)) ||
                width < 1 || height < 1 || width > 16384 || height > 16384)
                throw std::runtime_error("Cannot read a frame or its dimensions");
            if (!expected_width) {
                expected_width = width;
                expected_height = height;
            } else if (width != expected_width || height != expected_height) {
                throw std::runtime_error("Frames within each camera folder must have matching dimensions");
            }
        }
    }
    if (!fs::create_directory(output))
        throw std::runtime_error("Frame import output directory already exists");
    std::vector<fs::path> created;
    try {
        for (std::size_t i = 0; i < cameras.size(); ++i) {
            control.check();
            std::wostringstream name;
            name << L"camera_" << std::setw(3) << std::setfill(L'0') << i << L"_"
                 << cameras[i].folder.filename().wstring() << L".avi";
            const auto path = output / name.str();
            created.push_back(path);
            std::cout << "Importing camera " << (i + 1) << " of " << cameras.size() << std::endl;
            encode_frame_sequence(cameras[i].frames, path, fps, &control);
        }
        control.check();
    } catch (...) {
        const auto cause = std::current_exception();
        std::error_code ignored;
        bool cleanup_ok = true;
        for (const auto& path : created) {
            fs::remove(path, ignored);
            if (ignored) cleanup_ok = false;
            ignored.clear();
        }
        fs::remove(output, ignored);
        if (ignored || fs::exists(output, ignored) || ignored) cleanup_ok = false;
        if (!cleanup_ok) {
            try { std::rethrow_exception(cause); }
            catch (const std::exception& error) {
                throw std::runtime_error(std::string(error.what()) +
                    "; unable to remove incomplete files in " + output.u8string());
            }
        }
        std::rethrow_exception(cause);
    }
}

void import_frame_folders(const fs::path& source, const fs::path& output, double fps,
                          std::optional<FrameNumberRange> expected_range, const fs::path& control_path) {
    if (!std::isfinite(fps) || fps <= 0 || fps > 240)
        throw std::invalid_argument("Frame rate must be greater than zero and at most 240 fps");
    FrameImportControl control(control_path);
    control.check();
    import_discovered(discover_frame_folders(source, &control), output, fps, expected_range, control);
}

void import_camera_folders(const std::vector<fs::path>& folders, const fs::path& output, double fps,
                           std::optional<FrameNumberRange> expected_range, const fs::path& control_path) {
    if (!std::isfinite(fps) || fps <= 0 || fps > 240)
        throw std::invalid_argument("Frame rate must be greater than zero and at most 240 fps");
    FrameImportControl control(control_path);
    control.check();
    import_discovered(discover_camera_folders(folders, &control), output, fps, expected_range, control);
}

}
