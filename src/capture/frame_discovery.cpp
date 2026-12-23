#include "capture/frame_folders.hpp"
#include "core/natural_order.hpp"
#include "capture/frame_import_control.hpp"

#include <algorithm>
#include <cwctype>
#include <cstdint>
#include <limits>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <utility>

namespace blitz {
namespace {
namespace fs = std::filesystem;


bool supported_image(const fs::path& path) {
    auto ext = path.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), std::towlower);
    return ext == L".jpg" || ext == L".jpeg" || ext == L".png" || ext == L".bmp" ||
           ext == L".tif" || ext == L".tiff";
}

std::optional<std::uint64_t> trailing_number(const fs::path& path) {
    const auto name = path.stem().wstring();
    auto begin = name.size();
    while (begin && name[begin - 1] >= L'0' && name[begin - 1] <= L'9') --begin;
    if (begin == name.size()) return {};
    std::uint64_t number = 0;
    for (auto i = begin; i < name.size(); ++i) {
        const auto digit = std::uint64_t(name[i] - L'0');
        if (number > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) return {};
        number = number * 10 + digit;
    }
    return number;
}
}

std::vector<FrameCameraFolder> discover_frame_folders(const fs::path& source, FrameImportControl* control) {
    if (control) control->check();
    if (!fs::is_directory(source))
        throw std::runtime_error("Choose a folder containing one frame folder per camera");
    std::vector<fs::path> folders;
    for (const auto& entry : fs::directory_iterator(source)) {
        if (control) control->check();
        if (entry.is_directory()) folders.push_back(entry.path());
    }
    std::sort(folders.begin(), folders.end(), natural_less);
    return discover_camera_folders(folders, control);
}

std::vector<FrameCameraFolder> discover_camera_folders(const std::vector<fs::path>& folders, FrameImportControl* control) {
    if (folders.size() < 2 || folders.size() > 256)
        throw std::runtime_error("Select 2 to 256 camera frame folders");
    std::vector<FrameCameraFolder> cameras;
    for (const auto& folder : folders) {
        if (control) control->check();
        if (!fs::is_directory(folder))
            throw std::runtime_error("A selected camera folder is unavailable");
        for (const auto& existing : cameras) {
            std::error_code error;
            if (fs::equivalent(folder, existing.folder, error) && !error)
                throw std::runtime_error("Select each camera folder only once");
        }
        std::vector<fs::path> frames;
        for (const auto& entry : fs::directory_iterator(folder)) {
            if (control) control->check();
            if (entry.is_regular_file() && supported_image(entry.path())) {
                frames.push_back(entry.path());
                if (frames.size() > 50000)
                    throw std::runtime_error("A camera folder has more than 50,000 frames");
            }
        }
        std::sort(frames.begin(), frames.end(), natural_less);
        cameras.push_back({folder, std::move(frames)});
        if (cameras.size() > 256)
            throw std::runtime_error("Choose at most 256 camera folders");
    }
    if (cameras.size() < 2 || cameras.size() > 256)
        throw std::runtime_error("Choose a folder with 2 to 256 camera folders containing images");
    const FrameCameraFolder* reference = nullptr;
    for (auto& camera : cameras) {
        if (control) control->check();
        if (camera.frames.empty()) continue;
        auto previous = trailing_number(camera.frames.front());
        if (!previous) continue;
        camera.numbered = true;
        for (std::size_t i = 1; i < camera.frames.size(); ++i) {
            if (control) control->check();
            const auto next = trailing_number(camera.frames[i]);
            if (!next) { camera.numbered = false; camera.has_gaps = false; break; }
            if (*previous == std::numeric_limits<std::uint64_t>::max() || *next != *previous + 1)
                camera.has_gaps = true;
            previous = next;
        }
        if (!camera.numbered) continue;
        if (!reference) {
            reference = &camera;
        } else {
            const auto common = std::min(reference->frames.size(), camera.frames.size());
            for (std::size_t i = 0; i < common; ++i) {
                if (control) control->check();
                if (trailing_number(reference->frames[i]) != trailing_number(camera.frames[i])) {
                    camera.numbers_differ = true;
                    break;
                }
            }
        }
    }
    return cameras;
}

FrameNumberRange shared_frame_number_range(const std::vector<FrameCameraFolder>& cameras, FrameImportControl* control) {
    std::vector<std::uint64_t> common;
    bool first_camera = true;
    for (const auto& camera : cameras) {
        if (control) control->check();
        if (!camera.numbered || camera.frames.empty()) return {};
        std::vector<std::uint64_t> numbers;
        numbers.reserve(camera.frames.size());
        for (const auto& frame : camera.frames) {
            if (control) control->check();
            const auto number = trailing_number(frame);
            if (!number) return {};
            numbers.push_back(*number);
        }
        std::sort(numbers.begin(), numbers.end());
        if (std::adjacent_find(numbers.begin(), numbers.end()) != numbers.end()) return {};
        if (first_camera) {
            common = std::move(numbers);
            first_camera = false;
        } else {
            std::vector<std::uint64_t> intersection;
            std::set_intersection(common.begin(), common.end(), numbers.begin(), numbers.end(),
                                  std::back_inserter(intersection));
            common = std::move(intersection);
        }
        if (common.empty()) return {};
    }
    FrameNumberRange best{};
    for (std::size_t begin = 0; begin < common.size();) {
        std::size_t end = begin + 1;
        while (end < common.size() && common[end - 1] != std::numeric_limits<std::uint64_t>::max() &&
               common[end] == common[end - 1] + 1)
            ++end;
        if (end - begin > best.count) best = {common[begin], end - begin};
        begin = end;
    }
    return best;
}

void select_frame_number_range(std::vector<FrameCameraFolder>& cameras, FrameNumberRange range, FrameImportControl* control) {
    if (range.count == 0 || range.count - 1 > std::numeric_limits<std::uint64_t>::max() - range.first)
        throw std::invalid_argument("Invalid shared frame number range");
    const auto last = range.first + range.count - 1;
    for (auto& camera : cameras) {
        camera.frames.erase(std::remove_if(camera.frames.begin(), camera.frames.end(), [&](const auto& path) {
            if (control) control->check();
            const auto number = trailing_number(path);
            return !number || *number < range.first || *number > last;
        }), camera.frames.end());
        std::sort(camera.frames.begin(), camera.frames.end(), [](const auto& a, const auto& b) {
            return *trailing_number(a) < *trailing_number(b);
        });
        if (camera.frames.size() != range.count)
            throw std::runtime_error("Shared frame range changed; scan the folders again");
    }
}

}
