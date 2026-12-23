#pragma once

#include <filesystem>
#include <cstdint>
#include <optional>
#include <vector>

namespace blitz {

class FrameImportControl;

struct FrameCameraFolder {
    std::filesystem::path folder;
    std::vector<std::filesystem::path> frames;
    bool numbered = false;
    bool has_gaps = false;
    bool numbers_differ = false;
};

struct FrameNumberRange {
    std::uint64_t first{};
    std::size_t count{};
};

// Each immediate child folder represents one camera, in natural filename order.
std::vector<FrameCameraFolder> discover_frame_folders(const std::filesystem::path& source, FrameImportControl* control = nullptr);
std::vector<FrameCameraFolder> discover_camera_folders(const std::vector<std::filesystem::path>& folders, FrameImportControl* control = nullptr);
FrameNumberRange shared_frame_number_range(const std::vector<FrameCameraFolder>& cameras, FrameImportControl* control = nullptr);
void select_frame_number_range(std::vector<FrameCameraFolder>& cameras, FrameNumberRange range, FrameImportControl* control = nullptr);
void import_frame_folders(const std::filesystem::path& source,
                          const std::filesystem::path& output, double fps,
                          std::optional<FrameNumberRange> expected_range = {},
                          const std::filesystem::path& control = {});
void import_camera_folders(const std::vector<std::filesystem::path>& folders,
                           const std::filesystem::path& output, double fps,
                           std::optional<FrameNumberRange> expected_range = {},
                           const std::filesystem::path& control = {});

}
