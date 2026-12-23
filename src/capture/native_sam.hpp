#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace blitz {

struct SamPoint {
    float x{};
    float y{};
    int label{1}; // 1 = foreground, 0 = background
};

struct SamOptions {
    std::vector<SamPoint> points;
    bool has_box{false};
    std::array<float, 4> box{}; // x0, y0, x1, y1
    bool invert{false};
    bool cpu_only{false};
    std::string format{"png"}; // "png" or "ppm"
};

// Resolve a directory containing vision_encoder.onnx and prompt_encoder_mask_decoder.onnx.
// Checks `requested_model_dir` first, then `%LOCALAPPDATA%/Blitz/models/sam-vit-base-onnx`.
// Returns empty path if not found.
std::filesystem::path find_sam_onnx_dir(const std::filesystem::path& requested_model_dir = {});

// Run native C++/ONNX Runtime SAM segmentation (zero Python/PyTorch).
// Throws std::runtime_error / std::invalid_argument on error.
void segment_image_native(const std::filesystem::path& image_path,
                          const std::filesystem::path& sam_onnx_dir,
                          const std::filesystem::path& output_path,
                          const SamOptions& opts);

// Propagate a binary mask across ordered frames using native C++ coarse-to-fine optical flow (zero Python/OpenCV).
void propagate_mask_native(const std::filesystem::path& source_image,
                           const std::filesystem::path& source_mask,
                           const std::vector<std::filesystem::path>& targets,
                           const std::vector<std::filesystem::path>& outputs);

} // namespace blitz
