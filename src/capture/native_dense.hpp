#pragma once

#include <filesystem>
#include <string>

namespace blitz {

struct NativeDenseOptions {
    int frame_step{1};
    int spatial_neighbors{2};
    int max_trajectories{250000};
    float confidence_threshold{0.35f};
    float max_reproj_error_px{4.0f};
    bool use_trt{true};
};

// Resolve a directory containing romav2_dinov3.onnx and romav2_matcher.onnx.
std::filesystem::path find_roma_onnx_dir(const std::filesystem::path& requested_dir = {});

// Resolve official romav2.pt checkpoint (e.g. %LOCALAPPDATA%/Blitz/models/romav2.pt).
std::filesystem::path find_roma_pt_model(const std::filesystem::path& requested_pt = {});

// Resolve directory containing weight-free romav2_dinov3.skel.onnx and romav2_matcher.skel.onnx.
std::filesystem::path find_roma_skeleton_dir(const std::filesystem::path& engine_dir = {});

// Run native C++/ONNX Runtime RoMa v2 dense reconstruction + multi-view triangulation + trajectory init (zero Python).
// `roma_source` may be either a directory with pre-exported .onnx files OR a romav2.pt file (paired with `skeleton_dir`).
void reconstruct_dense_roma_native(const std::filesystem::path& dataset_manifest,
                                   const std::filesystem::path& output_init_path,
                                   const std::filesystem::path& roma_source,
                                   const NativeDenseOptions& opts = {},
                                   const std::filesystem::path& skeleton_dir = {});

} // namespace blitz
