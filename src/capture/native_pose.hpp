#pragma once

#include <filesystem>
#include <string>

namespace blitz {

// Resolve a directory containing loma_detector.onnx, loma_descriptor_dedode_b.onnx, and loma_matcher_B128.onnx.
// Checks `requested_dir` first, then `%BLITZ_APPDATA%/models/LoMa`, then `%LOCALAPPDATA%/Blitz/models/LoMa`.
std::filesystem::path find_loma_onnx_dir(const std::filesystem::path& requested_dir = {});

// Extract LoMa-B128 keypoints/descriptors and match image pairs using native C++ ONNX Runtime (CUDA/TRT EP),
// then import features and raw matches into the COLMAP database via `feature_importer` + `matches_importer` (zero Python).
void extract_and_match_loma_native(const std::filesystem::path& images_dir,
                                   const std::filesystem::path& database_path,
                                   const std::filesystem::path& colmap_exe,
                                   const std::filesystem::path& loma_onnx_dir,
                                   const std::wstring& camera_model,
                                   int num_features,
                                   bool sequential);

} // namespace blitz
