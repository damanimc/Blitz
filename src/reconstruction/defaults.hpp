#pragma once

namespace blitz::reconstruction_defaults {

// Single source of truth for pose & dense reconstruction defaults shared by
// blitz-cli (src/cli/main.cpp), Desktop UI (src/desktop/*), and verified
// against src/reconstruction/dense.py by CTest.
inline constexpr const char* camera_model = "SIMPLE_RADIAL";
inline constexpr const wchar_t* camera_model_w = L"SIMPLE_RADIAL";
inline constexpr int camera_model_index = 0; // 0: SIMPLE_RADIAL, 1: PINHOLE, 2: OPENCV
inline constexpr int loma_features = 5000;
inline constexpr float voxel_multiplier = 1.0f;
inline constexpr float dynamic_voxel_scale = 1.0f;
inline constexpr float static_voxel_scale = 5.0f;
inline constexpr int max_trajectories = 0;
inline constexpr int max_matches_timed = 0;
inline constexpr bool occupancy_retirement = true;
inline constexpr bool knn_after = true;
inline constexpr bool calibrate_colors = true;
inline constexpr bool projected_ownership = true;
inline constexpr int verify_depth_color = 1;
inline constexpr bool cross_view_filter = false;
inline constexpr bool use_trt = true;
inline constexpr bool save_depth_timed = true;

}
