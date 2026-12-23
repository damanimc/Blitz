#pragma once
#include <filesystem>

namespace blitz {
void decode_colmap_cameras_and_views(const std::filesystem::path& model,
                                     const std::filesystem::path& output);
void decode_colmap_model(const std::filesystem::path& model,
                         const std::filesystem::path& output);
}
