#pragma once
#include "core/gaussians.hpp"
#include <filesystem>
#include <optional>
#include <vector>

namespace blitz {
void save_scene(const std::filesystem::path& path, const std::vector<Gaussian>& rows,
                bool spatial_antialiasing = false, bool quantize_sh = false, bool compress = false,
                bool clamped_projection = false, int sh_degree = 1, bool epanechnikov = false);
std::vector<Gaussian> load_scene(const std::filesystem::path& path, bool* spatial_antialiasing = nullptr,
                                 bool* quantized_sh = nullptr, bool* compressed = nullptr,
                                 bool* clamped_projection = nullptr, int* sh_degree = nullptr,
                                 bool* epanechnikov = nullptr);
void repack_scene(const std::filesystem::path& input, const std::filesystem::path& output,
                  std::optional<bool> quantized_sh, std::optional<bool> compressed,
                  std::optional<bool> clamped_projection = {});
}
