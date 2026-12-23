#pragma once
#include "core/gaussians.hpp"
#include <filesystem>
#include <vector>

namespace blitz {
void export_ply(const std::filesystem::path& path, const std::vector<Gaussian>& rows, float timestamp, int sh_degree = 1);
bool is_standard_gaussian_ply(const std::filesystem::path& path);
std::vector<Gaussian> load_standard_gaussian_ply(const std::filesystem::path& path, int* sh_degree = nullptr);
}
