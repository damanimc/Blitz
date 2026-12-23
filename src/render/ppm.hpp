#pragma once
#include <filesystem>
#include <iosfwd>
#include <vector>

namespace blitz {
// PFM stores unclamped float RGB for evaluation.
void write_pfm(std::ostream& out, int width, int height, const std::vector<float>& rgb);
void write_pfm(const std::filesystem::path& path, int width, int height,
               const std::vector<float>& rgb);
void write_ppm(const std::filesystem::path& path, int width, int height,
               const std::vector<float>& rgb);
}
