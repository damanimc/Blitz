#pragma once
#include "capture/lens_validity.hpp"
#include <filesystem>
#include <string>
#include <vector>
namespace blitz {
struct Dataset;
std::filesystem::path registered_colmap_model(const std::filesystem::path& folder);
std::vector<Lens> original_colmap_lenses(const std::filesystem::path& model,
                                        const std::filesystem::path& staging,
                                        const std::vector<std::string>& names);

Dataset read_colmap_calibration(const std::filesystem::path& model_dir,
                                const std::filesystem::path& staging,
                                std::vector<std::string>& names);

void import_colmap(const std::filesystem::path& dataset, const std::filesystem::path& output,
                   int holdout_stride, const std::filesystem::path& converter = {},
                   const std::filesystem::path& images = {},
                   const std::filesystem::path& dense_points = {},
                   const std::filesystem::path& source_model = {});
}
