#pragma once
#include "cuda/ray_raster.hpp"
#include "capture/dataset.hpp"
#include "core/gaussians.hpp"
#include "render/cameras.hpp"
#include "training/options.hpp"
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <vector>

namespace blitz {

struct HeldOutScore {
    std::size_t index{}, valid_pixels{};
    float time{};
    double psnr{};
};

struct TrainingResult {
    int completed{};
    std::vector<HeldOutScore> held_out;
};

TrainingResult train(const Dataset& dataset, const std::filesystem::path& output,
                     const TrainingOptions& options);
void preview_initial(const Dataset& dataset, const View& view, const std::filesystem::path& output,
                     const TrainingOptions& options);
void render_sequence(const std::vector<Gaussian>& model, const std::vector<CameraSample>& cameras,
                     const std::filesystem::path& folder, bool spatial_antialiasing = false,
                     bool float_output = false, bool clamped_projection = false,
                     std::ostream* stream = nullptr, int sh_degree = 1, RayRenderMode mode = RayRenderMode::splat);
std::vector<float> render_view(const std::vector<Gaussian>& model, const View& view,
                               bool spatial_antialiasing = false, bool clamped_projection = false, int sh_degree = 1, RayRenderMode mode = RayRenderMode::splat);
void render_interactive(const std::vector<Gaussian>& model, const std::vector<CameraSample>& cameras,
                        bool spatial_antialiasing, bool clamped_projection, int sh_degree,
                        std::istream& commands, std::ostream& frames);
}
