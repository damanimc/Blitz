#pragma once

#include "core/camera.hpp"
#include "reconstruction/color.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <ios>
#include <memory>
#include <string>
#include <vector>

namespace blitz {

struct DepthSlice {
    std::uint64_t offset{};
    std::uint64_t size{};
    int width{};
    int height{};
};

struct View {
    Camera camera{};
    float time{};
    bool held_out{};
    std::vector<std::uint8_t> rgb;
    std::filesystem::path image_path;
    std::filesystem::path validity_mask;
    std::streamoff rgb_offset{};
    std::shared_ptr<const ColorLut> training_colors;
    std::filesystem::path edit_mask;
    std::filesystem::path depth_path;
    DepthSlice depth_slice{};
    Color saved_color_gain{1.f,1.f,1.f};

    bool has_validity() const { return !validity_mask.empty() || !edit_mask.empty(); }
};

struct Seed {
    std::array<float, 3> point{};
    std::array<std::uint8_t, 3> rgb{};
    float time{0.f};
    float duration{1.f};
    std::array<float, 3> velocity{};
    float depth_scale{};
    std::array<float,3> surface_normal{};
    bool reconstructed_trajectory{};
    std::array<float,4> spawning_rotation{};
    float spawning_normal_scale{};
    std::array<float,3> precise_rgb{-1.f,0.f,0.f};
    float color(int channel) const { return precise_rgb[0] < 0 ? rgb[channel]/255.f : precise_rgb[channel]; }
};

struct SeedMatch {
    std::size_t seed;
    unsigned first, second;
    float x1, y1, x2, y2;
};

struct Dataset {
    std::vector<View> views;
    std::vector<Seed> seeds;
    ColorFit color_fit;
    bool saved_camera_colors{};
    std::vector<SeedMatch> seed_matches;
    std::vector<std::string> seed_records;
    std::size_t verified_motion_tracks{};
    std::size_t verified_depth_seeds{};
    std::size_t verified_depth_normals{};
    std::size_t subframe_motion_tracks{};
    std::size_t fused_seeds{};
    std::size_t fused_observations{};
    float frame_interval{}; // Nominal sampling period in normalized clip time, if known.
};

std::filesystem::path::string_type captured_frame_label(const View& view);
float training_frame_interval(const Dataset& dataset);
std::vector<std::uint8_t> read_rgb(const View& view);
std::vector<std::uint8_t> read_training_rgb(const View& view);
std::vector<std::uint8_t> read_rgb_validity(const View& view);
std::vector<std::uint8_t> read_frame_mask(const View& view, const std::filesystem::path& path);
void probe_view_image(View& view);
Dataset load_capture_views(const std::filesystem::path& manifest);
Dataset load_dataset(const std::filesystem::path& manifest, bool require_seeds = true,
                     bool color_correction = false, bool collect_seed_matches = false,
                     bool collect_seed_records = false, const std::filesystem::path& mask_edits = {});

} // namespace blitz
