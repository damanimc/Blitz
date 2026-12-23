#pragma once

#include "../core/json.hpp"
#include "../reconstruction/defaults.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace blitz::desktop {

struct InitMatchingSettings {
    struct Field { const char* key; const char* label; float value, low, high; double divisor; };
    Field fields[7] = {
        {"matching_radius","Temporal matching radius (voxels)",2.25f,.01f,20.f,1.},
        {"color_tolerance","Temporal colour tolerance (0-255)",15,0,255,255.},
        {"static_radius","Static merge radius (voxels)",2.25f,.01f,20.f,1.},
        {"static_color_tolerance","Static colour tolerance (0-255)",15,0,255,255.},
        {"empty_relative","Empty depth margin (%)",2,0,100,100.},
        {"empty_voxels","Empty depth clearance (voxels)",2.25f,0,20,1.},
        {"empty_edge","Depth edge threshold (%)",5,0,100,100.}
    };
    int matching_mode = 0; // 0: radius, 1: screen, 2: voxel
    bool static_merge = true;
    int empty_votes = 2;
    float pixel_motion_threshold = 0.75f;
    int min_moving_frames = 3;

    json::Value json_value() const {
        static constexpr const char* mode_names[] = {"radius", "screen", "voxel"};
        json::Value result;
        for (const auto& f : fields) result[f.key] = f.value/f.divisor;
        result["matching"] = std::string(mode_names[std::clamp(matching_mode, 0, 2)]);
        result["static_merge"] = static_merge;
        result["empty_votes"] = empty_votes;
        result["pixel_motion_threshold"] = pixel_motion_threshold;
        result["min_moving_frames"] = min_moving_frames;
        return result;
    }

    void load(const json::Value& settings) {
        for (auto& f : fields) if (const auto* value = settings.find(f.key))
            f.value = std::clamp(float(value->as_number_or(f.value/f.divisor)*f.divisor), f.low, f.high);
        if (const auto* v = settings.find("matching")) {
            const auto m = v->as_string_or("");
            matching_mode = m == "screen" ? 1 : (m == "voxel" ? 2 : 0);
        }
        if (const auto* v = settings.find("static_merge")) static_merge = v->as_bool_or(true);
        if (const auto* v = settings.find("empty_votes")) empty_votes = std::clamp(int(v->as_int_or(2)),1,32);
        if (const auto* v = settings.find("pixel_motion_threshold"))
            pixel_motion_threshold = std::clamp(float(v->as_number_or(0.75)), 0.1f, 10.f);
        if (const auto* v = settings.find("min_moving_frames"))
            min_moving_frames = std::clamp(int(v->as_int_or(3)), 1, 20);
    }
};

struct DenseSettings {
    int method = -1;
    int roma_setting = 1; // turbo, fast, base, precise
    bool roma_refine = false;
    bool temporal_window_2 = false;
    int frame_step = 1;
    int spatial_neighbors = -1;
    int exposure_selection = 1;
    int motion = 0;
    float exposure_gap_ms{};
    float depth_edge_percent{};
    bool knn_after = blitz::reconstruction_defaults::knn_after;
    bool use_trt = blitz::reconstruction_defaults::use_trt;
    int trt_resize{};
    bool motion_init{};
    bool fusion{};
    bool generate_depth{};
    bool save_depth = blitz::reconstruction_defaults::save_depth_timed;
    bool cross_view_filter = blitz::reconstruction_defaults::cross_view_filter;
    bool projected_ownership = blitz::reconstruction_defaults::projected_ownership;
    int verify_depth_color = blitz::reconstruction_defaults::verify_depth_color;
    bool calibrate_colors = blitz::reconstruction_defaults::calibrate_colors;
    std::filesystem::path ufm_weights, trt_cache, python;

    int resolved_method(bool timed_video) const {
        return method >= 0 ? method : (timed_video ? 5 : 0);
    }
};

inline constexpr std::string_view dense_settings_prefix = "BLITZ_DENSE_SETTINGS_";
inline constexpr int dense_settings_version = 11;

inline DenseSettings read_dense_settings(std::istream& in, const std::filesystem::path& project_folder,
                                         bool photos) {
    DenseSettings settings;
    std::string tag, weights, engines, python;
    if (!(in >> tag) || tag.rfind(dense_settings_prefix,0) != 0)
        return {};
    int version{};
    const char* end = tag.data()+tag.size();
    const auto parsed = std::from_chars(tag.data()+dense_settings_prefix.size(),end,version);
    if (parsed.ec != std::errc{} || parsed.ptr != end || version < 1 || version > dense_settings_version)
        return {};
    if (!(in >> settings.method >> settings.frame_step >> settings.exposure_selection
             >> settings.motion >> settings.exposure_gap_ms >> settings.knn_after >> settings.use_trt
             >> settings.trt_resize >> settings.motion_init >> settings.fusion >> settings.generate_depth
             >> std::quoted(weights) >> std::quoted(engines)) ||
        (version >= 2 && !(in >> std::quoted(python))) ||
        (version >= 3 && !(in >> settings.save_depth)) ||
        (version >= 4 && !(in >> settings.depth_edge_percent)) ||
        (version >= 5 && !(in >> settings.cross_view_filter)) ||
        (version >= 6 && !(in >> settings.projected_ownership)) ||
        (version >= 7 && !(in >> settings.verify_depth_color)) ||
        (version >= 9 && !(in >> settings.calibrate_colors)) ||
        (version >= 10 && !(in >> settings.roma_setting)) ||
        (version >= 11 && !(in >> settings.spatial_neighbors)) ||
        settings.verify_depth_color < 0 || settings.verify_depth_color > 2 ||
        !std::isfinite(settings.depth_edge_percent) || settings.depth_edge_percent < 0.f ||
        settings.method < -1 || settings.method > (photos ? 3 : 6) || settings.frame_step < 1 ||
        settings.spatial_neighbors < -1 || settings.spatial_neighbors > 7 ||
        settings.exposure_selection < 0 || settings.exposure_selection > 1 ||
        settings.roma_setting < 0 || settings.roma_setting > 3 ||
        settings.motion < 0 || settings.motion > 2 || !std::isfinite(settings.exposure_gap_ms) ||
        settings.exposure_gap_ms < 0 || settings.trt_resize < 0 || settings.trt_resize > 1)
        return {};
    const auto resolve = [&](const std::string& value) {
        return value.empty() ? std::filesystem::path{} :
               (project_folder / std::filesystem::u8path(value)).lexically_normal();
    };
    settings.ufm_weights = resolve(weights);
    settings.trt_cache = resolve(engines);
    settings.python = resolve(python);
    return settings;
}

inline void write_dense_settings(std::ostream& out, const DenseSettings& settings,
                                 const std::filesystem::path& project_folder) {
    const auto portable = [&](const std::filesystem::path& value) {
        const auto relative = value.lexically_relative(project_folder);
        return (relative.empty() ? value : relative).generic_u8string();
    };
    out << dense_settings_prefix << dense_settings_version << ' ' << settings.method << ' ' << settings.frame_step
        << ' ' << settings.exposure_selection << ' ' << settings.motion << ' ' << settings.exposure_gap_ms
        << ' ' << settings.knn_after << ' ' << settings.use_trt << ' ' << settings.trt_resize
        << ' ' << settings.motion_init << ' ' << settings.fusion << ' ' << settings.generate_depth
        << ' ' << std::quoted(portable(settings.ufm_weights))
        << ' ' << std::quoted(portable(settings.trt_cache))
        << ' ' << std::quoted(portable(settings.python)) << ' ' << settings.save_depth
        << ' ' << settings.depth_edge_percent << ' ' << settings.cross_view_filter << ' ' << settings.projected_ownership << ' ' << settings.verify_depth_color << ' ' << settings.calibrate_colors
        << ' ' << settings.roma_setting << ' ' << settings.spatial_neighbors << '\n';
}

struct DenseManifest {
    bool timed{}, initialized{}, filter_replay{};

    bool needs_timed_initialization() const { return timed && !initialized; }
};

inline DenseManifest read_dense_manifest(std::istream& manifest) {
    if (blitz::json::starts_with_json(manifest)) {
        try {
            bool has_binary = false;
            const auto root = blitz::json::parse_stream(manifest, &has_binary);
            if (!root.is_object()) return {};
            const double fps = root.find("capture_fps") ? root.at("capture_fps").as_number_or(0.0) : 0.0;
            const double fi = root.find("frame_interval") ? root.at("frame_interval").as_number_or(0.0) : 0.0;
            const bool timed = fps > 0. && std::isfinite(fps) && fi > 0. && fi <= 1.;
            const bool initialized =
                (root.find("blitz_dense") && root.at("blitz_dense").as_int_or(0) != 0) ||
                (root.find("trajectory_blocks") && root.at("trajectory_blocks").is_array() && !root.at("trajectory_blocks").as_array().empty()) ||
                (root.find("dense_frames") && root.at("dense_frames").is_array() && !root.at("dense_frames").as_array().empty());
            return {timed, initialized, root.find("filter_batches") != nullptr};
        } catch (...) {
            return {};
        }
    }
    std::string line;
    double fps{}, frame_interval{};
    constexpr std::string_view fps_prefix = "# capture_fps ";
    constexpr std::string_view interval_prefix = "frame_interval ";
    bool initialized = false;
    bool has_binary_tail = false;
    while (std::getline(manifest,line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "# binary_payload") {
            has_binary_tail = true;
            break;
        }
        const auto first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first,4,"view") == 0 &&
            line.size() > first+4 && (line[first+4] == ' ' || line[first+4] == '\t'))
            break;
        if (line.rfind(fps_prefix,0) == 0)
            std::istringstream(line.substr(fps_prefix.size())) >> fps;
        else if (line.rfind(interval_prefix,0) == 0)
            std::istringstream(line.substr(interval_prefix.size())) >> frame_interval;
        else if (line == "# blitz-dense 1")
            initialized = true;
    }
    const bool timed = fps > 0. && std::isfinite(fps) && frame_interval > 0. && frame_interval <= 1.;
    if (timed && !initialized && !has_binary_tail) {
        // Older timed UFM outputs recorded their audit after the final trajectory.
        manifest.clear();
        manifest.seekg(0,std::ios::end);
        const auto end = manifest.tellg();
        if (end >= 0) {
            const auto bytes = std::min(std::streamoff(end),std::streamoff(8192));
            manifest.seekg(-bytes,std::ios::end);
            while (std::getline(manifest,line))
                if (line.rfind("# blitz-6dof ",0) == 0) {
                    initialized = true;
                    break;
                }
        }
    }
    return {timed, initialized};
}

} // namespace blitz::desktop
