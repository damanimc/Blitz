#include "dense_settings.hpp"

#include <iostream>

int main() {
    using namespace blitz::desktop;
    const std::filesystem::path base = "projects/timed capture";
    DenseSettings changed;
    changed.method = 6;
    changed.frame_step = 12;
    changed.spatial_neighbors = 0;
    changed.exposure_selection = 1;
    changed.motion = 2;
    changed.exposure_gap_ms = 3.25f;
    changed.depth_edge_percent = 4.f;
    changed.cross_view_filter = true;
    changed.projected_ownership = true;
    changed.verify_depth_color = 2;
    changed.calibrate_colors = true;
    changed.roma_setting = 1;
    changed.knn_after = false;
    changed.use_trt = true;
    changed.trt_resize = 1;
    changed.motion_init = changed.fusion = changed.generate_depth = changed.save_depth = true;
    changed.ufm_weights = base / std::filesystem::u8path(u8"UFM weights \u00e1");
    changed.trt_cache = base / "../shared engines";
    changed.python = base / "Dense Python/python.exe";
    std::stringstream file;
    write_dense_settings(file,changed,base);
    const auto reopened = read_dense_settings(file,base,false);
    if (reopened.method != changed.method || reopened.frame_step != changed.frame_step ||
        reopened.exposure_selection != changed.exposure_selection || reopened.motion != changed.motion ||
        reopened.spatial_neighbors != changed.spatial_neighbors ||
        reopened.exposure_gap_ms != changed.exposure_gap_ms || reopened.knn_after || !reopened.use_trt ||
        reopened.trt_resize != changed.trt_resize || !reopened.motion_init || !reopened.fusion ||
        !reopened.generate_depth || !reopened.save_depth || reopened.ufm_weights != changed.ufm_weights ||
        reopened.depth_edge_percent != changed.depth_edge_percent || !reopened.cross_view_filter ||
        !reopened.projected_ownership || reopened.verify_depth_color != 2 || !reopened.calibrate_colors ||
        reopened.roma_setting != changed.roma_setting ||
        reopened.trt_cache != changed.trt_cache.lexically_normal() || reopened.python != changed.python)
        return 1;

    std::stringstream legacy;
    const auto defaults = read_dense_settings(legacy,base,false);
    std::istringstream timed("BLITZ_DATASET 1\n# capture_fps 50\nframe_interval 0.05\nview sample\n");
    std::istringstream still("BLITZ_DATASET 1\n# capture_fps 50\nview sample\n");
    std::istringstream untimed("BLITZ_DATASET 1\nframe_interval 0.05\nview sample\n");
    std::istringstream invalid("BLITZ_DATASET 1\n# capture_fps 50\nframe_interval -1\nview sample\n");
    const auto timed_input = read_dense_manifest(timed);
    namespace rd = blitz::reconstruction_defaults;
    if (defaults.resolved_method(timed_input.timed) != 5 || !timed_input.needs_timed_initialization() ||
        defaults.knn_after != rd::knn_after || defaults.use_trt != rd::use_trt ||
        defaults.cross_view_filter != rd::cross_view_filter ||
        defaults.projected_ownership != rd::projected_ownership ||
        defaults.verify_depth_color != rd::verify_depth_color ||
        defaults.calibrate_colors != rd::calibrate_colors ||
        defaults.save_depth != rd::save_depth_timed || defaults.motion ||
        defaults.depth_edge_percent != 0.f || read_dense_manifest(still).timed ||
        read_dense_manifest(untimed).timed || read_dense_manifest(invalid).timed)
        return 2;

    file.clear();
    file.seekg(0);
    const auto photo = read_dense_settings(file,base,true);
    if (photo.resolved_method(false) != 0 || !photo.ufm_weights.empty() || !photo.use_trt)
        return 3;
    std::istringstream prior("BLITZ_DENSE_SETTINGS_3 5 1 0 0 0 1 0 0 0 0 0 \"\" \"\" \"\" 1\n");
    const auto migrated = read_dense_settings(prior,base,false);
    if (migrated.method != 5 || migrated.spatial_neighbors != -1 ||
        !migrated.save_depth || migrated.depth_edge_percent != 0.f || migrated.cross_view_filter)
        return 6;

    std::istringstream prior_edge("BLITZ_DENSE_SETTINGS_4 5 1 0 0 0 1 0 0 0 0 0 \"\" \"\" \"\" 1 4\n");
    const auto edge = read_dense_settings(prior_edge,base,false);
    if (edge.method != 5 || !edge.save_depth || edge.depth_edge_percent != 4.f || edge.cross_view_filter)
        return 7;

    std::istringstream prior_cross("BLITZ_DENSE_SETTINGS_5 5 1 0 0 0 1 0 0 0 0 0 \"\" \"\" \"\" 1 4 1\n");
    const auto cross = read_dense_settings(prior_cross,base,false);
    if (!cross.cross_view_filter || !cross.projected_ownership || cross.depth_edge_percent != 4.f)
        return 8;

    const auto valid_pathless = "BLITZ_DENSE_SETTINGS_1 2 1 0 0 0 1 0 0 0 0 0 \"\" \"\"\n";
    std::istringstream old_pathless(valid_pathless);
    const auto roma = read_dense_settings(old_pathless,base,true);
    if (roma.resolved_method(false) != 2 || roma.resolved_method(true) != 2 ||
        !roma.ufm_weights.empty() || !roma.trt_cache.empty() || roma.save_depth != rd::save_depth_timed)
        return 4;
    std::istringstream initialized("BLITZ_DATASET 1\r\n# capture_fps 50\r\nframe_interval .05\r\n"
                                   "# blitz-dense 1\r\nview sample\r\n");
    std::istringstream old_initialized("BLITZ_DATASET 1\n# capture_fps 50\nframe_interval .05\n"
                                      "view sample\n" + std::string(9000,' ') + "\n# blitz-6dof {}\n");
    std::istringstream initialized_photo("BLITZ_DATASET 1\n# blitz-dense 1\nview sample\n");
    for (auto* manifest : {&initialized, &old_initialized, &initialized_photo}) {
        const auto metadata = read_dense_manifest(*manifest);
        if (!metadata.initialized || metadata.needs_timed_initialization())
            return 5;
    }
    std::cout << "Desktop dense settings and the timed-video handoff verified.\n";
}
