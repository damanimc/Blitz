#include "effects/edit_spec.hpp"
#include "effects/timeline.hpp"

#include <cassert>
#include <cmath>
#include <optional>

using namespace blitz::effects;

namespace {

bool close(double a, double b, double tolerance = 1e-7) {
    return std::abs(a - b) <= tolerance;
}

} // namespace

int main() {
    SpeedRamp legacy;
    legacy.edge_speed = 2.0;
    legacy.frames = 10;
    migrate_legacy_speed_ramp(legacy, 2.0, 10.0);
    assert(legacy.points.size() == 4);
    assert(close(legacy.points.front().at, 0.0));
    assert(close(legacy.points.front().speed, 2.0));
    assert(close(legacy.points.back().at, 1.0));
    assert(close(ramp_progress(0.0, 2.0, 10.0, legacy), 0.0));
    assert(close(ramp_progress(2.0, 2.0, 10.0, legacy), 1.0));

    SpeedRamp reverse;
    reverse.points = {
        {0.0, -1.0, RetimeInterpolation::linear},
        {1.0, -1.0, RetimeInterpolation::linear}
    };
    assert(close(ramp_progress(0.0, 1.0, 30.0, reverse), 1.0));
    assert(close(ramp_progress(0.5, 1.0, 30.0, reverse), 0.5));
    assert(close(ramp_progress(1.0, 1.0, 30.0, reverse), 0.0));

    SpeedRamp freeze;
    freeze.points = {
        {0.0, 0.0, RetimeInterpolation::ease_in_out},
        {0.5, 0.0, RetimeInterpolation::ease_in_out},
        {1.0, 0.0, RetimeInterpolation::ease_in_out}
    };
    assert(close(ramp_progress(0.4, 1.0, 30.0, freeze), 0.0));

    const double fov = focal_length_to_vertical_fov(35.0, 36.0, 1920, 1080);
    assert(close(vertical_fov_to_focal_length(fov, 36.0, 1920, 1080), 35.0));

    OpticsState focus;
    focus.autofocus_smoothing = 0.8f;
    focus.autofocus_min_m = 0.1f;
    focus.autofocus_max_m = 20.0f;
    AutofocusController controller;
    assert(close(controller.update(std::nullopt, 4.0, focus), 4.0));
    assert(close(controller.update(std::optional<double>(4.01), 4.0, focus), 4.0));
    const double tracked = controller.update(std::optional<double>(8.0), 4.0, focus);
    assert(tracked > 4.0 && tracked < 8.0);
    assert(close(controller.update(std::optional<double>(100.0), 3.0, focus), 3.8));

    AutofocusController diopter_ctrl;
    assert(close(diopter_ctrl.update_diopters(std::optional<double>(2.0), 5.0, focus), 2.0));
    // Empty sky sample holds current 2.0m focus rather than snapping to 5.0m fallback
    assert(close(diopter_ctrl.update_diopters(std::nullopt, 5.0, focus), 2.0));
    // Diopter interpolation from 2.0m (0.5 D) toward 10.0m (0.1 D) with alpha = 0.2 -> 0.42 D -> 1/0.42 m
    const double pulled = diopter_ctrl.update_diopters(std::optional<double>(10.0), 5.0, focus);
    assert(close(pulled, 1.0 / 0.42, 1e-6));
    diopter_ctrl.reset();
    assert(close(diopter_ctrl.update_diopters(std::nullopt, 5.0, focus), 5.0));

    OpticsState fast_aperture;
    fast_aperture.set_parameter(find_optical_parameter("f_number"), 0.1f, true);
    validate_optics(fast_aperture);

    EditProject project;
    project.output.fps = 24.0;
    SceneSource scene;
    scene.capture_times = {0.0, 1.0};
    project.scenes.push_back(scene);
    EditShot shot;
    shot.duration = 2.0;
    shot.ramp.points = reverse.points;
    EditKeyframe a;
    a.at = 0.0;
    a.position = {-1.0, 0.0, 0.0};
    a.target = {0.0, 0.0, 2.0};
    EditKeyframe b = a;
    b.at = 2.0;
    b.position = {1.0, 0.0, 0.0};
    b.own_optics = true;
    b.optics.enabled = true;
    b.optics.set_parameter(find_optical_parameter("f_number"), 4.0f, true);
    a.own_optics = true;
    a.optics.enabled = true;
    a.optics.set_parameter(find_optical_parameter("f_number"), 2.0f, true);
    shot.keyframes = {a, b};
    shot.source.remap = true;
    shot.source.start = 0.0;
    shot.source.end = 1.0;
    shot.source.snap_capture = false;
    project.shots.push_back(shot);

    const auto midpoint = evaluate_shot_frame(project, shot, scene.capture_times, 1.0, 160, 90);
    assert(close(midpoint.c2w[3], 0.0));
    assert(close(midpoint.source_time, 0.5));
    assert(close(midpoint.optics.parameter("f_number"), 3.0));

    EditShot static_shot = shot;
    static_shot.keyframes = {a};
    const auto held_start = evaluate_shot_frame(project, static_shot, scene.capture_times, 0.0, 160, 90);
    const auto held_end = evaluate_shot_frame(project, static_shot, scene.capture_times, 2.0, 160, 90);
    assert(close(held_start.c2w[3], a.position[0]));
    assert(close(held_end.c2w[3], a.position[0]));
    auto static_project = project;
    static_project.shots.front() = static_shot;
    validate_edit_project(static_project, {}, false);

    const auto serialized = edit_project_to_json(project);
    const auto restored = edit_project_from_json(serialized);
    assert(restored.shots[0].ramp.points.size() == 2);
    assert(close(restored.shots[0].ramp.points[0].speed, -1.0));

    // Verify optics focal_mm override updates camera intrinsics even with imported_poses
    EditShot imp_shot = shot;
    for (auto& kf : imp_shot.keyframes)
        kf.own_optics = false;
    ImportedPose ip0{};
    ip0.at = 0.0;
    ip0.has_intrinsics = true;
    ip0.fx = 800.0; ip0.fy = 800.0; ip0.cx = 960.0; ip0.cy = 540.0;
    ImportedPose ip1 = ip0;
    ip1.at = 2.0;
    imp_shot.imported_poses = {ip0, ip1};
    imp_shot.optics.set_parameter(find_optical_parameter("focal_mm"), 72.0f, true);
    const auto ovr_frame = evaluate_shot_frame(project, imp_shot, scene.capture_times, 1.0, 160, 90);
    assert(close(ovr_frame.focal_mm, 72.0));
    assert(close(ovr_frame.camera.fx, 320.0)); // (72 / 36) * 160 = 320

    // Verify rig convergence depth estimation for two cameras aimed at (0, 0, 5)
    auto make_aimed = [](double x_pos, double target_z) {
        const double len = std::hypot(-x_pos, target_z);
        const double fx_dir = -x_pos / len, fz_dir = target_z / len;
        const double rx_dir = fz_dir, rz_dir = -fx_dir;
        std::array<double, 12> c2w{
            rx_dir, 0.0, fx_dir, x_pos,
            0.0,    1.0, 0.0,    0.0,
            rz_dir, 0.0, fz_dir, 0.0
        };
        return blitz::CameraSample{camera_from_c2w(c2w, 1000.0, 1000.0, 960.0, 540.0, 1920, 1080), 0.0f};
    };
    const std::vector<blitz::CameraSample> rig_samples{make_aimed(-1.5, 4.8), make_aimed(1.5, 4.8)};
    const double expected_dist = std::hypot(1.5, 4.8);
    assert(close(estimate_rig_subject_depth(rig_samples), expected_dist, 1e-3));
    return 0;
}
