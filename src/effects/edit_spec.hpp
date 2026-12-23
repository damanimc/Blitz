#pragma once

#include "core/camera.hpp"
#include "core/json.hpp"
#include "effects/optics_catalog.hpp"
#include "render/cameras.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace blitz::effects {

enum class SceneBackend {
    auto_detect = 0,
    blitz_splat,
    blitz_ray_global,
    blitz_ray_sorted,
    blitz_ellipsoid
};

enum class AspectPreset {
    landscape = 0, // 1920 x 1080
    portrait,      // 1080 x 1920
    square,        // 1080 x 1080
    social_4_5,    // 1080 x 1350
    cinema,        // 1920 x 804
    custom
};

enum class MotionKind {
    dolly = 0,
    truck,
    boom,
    pan,
    tilt,
    roll,
    orbit,
    zoom
};

enum class TransitionKind {
    cut = 0,
    crossfade,
    wipe,
    iris,
    mask,
    zoom,
    warp,
    morph
};

enum class WipeDirection {
    right = 0,
    left,
    down,
    up
};

enum class CurveKind {
    pchip = 0,
    linear
};

struct SceneSource {
    std::string id = "primary";
    std::string path;
    std::string cameras_path;
    SceneBackend backend = SceneBackend::auto_detect;
    int sh_degree = -1;
    double metres_per_unit = 1.0;
    std::array<float, 3> background{0.0f, 0.0f, 0.0f};
    std::vector<double> capture_times;
    std::string capture_times_file;
};

struct EditOutput {
    AspectPreset aspect = AspectPreset::landscape;
    int width = 1920;
    int height = 1080;
    int preview_width = 540;
    double fps = 30.0;
    std::string file = "renders/export.mp4";
    std::string encoder = "libx264";
    int crf = 18;
    bool include_camera_audio = true;
    std::string audio_file;
    double audio_start = 0.0;
    double audio_gain = 1.0;
};

struct EditRuntime {
    std::string python;
    std::string ffmpeg;
};

struct EditKeyframe {
    double at = 0.0;
    std::array<double, 3> position{0.0, 0.0, -4.0};
    std::array<double, 3> target{0.0, 0.0, 0.0};
    bool aim = true;
    // OpenCV camera-to-world quaternion (w, x, y, z): columns (+X right, +Y down, +Z forward).
    std::array<double, 4> rotation{1.0, 0.0, 0.0, 0.0};
    double roll = 0.0;
    double focal_mm = 35.0;
    double fy_over_fx = 1.0;
    std::array<double, 2> principal{0.5, 0.5};
    bool has_focus = false;
    double focus_m = 4.0;
    bool own_optics = false;
    OpticsState optics;
};

struct ImportedPose {
    double at = 0.0;
    // Row-major 3x4 OpenCV camera-to-world matrix (+X right, +Y down, +Z forward).
    std::array<double, 12> c2w{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0
    };
    bool has_intrinsics = false;
    double fx = 1000.0;
    double fy = 1000.0;
    double cx = 960.0;
    double cy = 540.0;
};

enum class RetimeInterpolation {
    linear = 0,
    ease_in_out
};

struct SpeedPoint {
    double at = 0.0;
    double speed = 1.0;
    RetimeInterpolation interpolation = RetimeInterpolation::ease_in_out;
};

struct SpeedRamp {
    std::vector<SpeedPoint> points;
    // Kept for reading and round-tripping pre-retime-curve projects.
    double edge_speed = 1.0;
    int frames = 5;
    bool has_seconds = false;
    double seconds = 0.0;
    bool camera_ramp = true;
};

struct SourceTiming {
    bool remap = false;
    double start = 0.0;
    double end = 1.0;
    bool has_freeze = false;
    double freeze_at = 0.0;
    bool snap_capture = true;
    int sample_subdivisions = 1;
};

struct MotionBlurSpec {
    double shutter = 0.5;
    bool has_edge_shutter = false;
    double edge_shutter = 0.5;
    double edge_seconds = -1.0;
    bool edge_start = true;
    bool edge_end = true;
    int samples = 1;
    bool dynamic = false;
};

struct WaveSpec {
    bool enabled = false;
    double start = 0.0;
    double duration = 0.32;
    bool reverse = false;
    bool has_center = false;
    std::array<double, 3> center{0.0, 0.0, 0.0};
    double radius = 0.0;      // <= 0 defaults to 0.6 * focus
    double sphere_min = 0.0;  // <= 0 defaults to 0.00055 * focus
    double sphere_max = 0.0;  // <= 0 defaults to 0.0018 * focus
    double overshoot = 0.48;
    double particles = 0.0;
    double particle_drift = 0.08;
};

enum class Text3DAnimation {
    none = 0,
    pop_up,
    typewriter,
    fade
};

struct Text3DSpec {
    bool enabled = false;
    std::string text = "4D GAUSSIAN SPLAT";
    std::string font = "Segoe UI";
    bool bold = true;
    bool has_position = false;
    std::array<double, 3> position{0.0, 0.0, 0.0};
    double depth_offset = 0.08;      // fraction of focus distance behind target when !has_position
    double horizontal_offset = 0.0;  // world units along camera right when !has_position
    double vertical_offset = 0.0;    // world units along camera up when !has_position
    bool face_camera = true;
    std::array<double, 3> rotation_deg{0.0, 0.0, 0.0}; // yaw, pitch, roll when !face_camera
    double height_world = 0.0;       // <= 0 defaults to 0.16 * focus distance
    std::array<float, 3> color{1.0f, 1.0f, 1.0f};
    std::array<float, 3> glow_color{1.0f, 0.94f, 0.82f};
    float glow_strength = 0.85f;
    float glow_radius = 22.0f;
    float opacity = 1.0f;
    bool depth_test = true;
    float depth_feather = 0.025f;
    double start = 0.0;
    double end = -1.0; // <= 0 means full shot duration
    Text3DAnimation animation = Text3DAnimation::pop_up;
    double anim_duration = 0.55;
    bool pop_animation = true;
    double pop_duration = 0.24;
};

struct MorphLandmarkPair {
    std::array<double, 2> from{0.5, 0.5};
    std::array<double, 2> to{0.5, 0.5};
};

struct TransitionSpec {
    TransitionKind kind = TransitionKind::cut;
    int frames = 0;
    double duration_seconds = 0.0;
    WipeDirection direction = WipeDirection::right;
    std::string mask_file;
    std::vector<MorphLandmarkPair> landmarks;
};

struct EditShot {
    std::string scene_id = "primary";
    double duration = 2.0;
    double sensor_width_mm = 36.0;
    std::array<double, 3> up{0.0, -1.0, 0.0};
    CurveKind curve = CurveKind::pchip;
    bool cut = true;
    SourceTiming source;
    SpeedRamp ramp;
    std::vector<EditKeyframe> keyframes;
    std::vector<ImportedPose> imported_poses;
    std::array<int, 2> intrinsics_size{0, 0};
    OpticsState optics;
    MotionBlurSpec motion_blur;
    WaveSpec wave;
    Text3DSpec text3d;
    TransitionSpec transition;
};

struct EditProject {
    int version = 1;
    float inspector_width = 360.0f;
    EditOutput output;
    EditRuntime runtime;
    std::vector<SceneSource> scenes;
    std::vector<EditShot> shots;

    const SceneSource* find_scene(std::string_view id) const;
    SceneSource* find_scene(std::string_view id);
};

const char* backend_name(SceneBackend backend);
SceneBackend parse_backend(std::string_view name);
SceneBackend resolve_scene_backend(const SceneSource& scene, const std::filesystem::path& base_dir);

const char* aspect_name(AspectPreset aspect);
AspectPreset parse_aspect(std::string_view name);
std::pair<int, int> aspect_dimensions(AspectPreset aspect);
AspectPreset detect_aspect(int width, int height);

const char* motion_name(MotionKind kind);
MotionKind parse_motion(std::string_view name);

const char* transition_name(TransitionKind kind);
TransitionKind parse_transition(std::string_view name);

const char* wipe_direction_name(WipeDirection dir);
WipeDirection parse_wipe_direction(std::string_view name);

const char* retime_interpolation_name(RetimeInterpolation mode);
RetimeInterpolation parse_retime_interpolation(std::string_view name);
void migrate_legacy_speed_ramp(SpeedRamp& ramp, double duration, double fps);

int shot_frame_count(const EditShot& shot, double fps);
int resolved_transition_frames(const EditShot* previous, const EditShot& current, double fps, bool is_first);

EditKeyframe keyframe_from_camera(const Camera& camera, double at_seconds, double orbit_distance = 4.0,
                                  double sensor_width_mm = 36.0);
Camera camera_from_c2w(const std::array<double, 12>& c2w, double fx, double fy, double cx, double cy,
                       int width, int height);
std::array<double, 12> c2w_from_camera(const Camera& camera);

std::vector<EditKeyframe> generate_motion_keys(MotionKind kind,
                                               const std::array<double, 3>& start_pos,
                                               const std::array<double, 3>& target_pos,
                                               double duration,
                                               double amount,
                                               const std::array<double, 3>& up = {0.0, -1.0, 0.0},
                                               double base_focal_mm = 35.0);
std::vector<EditKeyframe> generate_motion_keys(MotionKind kind, const EditKeyframe& source,
                                               double duration, double amount,
                                               const std::array<double, 3>& up);

void import_camera_path(EditProject& project, const json::Value& document, int shot_index = 0);
void import_camera_samples(EditProject& project, const std::vector<CameraSample>& samples, int shot_index = 0);

std::vector<double> resolve_capture_times(const SceneSource& scene, const std::filesystem::path& base_dir);
void validate_edit_project(const EditProject& project, const std::filesystem::path& base_dir,
                           bool require_files = true);

EditProject make_default_edit_project(const std::string& primary_model_path = {},
                                      const std::string& cameras_path = {});

json::Value edit_project_to_json(const EditProject& project,
                                 const std::filesystem::path& base_dir = {});
EditProject edit_project_from_json(const json::Value& root,
                                   const std::filesystem::path& base_dir = {});

// Loads an EditProject from a .blitz project JSON or standalone edit JSON.
EditProject load_edit_project_file(const std::filesystem::path& file);
// Saves an EditProject back into an existing .blitz file (preserving training/capture fields)
// or writes a standalone edit JSON file.
void save_edit_project_file(const std::filesystem::path& file, const EditProject& project);

} // namespace blitz::effects
