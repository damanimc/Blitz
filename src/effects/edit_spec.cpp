#include "effects/edit_spec.hpp"
#include "capture/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <mutex>
#include <set>
#include <unordered_map>
#include <sstream>
#include <stdexcept>

namespace blitz::effects {
namespace {

constexpr double kPi = 3.14159265358979323846;

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;

double dot3(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

double norm3(const Vec3& v) {
    return std::sqrt(dot3(v, v));
}

Vec3 normalize3(const Vec3& v, double eps = 1e-12) {
    const double n = norm3(v);
    if (n <= eps)
        return {0.0, 0.0, 0.0};
    return {v[0] / n, v[1] / n, v[2] / n};
}

Mat3 quat_to_mat3(const std::array<double, 4>& q_in) {
    const double len = std::sqrt(q_in[0] * q_in[0] + q_in[1] * q_in[1] +
                                 q_in[2] * q_in[2] + q_in[3] * q_in[3]);
    if (!std::isfinite(len) || len < 1e-9)
        throw std::invalid_argument("Invalid camera quaternion");
    const double w = q_in[0] / len, x = q_in[1] / len, y = q_in[2] / len, z = q_in[3] / len;
    return {
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)
    };
}

std::array<double, 4> mat3_to_quat(const Mat3& r) {
    const double trace = r[0] + r[4] + r[8];
    std::array<double, 4> q{};
    if (trace > 0.0) {
        const double s = 2.0 * std::sqrt(trace + 1.0);
        q = {0.25 * s, (r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s};
    } else if (r[0] >= r[4] && r[0] >= r[8]) {
        const double s = 2.0 * std::sqrt(1.0 + r[0] - r[4] - r[8]);
        q = {(r[7] - r[5]) / s, 0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s};
    } else if (r[4] >= r[8]) {
        const double s = 2.0 * std::sqrt(1.0 + r[4] - r[0] - r[8]);
        q = {(r[2] - r[6]) / s, (r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s};
    } else {
        const double s = 2.0 * std::sqrt(1.0 + r[8] - r[0] - r[4]);
        q = {(r[3] - r[1]) / s, (r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s};
    }
    const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (len > 1e-12)
        for (double& c : q)
            c /= len;
    return q;
}

Vec3 rotate_axis_angle(const Vec3& v, const Vec3& axis_in, double radians) {
    const Vec3 k = normalize3(axis_in);
    const double c = std::cos(radians), s = std::sin(radians);
    const Vec3 kxv = cross3(k, v);
    const double kdv = dot3(k, v);
    return {
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c)
    };
}

std::filesystem::path u8_path(std::string_view utf8) {
    if (utf8.empty())
        return {};
#ifdef _WIN32
    return std::filesystem::u8path(utf8.begin(), utf8.end());
#else
    return std::filesystem::path(utf8);
#endif
}

std::string path_to_u8(const std::filesystem::path& p) {
    return p.empty() ? std::string{} : p.generic_u8string();
}

std::filesystem::path resolve_path(const std::filesystem::path& base_dir, std::string_view raw) {
    if (raw.empty())
        return {};
    const auto p = u8_path(raw);
    if (p.is_absolute() || base_dir.empty())
        return p.lexically_normal();
    return (base_dir / p).lexically_normal();
}

std::string relativize_path(const std::filesystem::path& base_dir, std::string_view raw) {
    if (raw.empty())
        return {};
    const auto p = u8_path(raw);
    if (base_dir.empty() || !p.is_absolute())
        return p.generic_u8string();
    const auto rel = p.lexically_relative(base_dir);
    if (rel.empty())
        return p.generic_u8string();
    return rel.generic_u8string();
}

json::Value read_json_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open JSON file: " + path_to_u8(path));
    return json::parse_stream(in);
}

bool is_static_ply_header(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec)
        return false;
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    std::string line;
    if (!std::getline(in, line))
        return false;
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    if (line != "ply")
        return false;
    for (int i = 0; i < 128 && std::getline(in, line); ++i) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "end_header")
            return true;
        if (line.find("comment blitz_4d_scene") == 0)
            return false;
    }
    return false;
}

std::vector<double> parse_times_from_transforms_json(const std::filesystem::path& json_path) {
    const auto doc = read_json_file(json_path);
    std::set<double> unique_times;
    if (doc.is_array()) {
        for (const auto& item : doc.as_array())
            unique_times.insert(item.as_number());
    } else if (doc.is_object()) {
        if (const auto* frames = doc.find("frames"); frames && frames->is_array()) {
            bool has_cam0 = false;
            for (const auto& f : frames->as_array())
                if (f.is_object() && f.find("camera_id") && f.at("camera_id").as_string_or() == "camera_00")
                    has_cam0 = true;
            for (const auto& f : frames->as_array()) {
                if (!f.is_object() || !f.contains("time"))
                    continue;
                if (has_cam0 && f.find("camera_id") && f.at("camera_id").as_string_or() != "camera_00")
                    continue;
                unique_times.insert(f.at("time").as_number());
            }
        }
    }
    return {unique_times.begin(), unique_times.end()};
}

} // namespace

const SceneSource* EditProject::find_scene(std::string_view id) const {
    for (const auto& s : scenes)
        if (s.id == id)
            return &s;
    return nullptr;
}

SceneSource* EditProject::find_scene(std::string_view id) {
    for (auto& s : scenes)
        if (s.id == id)
            return &s;
    return nullptr;
}

const char* backend_name(SceneBackend backend) {
    switch (backend) {
    case SceneBackend::auto_detect: return "auto";
    case SceneBackend::blitz_splat: return "splat";
    case SceneBackend::blitz_ray_global: return "ray-global";
    case SceneBackend::blitz_ray_sorted: return "ray-sorted";
    case SceneBackend::blitz_ellipsoid: return "ellipsoid";
    }
    return "auto";
}

SceneBackend parse_backend(std::string_view name) {
    if (name.empty() || name == "auto") return SceneBackend::auto_detect;
    if (name == "splat" || name == "blitz-splat" || name == "native" || name == "projected") return SceneBackend::blitz_splat;
    if (name == "ray-global" || name == "blitz-ray-global" || name == "ray") return SceneBackend::blitz_ray_global;
    if (name == "ray-sorted" || name == "blitz-ray-sorted") return SceneBackend::blitz_ray_sorted;
    if (name == "ellipsoid" || name == "blitz-ellipsoid") return SceneBackend::blitz_ellipsoid;
    throw std::invalid_argument("Unknown renderer backend: " + std::string(name));
}

SceneBackend resolve_scene_backend(const SceneSource& scene, const std::filesystem::path&) {
    if (scene.backend == SceneBackend::auto_detect)
        return SceneBackend::blitz_splat;
    return scene.backend;
}

const char* aspect_name(AspectPreset aspect) {
    switch (aspect) {
    case AspectPreset::landscape: return "landscape";
    case AspectPreset::portrait: return "portrait";
    case AspectPreset::square: return "square";
    case AspectPreset::social_4_5: return "4:5";
    case AspectPreset::cinema: return "cinema";
    case AspectPreset::custom: return "custom";
    }
    return "custom";
}

AspectPreset parse_aspect(std::string_view name) {
    if (name == "landscape" || name == "16:9") return AspectPreset::landscape;
    if (name == "portrait" || name == "9:16") return AspectPreset::portrait;
    if (name == "square" || name == "1:1") return AspectPreset::square;
    if (name == "4:5") return AspectPreset::social_4_5;
    if (name == "cinema" || name == "2.39:1") return AspectPreset::cinema;
    if (name == "custom") return AspectPreset::custom;
    throw std::invalid_argument("Unknown aspect preset: " + std::string(name));
}

std::pair<int, int> aspect_dimensions(AspectPreset aspect) {
    switch (aspect) {
    case AspectPreset::landscape: return {1920, 1080};
    case AspectPreset::portrait: return {1080, 1920};
    case AspectPreset::square: return {1080, 1080};
    case AspectPreset::social_4_5: return {1080, 1350};
    case AspectPreset::cinema: return {1920, 804};
    case AspectPreset::custom: return {1920, 1080};
    }
    return {1920, 1080};
}

AspectPreset detect_aspect(int width, int height) {
    if (width <= 0 || height <= 0)
        return AspectPreset::custom;
    const double r = static_cast<double>(width) / height;
    if (std::abs(r - 16.0 / 9.0) < 0.01) return AspectPreset::landscape;
    if (std::abs(r - 9.0 / 16.0) < 0.01) return AspectPreset::portrait;
    if (std::abs(r - 1.0) < 0.01) return AspectPreset::square;
    if (std::abs(r - 4.0 / 5.0) < 0.01) return AspectPreset::social_4_5;
    if (std::abs(r - 1920.0 / 804.0) < 0.015) return AspectPreset::cinema;
    return AspectPreset::custom;
}

const char* motion_name(MotionKind kind) {
    switch (kind) {
    case MotionKind::dolly: return "dolly";
    case MotionKind::truck: return "truck";
    case MotionKind::boom: return "boom";
    case MotionKind::pan: return "pan";
    case MotionKind::tilt: return "tilt";
    case MotionKind::roll: return "roll";
    case MotionKind::orbit: return "orbit";
    case MotionKind::zoom: return "zoom";
    }
    return "dolly";
}

MotionKind parse_motion(std::string_view name) {
    if (name == "dolly") return MotionKind::dolly;
    if (name == "truck") return MotionKind::truck;
    if (name == "boom" || name == "jib") return MotionKind::boom;
    if (name == "pan") return MotionKind::pan;
    if (name == "tilt") return MotionKind::tilt;
    if (name == "roll") return MotionKind::roll;
    if (name == "orbit") return MotionKind::orbit;
    if (name == "zoom") return MotionKind::zoom;
    throw std::invalid_argument("Unknown camera motion: " + std::string(name));
}

const char* transition_name(TransitionKind kind) {
    switch (kind) {
    case TransitionKind::cut: return "cut";
    case TransitionKind::crossfade: return "crossfade";
    case TransitionKind::wipe: return "wipe";
    case TransitionKind::iris: return "iris";
    case TransitionKind::mask: return "mask";
    case TransitionKind::zoom: return "zoom";
    case TransitionKind::warp: return "warp";
    case TransitionKind::morph: return "morph";
    }
    return "cut";
}

TransitionKind parse_transition(std::string_view name) {
    if (name.empty() || name == "cut" || name == "none") return TransitionKind::cut;
    if (name == "crossfade") return TransitionKind::crossfade;
    if (name == "wipe") return TransitionKind::wipe;
    if (name == "iris") return TransitionKind::iris;
    if (name == "mask") return TransitionKind::mask;
    if (name == "zoom") return TransitionKind::zoom;
    if (name == "warp") return TransitionKind::warp;
    if (name == "morph") return TransitionKind::morph;
    throw std::invalid_argument("Transition kind must be cut, crossfade, wipe, iris, mask, zoom, warp, or morph");
}

const char* wipe_direction_name(WipeDirection dir) {
    switch (dir) {
    case WipeDirection::right: return "right";
    case WipeDirection::left: return "left";
    case WipeDirection::down: return "down";
    case WipeDirection::up: return "up";
    }
    return "right";
}

WipeDirection parse_wipe_direction(std::string_view name) {
    if (name == "right") return WipeDirection::right;
    if (name == "left") return WipeDirection::left;
    if (name == "down") return WipeDirection::down;
    if (name == "up") return WipeDirection::up;
    throw std::invalid_argument("Invalid wipe direction: " + std::string(name));
}

const char* retime_interpolation_name(RetimeInterpolation mode) {
    return mode == RetimeInterpolation::linear ? "linear" : "ease";
}

RetimeInterpolation parse_retime_interpolation(std::string_view name) {
    if (name == "linear") return RetimeInterpolation::linear;
    if (name == "ease" || name == "ease_in_out") return RetimeInterpolation::ease_in_out;
    throw std::invalid_argument("Unknown retime interpolation: " + std::string(name));
}

void migrate_legacy_speed_ramp(SpeedRamp& ramp, double duration, double fps) {
    if (!ramp.points.empty())
        return;
    if (!std::isfinite(duration) || duration <= 0.0 || !std::isfinite(fps) || fps <= 0.0)
        throw std::invalid_argument("Speed ramp duration and fps must be positive");
    const double requested = ramp.has_seconds
        ? ramp.seconds
        : static_cast<double>(ramp.frames) / fps;
    if (!std::isfinite(requested) || requested < 0.0 || !std::isfinite(ramp.edge_speed))
        throw std::invalid_argument("Speed ramp duration and speed must be finite and nonnegative");
    const double edge = std::clamp(requested / duration, 0.0, 0.5);
    auto add = [&ramp](double at, double speed) {
        if (!ramp.points.empty() && std::abs(ramp.points.back().at - at) < 1e-12)
            ramp.points.back().speed = speed;
        else
            ramp.points.push_back({at, speed, RetimeInterpolation::ease_in_out});
    };
    add(0.0, ramp.edge_speed);
    if (edge > 0.0 && edge < 0.5) add(edge, 1.0);
    if (edge > 0.0 && edge < 0.5) add(1.0 - edge, 1.0);
    add(1.0, ramp.edge_speed);
    ramp.camera_ramp = true;
}

int shot_frame_count(const EditShot& shot, double fps) {
    return static_cast<int>(std::llround(shot.duration * fps));
}

int resolved_transition_frames(const EditShot* previous, const EditShot& current, double fps, bool is_first) {
    const auto& tr = current.transition;
    if (tr.kind == TransitionKind::cut)
        return 0;
    if (is_first || !previous || !current.cut)
        throw std::invalid_argument("An incoming transition requires an edit between two shots");
    int frames = tr.frames;
    if (frames <= 0 && tr.duration_seconds > 0.0)
        frames = std::max(2, static_cast<int>(std::llround(tr.duration_seconds * fps)));
    const int max_allowed = std::min(shot_frame_count(*previous, fps), shot_frame_count(current, fps));
    if (frames < 2 || frames > max_allowed)
        throw std::invalid_argument("Transition must span at least two frames and fit both shots");
    if (tr.kind == TransitionKind::mask && tr.mask_file.empty())
        throw std::invalid_argument("A mask transition requires a grayscale image file");
    if (tr.kind == TransitionKind::morph) {
        if (tr.landmarks.empty() || tr.landmarks.size() > 32)
            throw std::invalid_argument("Morph requires 1 to 32 pairs of corresponding landmarks");
        for (const auto& pair : tr.landmarks) {
            for (int k = 0; k < 2; ++k) {
                if (!std::isfinite(pair.from[k]) || !std::isfinite(pair.to[k]) ||
                    pair.from[k] < 0.0 || pair.from[k] > 1.0 ||
                    pair.to[k] < 0.0 || pair.to[k] > 1.0)
                    throw std::invalid_argument("Each morph landmark must be normalized [x, y] in [0, 1]");
            }
        }
    }
    return frames;
}

std::array<double, 12> c2w_from_camera(const Camera& camera) {
    const auto* w = camera.world_to_camera;
    // R_c2w = R_w2c^T, C = -R_w2c^T * t
    const double cx = -(double(w[0]) * w[3] + double(w[4]) * w[7] + double(w[8]) * w[11]);
    const double cy = -(double(w[1]) * w[3] + double(w[5]) * w[7] + double(w[9]) * w[11]);
    const double cz = -(double(w[2]) * w[3] + double(w[6]) * w[7] + double(w[10]) * w[11]);
    return {
        double(w[0]), double(w[4]), double(w[8]),  cx,
        double(w[1]), double(w[5]), double(w[9]),  cy,
        double(w[2]), double(w[6]), double(w[10]), cz
    };
}

Camera camera_from_c2w(const std::array<double, 12>& c2w, double fx, double fy, double cx, double cy,
                       int width, int height) {
    Camera cam{};
    cam.width = width;
    cam.height = height;
    cam.fx = static_cast<float>(fx);
    cam.fy = static_cast<float>(fy);
    cam.cx = static_cast<float>(cx);
    cam.cy = static_cast<float>(cy);
    // R_w2c = R_c2w^T, t_w2c = -R_w2c * C
    const double r[9] = {
        c2w[0], c2w[4], c2w[8],
        c2w[1], c2w[5], c2w[9],
        c2w[2], c2w[6], c2w[10]
    };
    const double pos[3] = {c2w[3], c2w[7], c2w[11]};
    for (int row = 0; row < 3; ++row) {
        cam.world_to_camera[row * 4 + 0] = static_cast<float>(r[row * 3 + 0]);
        cam.world_to_camera[row * 4 + 1] = static_cast<float>(r[row * 3 + 1]);
        cam.world_to_camera[row * 4 + 2] = static_cast<float>(r[row * 3 + 2]);
        cam.world_to_camera[row * 4 + 3] = static_cast<float>(
            -(r[row * 3 + 0] * pos[0] + r[row * 3 + 1] * pos[1] + r[row * 3 + 2] * pos[2]));
    }
    return cam;
}

EditKeyframe keyframe_from_camera(const Camera& camera, double at_seconds, double orbit_distance,
                                  double sensor_width_mm) {
    EditKeyframe key{};
    key.at = at_seconds;
    const auto c2w = c2w_from_camera(camera);
    key.position = {c2w[3], c2w[7], c2w[11]};
    const double dist = (std::isfinite(orbit_distance) && orbit_distance > 1e-4) ? orbit_distance : 4.0;
    key.target = {
        c2w[3] + c2w[2] * dist,
        c2w[7] + c2w[6] * dist,
        c2w[11] + c2w[10] * dist
    };
    const Mat3 rot = {
        c2w[0], c2w[1], c2w[2],
        c2w[4], c2w[5], c2w[6],
        c2w[8], c2w[9], c2w[10]
    };
    key.rotation = mat3_to_quat(rot);
    key.aim = false; // Preserve exact 3D camera orientation including roll/up without pole ambiguity
    const int w = std::max(1, camera.width);
    const int h = std::max(1, camera.height);
    key.focal_mm = (camera.fx > 0.0f) ? (double(camera.fx) / w * sensor_width_mm) : 35.0;
    key.fy_over_fx = (camera.fx > 0.0f && camera.fy > 0.0f) ? (double(camera.fy) / camera.fx) : 1.0;
    key.principal = {double(camera.cx) / w, double(camera.cy) / h};
    key.has_focus = true;
    key.focus_m = dist;
    return key;
}

std::vector<EditKeyframe> generate_motion_keys(MotionKind kind,
                                               const std::array<double, 3>& start_pos,
                                               const std::array<double, 3>& target_pos,
                                               double duration,
                                               double amount,
                                               const std::array<double, 3>& up_in,
                                               double base_focal_mm) {
    if (!std::isfinite(duration) || duration <= 0.0 || !std::isfinite(amount))
        throw std::invalid_argument("Motion duration must be positive and amount finite");
    const Vec3 diff = {
        target_pos[0] - start_pos[0],
        target_pos[1] - start_pos[1],
        target_pos[2] - start_pos[2]
    };
    const double dist = norm3(diff);
    if (dist < 1e-9)
        throw std::invalid_argument("Camera start position and target must differ");
    const Vec3 direction = {diff[0] / dist, diff[1] / dist, diff[2] / dist};
    const Vec3 up = normalize3(up_in);
    if (norm3(up) < 1e-9)
        throw std::invalid_argument("Up vector must be nonzero");
    Vec3 right = cross3(direction, up);
    if (norm3(right) < 1e-6)
        throw std::invalid_argument("Camera target is parallel to up vector");
    right = normalize3(right);

    const double f0 = (std::isfinite(base_focal_mm) && base_focal_mm > 1.0) ? base_focal_mm : 35.0;
    std::vector<EditKeyframe> keys;
    keys.reserve(9);
    for (int i = 0; i < 9; ++i) {
        const double u = static_cast<double>(i) / 8.0;
        Vec3 pos = start_pos;
        Vec3 aim = target_pos;
        double focal = f0;
        double roll = 0.0;
        switch (kind) {
        case MotionKind::dolly:
            for (int k = 0; k < 3; ++k) pos[k] += direction[k] * amount * u;
            break;
        case MotionKind::truck:
            for (int k = 0; k < 3; ++k) pos[k] += right[k] * amount * u;
            break;
        case MotionKind::boom:
            for (int k = 0; k < 3; ++k) pos[k] += up[k] * amount * u;
            break;
        case MotionKind::orbit: {
            const Vec3 rel = {start_pos[0] - target_pos[0], start_pos[1] - target_pos[1], start_pos[2] - target_pos[2]};
            const Vec3 rot_rel = rotate_axis_angle(rel, up, (amount * u) * kPi / 180.0);
            for (int k = 0; k < 3; ++k) pos[k] = target_pos[k] + rot_rel[k];
            break;
        }
        case MotionKind::pan: {
            const double shift = std::tan((amount * u) * kPi / 180.0) * dist;
            for (int k = 0; k < 3; ++k) aim[k] += right[k] * shift;
            break;
        }
        case MotionKind::tilt: {
            const double shift = std::tan((amount * u) * kPi / 180.0) * dist;
            for (int k = 0; k < 3; ++k) aim[k] += up[k] * shift;
            break;
        }
        case MotionKind::roll:
            roll = amount * u;
            break;
        case MotionKind::zoom:
            focal = std::clamp(f0 * (1.0 + amount * u), 8.0, 300.0);
            break;
        }
        EditKeyframe kf{};
        kf.at = duration * u;
        kf.position = pos;
        kf.target = aim;
        kf.aim = true;
        kf.roll = roll;
        kf.focal_mm = focal;
        keys.push_back(std::move(kf));
    }
    return keys;
}

std::vector<EditKeyframe> generate_motion_keys(MotionKind kind, const EditKeyframe& source,
                                               double duration, double amount,
                                               const std::array<double, 3>& up) {
    auto keys = generate_motion_keys(
        kind, source.position, source.target, duration, amount, up, source.focal_mm);
    for (auto& key : keys) {
        key.fy_over_fx = source.fy_over_fx;
        key.principal = source.principal;
        key.rotation = source.rotation;
        key.own_optics = source.own_optics;
        key.optics = source.optics;
        key.has_focus = source.has_focus;
        key.focus_m = source.focus_m;
        if (kind != MotionKind::roll)
            key.roll = source.roll;
    }
    return keys;
}

void import_camera_samples(EditProject& project, const std::vector<CameraSample>& raw_samples, int shot_index) {
    if (shot_index < 0 || shot_index >= static_cast<int>(project.shots.size()))
        throw std::invalid_argument("Shot index out of range");
    if (raw_samples.size() < 2)
        throw std::invalid_argument("At least two camera frames are required to import a path");

    // Imported paths use one temporal track, not every simultaneous rig slot.
    const std::size_t rig_group = std::size_t(std::max(1, camera_rig_size(raw_samples)));
    std::vector<CameraSample> samples;
    if (rig_group > 1 && raw_samples.size() >= 2 * rig_group) {
        for (std::size_t i = 0; i < raw_samples.size(); i += rig_group)
            samples.push_back(raw_samples[i]);
    } else {
        samples = raw_samples;
    }

    auto& shot = project.shots[shot_index];
    const int out_w = project.output.width;
    const int out_h = project.output.height;
    shot.keyframes.clear();
    shot.imported_poses.clear();
    const double t0 = samples.front().time;
    const double t1 = samples.back().time;
    bool strictly_increasing = t1 > t0;
    for (std::size_t i = 1; strictly_increasing && i < samples.size(); ++i) {
        if (!(double(samples[i].time) > double(samples[i - 1].time) + 1e-7))
            strictly_increasing = false;
    }
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double frac = strictly_increasing
            ? (double(samples[i].time) - t0) / (t1 - t0)
            : double(i) / double(samples.size() - 1);
        const double at = frac * shot.duration;
        const auto& c = samples[i].camera;
        const auto c2w = c2w_from_camera(c);
        const int sw = std::max(1, c.width);
        const int sh = std::max(1, c.height);
        EditKeyframe kf = keyframe_from_camera(c, at, 4.0, shot.sensor_width_mm);
        shot.keyframes.push_back(std::move(kf));

        ImportedPose pose{};
        pose.at = at;
        pose.c2w = c2w;
        pose.has_intrinsics = true;
        pose.fx = double(c.fx) * out_w / sw;
        pose.fy = double(c.fy) * out_h / sh;
        pose.cx = double(c.cx) * out_w / sw;
        pose.cy = double(c.cy) * out_h / sh;
        shot.imported_poses.push_back(pose);
    }
    shot.intrinsics_size = {out_w, out_h};
    shot.ramp.camera_ramp = true;
}

void import_camera_path(EditProject& project, const json::Value& document, int shot_index) {
    if (shot_index < 0 || shot_index >= static_cast<int>(project.shots.size()))
        throw std::invalid_argument("Shot index out of range");
    // Support Blitz cameras.json format directly!
    if (document.is_object() && document.find("format") && document.at("format").as_string_or() == "cameras") {
        const auto* arr = document.find("cameras");
        if (!arr || !arr->is_array() || arr->as_array().size() < 2)
            throw std::invalid_argument("At least two imported camera frames required");
        std::vector<CameraSample> samples;
        samples.reserve(arr->as_array().size());
        for (const auto& item : arr->as_array()) {
            CameraSample s{};
            s.time = static_cast<float>(item.at("time").as_number());
            s.camera.width = item.at("width").as_int();
            s.camera.height = item.at("height").as_int();
            s.camera.fx = static_cast<float>(item.at("fx").as_number());
            s.camera.fy = static_cast<float>(item.at("fy").as_number());
            s.camera.cx = static_cast<float>(item.at("cx").as_number());
            s.camera.cy = static_cast<float>(item.at("cy").as_number());
            const auto& w2c = item.at("world_to_camera").as_array();
            if (w2c.size() != 12)
                throw std::invalid_argument("Expected 12 world_to_camera elements");
            for (std::size_t k = 0; k < 12; ++k)
                s.camera.world_to_camera[k] = static_cast<float>(w2c[k].as_number());
            samples.push_back(s);
        }
        import_camera_samples(project, samples, shot_index);
        return;
    }

    const json::Array* rows = nullptr;
    if (document.is_array())
        rows = &document.as_array();
    else if (document.is_object()) {
        if (const auto* f = document.find("frames"); f && f->is_array())
            rows = &f->as_array();
        else if (const auto* c = document.find("cameras"); c && c->is_array())
            rows = &c->as_array();
    }
    if (!rows || rows->size() < 2)
        throw std::invalid_argument("At least two imported camera frames required");

    const bool native_camera_path = document.is_object() &&
                                    document.find("format") &&
                                    document.at("format").as_string_or() == "blitz-camera-path";
    if (native_camera_path && document.at("version").as_int_or(0) != 1)
        throw std::invalid_argument("Unsupported blitz-camera-path version");

    auto& shot = project.shots[shot_index];
    const int out_w = project.output.width;
    const int out_h = project.output.height;

    std::vector<double> fractions(rows->size());
    if (native_camera_path) {
        std::vector<double> times;
        times.reserve(rows->size());
        for (const auto& row : *rows) {
            const double t = row.at("time").as_number();
            if (!std::isfinite(t) || (!times.empty() && t <= times.back()))
                throw std::invalid_argument("Native camera path times must be finite and strictly increasing");
            times.push_back(t);
        }
        for (std::size_t i = 0; i < rows->size(); ++i)
            fractions[i] = (times[i] - times.front()) / (times.back() - times.front());
    } else {
        for (std::size_t i = 0; i < rows->size(); ++i)
            fractions[i] = static_cast<double>(i) / static_cast<double>(rows->size() - 1);
    }

    std::vector<EditKeyframe> keys;
    std::vector<ImportedPose> poses;
    keys.reserve(rows->size());
    poses.reserve(rows->size());

    for (std::size_t i = 0; i < rows->size(); ++i) {
        const auto& row = (*rows)[i];
        if (!row.is_object())
            throw std::invalid_argument("Camera path entry must be an object");
        const json::Value* raw = row.find("c2w");
        if (!raw) raw = row.find("transform_matrix");
        if (!raw) raw = row.find("pose");
        if (!raw || !raw->is_array())
            throw std::invalid_argument("Each camera needs an explicit c2w, transform_matrix, or pose");

        std::array<double, 12> c2w{};
        const auto& raw_arr = raw->as_array();
        if (native_camera_path) {
            if (row.find("projection") && row.at("projection").as_string_or() != "perspective")
                throw std::invalid_argument("Only perspective cameras are supported from native camera paths");
            if (raw_arr.size() != 12)
                throw std::invalid_argument("Expected 12 c2w elements in native camera path");
            for (int r = 0; r < 3; ++r) {
                c2w[r * 4 + 0] = raw_arr[r * 4 + 0].as_number();
                c2w[r * 4 + 1] = -raw_arr[r * 4 + 1].as_number();
                c2w[r * 4 + 2] = -raw_arr[r * 4 + 2].as_number();
                c2w[r * 4 + 3] = raw_arr[r * 4 + 3].as_number();
            }
        } else if (raw_arr.size() == 12) {
            for (int k = 0; k < 12; ++k)
                c2w[k] = raw_arr[k].as_number();
        } else if (raw_arr.size() == 3 || raw_arr.size() == 4) {
            for (int r = 0; r < 3; ++r) {
                const auto& rrow = raw_arr[r].as_array();
                if (rrow.size() != 4)
                    throw std::invalid_argument("Camera matrix rows must have 4 elements");
                for (int c = 0; c < 4; ++c)
                    c2w[r * 4 + c] = rrow[c].as_number();
            }
        } else {
            throw std::invalid_argument("Camera matrix must be 3x4, 4x4, or 12-element flat array");
        }
        for (double v : c2w)
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite camera pose in imported path");

        // Orthonormality & proper determinant check
        const Mat3 rot = {
            c2w[0], c2w[1], c2w[2],
            c2w[4], c2w[5], c2w[6],
            c2w[8], c2w[9], c2w[10]
        };
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                const double ip = rot[a] * rot[b] + rot[3 + a] * rot[3 + b] + rot[6 + a] * rot[6 + b];
                if (std::abs(ip - (a == b ? 1.0 : 0.0)) > 0.003)
                    throw std::invalid_argument("Camera rotation must be orthonormal");
            }
        }
        const double det = rot[0] * (rot[4] * rot[8] - rot[5] * rot[7]) -
                           rot[1] * (rot[3] * rot[8] - rot[5] * rot[6]) +
                           rot[2] * (rot[3] * rot[7] - rot[4] * rot[6]);
        if (det <= 0.0)
            throw std::invalid_argument("Camera rotation must have positive determinant");

        double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
        if (native_camera_path) {
            const auto& intr = row.at("intrinsics").as_array();
            if (intr.size() != 4)
                throw std::invalid_argument("Expected 4 intrinsics values");
            fx = intr[0].as_number();
            fy = intr[1].as_number();
            cx = intr[2].as_number();
            cy = intr[3].as_number();
        } else {
            const json::Value* k_val = row.find("K");
            if (!k_val && document.is_object())
                k_val = document.find("K");
            if (!k_val || !k_val->is_array() || k_val->as_array().size() != 3)
                throw std::invalid_argument("Supply finite 3x3 intrinsics K");
            const auto& ka = k_val->as_array();
            fx = ka[0].as_array().at(0).as_number();
            cx = ka[0].as_array().at(2).as_number();
            fy = ka[1].as_array().at(1).as_number();
            cy = ka[1].as_array().at(2).as_number();
        }
        const int src_w = row.find("width") ? row.at("width").as_int()
                        : (document.is_object() && document.find("width") ? document.at("width").as_int() : out_w);
        const int src_h = row.find("height") ? row.at("height").as_int()
                        : (document.is_object() && document.find("height") ? document.at("height").as_int() : out_h);
        if (!std::isfinite(fx + fy + cx + cy) || src_w <= 0 || src_h <= 0 || fx <= 0.0 || fy <= 0.0)
            throw std::invalid_argument("Supply positive source dimensions and focal lengths");

        const double focus = row.find("focus_depth") ? row.at("focus_depth").as_number()
                           : (row.find("focus") ? row.at("focus").as_number() : 5.0);
        const double at = fractions[i] * shot.duration;

        EditKeyframe kf{};
        kf.at = at;
        kf.position = {c2w[3], c2w[7], c2w[11]};
        kf.target = {c2w[3] + c2w[2] * focus, c2w[7] + c2w[6] * focus, c2w[11] + c2w[10] * focus};
        kf.aim = false;
        kf.rotation = mat3_to_quat(rot);
        kf.focal_mm = fx / src_w * shot.sensor_width_mm;
        kf.fy_over_fx = fy / fx;
        kf.principal = {cx / src_w, cy / src_h};
        kf.has_focus = true;
        kf.focus_m = focus;
        if (row.find("lens") || row.find("post")) {
            kf.own_optics = true;
            kf.optics = optics_from_json(row.find("lens"), row.find("post"));
        }
        keys.push_back(std::move(kf));

        ImportedPose p{};
        p.at = at;
        p.c2w = c2w;
        p.has_intrinsics = true;
        p.fx = fx * out_w / src_w;
        p.fy = fy * out_h / src_h;
        p.cx = cx * out_w / src_w;
        p.cy = cy * out_h / src_h;
        poses.push_back(p);
    }

    shot.keyframes = std::move(keys);
    shot.imported_poses = std::move(poses);
    shot.intrinsics_size = {out_w, out_h};
    shot.ramp.camera_ramp = true;
    if (rows->front().find("source_time") && rows->back().find("source_time")) {
        shot.source.remap = true;
        shot.source.start = rows->front().at("source_time").as_number();
        shot.source.end = rows->back().at("source_time").as_number();
        shot.source.snap_capture = false;
    }
    if (!keys.empty() && keys.front().own_optics)
        shot.optics = keys.front().optics;
}

namespace {
struct CaptureTimesCacheEntry {
    std::uintmax_t size{};
    std::filesystem::file_time_type mtime{};
    std::vector<double> times;
};

template <typename Loader>
std::vector<double> cached_capture_times(const std::filesystem::path& path, Loader&& loader) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::wstring, CaptureTimesCacheEntry> cache;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    const auto mt = std::filesystem::last_write_time(path, ec);
    const auto key = path.wstring();
    if (!ec) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        const auto it = cache.find(key);
        if (it != cache.end() && it->second.size == sz && it->second.mtime == mt)
            return it->second.times;
    }
    auto result = loader();
    if (!ec && !result.empty()) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache[key] = CaptureTimesCacheEntry{sz, mt, result};
    }
    return result;
}
} // namespace

std::vector<double> resolve_capture_times(const SceneSource& scene, const std::filesystem::path& base_dir) {
    if (!scene.capture_times.empty()) {
        for (double t : scene.capture_times)
            if (!std::isfinite(t))
                throw std::invalid_argument("Scene capture timestamps must be finite");
        return scene.capture_times;
    }
    if (!scene.capture_times_file.empty()) {
        const auto tf = resolve_path(base_dir, scene.capture_times_file);
        const auto times = cached_capture_times(tf, [&]() -> std::vector<double> {
            if (is_camera_file(tf)) {
                std::set<double> unique_t;
                for (const auto& s : load_cameras(tf))
                    unique_t.insert(double(s.time));
                if (!unique_t.empty())
                    return {unique_t.begin(), unique_t.end()};
            }
            return parse_times_from_transforms_json(tf);
        });
        if (times.empty())
            throw std::invalid_argument("No capture timestamps found in " + scene.capture_times_file);
        return times;
    }
    if (!scene.cameras_path.empty()) {
        const auto cf = resolve_path(base_dir, scene.cameras_path);
        std::error_code ec;
        if (std::filesystem::is_regular_file(cf, ec)) {
            const auto times = cached_capture_times(cf, [&]() -> std::vector<double> {
                std::set<double> unique_t;
                if (is_camera_file(cf)) {
                    for (const auto& s : load_cameras(cf))
                        unique_t.insert(double(s.time));
                } else {
                    const auto ds = load_dataset(cf, false);
                    for (const auto& v : ds.views)
                        unique_t.insert(double(v.time));
                }
                return {unique_t.begin(), unique_t.end()};
            });
            if (!times.empty())
                return times;
        }
    }
    if (!scene.path.empty()) {
        const auto mp = resolve_path(base_dir, scene.path);
        std::error_code ec;
        // 1. Sibling Blitz cameras.json
        const auto sibling_cams = mp.parent_path() / "cameras.json";
        if (std::filesystem::is_regular_file(sibling_cams, ec) && is_camera_file(sibling_cams)) {
            const auto times = cached_capture_times(sibling_cams, [&]() -> std::vector<double> {
                std::set<double> unique_t;
                for (const auto& s : load_cameras(sibling_cams))
                    unique_t.insert(double(s.time));
                return {unique_t.begin(), unique_t.end()};
            });
            if (!times.empty())
                return times;
        }
        // 2. External transforms_train.json (if present next to model)
        std::vector<std::filesystem::path> candidates = {
            mp.parent_path() / "gaussians" / "dataset" / "transforms_train.json",
            mp.parent_path().parent_path() / "dataset" / "transforms_train.json",
            mp.parent_path().parent_path().parent_path() / "gaussians" / "dataset" / "transforms_train.json"
        };
        for (const auto& cand : candidates) {
            if (std::filesystem::is_regular_file(cand, ec)) {
                const auto times = cached_capture_times(cand, [&]() {
                    return parse_times_from_transforms_json(cand);
                });
                if (!times.empty())
                    return times;
            }
        }
        // 3. Static 3D Gaussian PLY
        const auto static_times = cached_capture_times(mp, [&]() -> std::vector<double> {
            return is_static_ply_header(mp) ? std::vector<double>{0.0} : std::vector<double>{};
        });
        if (!static_times.empty())
            return static_times;
    }
    throw std::invalid_argument("Explicit capture timestamps or cameras file required for scene '" + scene.id + "'");
}

void validate_edit_project(const EditProject& project, const std::filesystem::path& base_dir,
                           bool require_files) {
    if (project.version != 1)
        throw std::invalid_argument("Edit project version must be 1");
    const auto& out = project.output;
    if (out.width < 16 || out.width > 16384 || (out.width % 2) != 0 ||
        out.height < 16 || out.height > 16384 || (out.height % 2) != 0)
        throw std::invalid_argument("Output dimensions must be even integers between 16 and 16384");
    if (!std::isfinite(out.fps) || out.fps < 1.0 || out.fps > 240.0)
        throw std::invalid_argument("Output fps must be between 1 and 240");
    if (out.preview_width < 16 || out.preview_width > 16384)
        throw std::invalid_argument("Preview width must be between 16 and 16384");
    if (project.scenes.empty())
        throw std::invalid_argument("At least one scene source is required");
    if (project.shots.empty())
        throw std::invalid_argument("At least one shot is required");

    for (std::size_t si = 0; si < project.shots.size(); ++si) {
        const auto& shot = project.shots[si];
        const auto* scene = project.find_scene(shot.scene_id);
        if (!scene)
            throw std::invalid_argument("Shot references unknown scene: " + shot.scene_id);
        if (require_files && !scene->path.empty()) {
            const auto mp = resolve_path(base_dir, scene->path);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(mp, ec))
                throw std::invalid_argument("Scene model file not found: " + scene->path);
        } else if (require_files && scene->path.empty()) {
            throw std::invalid_argument("Scene model path is empty for scene: " + scene->id);
        }
        if (require_files || !scene->capture_times.empty() || !scene->capture_times_file.empty()) {
            const auto times = resolve_capture_times(*scene, base_dir);
            if (times.empty())
                throw std::invalid_argument("Scene capture timestamps must be nonempty");
        }
        if (!std::isfinite(shot.duration) || shot_frame_count(shot, out.fps) < 1)
            throw std::invalid_argument("Shot duration must produce at least one frame");
        if (!std::isfinite(shot.sensor_width_mm) || shot.sensor_width_mm <= 0.0)
            throw std::invalid_argument("Sensor width must be positive");
        if (shot.keyframes.empty())
            throw std::invalid_argument("Each shot needs a camera keyframe");
        if (shot.keyframes.size() > 1 &&
            (std::abs(shot.keyframes.front().at) > 1e-6 ||
             std::abs(shot.keyframes.back().at - shot.duration) > 1e-5))
            throw std::invalid_argument("Camera keyframes must cover [0, duration] of the shot");
        for (std::size_t ki = 0; ki < shot.keyframes.size(); ++ki) {
            const auto& k = shot.keyframes[ki];
            if (k.at < -1e-9 || k.at > shot.duration + 1e-7)
                throw std::invalid_argument("Camera keyframe time is outside the shot");
            if (ki > 0 && k.at <= shot.keyframes[ki - 1].at)
                throw std::invalid_argument("Camera keyframe times must be strictly increasing");
            for (int a = 0; a < 3; ++a)
                if (!std::isfinite(k.position[a]) || !std::isfinite(k.target[a]))
                    throw std::invalid_argument("Camera coordinates must be finite");
            if (k.aim) {
                const Vec3 diff = {k.target[0] - k.position[0], k.target[1] - k.position[1], k.target[2] - k.position[2]};
                if (dot3(diff, diff) < 1e-12)
                    throw std::invalid_argument("Aimed camera position and target must differ");
                if (norm3(cross3(normalize3(diff), normalize3(shot.up))) < 1e-6)
                    throw std::invalid_argument("Camera target is parallel to up vector");
            }
            if (!std::isfinite(k.focal_mm) || k.focal_mm <= 0.0)
                throw std::invalid_argument("Focal length must be positive");
            if (k.own_optics)
                validate_optics(k.optics);
        }
        if (!std::isfinite(shot.source.start) || !std::isfinite(shot.source.end) ||
            (shot.source.has_freeze && !std::isfinite(shot.source.freeze_at)))
            throw std::invalid_argument("Source times must be finite");
        if (!std::isfinite(shot.ramp.edge_speed) || shot.ramp.edge_speed < 0.0)
            throw std::invalid_argument("Speed ramp edge_speed must be finite and nonnegative");
        if (shot.ramp.frames < 0 || (shot.ramp.has_seconds && (!std::isfinite(shot.ramp.seconds) || shot.ramp.seconds < 0.0)))
            throw std::invalid_argument("Speed ramp duration must be finite and nonnegative");
        for (std::size_t pi = 0; pi < shot.ramp.points.size(); ++pi) {
            const auto& point = shot.ramp.points[pi];
            if (!std::isfinite(point.at) || point.at < 0.0 || point.at > 1.0 ||
                !std::isfinite(point.speed) || point.speed < -8.0 || point.speed > 8.0)
                throw std::invalid_argument("Retime points require normalized finite times and speeds in [-8, 8]");
            if (pi > 0 && point.at <= shot.ramp.points[pi - 1].at)
                throw std::invalid_argument("Retime point times must be strictly increasing");
        }
        if (!shot.ramp.points.empty() &&
            (shot.ramp.points.size() < 2 || std::abs(shot.ramp.points.front().at) > 1e-9 ||
             std::abs(shot.ramp.points.back().at - 1.0) > 1e-9))
            throw std::invalid_argument("Retime curve must have endpoints at 0 and 1");

        validate_optics(shot.optics);

        if (!std::isfinite(shot.motion_blur.shutter) || shot.motion_blur.shutter < 0.0 ||
            (shot.motion_blur.has_edge_shutter && (!std::isfinite(shot.motion_blur.edge_shutter) || shot.motion_blur.edge_shutter < 0.0)) ||
            shot.motion_blur.samples < 1)
            throw std::invalid_argument("Invalid motion blur shutter settings");
        if (shot.motion_blur.dynamic && shot.source.snap_capture)
            throw std::invalid_argument("Dynamic shutter requires continuous source timing (snap_capture = false)");
        if (shot.source.sample_subdivisions < 1 || shot.source.sample_subdivisions > 64)
            throw std::invalid_argument("Source sample subdivisions must be between 1 and 64");

        if (shot.wave.enabled) {
            if (!std::isfinite(shot.wave.start) || !std::isfinite(shot.wave.duration) || shot.wave.duration <= 0.0)
                throw std::invalid_argument("Wave start must be finite and duration positive");
            if (shot.wave.has_center)
                for (double c : shot.wave.center)
                    if (!std::isfinite(c))
                        throw std::invalid_argument("Wave 3D center must be finite");
            if (shot.wave.radius < 0.0 || !std::isfinite(shot.wave.radius) ||
                shot.wave.sphere_min < 0.0 || !std::isfinite(shot.wave.sphere_min) ||
                shot.wave.sphere_max < 0.0 || !std::isfinite(shot.wave.sphere_max) ||
                (shot.wave.sphere_min > 0.0 && shot.wave.sphere_max > 0.0 && shot.wave.sphere_min > shot.wave.sphere_max) ||
                !std::isfinite(shot.wave.overshoot) || shot.wave.overshoot < 0.0)
                throw std::invalid_argument("Invalid wave radius, sphere limits, or overshoot");
            if (!std::isfinite(shot.wave.particles) || shot.wave.particles < 0.0 || shot.wave.particles > 1.0 ||
                !std::isfinite(shot.wave.particle_drift) || shot.wave.particle_drift < 0.0 || shot.wave.particle_drift > 1.0)
                throw std::invalid_argument("Wave particles and particle_drift must be fractions in [0, 1]");
        }

        const EditShot* prev = si > 0 ? &project.shots[si - 1] : nullptr;
        resolved_transition_frames(prev, shot, out.fps, si == 0);
        if (require_files && shot.transition.kind == TransitionKind::mask) {
            const auto mf = resolve_path(base_dir, shot.transition.mask_file);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(mf, ec))
                throw std::invalid_argument("Transition mask image not found: " + shot.transition.mask_file);
        }
    }
}

EditProject make_default_edit_project(const std::string& primary_model_path,
                                      const std::string& cameras_path) {
    EditProject p;
    SceneSource src;
    src.id = "primary";
    src.path = primary_model_path;
    src.cameras_path = cameras_path;
    if (cameras_path.empty() && !primary_model_path.empty()) {
        const auto mp = u8_path(primary_model_path);
        std::error_code ec;
        const auto sib = mp.parent_path() / "cameras.json";
        if (std::filesystem::is_regular_file(sib, ec))
            src.cameras_path = path_to_u8(sib);
    }

    EditShot shot;
    shot.scene_id = "primary";
    shot.duration = 2.0;
    shot.source.remap = true;
    shot.source.start = 0.0;
    shot.source.end = 1.0;
    shot.source.snap_capture = true;

    // Seed keyframes from first available camera if present!
    bool seeded_from_cameras = false;
    if (!src.cameras_path.empty()) {
        std::error_code ec;
        const auto cp = u8_path(src.cameras_path);
        if (std::filesystem::is_regular_file(cp, ec) && is_camera_file(cp)) {
            try {
                const auto cams = load_cameras(cp);
                if (!cams.empty()) {
                    const auto down = rig_down_axis(cams);
                    shot.up = {-double(down[0]), -double(down[1]), -double(down[2])};
                    p.output.width = (cams[0].camera.width / 2) * 2;
                    p.output.height = (cams[0].camera.height / 2) * 2;
                    p.output.aspect = detect_aspect(p.output.width, p.output.height);
                    shot.source.start = double(cams.front().time);
                    shot.source.end = double(cams.back().time);
                    shot.keyframes.push_back(keyframe_from_camera(cams.front().camera, 0.0, 4.0));
                    shot.keyframes.push_back(keyframe_from_camera(cams.back().camera, shot.duration, 4.0));
                    seeded_from_cameras = true;
                }
            } catch (...) {}
        }
    }
    if (!seeded_from_cameras) {
        EditKeyframe k0{};
        k0.at = 0.0;
        k0.position = {0.0, 0.0, -4.0};
        k0.target = {0.0, 0.0, 0.0};
        k0.focal_mm = 35.0;
        EditKeyframe k1 = k0;
        k1.at = shot.duration;
        k1.position = {0.35, 0.0, -3.8};
        shot.keyframes = {k0, k1};
    }

    p.scenes.push_back(std::move(src));
    p.shots.push_back(std::move(shot));
    for (auto& shot : p.shots)
        migrate_legacy_speed_ramp(shot.ramp, shot.duration, p.output.fps);
    return p;
}

json::Value edit_project_to_json(const EditProject& project,
                                 const std::filesystem::path& base_dir) {
    json::Value root;
    root["format"] = "blitz_edit";
    root["version"] = project.version;
    json::Value ui;
    ui["inspector_width"] = project.inspector_width;
    root["ui"] = std::move(ui);

    json::Value out;
    out["aspect"] = aspect_name(project.output.aspect);
    out["width"] = project.output.width;
    out["height"] = project.output.height;
    out["preview_width"] = project.output.preview_width;
    out["fps"] = project.output.fps;
    out["file"] = relativize_path(base_dir, project.output.file);
    out["encoder"] = project.output.encoder;
    out["crf"] = project.output.crf;
    out["include_camera_audio"] = project.output.include_camera_audio;
    if (!project.output.audio_file.empty()) {
        out["audio_file"] = relativize_path(base_dir, project.output.audio_file);
        out["audio_start"] = project.output.audio_start;
        out["audio_gain"] = project.output.audio_gain;
    }
    root["output"] = std::move(out);

    if (!project.runtime.python.empty() || !project.runtime.ffmpeg.empty()) {
        json::Value rt;
        if (!project.runtime.python.empty())
            rt["python"] = relativize_path(base_dir, project.runtime.python);
        if (!project.runtime.ffmpeg.empty())
            rt["ffmpeg"] = relativize_path(base_dir, project.runtime.ffmpeg);
        root["runtime"] = std::move(rt);
    }

    json::Array scenes_arr;
    for (const auto& s : project.scenes) {
        json::Value sv;
        sv["id"] = s.id;
        sv["path"] = relativize_path(base_dir, s.path);
        if (!s.cameras_path.empty())
            sv["cameras"] = relativize_path(base_dir, s.cameras_path);
        sv["backend"] = backend_name(s.backend);
        if (s.sh_degree >= 0)
            sv["sh_degree"] = s.sh_degree;
        sv["metres_per_unit"] = s.metres_per_unit;
        if (s.background[0] != 0.f || s.background[1] != 0.f || s.background[2] != 0.f) {
            json::Array bg;
            for (float c : s.background) bg.emplace_back(double(c));
            sv["background"] = std::move(bg);
        }
        if (!s.capture_times.empty()) {
            json::Array ct;
            ct.reserve(s.capture_times.size());
            for (double t : s.capture_times) ct.emplace_back(t);
            sv["capture_times"] = std::move(ct);
        }
        if (!s.capture_times_file.empty())
            sv["capture_times_file"] = relativize_path(base_dir, s.capture_times_file);
        scenes_arr.push_back(std::move(sv));
    }
    root["scenes"] = std::move(scenes_arr);

    json::Array shots_arr;
    for (const auto& shot : project.shots) {
        json::Value sh;
        sh["scene"] = shot.scene_id;
        sh["duration"] = shot.duration;
        sh["sensor_width_mm"] = shot.sensor_width_mm;
        sh["curve"] = (shot.curve == CurveKind::linear) ? "linear" : "pchip";
        sh["cut"] = shot.cut;
        {
            json::Array up_arr;
            for (double v : shot.up) up_arr.emplace_back(v);
            sh["up"] = std::move(up_arr);
        }
        {
            json::Value src;
            src["remap"] = shot.source.remap;
            src["start"] = shot.source.start;
            src["end"] = shot.source.end;
            if (shot.source.has_freeze)
                src["freeze"] = shot.source.freeze_at;
            src["timing"] = shot.source.snap_capture ? "capture" : "continuous";
            if (shot.source.sample_subdivisions != 1)
                src["sample_subdivisions"] = shot.source.sample_subdivisions;
            sh["source"] = std::move(src);
        }
        {
            json::Value rmp;
            rmp["edge_speed"] = shot.ramp.edge_speed;
            rmp["frames"] = shot.ramp.frames;
            if (shot.ramp.has_seconds)
                rmp["seconds"] = shot.ramp.seconds;
            if (!shot.ramp.points.empty()) {
                json::Array points;
                for (const auto& point : shot.ramp.points) {
                    json::Value value;
                    value["at"] = point.at;
                    value["speed"] = point.speed;
                    value["interpolation"] = retime_interpolation_name(point.interpolation);
                    points.push_back(std::move(value));
                }
                rmp["points"] = std::move(points);
            }
            sh["ramp"] = std::move(rmp);
            sh["camera_ramp"] = shot.ramp.camera_ramp;
        }
        {
            json::Array keys_arr;
            for (const auto& kf : shot.keyframes) {
                json::Value kv;
                kv["at"] = kf.at;
                json::Array pos, tgt, prin;
                for (double v : kf.position) pos.emplace_back(v);
                for (double v : kf.target) tgt.emplace_back(v);
                for (double v : kf.principal) prin.emplace_back(v);
                kv["position"] = std::move(pos);
                kv["target"] = std::move(tgt);
                kv["aim"] = kf.aim;
                if (!kf.aim) {
                    json::Array rot;
                    for (double v : kf.rotation) rot.emplace_back(v);
                    kv["rotation"] = std::move(rot);
                }
                kv["roll"] = kf.roll;
                kv["focal_mm"] = kf.focal_mm;
                if (std::abs(kf.fy_over_fx - 1.0) > 1e-6)
                    kv["fy_over_fx"] = kf.fy_over_fx;
                kv["principal"] = std::move(prin);
                if (kf.has_focus)
                    kv["focus"] = kf.focus_m;
                if (kf.own_optics) {
                    kv["lens"] = optics_lens_to_json(kf.optics);
                    kv["post"] = optics_post_to_json(kf.optics);
                }
                keys_arr.push_back(std::move(kv));
            }
            sh["keyframes"] = std::move(keys_arr);
        }
        if (!shot.imported_poses.empty()) {
            json::Array imp_arr;
            for (const auto& ip : shot.imported_poses) {
                json::Value iv;
                iv["at"] = ip.at;
                json::Array mat;
                for (double v : ip.c2w) mat.emplace_back(v);
                iv["c2w"] = std::move(mat);
                if (ip.has_intrinsics) {
                    json::Array intr;
                    intr.emplace_back(ip.fx);
                    intr.emplace_back(ip.fy);
                    intr.emplace_back(ip.cx);
                    intr.emplace_back(ip.cy);
                    iv["intrinsics"] = std::move(intr);
                }
                imp_arr.push_back(std::move(iv));
            }
            sh["imported_poses"] = std::move(imp_arr);
            if (shot.intrinsics_size[0] > 0 && shot.intrinsics_size[1] > 0) {
                json::Array isz;
                isz.emplace_back(shot.intrinsics_size[0]);
                isz.emplace_back(shot.intrinsics_size[1]);
                sh["intrinsics_size"] = std::move(isz);
            }
        }

        sh["lens"] = optics_lens_to_json(shot.optics);
        sh["post"] = optics_post_to_json(shot.optics);

        {
            json::Value mb;
            mb["shutter"] = shot.motion_blur.shutter;
            if (shot.motion_blur.has_edge_shutter)
                mb["edge_shutter"] = shot.motion_blur.edge_shutter;
            if (shot.motion_blur.edge_seconds >= 0.0)
                mb["edge_seconds"] = shot.motion_blur.edge_seconds;
            mb["edge_start"] = shot.motion_blur.edge_start;
            mb["edge_end"] = shot.motion_blur.edge_end;
            mb["samples"] = shot.motion_blur.samples;
            mb["dynamic"] = shot.motion_blur.dynamic;
            sh["motion_blur"] = std::move(mb);
        }
        if (shot.wave.enabled) {
            json::Value wv;
            wv["enabled"] = true;
            wv["start"] = shot.wave.start;
            wv["duration"] = shot.wave.duration;
            wv["reverse"] = shot.wave.reverse;
            if (shot.wave.has_center) {
                json::Array ctr;
                for (double c : shot.wave.center) ctr.emplace_back(c);
                wv["center"] = std::move(ctr);
            }
            if (shot.wave.radius > 0.0) wv["radius"] = shot.wave.radius;
            if (shot.wave.sphere_min > 0.0) wv["sphere_min"] = shot.wave.sphere_min;
            if (shot.wave.sphere_max > 0.0) wv["sphere_max"] = shot.wave.sphere_max;
            wv["overshoot"] = shot.wave.overshoot;
            wv["particles"] = shot.wave.particles;
            wv["particle_drift"] = shot.wave.particle_drift;
            sh["wave"] = std::move(wv);
        }
        if (shot.text3d.enabled) {
            json::Value t3;
            t3["enabled"] = true;
            t3["text"] = shot.text3d.text;
            t3["font"] = shot.text3d.font;
            t3["bold"] = shot.text3d.bold;
            if (shot.text3d.has_position) {
                json::Array pos;
                for (double c : shot.text3d.position) pos.emplace_back(c);
                t3["position"] = std::move(pos);
            }
            t3["depth_offset"] = shot.text3d.depth_offset;
            t3["horizontal_offset"] = shot.text3d.horizontal_offset;
            t3["vertical_offset"] = shot.text3d.vertical_offset;
            t3["face_camera"] = shot.text3d.face_camera;
            if (!shot.text3d.face_camera) {
                json::Array rot;
                for (double r : shot.text3d.rotation_deg) rot.emplace_back(r);
                t3["rotation_deg"] = std::move(rot);
            }
            if (shot.text3d.height_world > 0.0) t3["height_world"] = shot.text3d.height_world;
            {
                json::Array col, gcol;
                for (float c : shot.text3d.color) col.emplace_back(double(c));
                for (float c : shot.text3d.glow_color) gcol.emplace_back(double(c));
                t3["color"] = std::move(col);
                t3["glow_color"] = std::move(gcol);
            }
            t3["glow_strength"] = double(shot.text3d.glow_strength);
            t3["glow_radius"] = double(shot.text3d.glow_radius);
            t3["opacity"] = double(shot.text3d.opacity);
            t3["depth_test"] = shot.text3d.depth_test;
            t3["depth_feather"] = double(shot.text3d.depth_feather);
            t3["start"] = shot.text3d.start;
            if (shot.text3d.end > 0.0) t3["end"] = shot.text3d.end;
            const char* aname = "pop_up";
            if (shot.text3d.animation == Text3DAnimation::none) aname = "none";
            else if (shot.text3d.animation == Text3DAnimation::typewriter) aname = "typewriter";
            else if (shot.text3d.animation == Text3DAnimation::fade) aname = "fade";
            t3["animation"] = aname;
            t3["anim_duration"] = shot.text3d.anim_duration;
            t3["pop_animation"] = (shot.text3d.animation == Text3DAnimation::pop_up);
            t3["pop_duration"] = shot.text3d.anim_duration;
            sh["text3d"] = std::move(t3);
        }
        if (shot.transition.kind != TransitionKind::cut) {
            json::Value tr;
            tr["kind"] = transition_name(shot.transition.kind);
            if (shot.transition.frames > 0)
                tr["frames"] = shot.transition.frames;
            if (shot.transition.duration_seconds > 0.0)
                tr["duration"] = shot.transition.duration_seconds;
            if (shot.transition.kind == TransitionKind::wipe)
                tr["direction"] = wipe_direction_name(shot.transition.direction);
            if (shot.transition.kind == TransitionKind::mask)
                tr["file"] = relativize_path(base_dir, shot.transition.mask_file);
            if (shot.transition.kind == TransitionKind::morph) {
                json::Array lms;
                for (const auto& pair : shot.transition.landmarks) {
                    json::Array p, f, t;
                    f.emplace_back(pair.from[0]); f.emplace_back(pair.from[1]);
                    t.emplace_back(pair.to[0]); t.emplace_back(pair.to[1]);
                    p.push_back(std::move(f));
                    p.push_back(std::move(t));
                    lms.push_back(std::move(p));
                }
                tr["landmarks"] = std::move(lms);
            }
            sh["transition"] = std::move(tr);
        }
        shots_arr.push_back(std::move(sh));
    }
    root["shots"] = std::move(shots_arr);
    return root;
}

namespace {

EditProject parse_external_edit_json(const json::Value& root, const std::filesystem::path& base_dir) {
    EditProject p;
    p.version = root.at("version").as_int_or(1);
    const auto& out = root.at("output");
    p.output.width = out.at("width").as_int();
    p.output.height = out.at("height").as_int();
    p.output.aspect = detect_aspect(p.output.width, p.output.height);
    p.output.fps = out.at("fps").as_number_or(30.0);
    p.output.file = path_to_u8(resolve_path(base_dir, out.find("path") ? out.at("path").as_string_or() : "output.mp4"));
    const auto codec = out.find("codec") ? out.at("codec").as_string_or("h264") : "h264";
    p.output.encoder = (codec == "h265" || codec == "hevc") ? "libx265" : "libx264";

    const auto& sources = root.at("sources").as_array();
    for (std::size_t i = 0; i < sources.size(); ++i) {
        SceneSource s;
        s.id = "source_" + std::to_string(i);
        s.path = path_to_u8(resolve_path(base_dir, sources[i].at("path").as_string()));
        s.backend = SceneBackend::auto_detect;
        p.scenes.push_back(std::move(s));
    }

    CurveKind curve = CurveKind::pchip;
    if (const auto* mot = root.find("motion"); mot && mot->is_object()) {
        if (mot->find("curve") && mot->at("curve").as_string_or() == "linear")
            curve = CurveKind::linear;
    }

    const double total_end = root.find("end") ? root.at("end").as_number_or(0.0) : 0.0;
    const auto& raw_keys = root.at("keyframes").as_array();
    if (raw_keys.size() < 2)
        throw std::invalid_argument("A desktop render project requires at least two camera keyframes");

    struct GlobalKey {
        double time;
        EditKeyframe kf;
    };
    std::vector<GlobalKey> gkeys;
    gkeys.reserve(raw_keys.size());
    OpticsState running_optics{};
    for (std::size_t i = 0; i < raw_keys.size(); ++i) {
        const auto& rk = raw_keys[i];
        EditKeyframe kf{};
        const double t = rk.at("time").as_number();
        const auto& pos = rk.at("position").as_array();
        kf.position = {pos.at(0).as_number(), pos.at(1).as_number(), pos.at(2).as_number()};
        const auto& rot_gl = rk.at("rotation").as_array();
        const Mat3 r_gl = quat_to_mat3({
            rot_gl.at(0).as_number(), rot_gl.at(1).as_number(),
            rot_gl.at(2).as_number(), rot_gl.at(3).as_number()
        });
        // Convert OpenGL (+X right, +Y up, -Z forward) to OpenCV (+X right, +Y down, +Z forward)
        const Mat3 r_cv = {
            r_gl[0], -r_gl[1], -r_gl[2],
            r_gl[3], -r_gl[4], -r_gl[5],
            r_gl[6], -r_gl[7], -r_gl[8]
        };
        kf.aim = false;
        kf.rotation = mat3_to_quat(r_cv);
        kf.focal_mm = 36.0 * 0.8660254;
        if (const auto* lens = rk.find("lens"); lens && lens->is_object()) {
            const double focal_norm = lens->find("focal") ? lens->at("focal").as_number_or(0.8660254) : 0.8660254;
            kf.focal_mm = 36.0 * focal_norm;
            kf.fy_over_fx = lens->find("fy_over_fx") ? lens->at("fy_over_fx").as_number_or(1.0) : 1.0;
            kf.principal = {
                lens->find("principal_x") ? lens->at("principal_x").as_number_or(0.5) : 0.5,
                lens->find("principal_y") ? lens->at("principal_y").as_number_or(0.5) : 0.5
            };
            if (const auto* opt = lens->find("optics"); opt && opt->is_object()) {
                running_optics = optics_from_json(opt, nullptr);
                kf.own_optics = true;
                kf.optics = running_optics;
                if (!running_optics.auto_focus) {
                    kf.has_focus = true;
                    kf.focus_m = running_optics.parameter("focus_m");
                }
            }
        }
        const double focus_d = kf.has_focus ? kf.focus_m : 4.0;
        kf.target = {
            kf.position[0] + r_cv[2] * focus_d,
            kf.position[1] + r_cv[5] * focus_d,
            kf.position[2] + r_cv[8] * focus_d
        };
        gkeys.push_back({t, std::move(kf)});
    }
    const double timeline_end = total_end > 0.0 ? total_end : gkeys.back().time;

    auto eval_global_key = [&](double t) -> EditKeyframe {
        if (t <= gkeys.front().time) {
            auto k = gkeys.front().kf;
            k.at = 0.0;
            return k;
        }
        if (t >= gkeys.back().time) {
            auto k = gkeys.back().kf;
            k.at = 0.0;
            return k;
        }
        std::size_t hi = 1;
        while (hi + 1 < gkeys.size() && t > gkeys[hi].time)
            ++hi;
        const auto& a = gkeys[hi - 1];
        const auto& b = gkeys[hi];
        const double u = (t - a.time) / std::max(1e-9, b.time - a.time);
        EditKeyframe k = a.kf;
        for (int axis = 0; axis < 3; ++axis) {
            k.position[axis] = (1.0 - u) * a.kf.position[axis] + u * b.kf.position[axis];
            k.target[axis] = (1.0 - u) * a.kf.target[axis] + u * b.kf.target[axis];
        }
        // SLERP rotation
        auto qa = a.kf.rotation;
        auto qb = b.kf.rotation;
        double cos_th = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
        if (cos_th < 0.0) {
            for (double& c : qb) c = -c;
            cos_th = -cos_th;
        }
        double wa = 1.0 - u, wb = u;
        if (cos_th < 0.9995) {
            const double ang = std::acos(std::clamp(cos_th, -1.0, 1.0));
            wa = std::sin(wa * ang) / std::sin(ang);
            wb = std::sin(wb * ang) / std::sin(ang);
        }
        for (int i = 0; i < 4; ++i) k.rotation[i] = wa * qa[i] + wb * qb[i];
        k.focal_mm = (1.0 - u) * a.kf.focal_mm + u * b.kf.focal_mm;
        k.fy_over_fx = (1.0 - u) * a.kf.fy_over_fx + u * b.kf.fy_over_fx;
        k.principal[0] = (1.0 - u) * a.kf.principal[0] + u * b.kf.principal[0];
        k.principal[1] = (1.0 - u) * a.kf.principal[1] + u * b.kf.principal[1];
        if (a.kf.has_focus || b.kf.has_focus) {
            k.has_focus = true;
            k.focus_m = (1.0 - u) * a.kf.focus_m + u * b.kf.focus_m;
        }
        if (a.kf.own_optics || b.kf.own_optics) {
            k.own_optics = true;
            k.optics = interpolate_optics(a.kf.own_optics ? a.kf.optics : running_optics,
                                          b.kf.own_optics ? b.kf.optics : running_optics, u);
        }
        return k;
    };

    struct RawShot {
        double start;
        const json::Value* val;
    };
    std::vector<RawShot> rshots;
    if (const auto* sh_arr = root.find("shots"); sh_arr && sh_arr->is_array() && !sh_arr->as_array().empty()) {
        for (const auto& s : sh_arr->as_array())
            rshots.push_back({s.find("start") ? s.at("start").as_number_or(0.0) : 0.0, &s});
    } else {
        rshots.push_back({0.0, nullptr});
    }

    for (std::size_t si = 0; si < rshots.size(); ++si) {
        const double t0 = rshots[si].start;
        const double t1 = (si + 1 < rshots.size()) ? rshots[si + 1].start : timeline_end;
        EditShot shot;
        shot.duration = std::max(1.0 / p.output.fps, t1 - t0);
        shot.curve = curve;
        shot.ramp.camera_ramp = false; // Global timeline evaluates camera linearly in shot time
        int src_idx = 0;
        if (const auto* sv = rshots[si].val) {
            src_idx = sv->find("source") ? sv->at("source").as_int_or(0) : 0;
            if (const auto* tr = sv->find("transition"); tr && tr->is_string() && si > 0) {
                shot.transition.kind = parse_transition(tr->as_string());
                shot.transition.duration_seconds = sv->find("duration") ? sv->at("duration").as_number_or(0.0) : 0.0;
                if (shot.transition.duration_seconds > 0.0)
                    shot.transition.frames = std::max(2, static_cast<int>(std::llround(shot.transition.duration_seconds * p.output.fps)));
                if (shot.transition.kind == TransitionKind::morph) {
                    MorphLandmarkPair pair{};
                    if (const auto* mf = sv->find("morph_from"); mf && mf->is_array() && mf->as_array().size() == 2)
                        pair.from = {mf->as_array()[0].as_number(), mf->as_array()[1].as_number()};
                    if (const auto* mt = sv->find("morph_to"); mt && mt->is_array() && mt->as_array().size() == 2)
                        pair.to = {mt->as_array()[0].as_number(), mt->as_array()[1].as_number()};
                    shot.transition.landmarks.push_back(pair);
                }
            }
            if (const auto* st = sv->find("source_timing"); st && st->is_object()) {
                shot.source.remap = st->find("remap") ? st->at("remap").as_bool_or(true) : true;
                shot.source.start = st->find("start") ? st->at("start").as_number_or(0.0) : 0.0;
                shot.source.end = st->find("end") ? st->at("end").as_number_or(shot.source.start) : shot.source.start;
                shot.source.snap_capture = st->find("snap_capture") ? st->at("snap_capture").as_bool_or(true) : true;
                shot.ramp.edge_speed = st->find("edge_speed") ? st->at("edge_speed").as_number_or(1.0) : 1.0;
                shot.ramp.frames = st->find("edge_frames") ? st->at("edge_frames").as_int_or(5) : 5;
            }
        }
        src_idx = std::clamp(src_idx, 0, static_cast<int>(p.scenes.size()) - 1);
        shot.scene_id = p.scenes[src_idx].id;

        auto k_start = eval_global_key(t0);
        k_start.at = 0.0;
        shot.keyframes.push_back(k_start);
        for (const auto& gk : gkeys) {
            if (gk.time > t0 + 1e-6 && gk.time < t1 - 1e-6) {
                auto km = gk.kf;
                km.at = gk.time - t0;
                shot.keyframes.push_back(std::move(km));
            }
        }
        auto k_end = eval_global_key(t1);
        k_end.at = shot.duration;
        shot.keyframes.push_back(k_end);
        shot.optics = k_start.own_optics ? k_start.optics : running_optics;
        p.shots.push_back(std::move(shot));
    }
    for (auto& shot : p.shots)
        migrate_legacy_speed_ramp(shot.ramp, shot.duration, p.output.fps);
    return p;
}

EditProject parse_blitz_project_fallback(const json::Value& root, const std::filesystem::path& base_dir) {
    const std::string out_dir_raw = root.find("output") ? root.at("output").as_string_or() : "";
    const auto out_dir = resolve_path(base_dir, out_dir_raw);
    std::filesystem::path model_path = out_dir / "scene.ply";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(model_path, ec) && std::filesystem::is_regular_file(out_dir / "scene.blitz", ec))
        model_path = out_dir / "scene.blitz";
    const auto cams_path = out_dir / "cameras.json";

    auto p = make_default_edit_project(path_to_u8(model_path),
                                       std::filesystem::is_regular_file(cams_path, ec) ? path_to_u8(cams_path) : "");
    static constexpr SceneBackend kBlitzBackends[] = {
        SceneBackend::blitz_splat,
        SceneBackend::blitz_ray_global,
        SceneBackend::blitz_ray_sorted,
        SceneBackend::blitz_ellipsoid
    };
    int r_idx = 0;
    if (const auto* tr = root.find("training"); tr && tr->is_object() && tr->find("renderer_index"))
        r_idx = std::clamp(tr->at("renderer_index").as_int_or(0), 0, 3);
    if (const auto* rnd = root.find("render"); rnd && rnd->is_object()) {
        if (rnd->find("renderer_index"))
            r_idx = std::clamp(rnd->at("renderer_index").as_int_or(r_idx), 0, 3);
        if (const auto* cp = rnd->find("camera_path"); cp && cp->is_string()) {
            std::istringstream in(cp->as_string());
            std::string tag;
            int frames{}, count{};
            if ((in >> tag >> frames >> count) && tag == "BLITZ_PATH_1" && frames >= 2 && count >= 2) {
                std::vector<CameraSample> samples;
                for (int i = 0; i < count; ++i) {
                    int frame{};
                    Camera c{};
                    if (!(in >> frame >> c.width >> c.height >> c.fx >> c.fy >> c.cx >> c.cy))
                        break;
                    for (float& x : c.world_to_camera)
                        in >> x;
                    samples.push_back({c, float(frame - 1) / float(frames - 1)});
                }
                if (samples.size() >= 2) {
                    p.output.width = (samples[0].camera.width / 2) * 2;
                    p.output.height = (samples[0].camera.height / 2) * 2;
                    p.output.aspect = detect_aspect(p.output.width, p.output.height);
                    p.shots[0].duration = double(frames) / p.output.fps;
                    import_camera_samples(p, samples, 0);
                }
            }
        }
    }
    p.scenes[0].backend = kBlitzBackends[r_idx];
    for (auto& shot : p.shots)
        migrate_legacy_speed_ramp(shot.ramp, shot.duration, p.output.fps);
    return p;
}

SceneSource parse_scene_source_obj(std::string id, const json::Value& sv, const std::filesystem::path& base_dir) {
    SceneSource s;
    s.id = std::move(id);
    if (const auto* idv = sv.find("id"); idv && idv->is_string())
        s.id = idv->as_string();
    const std::string raw_path = sv.find("path") ? sv.at("path").as_string_or()
                               : (sv.find("checkpoint") ? sv.at("checkpoint").as_string_or() : "");
    s.path = path_to_u8(resolve_path(base_dir, raw_path));
    if (const auto* cam = sv.find("cameras"); cam && cam->is_string())
        s.cameras_path = path_to_u8(resolve_path(base_dir, cam->as_string()));
    if (const auto* b = sv.find("backend"); b && b->is_string())
        s.backend = parse_backend(b->as_string());
    if (const auto* sh = sv.find("sh_degree"); sh && sh->is_number())
        s.sh_degree = sh->as_int();
    if (const auto* mpu = sv.find("metres_per_unit"); mpu && mpu->is_number())
        s.metres_per_unit = mpu->as_number();
    if (const auto* bg = sv.find("background"); bg && bg->is_array() && bg->as_array().size() == 3) {
        for (int k = 0; k < 3; ++k)
            s.background[k] = static_cast<float>(bg->as_array()[k].as_number());
    }
    if (const auto* ct = sv.find("capture_times"); ct && ct->is_array()) {
        for (const auto& t : ct->as_array())
            s.capture_times.push_back(t.as_number());
    }
    if (const auto* ctf = sv.find("capture_times_file"); ctf && ctf->is_string())
        s.capture_times_file = path_to_u8(resolve_path(base_dir, ctf->as_string()));
    return s;
}

} // namespace

EditProject edit_project_from_json(const json::Value& root, const std::filesystem::path& base_dir) {
    if (!root.is_object())
        throw std::invalid_argument("Edit project root must be a JSON object");

    const std::string fmt = root.find("format") ? root.at("format").as_string_or() : "";
    if (fmt == "blitz_project") {
        if (const auto* ed = root.find("edit"); ed && ed->is_object()) {
            auto p = edit_project_from_json(*ed, base_dir);
            // If primary scene path was left empty, bind to the Blitz project's trained scene!
            if (!p.scenes.empty() && p.scenes[0].path.empty() && root.find("output")) {
                const auto out_dir = resolve_path(base_dir, root.at("output").as_string_or());
                p.scenes[0].path = path_to_u8(out_dir / "scene.ply");
                if (p.scenes[0].cameras_path.empty())
                    p.scenes[0].cameras_path = path_to_u8(out_dir / "cameras.json");
            }
            return p;
        }
        return parse_blitz_project_fallback(root, base_dir);
    }
    if (fmt == "blitz-render")
        return parse_external_edit_json(root, base_dir);

    EditProject p;
    p.version = root.find("version") ? root.at("version").as_int() : 1;
    if (const auto* ui = root.find("ui"); ui && ui->is_object()) {
        if (const auto* width = ui->find("inspector_width"); width && width->is_number())
            p.inspector_width = std::clamp(static_cast<float>(width->as_number()), 300.0f, 900.0f);
    }

    if (const auto* out = root.find("output"); out && out->is_object()) {
        p.output.width = out->at("width").as_int();
        p.output.height = out->at("height").as_int();
        if (const auto* asp = out->find("aspect"); asp && asp->is_string())
            p.output.aspect = parse_aspect(asp->as_string());
        else
            p.output.aspect = detect_aspect(p.output.width, p.output.height);
        if (const auto* pw = out->find("preview_width"); pw && pw->is_number())
            p.output.preview_width = pw->as_int();
        p.output.fps = out->at("fps").as_number();
        if (const auto* f = out->find("file"); f && f->is_string())
            p.output.file = path_to_u8(resolve_path(base_dir, f->as_string()));
        if (const auto* enc = out->find("encoder"); enc && enc->is_string())
            p.output.encoder = enc->as_string();
        if (const auto* crf = out->find("crf"); crf && crf->is_number())
            p.output.crf = crf->as_int();
        if (const auto* ica = out->find("include_camera_audio"); ica && ica->is_bool())
            p.output.include_camera_audio = ica->as_bool();
        if (const auto* af = out->find("audio_file"); af && af->is_string())
            p.output.audio_file = path_to_u8(resolve_path(base_dir, af->as_string()));
        if (const auto* as = out->find("audio_start"); as && as->is_number())
            p.output.audio_start = as->as_number();
        if (const auto* ag = out->find("audio_gain"); ag && ag->is_number())
            p.output.audio_gain = ag->as_number();
    }
    if (const auto* aud = root.find("audio"); aud && aud->is_object() && p.output.audio_file.empty()) {
        if (const auto* mus = aud->find("music"); mus && mus->is_string() && !mus->as_string().empty()) {
            p.output.audio_file = path_to_u8(resolve_path(base_dir, mus->as_string()));
            p.output.audio_gain = aud->find("music_gain") ? aud->at("music_gain").as_number_or(1.0) : 1.0;
        }
    }
    if (const auto* rt = root.find("runtime"); rt && rt->is_object()) {
        if (const auto* py = rt->find("python"); py && py->is_string() && !py->as_string().empty())
            p.runtime.python = path_to_u8(resolve_path(base_dir, py->as_string()));
        if (const auto* ff = rt->find("ffmpeg"); ff && ff->is_string() && !ff->as_string().empty())
            p.runtime.ffmpeg = (ff->as_string() == "ffmpeg") ? "ffmpeg" : path_to_u8(resolve_path(base_dir, ff->as_string()));
    }

    if (const auto* sc = root.find("scenes")) {
        if (sc->is_array()) {
            for (std::size_t i = 0; i < sc->as_array().size(); ++i)
                p.scenes.push_back(parse_scene_source_obj("scene_" + std::to_string(i), sc->as_array()[i], base_dir));
        } else if (sc->is_object()) {
            for (const auto& [k, v] : sc->as_object())
                p.scenes.push_back(parse_scene_source_obj(k, v, base_dir));
        }
    }

    if (const auto* shots_v = root.find("shots"); shots_v && shots_v->is_array()) {
        for (const auto& sv : shots_v->as_array()) {
            EditShot shot;
            shot.scene_id = sv.at("scene").as_string();
            shot.duration = sv.at("duration").as_number();
            if (const auto* sw = sv.find("sensor_width_mm"); sw && sw->is_number())
                shot.sensor_width_mm = sw->as_number();
            if (const auto* cv = sv.find("curve"); cv && cv->is_string())
                shot.curve = (cv->as_string() == "linear") ? CurveKind::linear : CurveKind::pchip;
            if (const auto* ct = sv.find("cut"); ct && ct->is_bool())
                shot.cut = ct->as_bool();
            if (const auto* up = sv.find("up"); up && up->is_array() && up->as_array().size() == 3)
                shot.up = {up->as_array()[0].as_number(), up->as_array()[1].as_number(), up->as_array()[2].as_number()};

            if (const auto* src = sv.find("source"); src && src->is_object()) {
                shot.source.remap = src->find("remap") ? src->at("remap").as_bool() : true;
                shot.source.start = src->find("start") ? src->at("start").as_number() : 0.0;
                shot.source.end = src->find("end") ? src->at("end").as_number() : shot.source.start;
                if (const auto* frz = src->find("freeze"); frz && frz->is_number()) {
                    shot.source.has_freeze = true;
                    shot.source.freeze_at = frz->as_number();
                } else if (const auto* frz_at = src->find("freeze_at"); frz_at && frz_at->is_number()) {
                    shot.source.has_freeze = true;
                    shot.source.freeze_at = frz_at->as_number();
                }
                if (const auto* tm = src->find("timing"); tm && tm->is_string()) {
                    if (tm->as_string() != "capture" && tm->as_string() != "continuous")
                        throw std::invalid_argument("Source timing must be capture or continuous");
                    shot.source.snap_capture = (tm->as_string() == "capture");
                } else if (const auto* sc_snap = src->find("snap_capture"); sc_snap && sc_snap->is_bool()) {
                    shot.source.snap_capture = sc_snap->as_bool();
                }
                if (const auto* sub = src->find("sample_subdivisions"))
                    shot.source.sample_subdivisions = sub->as_int();
            }

            if (const auto* rmp = sv.find("ramp"); rmp && rmp->is_object()) {
                if (const auto* es = rmp->find("edge_speed")) shot.ramp.edge_speed = es->as_number();
                if (const auto* fr = rmp->find("frames")) shot.ramp.frames = fr->as_int();
                if (const auto* sc = rmp->find("seconds")) {
                    shot.ramp.has_seconds = true;
                    shot.ramp.seconds = sc->as_number();
                }
                if (const auto* cr_in = rmp->find("camera_ramp"); cr_in && cr_in->is_bool())
                    shot.ramp.camera_ramp = cr_in->as_bool();
                if (const auto* points = rmp->find("points"); points && points->is_array()) {
                    for (const auto& raw : points->as_array()) {
                        if (!raw.is_object())
                            throw std::invalid_argument("Retime points must be objects");
                        SpeedPoint point{};
                        point.at = raw.at("at").as_number();
                        point.speed = raw.at("speed").as_number();
                        if (const auto* mode = raw.find("interpolation"); mode && mode->is_string())
                            point.interpolation = parse_retime_interpolation(mode->as_string());
                        shot.ramp.points.push_back(std::move(point));
                    }
                }
            }
            if (const auto* cr = sv.find("camera_ramp"); cr && cr->is_bool())
                shot.ramp.camera_ramp = cr->as_bool();
            migrate_legacy_speed_ramp(shot.ramp, shot.duration, p.output.fps);

            shot.optics = optics_from_json(sv.find("lens"), sv.find("post"));

            const json::Value* cam_sub = sv.find("camera");
            const json::Value* kfs = sv.find("keyframes");
            if (!kfs && cam_sub && cam_sub->is_object())
                kfs = cam_sub->find("keyframes");
            if (kfs && kfs->is_array()) {
                for (const auto& kv : kfs->as_array()) {
                    EditKeyframe kf{};
                    kf.at = kv.at("at").as_number();
                    const auto& pos = kv.at("position").as_array();
                    const auto& tgt = kv.at("target").as_array();
                    if (pos.size() != 3 || tgt.size() != 3)
                        throw std::invalid_argument("Keyframe position and target must have 3 components");
                    kf.position = {pos[0].as_number(), pos[1].as_number(), pos[2].as_number()};
                    kf.target = {tgt[0].as_number(), tgt[1].as_number(), tgt[2].as_number()};
                    kf.aim = kv.find("aim") ? kv.at("aim").as_bool() : true;
                    if (const auto* rot = kv.find("rotation"); rot && rot->is_array() && rot->as_array().size() == 4) {
                        kf.rotation = {
                            rot->as_array()[0].as_number(), rot->as_array()[1].as_number(),
                            rot->as_array()[2].as_number(), rot->as_array()[3].as_number()
                        };
                    }
                    if (const auto* rl = kv.find("roll")) kf.roll = rl->as_number();
                    if (const auto* fl = kv.find("focal_mm")) kf.focal_mm = fl->as_number();
                    if (const auto* fy = kv.find("fy_over_fx")) kf.fy_over_fx = fy->as_number();
                    if (const auto* pr = kv.find("principal"); pr && pr->is_array() && pr->as_array().size() == 2)
                        kf.principal = {pr->as_array()[0].as_number(), pr->as_array()[1].as_number()};
                    if (const auto* fc = kv.find("focus")) {
                        kf.has_focus = true;
                        kf.focus_m = fc->as_number();
                    }
                    if (kv.find("lens") || kv.find("post")) {
                        kf.own_optics = true;
                        kf.optics = optics_from_json(kv.find("lens"), kv.find("post"));
                    }
                    shot.keyframes.push_back(std::move(kf));
                }
            }

            if (const auto* imp = sv.find("imported_poses"); imp && imp->is_array()) {
                for (const auto& iv : imp->as_array()) {
                    ImportedPose ip{};
                    ip.at = iv.at("at").as_number();
                    if (const auto* c2w = iv.find("c2w"); c2w && c2w->is_array() && c2w->as_array().size() == 12) {
                        for (int k = 0; k < 12; ++k)
                            ip.c2w[k] = c2w->as_array()[k].as_number();
                    } else if (const auto* ps = iv.find("pose"); ps && ps->is_array()) {
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 4; ++c)
                                ip.c2w[r * 4 + c] = ps->as_array().at(r).as_array().at(c).as_number();
                    } else {
                        throw std::invalid_argument("Imported pose entry requires c2w or pose");
                    }
                    if (const auto* intr = iv.find("intrinsics"); intr && intr->is_array() && intr->as_array().size() == 4) {
                        ip.has_intrinsics = true;
                        ip.fx = intr->as_array()[0].as_number();
                        ip.fy = intr->as_array()[1].as_number();
                        ip.cx = intr->as_array()[2].as_number();
                        ip.cy = intr->as_array()[3].as_number();
                    } else if (const auto* km = iv.find("K"); km && km->is_array() && km->as_array().size() == 3) {
                        ip.has_intrinsics = true;
                        ip.fx = km->as_array()[0].as_array().at(0).as_number();
                        ip.cx = km->as_array()[0].as_array().at(2).as_number();
                        ip.fy = km->as_array()[1].as_array().at(1).as_number();
                        ip.cy = km->as_array()[1].as_array().at(2).as_number();
                    }
                    shot.imported_poses.push_back(ip);
                }
                if (const auto* isz = sv.find("intrinsics_size"); isz && isz->is_array() && isz->as_array().size() == 2)
                    shot.intrinsics_size = {isz->as_array()[0].as_int(), isz->as_array()[1].as_int()};
            }

            if (const auto* mb = sv.find("motion_blur"); mb && mb->is_object()) {
                if (const auto* sh = mb->find("shutter")) shot.motion_blur.shutter = sh->as_number();
                if (const auto* es = mb->find("edge_shutter")) {
                    shot.motion_blur.has_edge_shutter = true;
                    shot.motion_blur.edge_shutter = es->as_number();
                }
                if (const auto* ec = mb->find("edge_seconds")) shot.motion_blur.edge_seconds = ec->as_number();
                if (const auto* st = mb->find("edge_start")) shot.motion_blur.edge_start = st->as_bool();
                if (const auto* en = mb->find("edge_end")) shot.motion_blur.edge_end = en->as_bool();
                if (const auto* sm = mb->find("samples")) shot.motion_blur.samples = sm->as_int();
                if (const auto* dy = mb->find("dynamic")) {
                    if (!dy->is_bool())
                        throw std::invalid_argument("Dynamic shutter must be boolean");
                    shot.motion_blur.dynamic = dy->as_bool();
                }
            }

            if (const auto* wv = sv.find("wave"); wv && !wv->is_null()) {
                if (!wv->is_object())
                    throw std::invalid_argument("Wave settings must be an object");
                shot.wave.enabled = wv->find("enabled") ? wv->at("enabled").as_bool() : true;
                if (const auto* st = wv->find("start")) shot.wave.start = st->as_number();
                if (const auto* du = wv->find("duration")) shot.wave.duration = du->as_number();
                if (const auto* rv = wv->find("reverse")) {
                    if (!rv->is_bool())
                        throw std::invalid_argument("Wave reverse must be boolean");
                    shot.wave.reverse = rv->as_bool();
                }
                if (const auto* ct = wv->find("center"); ct && ct->is_array() && ct->as_array().size() == 3) {
                    shot.wave.has_center = true;
                    shot.wave.center = {
                        ct->as_array()[0].as_number(),
                        ct->as_array()[1].as_number(),
                        ct->as_array()[2].as_number()
                    };
                }
                if (const auto* rd = wv->find("radius")) shot.wave.radius = rd->as_number();
                if (const auto* smin = wv->find("sphere_min")) shot.wave.sphere_min = smin->as_number();
                if (const auto* smax = wv->find("sphere_max")) shot.wave.sphere_max = smax->as_number();
                if (const auto* ov = wv->find("overshoot")) shot.wave.overshoot = ov->as_number();
                if (const auto* pt = wv->find("particles")) shot.wave.particles = pt->as_number();
                if (const auto* pd = wv->find("particle_drift")) shot.wave.particle_drift = pd->as_number();
            }

            if (const auto* t3 = sv.find("text3d"); t3 && !t3->is_null()) {
                if (!t3->is_object())
                    throw std::invalid_argument("text3d settings must be an object");
                shot.text3d.enabled = t3->find("enabled") ? t3->at("enabled").as_bool() : true;
                if (const auto* tx = t3->find("text"); tx && tx->is_string()) shot.text3d.text = tx->as_string();
                if (const auto* fn = t3->find("font"); fn && fn->is_string()) shot.text3d.font = fn->as_string();
                if (const auto* bd = t3->find("bold"); bd && bd->is_bool()) shot.text3d.bold = bd->as_bool();
                if (const auto* ps = t3->find("position"); ps && ps->is_array() && ps->as_array().size() == 3) {
                    shot.text3d.has_position = true;
                    shot.text3d.position = {
                        ps->as_array()[0].as_number(),
                        ps->as_array()[1].as_number(),
                        ps->as_array()[2].as_number()
                    };
                }
                if (const auto* v = t3->find("depth_offset")) shot.text3d.depth_offset = v->as_number();
                if (const auto* v = t3->find("horizontal_offset")) shot.text3d.horizontal_offset = v->as_number();
                if (const auto* v = t3->find("vertical_offset")) shot.text3d.vertical_offset = v->as_number();
                if (const auto* v = t3->find("face_camera"); v && v->is_bool()) shot.text3d.face_camera = v->as_bool();
                if (const auto* rt = t3->find("rotation_deg"); rt && rt->is_array() && rt->as_array().size() == 3) {
                    shot.text3d.rotation_deg = {
                        rt->as_array()[0].as_number(),
                        rt->as_array()[1].as_number(),
                        rt->as_array()[2].as_number()
                    };
                }
                if (const auto* v = t3->find("height_world")) shot.text3d.height_world = v->as_number();
                if (const auto* cl = t3->find("color"); cl && cl->is_array() && cl->as_array().size() == 3) {
                    shot.text3d.color = {
                        float(cl->as_array()[0].as_number()),
                        float(cl->as_array()[1].as_number()),
                        float(cl->as_array()[2].as_number())
                    };
                }
                if (const auto* gc = t3->find("glow_color"); gc && gc->is_array() && gc->as_array().size() == 3) {
                    shot.text3d.glow_color = {
                        float(gc->as_array()[0].as_number()),
                        float(gc->as_array()[1].as_number()),
                        float(gc->as_array()[2].as_number())
                    };
                }
                if (const auto* v = t3->find("glow_strength")) shot.text3d.glow_strength = float(v->as_number());
                if (const auto* v = t3->find("glow_radius")) shot.text3d.glow_radius = float(v->as_number());
                if (const auto* v = t3->find("opacity")) shot.text3d.opacity = float(v->as_number());
                if (const auto* v = t3->find("depth_test"); v && v->is_bool()) shot.text3d.depth_test = v->as_bool();
                if (const auto* v = t3->find("depth_feather")) shot.text3d.depth_feather = float(v->as_number());
                if (const auto* v = t3->find("start")) shot.text3d.start = v->as_number();
                if (const auto* v = t3->find("end")) shot.text3d.end = v->as_number();
                if (const auto* v = t3->find("pop_animation"); v && v->is_bool()) {
                    shot.text3d.pop_animation = v->as_bool();
                    shot.text3d.animation = v->as_bool() ? Text3DAnimation::pop_up : Text3DAnimation::none;
                }
                if (const auto* v = t3->find("pop_duration")) {
                    shot.text3d.pop_duration = v->as_number();
                    shot.text3d.anim_duration = v->as_number();
                }
                if (const auto* v = t3->find("animation"); v && v->is_string()) {
                    const auto& s = v->as_string();
                    if (s == "none") shot.text3d.animation = Text3DAnimation::none;
                    else if (s == "typewriter") shot.text3d.animation = Text3DAnimation::typewriter;
                    else if (s == "fade") shot.text3d.animation = Text3DAnimation::fade;
                    else shot.text3d.animation = Text3DAnimation::pop_up;
                }
                if (const auto* v = t3->find("anim_duration")) shot.text3d.anim_duration = v->as_number();
            }

            if (const auto* tr = sv.find("transition"); tr && !tr->is_null()) {
                if (!tr->is_object())
                    throw std::invalid_argument("Transition must be an object");
                const json::Value* kind_v = tr->find("kind");
                if (!kind_v) kind_v = tr->find("type");
                if (!kind_v || !kind_v->is_string())
                    throw std::invalid_argument("Transition requires kind or type");
                shot.transition.kind = parse_transition(kind_v->as_string());
                if (const auto* fr = tr->find("frames")) {
                    const double fn = fr->as_number();
                    if (std::abs(fn - std::round(fn)) > 1e-6)
                        throw std::invalid_argument("Transition frames must be an integer");
                    shot.transition.frames = static_cast<int>(std::llround(fn));
                }
                if (const auto* du = tr->find("duration"))
                    shot.transition.duration_seconds = du->as_number();
                else if (const auto* ds = tr->find("duration_seconds"))
                    shot.transition.duration_seconds = ds->as_number();
                if (const auto* dir = tr->find("direction"))
                    shot.transition.direction = parse_wipe_direction(dir->as_string());
                if (const auto* fl = tr->find("file"))
                    shot.transition.mask_file = path_to_u8(resolve_path(base_dir, fl->as_string()));
                else if (const auto* mf = tr->find("mask_file"))
                    shot.transition.mask_file = path_to_u8(resolve_path(base_dir, mf->as_string()));
                if (const auto* lms = tr->find("landmarks"); lms && lms->is_array()) {
                    for (const auto& pair_v : lms->as_array()) {
                        const json::Value* a = nullptr;
                        const json::Value* b = nullptr;
                        if (pair_v.is_array() && pair_v.as_array().size() == 2) {
                            a = &pair_v.as_array()[0];
                            b = &pair_v.as_array()[1];
                        } else if (pair_v.is_object() && pair_v.find("from") && pair_v.find("to")) {
                            a = pair_v.find("from");
                            b = pair_v.find("to");
                        } else {
                            throw std::invalid_argument("Each morph landmark must be [[out_x, out_y], [in_x, in_y]] or {from, to}");
                        }
                        if (!a->is_array() || a->as_array().size() != 2 || a->as_array()[0].is_bool() || a->as_array()[1].is_bool() ||
                            !b->is_array() || b->as_array().size() != 2 || b->as_array()[0].is_bool() || b->as_array()[1].is_bool())
                            throw std::invalid_argument("Each morph landmark must be two normalized [x, y] positions");
                        MorphLandmarkPair pair{};
                        pair.from = {a->as_array()[0].as_number(), a->as_array()[1].as_number()};
                        pair.to = {b->as_array()[0].as_number(), b->as_array()[1].as_number()};
                        shot.transition.landmarks.push_back(pair);
                    }
                }
            }
            p.shots.push_back(std::move(shot));
        }
    }
    return p;
}

EditProject load_edit_project_file(const std::filesystem::path& file) {
    const auto abs_file = std::filesystem::absolute(file);
    const auto doc = read_json_file(abs_file);
    return edit_project_from_json(doc, abs_file.parent_path());
}

void save_edit_project_file(const std::filesystem::path& file, const EditProject& project) {
    const auto abs_file = std::filesystem::absolute(file);
    const auto base_dir = abs_file.parent_path();
    std::filesystem::create_directories(base_dir);

    json::Value root_to_write;
    std::error_code ec;
    if (std::filesystem::is_regular_file(abs_file, ec)) {
        try {
            auto existing = read_json_file(abs_file);
            if (existing.is_object() && existing.find("format") &&
                existing.at("format").as_string_or() == "blitz_project") {
                existing["edit"] = edit_project_to_json(project, base_dir);
                root_to_write = std::move(existing);
            }
        } catch (...) {}
    }
    if (root_to_write.is_null()) {
        if (abs_file.extension() == ".blitz") {
            root_to_write["format"] = "blitz_project";
            root_to_write["version"] = 1;
            root_to_write["steps"] = 30000;
            root_to_write["cap"] = 5000000;
            root_to_write["view"] = 0;
            root_to_write["stage"] = 4;
            root_to_write["edit"] = edit_project_to_json(project, base_dir);
        } else {
            root_to_write = edit_project_to_json(project, base_dir);
        }
    }

    const auto pending = std::filesystem::path(abs_file.wstring() + L".pending");
    {
        std::ofstream out(pending, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        json::dump(out, root_to_write, 2);
        out.put('\n');
    }
    std::filesystem::rename(pending, abs_file);
}

} // namespace blitz::effects
