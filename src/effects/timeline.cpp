#include "effects/timeline.hpp"

#include <algorithm>
#include <cmath>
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

Mat3 mul3(const Mat3& a, const Mat3& b) {
    Mat3 out{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                             a[r * 3 + 1] * b[1 * 3 + c] +
                             a[r * 3 + 2] * b[2 * 3 + c];
    return out;
}

Mat3 quat_to_mat3(const std::array<double, 4>& q_in) {
    const double len = std::sqrt(q_in[0] * q_in[0] + q_in[1] * q_in[1] +
                                 q_in[2] * q_in[2] + q_in[3] * q_in[3]);
    if (!std::isfinite(len) || len < 1e-9)
        return {1, 0, 0, 0, 1, 0, 0, 0, 1};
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
        for (double& c : q) c /= len;
    return q;
}

std::array<double, 4> slerp_quat(std::array<double, 4> a, std::array<double, 4> b, double u) {
    u = std::clamp(u, 0.0, 1.0);
    double cos_th = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (cos_th < 0.0) {
        for (double& c : b) c = -c;
        cos_th = -cos_th;
    }
    double wa = 1.0 - u, wb = u;
    if (cos_th < 0.9995) {
        const double ang = std::acos(std::clamp(cos_th, -1.0, 1.0));
        const double sin_a = std::sin(ang);
        wa = std::sin(wa * ang) / sin_a;
        wb = std::sin(wb * ang) / sin_a;
    }
    std::array<double, 4> out{};
    for (int i = 0; i < 4; ++i)
        out[i] = wa * a[i] + wb * b[i];
    const double len = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
    if (len > 1e-12)
        for (double& c : out) c /= len;
    return out;
}

double pchip_end_slope(double h1, double h2, double del1, double del2) {
    double d = ((2.0 * h1 + h2) * del1 - h1 * del2) / (h1 + h2);
    if (d * del1 <= 0.0)
        return 0.0;
    if (del1 * del2 < 0.0 && std::abs(d) > std::abs(3.0 * del1))
        return 3.0 * del1;
    return d;
}

double eval_pchip_1d(const std::vector<double>& ts, const std::vector<double>& ys,
                     double t, CurveKind kind) {
    const std::size_t n = ts.size();
    if (n == 0) return 0.0;
    if (n == 1 || t <= ts.front()) return ys.front();
    if (t >= ts.back()) return ys.back();

    std::size_t k = 0;
    while (k + 2 < n && t > ts[k + 1])
        ++k;
    const double h = ts[k + 1] - ts[k];
    if (h <= 1e-12) return ys[k];
    const double s = std::clamp((t - ts[k]) / h, 0.0, 1.0);
    if (kind == CurveKind::linear || n == 2)
        return (1.0 - s) * ys[k] + s * ys[k + 1];

    std::vector<double> hs(n - 1), deltas(n - 1);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        hs[i] = ts[i + 1] - ts[i];
        deltas[i] = (ys[i + 1] - ys[i]) / std::max(1e-12, hs[i]);
    }
    std::vector<double> d(n, 0.0);
    d[0] = pchip_end_slope(hs[0], hs[1], deltas[0], deltas[1]);
    d[n - 1] = pchip_end_slope(hs[n - 2], hs[n - 3], deltas[n - 2], deltas[n - 3]);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        if (deltas[i - 1] * deltas[i] > 0.0) {
            const double w1 = 2.0 * hs[i] + hs[i - 1];
            const double w2 = hs[i] + 2.0 * hs[i - 1];
            d[i] = (w1 + w2) / (w1 / deltas[i - 1] + w2 / deltas[i]);
        }
    }
    const double one_m_s = 1.0 - s;
    const double h00 = (1.0 + 2.0 * s) * one_m_s * one_m_s;
    const double h10 = s * one_m_s * one_m_s;
    const double h01 = s * s * (3.0 - 2.0 * s);
    const double h11 = s * s * (s - 1.0);
    return h00 * ys[k] + h10 * hs[k] * d[k] + h01 * ys[k + 1] + h11 * hs[k] * d[k + 1];
}

double smoothstep01(double x) {
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

double retime_segment_integral(double span, double from, double to,
                               RetimeInterpolation mode, double u) {
    u = std::clamp(u, 0.0, 1.0);
    if (mode == RetimeInterpolation::linear)
        return span * (from * u + 0.5 * (to - from) * u * u);
    const double u3 = u * u * u;
    return span * (from * u + (to - from) * (u3 - 0.5 * u3 * u));
}

} // namespace

AutofocusController::AutofocusController(double initial_focus_m)
    : initialized_(std::isfinite(initial_focus_m) && initial_focus_m > 0.0),
      focus_m_(initialized_ ? initial_focus_m : 4.0) {
}

void AutofocusController::reset() {
    initialized_ = false;
}

double AutofocusController::update(std::optional<double> sampled_depth_m, double fallback_m,
                                   const OpticsState& optics) {
    double candidate = sampled_depth_m && std::isfinite(*sampled_depth_m) &&
                               *sampled_depth_m >= optics.autofocus_min_m &&
                               *sampled_depth_m <= optics.autofocus_max_m
        ? *sampled_depth_m : fallback_m;
    candidate = std::clamp(candidate,
        static_cast<double>(optics.autofocus_min_m),
        static_cast<double>(optics.autofocus_max_m));
    if (!initialized_) {
        focus_m_ = candidate;
        initialized_ = true;
        return focus_m_;
    }
    const double hysteresis = std::max(0.002, focus_m_ * 0.015);
    if (std::abs(candidate - focus_m_) <= hysteresis)
        return focus_m_;
    const double alpha = 1.0 - std::clamp(
        static_cast<double>(optics.autofocus_smoothing), 0.0, 1.0);
    focus_m_ += (candidate - focus_m_) * alpha;
    return focus_m_;
}

double AutofocusController::update_diopters(std::optional<double> sampled_depth_m,
                                            double fallback_m,
                                            const OpticsState& optics) {
    const double min_m = std::max(1e-4, static_cast<double>(optics.autofocus_min_m));
    const double max_m = std::max(min_m, static_cast<double>(optics.autofocus_max_m));
    const bool valid_sample = sampled_depth_m && std::isfinite(*sampled_depth_m) &&
                              *sampled_depth_m >= min_m && *sampled_depth_m <= max_m;
    double candidate = valid_sample
        ? *sampled_depth_m
        : (initialized_ && std::isfinite(focus_m_) && focus_m_ > 0.0 ? focus_m_ : fallback_m);
    candidate = std::clamp(std::isfinite(candidate) && candidate > 0.0 ? candidate : min_m, min_m, max_m);
    if (!initialized_ || !std::isfinite(focus_m_) || focus_m_ <= 0.0) {
        focus_m_ = candidate;
        initialized_ = true;
        return focus_m_;
    }
    if (std::abs(candidate - focus_m_) <= std::max(0.0015, focus_m_ * 0.012))
        return focus_m_;
    const double alpha = 1.0 - std::clamp(static_cast<double>(optics.autofocus_smoothing), 0.0, 0.98);
    const double d_cur = 1.0 / focus_m_;
    const double d_cand = 1.0 / candidate;
    const double d_next = d_cur + (d_cand - d_cur) * alpha;
    focus_m_ = std::clamp(1.0 / std::max(1e-6, d_next), min_m, max_m);
    return focus_m_;
}

double focal_length_to_vertical_fov(double focal_mm, double sensor_width_mm,
                                    int width, int height) {
    if (!std::isfinite(focal_mm) || focal_mm <= 0.0 ||
        !std::isfinite(sensor_width_mm) || sensor_width_mm <= 0.0 ||
        width <= 0 || height <= 0)
        throw std::invalid_argument("Focal length, sensor width, and image dimensions must be positive");
    const double sensor_height = sensor_width_mm * static_cast<double>(height) / width;
    return 2.0 * std::atan(sensor_height / (2.0 * focal_mm)) * 180.0 / kPi;
}

double vertical_fov_to_focal_length(double fov_degrees, double sensor_width_mm,
                                    int width, int height) {
    if (!std::isfinite(fov_degrees) || fov_degrees <= 0.0 || fov_degrees >= 180.0 ||
        !std::isfinite(sensor_width_mm) || sensor_width_mm <= 0.0 ||
        width <= 0 || height <= 0)
        throw std::invalid_argument("FOV must be in (0, 180) and sensor dimensions must be positive");
    const double sensor_height = sensor_width_mm * static_cast<double>(height) / width;
    return sensor_height / (2.0 * std::tan(fov_degrees * kPi / 360.0));
}

double estimate_rig_subject_depth(const std::vector<CameraSample>& cameras) {
    if (cameras.empty())
        return 1.0;
    const std::size_t stride = std::max<std::size_t>(1, cameras.size() / 32);
    std::vector<const Camera*> sampled;
    sampled.reserve(32);
    for (std::size_t i = 0; i < cameras.size() && sampled.size() < 32; i += stride)
        sampled.push_back(&cameras[i].camera);

    std::vector<double> rig_depths;
    rig_depths.reserve(sampled.size());
    for (const Camera* cam : sampled) {
        const auto* m = cam->world_to_camera;
        std::vector<double> pair_depths;
        for (const Camera* other : sampled) {
            if (other == cam)
                continue;
            const auto* n = other->world_to_camera;
            const double dot = double(m[8]) * n[8] + double(m[9]) * n[9] + double(m[10]) * n[10];
            if (1.0 - dot * dot < 0.005)
                continue;
            double a = 0.0, b = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double delta = double(m[k]) * m[3] + double(m[4 + k]) * m[7] + double(m[8 + k]) * m[11]
                                   - double(n[k]) * n[3] - double(n[4 + k]) * n[7] - double(n[8 + k]) * n[11];
                a += delta * m[8 + k];
                b += delta * n[8 + k];
            }
            const double depth = (a - dot * b) / (1.0 - dot * dot);
            if (std::isfinite(depth) && depth > 0.02 && depth * dot - b > 0.02)
                pair_depths.push_back(depth);
        }
        if (!pair_depths.empty()) {
            auto mid = pair_depths.begin() + pair_depths.size() / 2;
            std::nth_element(pair_depths.begin(), mid, pair_depths.end());
            rig_depths.push_back(*mid);
        } else if (std::isfinite(m[11]) && m[11] > 0.05f) {
            rig_depths.push_back(double(m[11]));
        }
    }
    if (rig_depths.empty())
        return 2.0;
    auto mid = rig_depths.begin() + rig_depths.size() / 2;
    std::nth_element(rig_depths.begin(), mid, rig_depths.end());
    return std::clamp(*mid, 0.05, 10000.0);
}

double ramp_progress(double local_time, double duration, double fps, const SpeedRamp& ramp) {
    if (duration <= 0.0)
        return 0.0;
    SpeedRamp migrated = ramp;
    migrate_legacy_speed_ramp(migrated, duration, fps);
    const auto& points = migrated.points;
    if (points.size() < 2)
        return std::clamp(local_time / duration, 0.0, 1.0);

    auto total_speed = [&](double x) {
        const double xn = std::clamp(x / duration, 0.0, 1.0);
        double total = 0.0;
        for (std::size_t i = 0; i + 1 < points.size(); ++i) {
            const double span = points[i + 1].at - points[i].at;
            if (span <= 0.0)
                continue;
            const double u = std::clamp((xn - points[i].at) / span, 0.0, 1.0);
            total += retime_segment_integral(
                span, points[i].speed, points[i + 1].speed, points[i].interpolation, u);
            if (xn <= points[i + 1].at)
                break;
        }
        return total;
    };

    const double full = total_speed(duration);
    if (std::abs(full) < 1e-12)
        return 0.0;
    const double value = total_speed(std::clamp(local_time, 0.0, duration)) / std::abs(full);
    return std::clamp(full < 0.0 ? 1.0 + value : value, 0.0, 1.0);
}

double shutter_frames_at(const EditShot& shot, double local_time, double fps) {
    const auto& blur = shot.motion_blur;
    const double base = blur.shutter;
    const double peak = blur.has_edge_shutter ? blur.edge_shutter : base;
    const double edge_raw = (blur.edge_seconds >= 0.0)
        ? blur.edge_seconds
        : (shot.ramp.has_seconds ? shot.ramp.seconds : (double(shot.ramp.frames) / std::max(1.0, fps)));
    if (!std::isfinite(base) || !std::isfinite(peak) || !std::isfinite(edge_raw) ||
        base < 0.0 || peak < 0.0 || edge_raw < 0.0)
        throw std::invalid_argument("Shutter settings must be finite and nonnegative");
    const double edge = std::min(edge_raw, shot.duration * 0.5);
    if (peak == base || edge <= 0.0)
        return base;
    const double start_act = blur.edge_start ? (1.0 - smoothstep01(local_time / edge)) : 0.0;
    const double end_act = blur.edge_end ? smoothstep01((local_time - (shot.duration - edge)) / edge) : 0.0;
    const double activity = std::max(start_act, end_act);
    return base + (peak - base) * activity;
}

std::optional<EvaluatedWave> evaluate_wave(const WaveSpec& config,
                                           const std::array<double, 3>& camera_target,
                                           double focus_m,
                                           double local_time) {
    if (!config.enabled)
        return std::nullopt;
    if (!std::isfinite(config.duration) || config.duration <= 0.0 || !std::isfinite(config.start))
        throw std::invalid_argument("Wave start and positive duration must be finite");
    const double elapsed = local_time - config.start;
    if ((config.reverse && elapsed < 0.0) || (!config.reverse && elapsed >= config.duration))
        return std::nullopt;
    const auto center = config.has_center ? config.center : camera_target;
    for (double c : center)
        if (!std::isfinite(c))
            throw std::invalid_argument("Wave requires a finite 3D center or camera target");
    const double depth = std::max(1e-4, focus_m);
    const double radius = config.radius > 0.0 ? config.radius : depth * 0.6;
    const double smin = config.sphere_min > 0.0 ? config.sphere_min : depth * 0.00055;
    const double smax = config.sphere_max > 0.0 ? config.sphere_max : depth * 0.0018;
    if (!(radius > 0.0) || !(0.0 < smin && smin <= smax) || config.overshoot < 0.0)
        throw std::invalid_argument("Invalid wave radius, sphere limits, or overshoot");
    if (config.particles < 0.0 || config.particles > 1.0 ||
        config.particle_drift < 0.0 || config.particle_drift > 1.0)
        throw std::invalid_argument("Wave particles and particle_drift must be in [0, 1]");

    EvaluatedWave out{};
    out.center = {float(center[0]), float(center[1]), float(center[2])};
    out.radius = static_cast<float>(radius);
    out.age = static_cast<float>((config.reverse ? (config.duration - elapsed) : elapsed) * (0.32 / config.duration));
    out.sphere_min = static_cast<float>(smin);
    out.sphere_max = static_cast<float>(smax);
    out.overshoot = static_cast<float>(config.overshoot);
    out.particles = static_cast<float>(config.particles);
    out.particle_drift = static_cast<float>(config.particle_drift);
    return out;
}

FrameState evaluate_shot_frame(const EditProject& project,
                               const EditShot& shot,
                               const std::vector<double>& capture_times,
                               double local_time,
                               int render_width,
                               int render_height) {
    if (shot.keyframes.empty())
        throw std::invalid_argument("Shot requires a camera keyframe");
    if (capture_times.empty())
        throw std::invalid_argument("Scene capture timestamps must be nonempty");

    const double fps = project.output.fps;
    const int w = render_width > 0 ? render_width : project.output.width;
    const int h = render_height > 0 ? render_height : project.output.height;
    const double u = ramp_progress(local_time, shot.duration, fps, shot.ramp);
    const double ct = u * shot.duration;

    std::vector<double> ts;
    ts.reserve(shot.keyframes.size());
    std::vector<double> px, py, pz, tx, ty, tz, focals, fy_ratios, cx_norm, cy_norm, focuses;
    bool any_explicit_focus = false;
    for (const auto& k : shot.keyframes) {
        ts.push_back(k.at);
        px.push_back(k.position[0]); py.push_back(k.position[1]); pz.push_back(k.position[2]);
        tx.push_back(k.target[0]);   ty.push_back(k.target[1]);   tz.push_back(k.target[2]);
        focals.push_back(k.focal_mm);
        fy_ratios.push_back(k.fy_over_fx);
        cx_norm.push_back(k.principal[0]);
        cy_norm.push_back(k.principal[1]);
        const Vec3 d = {k.target[0] - k.position[0], k.target[1] - k.position[1], k.target[2] - k.position[2]};
        focuses.push_back(k.has_focus ? k.focus_m : norm3(d));
        any_explicit_focus = any_explicit_focus || k.has_focus;
    }

    const double t_clamped = std::clamp(ct, ts.front(), ts.back());
    const Vec3 pos = {
        eval_pchip_1d(ts, px, t_clamped, shot.curve),
        eval_pchip_1d(ts, py, t_clamped, shot.curve),
        eval_pchip_1d(ts, pz, t_clamped, shot.curve)
    };
    const Vec3 target = {
        eval_pchip_1d(ts, tx, t_clamped, shot.curve),
        eval_pchip_1d(ts, ty, t_clamped, shot.curve),
        eval_pchip_1d(ts, tz, t_clamped, shot.curve)
    };
    double focal_mm = eval_pchip_1d(ts, focals, t_clamped, shot.curve);
    const double fy_ratio = eval_pchip_1d(ts, fy_ratios, t_clamped, shot.curve);
    const double pr_x = eval_pchip_1d(ts, cx_norm, t_clamped, shot.curve);
    const double pr_y = eval_pchip_1d(ts, cy_norm, t_clamped, shot.curve);
    const Vec3 aim_vec = {target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]};
    const double focus_m = std::max(1e-5, any_explicit_focus
        ? eval_pchip_1d(ts, focuses, t_clamped, shot.curve)
        : norm3(aim_vec));

    auto orientation_at = [&](const EditKeyframe& key) {
        if (!key.aim)
            return key.rotation;
        const Vec3 aim = {
            key.target[0] - key.position[0],
            key.target[1] - key.position[1],
            key.target[2] - key.position[2]
        };
        const double flen = std::max(norm3(aim), 1e-9);
        const Vec3 forward = {aim[0] / flen, aim[1] / flen, aim[2] / flen};
        Vec3 right = cross3(forward, shot.up);
        const double rlen = norm3(right);
        if (rlen < 1e-6)
            throw std::invalid_argument("Camera target is parallel to up vector");
        right = {right[0] / rlen, right[1] / rlen, right[2] / rlen};
        const Vec3 down = cross3(forward, right);
        const Mat3 base_rot = {
            right[0], down[0], forward[0],
            right[1], down[1], forward[1],
            right[2], down[2], forward[2]
        };
        const double roll_rad = key.roll * kPi / 180.0;
        const double cr = std::cos(roll_rad), sr = std::sin(roll_rad);
        const Mat3 roll_rot = {
            cr, -sr, 0.0,
            sr,  cr, 0.0,
            0.0, 0.0, 1.0
        };
        return mat3_to_quat(mul3(base_rot, roll_rot));
    };
    std::array<double, 4> orientation = orientation_at(shot.keyframes.front());
    if (shot.keyframes.size() > 1) {
        std::size_t ki = 0;
        while (ki + 2 < ts.size() && t_clamped > ts[ki + 1])
            ++ki;
        const double seg_u = (t_clamped - ts[ki]) /
                              std::max(1e-12, ts[ki + 1] - ts[ki]);
        orientation = slerp_quat(
            orientation_at(shot.keyframes[ki]),
            orientation_at(shot.keyframes[ki + 1]), seg_u);
    }
    Mat3 rot = quat_to_mat3(orientation);

    double fx = focal_mm / shot.sensor_width_mm * w;
    double fy = fx * fy_ratio;
    double cx = pr_x * w;
    double cy = pr_y * h;

    std::array<double, 12> c2w = {
        rot[0], rot[1], rot[2], pos[0],
        rot[3], rot[4], rot[5], pos[1],
        rot[6], rot[7], rot[8], pos[2]
    };

    if (shot.imported_poses.size() >= 2) {
        std::vector<double> its;
        std::vector<double> ipx, ipy, ipz, ifx, ify, icx, icy;
        bool all_have_k = true;
        its.reserve(shot.imported_poses.size());
        for (const auto& ip : shot.imported_poses) {
            its.push_back(ip.at);
            ipx.push_back(ip.c2w[3]); ipy.push_back(ip.c2w[7]); ipz.push_back(ip.c2w[11]);
            all_have_k = all_have_k && ip.has_intrinsics;
            if (ip.has_intrinsics) {
                ifx.push_back(ip.fx); ify.push_back(ip.fy);
                icx.push_back(ip.cx); icy.push_back(ip.cy);
            }
        }
        const double tc = std::clamp(ct, its.front(), its.back());
        std::size_t ki = 0;
        while (ki + 2 < its.size() && tc > its[ki + 1])
            ++ki;
        const double seg_u = (tc - its[ki]) / std::max(1e-12, its[ki + 1] - its[ki]);
        const auto& pa = shot.imported_poses[ki];
        const auto& pb = shot.imported_poses[ki + 1];
        const auto qa = mat3_to_quat({pa.c2w[0], pa.c2w[1], pa.c2w[2], pa.c2w[4], pa.c2w[5], pa.c2w[6], pa.c2w[8], pa.c2w[9], pa.c2w[10]});
        const auto qb = mat3_to_quat({pb.c2w[0], pb.c2w[1], pb.c2w[2], pb.c2w[4], pb.c2w[5], pb.c2w[6], pb.c2w[8], pb.c2w[9], pb.c2w[10]});
        const Mat3 irot = quat_to_mat3(slerp_quat(qa, qb, seg_u));
        const Vec3 ipos = {
            eval_pchip_1d(its, ipx, tc, CurveKind::pchip),
            eval_pchip_1d(its, ipy, tc, CurveKind::pchip),
            eval_pchip_1d(its, ipz, tc, CurveKind::pchip)
        };
        c2w = {
            irot[0], irot[1], irot[2], ipos[0],
            irot[3], irot[4], irot[5], ipos[1],
            irot[6], irot[7], irot[8], ipos[2]
        };
        if (all_have_k) {
            const double src_w = shot.intrinsics_size[0] > 0 ? shot.intrinsics_size[0] : project.output.width;
            const double src_h = shot.intrinsics_size[1] > 0 ? shot.intrinsics_size[1] : project.output.height;
            fx = eval_pchip_1d(its, ifx, tc, CurveKind::pchip) * (w / src_w);
            fy = eval_pchip_1d(its, ify, tc, CurveKind::pchip) * (h / src_h);
            cx = eval_pchip_1d(its, icx, tc, CurveKind::pchip) * (w / src_w);
            cy = eval_pchip_1d(its, icy, tc, CurveKind::pchip) * (h / src_h);
            focal_mm = fx / w * shot.sensor_width_mm;
        }
    }

    // Evaluate source time and optional capture-timestamp snapping
    const double t_min = *std::min_element(capture_times.begin(), capture_times.end());
    const double t_max = *std::max_element(capture_times.begin(), capture_times.end());
    double raw_source_t = 0.0;
    if (shot.source.has_freeze) {
        raw_source_t = shot.source.freeze_at;
    } else if (shot.source.remap) {
        raw_source_t = shot.source.start + (shot.source.end - shot.source.start) * u;
    } else {
        raw_source_t = t_min + (t_max - t_min) * u;
    }

    double stamp = std::clamp(raw_source_t, t_min, t_max);
    if (shot.source.snap_capture) {
        const int div = std::max(1, shot.source.sample_subdivisions);
        if (div == 1 || capture_times.size() < 2) {
            auto best = std::min_element(capture_times.begin(), capture_times.end(),
                [raw_source_t](double a, double b) {
                    return std::abs(a - raw_source_t) < std::abs(b - raw_source_t);
                });
            stamp = *best;
        } else {
            std::vector<double> sorted = capture_times;
            if (!std::is_sorted(sorted.begin(), sorted.end()))
                std::sort(sorted.begin(), sorted.end());
            if (raw_source_t <= sorted.front()) {
                stamp = sorted.front();
            } else if (raw_source_t >= sorted.back()) {
                stamp = sorted.back();
            } else {
                auto hi = std::lower_bound(sorted.begin(), sorted.end(), raw_source_t);
                const double t1 = *hi;
                const double t0 = *(hi - 1);
                const double span = t1 - t0;
                if (span > 1e-12) {
                    const double k = std::round(((raw_source_t - t0) / span) * div);
                    stamp = t0 + span * (std::clamp(k, 0.0, double(div)) / double(div));
                } else {
                    stamp = t0;
                }
            }
        }
    }

    // Interpolate per-key optics if keys carry own_optics
    OpticsState optics = shot.optics;
    {
        int prev_opt = -1, next_opt = -1;
        for (int i = 0; i < static_cast<int>(shot.keyframes.size()); ++i) {
            if (!shot.keyframes[i].own_optics)
                continue;
            if (shot.keyframes[i].at <= t_clamped + 1e-9)
                prev_opt = i;
            if (next_opt < 0 && shot.keyframes[i].at >= t_clamped - 1e-9)
                next_opt = i;
        }
        if (prev_opt >= 0 && next_opt >= 0 && prev_opt != next_opt) {
            const double span = shot.keyframes[next_opt].at - shot.keyframes[prev_opt].at;
            const double alpha = span > 1e-9 ? (t_clamped - shot.keyframes[prev_opt].at) / span : 0.0;
            optics = interpolate_optics(shot.keyframes[prev_opt].optics, shot.keyframes[next_opt].optics, alpha);
        } else if (prev_opt >= 0) {
            optics = shot.keyframes[prev_opt].optics;
        } else if (next_opt >= 0) {
            optics = shot.keyframes[next_opt].optics;
        }
    }

    const int focal_idx = find_optical_parameter("focal_mm");
    if (focal_idx >= 0 && optics.overridden[std::size_t(focal_idx)] && shot.sensor_width_mm > 0.0) {
        const double aspect_fy = (fx > 1e-9) ? (fy / fx) : 1.0;
        focal_mm = std::clamp(static_cast<double>(optics.values[std::size_t(focal_idx)]), 4.0, 600.0);
        fx = (focal_mm / shot.sensor_width_mm) * w;
        fy = fx * aspect_fy;
    }

    FrameState state{};
    state.camera = camera_from_c2w(c2w, fx, fy, cx, cy, w, h);
    state.c2w = c2w;
    state.target = target;
    state.focal_mm = focal_mm;
    state.vertical_fov_deg = focal_length_to_vertical_fov(
        focal_mm, shot.sensor_width_mm, w, h);
    state.focus_m = (optics.enabled && !optics.auto_focus && optics.overridden[find_optical_parameter("focus_m")])
        ? static_cast<double>(optics.parameter("focus_m"))
        : focus_m;
    if (optics.auto_focus)
        state.focus_m = std::clamp(
            state.focus_m, static_cast<double>(optics.autofocus_min_m),
            static_cast<double>(optics.autofocus_max_m));
    state.source_time = stamp;
    state.snapped_capture = shot.source.snap_capture;
    state.shutter_seconds = shutter_frames_at(shot, local_time, fps) / fps;
    state.motion_blur_samples = shot.motion_blur.samples;
    state.dynamic_motion_blur = shot.motion_blur.dynamic;
    state.optics = std::move(optics);
    state.wave = evaluate_wave(shot.wave, target, state.focus_m, local_time);
    state.text3d = evaluate_text3d(shot.text3d, c2w, target, state.focus_m, local_time, shot.duration);
    return state;
}

std::optional<EvaluatedText3D> evaluate_text3d(const Text3DSpec& config,
                                               const std::array<double, 12>& c2w,
                                               const std::array<double, 3>& camera_target,
                                               double focus_m,
                                               double local_time,
                                               double shot_duration) {
    if (!config.enabled || config.text.empty() || config.opacity <= 0.0f)
        return std::nullopt;
    const double t_end = (config.end > 0.0) ? config.end : std::max(shot_duration, config.start + 0.01);
    if (local_time < config.start - 1e-6 || local_time > t_end + 1e-6)
        return std::nullopt;

    const double span = std::max(0.05, t_end - config.start);
    const double t_loc = std::clamp(local_time - config.start, 0.0, span);
    double pop_scale = 1.0;
    double alpha = double(std::clamp(config.opacity, 0.0f, 1.0f));
    int reveal_chars = -1;
    const double ad = std::max(0.05, config.anim_duration);

    if (config.animation == Text3DAnimation::pop_up) {
        if (t_loc < ad) {
            const double p = t_loc / ad;
            pop_scale = 0.72 + 0.28 * (1.0 - std::exp(-6.5 * p) * std::cos(3.14159265358979323846 * 1.35 * p));
            alpha *= std::min(1.0, p / 0.32);
        } else if (t_loc > span - 0.14 && span > 0.30) {
            const double p = std::max(0.0, (span - t_loc) / 0.14);
            pop_scale = 0.92 + 0.08 * p;
            alpha *= p;
        }
    } else if (config.animation == Text3DAnimation::typewriter) {
        int total_chars = 0;
        for (char c : config.text) if (c != '\r' && c != '\n') ++total_chars;
        if (total_chars > 0) {
            const double p = std::clamp(t_loc / ad, 0.0, 1.0);
            reveal_chars = std::clamp(int(std::floor(p * double(total_chars) + 1e-6)), 0, total_chars);
            if (reveal_chars == 0) return std::nullopt;
        }
    } else if (config.animation == Text3DAnimation::fade) {
        if (t_loc < ad) alpha *= std::clamp(t_loc / ad, 0.0, 1.0);
        else if (t_loc > span - 0.18 && span > 0.36) alpha *= std::max(0.0, (span - t_loc) / 0.18);
    }
    if (alpha <= 1e-4)
        return std::nullopt;

    // Camera basis in world coordinates (OpenCV c2w: col0=+X right, col1=+Y down, col2=+Z forward, col3=pos)
    const double cam_rx = c2w[0], cam_ry = c2w[4], cam_rz = c2w[8];
    const double cam_ux = -c2w[1], cam_uy = -c2w[5], cam_uz = -c2w[9]; // world up on screen (-Y down)
    const double cam_fx = c2w[2], cam_fy = c2w[6], cam_fz = c2w[10];

    std::array<double, 3> center = config.position;
    if (!config.has_position) {
        const double d_ref = std::max(0.1, focus_m);
        center = {
            camera_target[0] + cam_fx * (config.depth_offset * d_ref) + cam_rx * config.horizontal_offset + cam_ux * config.vertical_offset,
            camera_target[1] + cam_fy * (config.depth_offset * d_ref) + cam_ry * config.horizontal_offset + cam_uy * config.vertical_offset,
            camera_target[2] + cam_fz * (config.depth_offset * d_ref) + cam_rz * config.horizontal_offset + cam_uz * config.vertical_offset
        };
    }

    std::array<double, 3> r_vec{cam_rx, cam_ry, cam_rz};
    std::array<double, 3> u_vec{cam_ux, cam_uy, cam_uz};
    if (!config.face_camera) {
        // Apply yaw (around screen up), pitch (around screen right), roll (around forward)
        constexpr double kDeg = 3.14159265358979323846 / 180.0;
        const double cy = std::cos(config.rotation_deg[0] * kDeg), sy = std::sin(config.rotation_deg[0] * kDeg);
        const double cp = std::cos(config.rotation_deg[1] * kDeg), sp = std::sin(config.rotation_deg[1] * kDeg);
        const double cr = std::cos(config.rotation_deg[2] * kDeg), sr = std::sin(config.rotation_deg[2] * kDeg);
        // Rotate basis relative to camera axes
        auto rot_local = [&](double lx, double ly, double lz) -> std::array<double, 3> {
            // Roll around Z
            double x1 = lx * cr - ly * sr, y1 = lx * sr + ly * cr, z1 = lz;
            // Pitch around X
            double x2 = x1, y2 = y1 * cp - z1 * sp, z2 = y1 * sp + z1 * cp;
            // Yaw around Y
            double x3 = x2 * cy + z2 * sy, y3 = y2, z3 = -x2 * sy + z2 * cy;
            return {
                cam_rx * x3 + cam_ux * y3 + cam_fx * z3,
                cam_ry * x3 + cam_uy * y3 + cam_fy * z3,
                cam_rz * x3 + cam_uz * y3 + cam_fz * z3
            };
        };
        r_vec = rot_local(1.0, 0.0, 0.0);
        u_vec = rot_local(0.0, 1.0, 0.0);
    }

    const double base_h = (config.height_world > 0.0) ? config.height_world : std::max(0.05, focus_m * 0.16);
    EvaluatedText3D out{};
    out.text = config.text;
    out.font = config.font.empty() ? "Segoe UI" : config.font;
    out.bold = config.bold;
    out.center = {float(center[0]), float(center[1]), float(center[2])};
    out.right = {float(r_vec[0]), float(r_vec[1]), float(r_vec[2])};
    out.up = {float(u_vec[0]), float(u_vec[1]), float(u_vec[2])};
    out.height_world = float(base_h * pop_scale);
    out.color = config.color;
    out.glow_color = config.glow_color;
    out.glow_strength = std::max(0.0f, config.glow_strength);
    out.glow_radius = std::clamp(config.glow_radius, 0.0f, 80.0f);
    out.alpha = float(alpha);
    out.depth_test = config.depth_test;
    out.depth_feather = std::clamp(config.depth_feather, 0.0f, 0.25f);
    out.reveal_chars = reveal_chars;
    return out;
}

std::vector<TimelineFramePlan> build_timeline_plan(const EditProject& project) {
    std::vector<TimelineFramePlan> plan;
    int global_idx = 0;
    for (std::size_t si = 0; si < project.shots.size(); ++si) {
        const auto& shot = project.shots[si];
        const int count = shot_frame_count(shot, project.output.fps);
        const EditShot* prev = si > 0 ? &project.shots[si - 1] : nullptr;
        const int tr_frames = resolved_transition_frames(prev, shot, project.output.fps, si == 0);
        for (int f = 0; f < count; ++f) {
            TimelineFramePlan item{};
            item.global_frame = global_idx++;
            item.shot_index = static_cast<int>(si);
            item.shot_frame = f;
            item.shot_total_frames = count;
            item.local_time = static_cast<double>(f) / project.output.fps;
            item.transition_frames = tr_frames;
            if (tr_frames >= 2 && f < tr_frames - 1) {
                item.in_transition = true;
                item.transition_phase = static_cast<double>(f) / static_cast<double>(tr_frames - 1);
            }
            plan.push_back(item);
        }
    }
    return plan;
}

} // namespace blitz::effects
