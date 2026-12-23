#pragma once

#include "effects/edit_spec.hpp"

#include <optional>
#include <vector>

namespace blitz::effects {

struct EvaluatedWave {
    std::array<float, 3> center{};
    float radius = 1.0f;
    float age = 0.0f;
    float sphere_min = 0.001f;
    float sphere_max = 0.01f;
    float overshoot = 0.48f;
    float particles = 0.0f;
    float particle_drift = 0.08f;
};

struct EvaluatedText3D {
    std::string text;
    std::string font;
    bool bold = true;
    std::array<float, 3> center{};
    std::array<float, 3> right{1.0f, 0.0f, 0.0f};
    std::array<float, 3> up{0.0f, 1.0f, 0.0f};
    float height_world = 1.0f;
    std::array<float, 3> color{1.0f, 1.0f, 1.0f};
    std::array<float, 3> glow_color{1.0f, 0.94f, 0.82f};
    float glow_strength = 0.85f;
    float glow_radius = 22.0f;
    float alpha = 1.0f;
    bool depth_test = true;
    float depth_feather = 0.025f;
    int reveal_chars = -1; // -1 = full text; >= 0 = typewriter revealed character count
};

struct FrameState {
    Camera camera{};
    std::array<double, 12> c2w{};
    std::array<double, 3> target{};
    double focal_mm = 35.0;
    double vertical_fov_deg = 0.0;
    double focus_m = 4.0;
    double source_time = 0.0;
    bool snapped_capture = true;
    double shutter_seconds = 0.0;
    int motion_blur_samples = 1;
    bool dynamic_motion_blur = false;
    OpticsState optics;
    std::optional<EvaluatedWave> wave;
    std::optional<EvaluatedText3D> text3d;
};

class AutofocusController {
public:
    AutofocusController() = default;
    explicit AutofocusController(double initial_focus_m);
    void reset();
    double update(std::optional<double> sampled_depth_m, double fallback_m,
                  const OpticsState& optics);
    double update_diopters(std::optional<double> sampled_depth_m, double fallback_m,
                           const OpticsState& optics);
    double focus_m() const { return focus_m_; }
private:
    bool initialized_ = false;
    double focus_m_ = 4.0;
};

double focal_length_to_vertical_fov(double focal_mm, double sensor_width_mm,
                                    int width, int height);
double vertical_fov_to_focal_length(double fov_degrees, double sensor_width_mm,
                                    int width, int height);

// Estimates median optical-axis convergence depth (in scene units) across a capture camera rig.
double estimate_rig_subject_depth(const std::vector<CameraSample>& cameras);

double ramp_progress(double local_time, double duration, double fps, const SpeedRamp& ramp);
double shutter_frames_at(const EditShot& shot, double local_time, double fps);

std::optional<EvaluatedWave> evaluate_wave(const WaveSpec& config,
                                           const std::array<double, 3>& camera_target,
                                           double focus_m,
                                           double local_time);

std::optional<EvaluatedText3D> evaluate_text3d(const Text3DSpec& config,
                                               const std::array<double, 12>& c2w,
                                               const std::array<double, 3>& camera_target,
                                               double focus_m,
                                               double local_time,
                                               double shot_duration);

FrameState evaluate_shot_frame(const EditProject& project,
                               const EditShot& shot,
                               const std::vector<double>& capture_times,
                               double local_time,
                               int render_width = 0,
                               int render_height = 0);

struct TimelineFramePlan {
    int global_frame = 0;
    int shot_index = 0;
    int shot_frame = 0;
    int shot_total_frames = 0;
    double local_time = 0.0;
    int transition_frames = 0; // > 0 when this shot has an incoming transition
    bool in_transition = false;
    double transition_phase = 0.0;
};

std::vector<TimelineFramePlan> build_timeline_plan(const EditProject& project);

} // namespace blitz::effects
