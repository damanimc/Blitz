#pragma once
#include "core/camera.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <set>
#include <vector>

namespace blitz {
struct CameraSample {
    Camera camera;
    float time;
};

void set_vertical_fov(Camera& camera, double degrees);
using CameraAxis = std::array<float, 3>;
using CameraPose = std::array<float, 12>;
CameraAxis mean_camera_down(const std::set<CameraPose>& poses);

inline const Camera& camera_pose_source(const Camera& camera) { return camera; }
template<class Sample>
const Camera& camera_pose_source(const Sample& sample) { return sample.camera; }

template<class Sample>
CameraAxis rig_down_axis(const std::vector<Sample>& samples) {
    std::array<double, 3> sum{};
    CameraAxis fallback{0.f, 1.f, 0.f};
    std::size_t count = 0;
    for (const auto& sample : samples) {
        const auto& camera = camera_pose_source(sample);
        const double length = std::hypot(
            double(camera.world_to_camera[4]),
            double(camera.world_to_camera[5]),
            double(camera.world_to_camera[6]));
        if (!(length > 0.0) || !std::isfinite(length))
            continue;
        for (int axis = 0; axis < 3; ++axis) {
            const double component = camera.world_to_camera[4 + axis] / length;
            sum[axis] += component;
            if (count == 0)
                fallback[axis] = float(component);
        }
        ++count;
    }
    if (count == 0)
        return fallback;
    const double length = std::hypot(sum[0], sum[1], sum[2]);
    if (length <= 1e-5 * double(count))
        return fallback;
    return {
        float(sum[0] / length),
        float(sum[1] / length),
        float(sum[2] / length)
    };
}

std::array<double, 2> screen_to_camera_plane(
    double pixel_x, double pixel_y, double depth,
    double fx, double fy, double principal_x, double principal_y);
Camera orbit_camera(const Camera& camera, double yaw_degrees, double pitch_degrees, double distance,
                    const CameraAxis& down = {0.f, 1.f, 0.f});
Camera roll_camera(const Camera& camera, double roll_degrees);
Camera move_camera(const Camera& camera, double right, double down, double forward);
int camera_view_at_time(int slot, float time, int group, int total,
                        const std::vector<float>& frame_times);
int camera_rig_size(const std::vector<CameraSample>& cameras);

void save_cameras(const std::filesystem::path& file, const std::vector<CameraSample>& views);
std::vector<CameraSample> load_cameras(const std::filesystem::path& file);
bool is_camera_file(const std::filesystem::path& file);
}
