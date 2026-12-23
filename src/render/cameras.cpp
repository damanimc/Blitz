#include "render/cameras.hpp"
#include "core/json.hpp"
#include <cmath>
#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <algorithm>

namespace blitz {
std::array<double, 2> screen_to_camera_plane(
    double pixel_x, double pixel_y, double depth,
    double fx, double fy, double principal_x, double principal_y) {
    if (!(depth > 0.0) || !std::isfinite(depth) ||
        !(fx > 0.0) || !(fy > 0.0) || !std::isfinite(fx + fy))
        throw std::invalid_argument("Invalid camera recenter ray");
    return {
        (pixel_x - principal_x) * depth / fx,
        (pixel_y - principal_y) * depth / fy
    };
}

void set_vertical_fov(Camera& camera, double degrees) {
    if (degrees == 0.) return;
    if (!(degrees >= 5. && degrees <= 170.)) throw std::invalid_argument("Invalid vertical FOV");
    const double aspect = camera.fx > 0.0f ? double(camera.fy) / double(camera.fx) : 1.0;
    camera.fy = float(.5*camera.height/std::tan(degrees*3.14159265358979323846/360.));
    camera.fx = float(camera.fy / std::max(1e-6, aspect));
}

CameraAxis mean_camera_down(const std::set<CameraPose>& poses) {
    std::array<double, 3> sum{};
    CameraAxis fallback{0.f, 1.f, 0.f};
    size_t count = 0;
    for (const auto& pose : poses) {
        const double length = std::hypot(double(pose[4]), double(pose[5]), double(pose[6]));
        if (!(length > 0.) || !std::isfinite(length)) continue;
        for (int i = 0; i < 3; ++i) {
            const double component = pose[4+i] / length;
            sum[i] += component;
            if (!count) fallback[i] = float(component);
        }
        ++count;
    }
    const double length = std::hypot(sum[0], sum[1], sum[2]);
    if (length <= 1e-5 * count) return fallback;
    return {float(sum[0]/length), float(sum[1]/length), float(sum[2]/length)};
}

Camera orbit_camera(const Camera& camera, double yaw_degrees, double pitch_degrees, double distance,
                    const CameraAxis& down) {
    if (!std::isfinite(yaw_degrees) || !std::isfinite(pitch_degrees) ||
        !std::isfinite(distance) || distance < 0)
        throw std::invalid_argument("Invalid orbit parameters");
    if (yaw_degrees == 0 && pitch_degrees == 0)
        return camera;
    using Vector = std::array<double, 3>;
    const auto* r = camera.world_to_camera;
    std::array<Vector, 3> axes{{{r[0], r[1], r[2]}, {r[4], r[5], r[6]}, {r[8], r[9], r[10]}}};
    Vector center{};
    for (int axis = 0; axis < 3; ++axis)
        center[axis] = -r[axis] * r[3] - r[4+axis] * r[7] - r[8+axis] * r[11];
    Vector target{};
    for (int axis = 0; axis < 3; ++axis)
        target[axis] = center[axis] + distance * axes[2][axis];
    auto rotate = [](const Vector& value, const Vector& axis, double angle) {
        const double c = std::cos(angle), s = std::sin(angle);
        const double dot = value[0]*axis[0] + value[1]*axis[1] + value[2]*axis[2];
        const Vector cross{axis[1]*value[2]-axis[2]*value[1],
                           axis[2]*value[0]-axis[0]*value[2],
                           axis[0]*value[1]-axis[1]*value[0]};
        return Vector{value[0]*c + cross[0]*s + axis[0]*dot*(1-c),
                      value[1]*c + cross[1]*s + axis[1]*dot*(1-c),
                      value[2]*c + cross[2]*s + axis[2]*dot*(1-c)};
    };
    constexpr double radians = 3.14159265358979323846 / 180.;
    const Vector yaw_axis{down[0], down[1], down[2]};
    for (auto& axis : axes)
        axis = rotate(axis, yaw_axis, yaw_degrees * radians);
    const auto pitch_axis = axes[0];
    for (auto& axis : axes)
        axis = rotate(axis, pitch_axis, pitch_degrees * radians);
    for (int axis = 0; axis < 3; ++axis)
        center[axis] = target[axis] - distance * axes[2][axis];
    Camera result = camera;
    for (int row = 0; row < 3; ++row) {
        double translation = 0;
        for (int axis = 0; axis < 3; ++axis) {
            result.world_to_camera[row*4+axis] = static_cast<float>(axes[row][axis]);
            translation -= axes[row][axis] * center[axis];
        }
        result.world_to_camera[row*4+3] = static_cast<float>(translation);
    }
    return result;
}

Camera roll_camera(const Camera& camera, double roll_degrees) {
    if (!std::isfinite(roll_degrees))
        throw std::invalid_argument("Invalid camera roll");
    if (roll_degrees == 0) return camera;
    constexpr double radians = 3.14159265358979323846 / 180.;
    const double angle = std::remainder(roll_degrees,360.)*radians;
    const double cosine = std::cos(angle), sine = std::sin(angle);
    Camera result = camera;
    for (int column=0;column<4;++column) {
        const double x = camera.world_to_camera[column];
        const double y = camera.world_to_camera[4+column];
        result.world_to_camera[column] = float(cosine*x+sine*y);
        result.world_to_camera[4+column] = float(-sine*x+cosine*y);
    }
    return result;
}

Camera move_camera(const Camera& camera, double right, double down, double forward) {
    if (!std::isfinite(right) || !std::isfinite(down) || !std::isfinite(forward))
        throw std::invalid_argument("Invalid camera movement");
    Camera result = camera;
    const double offset[] = {right, down, forward};
    for (int i = 0; i < 3; ++i) {
        const double value = double(result.world_to_camera[i*4+3]) - offset[i];
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::invalid_argument("Camera movement exceeds supported range");
        result.world_to_camera[i*4+3] = static_cast<float>(value);
    }
    return result;
}

int camera_view_at_time(int slot, float time, int group, int total,
                        const std::vector<float>& times) {
    if (slot < 0 || group < 1 || total < 1 || times.empty() || !std::isfinite(time))
        return slot;
    auto nearest = std::lower_bound(times.begin(),times.end(),time);
    std::size_t frame = std::size_t(nearest-times.begin());
    if (frame == times.size()) --frame;
    else if (frame && time-times[frame-1] < times[frame]-time) --frame;
    const auto index = frame*std::size_t(group)+std::size_t(slot);
    return index < std::size_t(total) ? int(index) : slot;
}

int camera_rig_size(const std::vector<CameraSample>& cameras) {
    if (cameras.empty())
        return 0;
    std::set<CameraPose> poses;
    for (const auto& sample : cameras) {
        CameraPose pose;
        std::copy_n(sample.camera.world_to_camera, pose.size(), pose.begin());
        poses.insert(pose);
    }
    const int unique = int(poses.size());
    const int total = int(cameras.size());
    if (unique > 1 && unique < total && unique <= 256) {
        std::vector<CameraPose> sequence;
        sequence.reserve(cameras.size());
        for (const auto& sample : cameras) {
            CameraPose pose;
            std::copy_n(sample.camera.world_to_camera, pose.size(), pose.begin());
            sequence.push_back(pose);
        }
        bool periodic = true;
        for (int i = unique; i < total && periodic; ++i)
            periodic = sequence[std::size_t(i)] == sequence[std::size_t(i % unique)];
        if (periodic)
            return unique;
    }

    const auto first_time = cameras.front().time;
    int simultaneous = 1;
    for (int i = 1; i < total &&
                    std::abs(cameras[std::size_t(i)].time - first_time) <= 1e-6f; ++i)
        ++simultaneous;
    if (simultaneous > 1 && simultaneous <= 256)
        return simultaneous;

    if (total > 1) {
        const auto& first_pose = cameras.front().camera.world_to_camera;
        for (int i = 1; i < total; ++i) {
            if (total % i == 0 &&
                std::equal(std::begin(first_pose), std::end(first_pose),
                           std::begin(cameras[std::size_t(i)].camera.world_to_camera)))
                return i;
        }
    }
    return 1;
}

void save_cameras(const std::filesystem::path& file, const std::vector<CameraSample>& views) {
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    json::Value root;
    root["format"] = "cameras";
    root["version"] = 1;
    json::Array list;
    list.reserve(views.size());
    for (const auto& view : views) {
        const auto& c = view.camera;
        json::Value item;
        item["time"] = double(view.time);
        item["width"] = c.width;
        item["height"] = c.height;
        item["fx"] = double(c.fx);
        item["fy"] = double(c.fy);
        item["cx"] = double(c.cx);
        item["cy"] = double(c.cy);
        json::Array pose;
        pose.reserve(12);
        for (float component : c.world_to_camera)
            pose.emplace_back(double(component));
        item["world_to_camera"] = std::move(pose);
        list.push_back(std::move(item));
    }
    root["cameras"] = std::move(list);
    json::dump(stream, root, 2);
    stream.put('\n');
}

namespace {
void validate_camera_sample(const CameraSample& view) {
    const auto& c = view.camera;
    for (float component : c.world_to_camera)
        if (!std::isfinite(component))
            throw std::runtime_error("Nonfinite camera pose");
    if (!(view.time >= 0.f && view.time <= 1.f) || c.width < 1 || c.height < 1 ||
        c.width > 16384 || c.height > 16384 || !(c.fx > 0.f && c.fy > 0.f) ||
        !std::isfinite(c.fx + c.fy + c.cx + c.cy))
        throw std::runtime_error("Invalid camera sample");
}
} // namespace

std::vector<CameraSample> load_cameras(const std::filesystem::path& file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Invalid Blitz camera file");
    if (json::starts_with_json(stream)) {
        bool has_binary = false;
        const auto root = json::parse_stream(stream, &has_binary);
        if (has_binary || !root.is_object())
            throw std::runtime_error("Invalid Blitz camera file");
        if (const auto* fmt = root.find("format"); fmt && fmt->as_string_or() != "cameras")
            throw std::runtime_error("Invalid Blitz camera file");
        if (const auto* ver = root.find("version"); ver && ver->as_int_or(0) != 1)
            throw std::runtime_error("Invalid Blitz camera file");
        const auto* arr = root.find("cameras");
        if (!arr || !arr->is_array())
            throw std::runtime_error("Invalid Blitz camera file");
        const auto& items = arr->as_array();
        if (items.empty() || items.size() > 1'000'000)
            throw std::runtime_error("Invalid Blitz camera file");
        std::vector<CameraSample> result;
        result.reserve(items.size());
        for (const auto& item : items) {
            if (!item.is_object())
                throw std::runtime_error("Invalid camera sample");
            CameraSample view{};
            view.time = static_cast<float>(item.at("time").as_number());
            auto& c = view.camera;
            c.width = item.at("width").as_int();
            c.height = item.at("height").as_int();
            c.fx = static_cast<float>(item.at("fx").as_number());
            c.fy = static_cast<float>(item.at("fy").as_number());
            c.cx = static_cast<float>(item.at("cx").as_number());
            c.cy = static_cast<float>(item.at("cy").as_number());
            const auto& pose = item.at("world_to_camera").as_array();
            if (pose.size() != 12)
                throw std::runtime_error("Invalid camera sample");
            for (std::size_t i = 0; i < 12; ++i)
                c.world_to_camera[i] = static_cast<float>(pose[i].as_number());
            validate_camera_sample(view);
            result.push_back(view);
        }
        return result;
    }
    std::string tag;
    int version{}, count{};
    if (!(stream >> tag >> version >> count) || tag != "BLITZ_CAMERAS" ||
        version != 1 || count < 1 || count > 1'000'000)
        throw std::runtime_error("Invalid Blitz camera file");
    std::vector<CameraSample> result(count);
    for (auto& view : result) {
        auto& c = view.camera;
        stream >> view.time >> c.width >> c.height >> c.fx >> c.fy >> c.cx >> c.cy;
        for (auto& component : c.world_to_camera) {
            stream >> component;
            if (!std::isfinite(component))
                throw std::runtime_error("Nonfinite camera pose");
        }
        if (!stream)
            throw std::runtime_error("Invalid camera sample");
        validate_camera_sample(view);
    }
    return result;
}

bool is_camera_file(const std::filesystem::path& file) {
    if (file.extension() == ".blitzcam") return true;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec) || ec) return false;
    std::ifstream in(file, std::ios::binary);
    if (!in) return false;
    char head[512]{};
    in.read(head, sizeof(head));
    const auto got = static_cast<std::size_t>(in.gcount());
    if (got == 0) return false;
    const std::string_view prefix(head, got);
    if (prefix.find('\0') != std::string_view::npos) return false;
    in.clear();
    in.seekg(0);
    if (!json::starts_with_json(in)) {
        std::string tag;
        int version{};
        return bool(in >> tag >> version) && tag == "BLITZ_CAMERAS" && version == 1;
    }
    if (prefix.find("\"format\": \"cameras\"") != std::string_view::npos ||
        prefix.find("\"format\":\"cameras\"") != std::string_view::npos)
        return true;
    if (prefix.find("\"format\": \"dataset\"") != std::string_view::npos ||
        prefix.find("\"format\":\"dataset\"") != std::string_view::npos)
        return false;
    const auto fsize = std::filesystem::file_size(file, ec);
    if (ec || fsize > (32ull << 20)) return false;
    try {
        const auto root = json::parse_stream(in);
        if (!root.is_object()) return false;
        if (const auto* fmt = root.find("format"))
            return fmt->as_string_or() == "cameras";
        return root.contains("cameras") && !root.contains("views");
    } catch (...) {
        return false;
    }
}
}
