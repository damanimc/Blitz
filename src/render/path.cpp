#include "render/path.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace blitz {
namespace {
using Rotation = std::array<double, 4>;
Rotation quaternion(const Camera& camera) {
    const auto* r = camera.world_to_camera;
    const double trace = r[0]+r[5]+r[10];
    Rotation q;
    if (trace > 0) {
        const double s = 2*std::sqrt(trace+1);
        q = {s/4, (r[9]-r[6])/s, (r[2]-r[8])/s, (r[4]-r[1])/s};
    } else if (r[0] >= r[5] && r[0] >= r[10]) {
        const double s = 2*std::sqrt(1+r[0]-r[5]-r[10]);
        q = {(r[9]-r[6])/s, s/4, (r[1]+r[4])/s, (r[2]+r[8])/s};
    } else if (r[5] >= r[10]) {
        const double s = 2*std::sqrt(1+r[5]-r[0]-r[10]);
        q = {(r[2]-r[8])/s, (r[1]+r[4])/s, s/4, (r[6]+r[9])/s};
    } else {
        const double s = 2*std::sqrt(1+r[10]-r[0]-r[5]);
        q = {(r[4]-r[1])/s, (r[2]+r[8])/s, (r[6]+r[9])/s, s/4};
    }
    const double norm = std::sqrt(std::inner_product(q.begin(), q.end(), q.begin(), 0.));
    if (!std::isfinite(norm) || norm < .5)
        throw std::invalid_argument("Invalid camera path rotation");
    for (auto& component : q)
        component /= norm;
    return q;
}
Rotation interpolate(Rotation a, Rotation b, double t) {
    double cosine = std::inner_product(a.begin(), a.end(), b.begin(), 0.);
    if (cosine < 0) {
        for (auto& component : b)
            component = -component;
        cosine = -cosine;
    }
    double left = 1-t, right = t;
    if (cosine < .9995) {
        const double angle = std::acos(cosine);
        left = std::sin(left*angle)/std::sin(angle);
        right = std::sin(right*angle)/std::sin(angle);
    }
    for (int i = 0; i < 4; ++i)
        a[i] = left*a[i]+right*b[i];
    const double length = std::sqrt(std::inner_product(a.begin(), a.end(), a.begin(), 0.));
    for (auto& component : a)
        component /= length;
    return a;
}
std::array<double, 3> center(const Camera& camera) {
    const auto* r = camera.world_to_camera;
    std::array<double, 3> result{};
    for (int i = 0; i < 3; ++i)
        result[i] = -r[i]*r[3]-r[4+i]*r[7]-r[8+i]*r[11];
    return result;
}

Camera between(const Camera& a, const Camera& b, double t) {
    const auto q = interpolate(quaternion(a), quaternion(b), t);
    const auto [w, x, y, z] = q;
    const double rotation[9]{
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
    };
    const auto first = center(a), second = center(b);
    auto blend = [t](double from, double to) { return (1-t)*from+t*to; };
    Camera output = a;
    output.fx = float(blend(a.fx, b.fx));
    output.fy = float(blend(a.fy, b.fy));
    output.cx = float(blend(a.cx, b.cx));
    output.cy = float(blend(a.cy, b.cy));
    for (int row = 0; row < 3; ++row) {
        output.world_to_camera[4*row+3] = 0;
        for (int col = 0; col < 3; ++col) {
            const double coefficient = rotation[3*row+col];
            output.world_to_camera[4*row+col] = float(coefficient);
            output.world_to_camera[4*row+3] -= float(coefficient*blend(first[col], second[col]));
        }
    }
    return output;
}
}

std::vector<CameraSample> sample_camera_path(const std::vector<CameraSample>& keys, int frames) {
    if (keys.size() < 2 || frames < 2 || frames > 100000)
        throw std::invalid_argument("Camera path requires at least two keys and 2 to 100000 frames");
    for (size_t i = 1; i < keys.size(); ++i)
        if (keys[i].time <= keys[i-1].time || keys[i].camera.width != keys[0].camera.width ||
            keys[i].camera.height != keys[0].camera.height)
            throw std::invalid_argument("Camera key times must increase and dimensions must match");
    std::vector<CameraSample> path;
    path.reserve(frames);
    size_t next = 1;
    for (int i = 0; i < frames; ++i) {
        const float time = keys.front().time + (keys.back().time-keys.front().time)*i/(frames-1);
        while (next+1 < keys.size() && time > keys[next].time)
            ++next;
        const auto& a = keys[next-1];
        const auto& b = keys[next];
        path.push_back({between(a.camera, b.camera, double(time-a.time)/(b.time-a.time)), time});
    }
    return path;
}
}
