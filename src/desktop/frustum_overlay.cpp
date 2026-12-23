#include "frustum_overlay.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>

namespace blitz::desktop {
namespace {
using Point = std::array<double,3>;

Point world_point(const Camera& camera, const Point& local) {
    const auto* p = camera.world_to_camera;
    const Point shifted{local[0]-p[3],local[1]-p[7],local[2]-p[11]};
    return {p[0]*shifted[0]+p[4]*shifted[1]+p[8]*shifted[2],
            p[1]*shifted[0]+p[5]*shifted[1]+p[9]*shifted[2],
            p[2]*shifted[0]+p[6]*shifted[1]+p[10]*shifted[2]};
}

Point viewer_point(const Camera& camera, const Point& world) {
    const auto* p = camera.world_to_camera;
    return {p[0]*world[0]+p[1]*world[1]+p[2]*world[2]+p[3],
            p[4]*world[0]+p[5]*world[1]+p[6]*world[2]+p[7],
            p[8]*world[0]+p[9]*world[1]+p[10]*world[2]+p[11]};
}
}

std::vector<FrustumSegment> project_camera_frustum(const Camera& source,
                                                   const Camera& viewer, float length) {
    std::vector<FrustumSegment> segments;
    if (!(std::isfinite(length) && length > 0 && source.fx > 0 && source.fy > 0 &&
          viewer.fx > 0 && viewer.fy > 0 && source.width > 0 && source.height > 0))
        return segments;
    std::array<Point,5> vertices;
    vertices[0] = viewer_point(viewer,world_point(source,{0,0,0}));
    for (int corner=0;corner<4;++corner) {
        const double u = corner&1 ? source.width : 0;
        const double v = corner&2 ? source.height : 0;
        const Point local{(u-source.cx)*length/source.fx,
                          (v-source.cy)*length/source.fy,length};
        vertices[corner+1] = viewer_point(viewer,world_point(source,local));
    }
    const double near = std::max(.01,double(length)*.001);
    const auto line = [&](Point a,Point b) {
        if (a[2] <= near && b[2] <= near) return;
        if (a[2] <= near) {
            const double t = (near-a[2])/(b[2]-a[2]);
            for (int i=0;i<3;++i) a[i] += t*(b[i]-a[i]);
        } else if (b[2] <= near) {
            const double t = (near-b[2])/(a[2]-b[2]);
            for (int i=0;i<3;++i) b[i] += t*(a[i]-b[i]);
        }
        const double x0 = viewer.fx*a[0]/a[2]+viewer.cx;
        const double y0 = viewer.fy*a[1]/a[2]+viewer.cy;
        const double x1 = viewer.fx*b[0]/b[2]+viewer.cx;
        const double y1 = viewer.fy*b[1]/b[2]+viewer.cy;
        if (!std::isfinite(x0+y0+x1+y1) ||
            std::max({std::abs(x0),std::abs(y0),std::abs(x1),std::abs(y1)}) > 1e6)
            return;
        segments.push_back({float(x0),float(y0),float(x1),float(y1)});
    };
    for (int corner=0;corner<4;++corner) {
        line(vertices[0],vertices[corner+1]);
        if ((corner&1) == 0) line(vertices[corner+1],vertices[(corner^1)+1]);
        if ((corner&2) == 0) line(vertices[corner+1],vertices[(corner^2)+1]);
    }
    return segments;
}

std::optional<std::pair<float, float>> project_camera_center(const Camera& source,
                                                             const Camera& viewer) {
    if (!(viewer.fx > 0 && viewer.fy > 0))
        return std::nullopt;
    const Point v = viewer_point(viewer, world_point(source, {0, 0, 0}));
    if (!(std::isfinite(v[2]) && v[2] > 0.05))
        return std::nullopt;
    const double x = viewer.fx * v[0] / v[2] + viewer.cx;
    const double y = viewer.fy * v[1] / v[2] + viewer.cy;
    if (!std::isfinite(x + y) || std::max(std::abs(x), std::abs(y)) > 1e6)
        return std::nullopt;
    return std::pair<float, float>{float(x), float(y)};
}

std::vector<Camera> unique_rig_cameras(const std::vector<Camera>& cameras) {
    std::vector<Camera> unique;
    std::set<std::array<float, 12>> seen;
    for (const auto& cam : cameras) {
        std::array<float, 12> pose{};
        std::copy_n(cam.world_to_camera, pose.size(), pose.begin());
        if (seen.insert(pose).second)
            unique.push_back(cam);
    }
    return unique;
}

float compute_frustum_length(const std::vector<Camera>& rig_cameras, float fallback) {
    if (rig_cameras.size() < 2)
        return std::max(0.08f, fallback);
    double min_p[3] = {1e30, 1e30, 1e30};
    double max_p[3] = {-1e30, -1e30, -1e30};
    for (const auto& cam : rig_cameras) {
        const Point c = world_point(cam, {0, 0, 0});
        for (int a = 0; a < 3; ++a) {
            min_p[a] = std::min(min_p[a], c[a]);
            max_p[a] = std::max(max_p[a], c[a]);
        }
    }
    const double dx = max_p[0] - min_p[0];
    const double dy = max_p[1] - min_p[1];
    const double dz = max_p[2] - min_p[2];
    const double diag = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!std::isfinite(diag) || diag <= 1e-4)
        return std::max(0.08f, fallback);
    return std::max(0.08f, float(diag * 0.08));
}

}
