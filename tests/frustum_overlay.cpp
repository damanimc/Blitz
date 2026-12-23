#include "desktop/frustum_overlay.hpp"

#include <cmath>

int main() {
    blitz::Camera viewer{};
    viewer.world_to_camera[0] = viewer.world_to_camera[5] = viewer.world_to_camera[10] = 1;
    viewer.width = 640; viewer.height = 480;
    viewer.fx = viewer.fy = 500;
    viewer.cx = 320; viewer.cy = 240;
    auto source = viewer;
    source.world_to_camera[11] = -2;
    const auto visible = blitz::desktop::project_camera_frustum(source,viewer,1);
    if (visible.size() != 8) return 1;
    bool nonzero = false;
    for (const auto& line : visible) {
        if (!std::isfinite(line.x0+line.y0+line.x1+line.y1)) return 2;
        nonzero |= std::abs(line.x0-line.x1)+std::abs(line.y0-line.y1) > .01f;
    }
    if (!nonzero) return 3;
    source.world_to_camera[11] = 5;
    if (!blitz::desktop::project_camera_frustum(source,viewer,1).empty()) return 4;
    if (!blitz::desktop::project_camera_frustum(viewer,viewer,0).empty()) return 5;

    // Camera-first video dataset: 3 cameras x 4 frames each (timestamps not globally sorted)
    std::vector<blitz::Camera> video_cams;
    for (int cam = 0; cam < 3; ++cam) {
        for (int frame = 0; frame < 4; ++frame) {
            auto c = viewer;
            c.world_to_camera[3] = -float(cam) * 2.0f;
            video_cams.push_back(c);
        }
    }
    const auto rig = blitz::desktop::unique_rig_cameras(video_cams);
    if (rig.size() != 3) return 6;
    const float flen = blitz::desktop::compute_frustum_length(rig, 0.25f);
    if (!std::isfinite(flen) || flen <= 0.0f) return 7;
    return 0;
}
