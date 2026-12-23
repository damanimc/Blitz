#pragma once

#include "../core/camera.hpp"

#include <optional>
#include <utility>
#include <vector>

namespace blitz::desktop {

struct FrustumSegment {
    float x0{}, y0{}, x1{}, y1{};
};

std::vector<FrustumSegment> project_camera_frustum(const Camera& source,
                                                   const Camera& viewer, float length);
std::optional<std::pair<float, float>> project_camera_center(const Camera& source,
                                                             const Camera& viewer);
std::vector<Camera> unique_rig_cameras(const std::vector<Camera>& cameras);
float compute_frustum_length(const std::vector<Camera>& rig_cameras, float fallback = 0.25f);

#ifdef IMGUI_VERSION
inline void draw_camera_frustums(ImDrawList* draw, ImVec2 rect_min, ImVec2 rect_max,
                                 const std::vector<Camera>& rig_cameras, const Camera& viewer,
                                 int active_camera, float frustum_length) {
    if (!draw || rig_cameras.empty() || viewer.width <= 0 || viewer.height <= 0 ||
        rect_max.x <= rect_min.x || rect_max.y <= rect_min.y)
        return;
    const float sx = (rect_max.x - rect_min.x) / float(viewer.width);
    const float sy = (rect_max.y - rect_min.y) / float(viewer.height);
    draw->PushClipRect(rect_min, rect_max, true);
    for (std::size_t i = 0; i < rig_cameras.size(); ++i) {
        const bool active = int(i) == active_camera;
        const ImU32 color = active ? IM_COL32(255, 205, 120, 225) : IM_COL32(90, 195, 255, 190);
        const float thickness = active ? 2.f : 1.2f;
        const auto lines = project_camera_frustum(rig_cameras[i], viewer, frustum_length);
        for (const auto& line : lines) {
            draw->AddLine(ImVec2(rect_min.x + line.x0 * sx, rect_min.y + line.y0 * sy),
                          ImVec2(rect_min.x + line.x1 * sx, rect_min.y + line.y1 * sy),
                          color, thickness);
        }
        if (const auto center = project_camera_center(rig_cameras[i], viewer)) {
            draw->AddCircleFilled(
                ImVec2(rect_min.x + center->first * sx, rect_min.y + center->second * sy),
                active ? 4.5f : 3.0f, color);
        }
    }
    draw->PopClipRect();
}
#endif

}
