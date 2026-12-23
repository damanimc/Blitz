#pragma once
#include "imgui.h"
#include <algorithm>

namespace blitz::desktop {

// Input mapping for the 4D viewer.
// Keep the drag gesture selected at pointer-down even if modifiers change or the cursor leaves.
struct ViewerMotion {
    float yaw{}, pitch{}, right{}, down{}, forward{};
    int camera_step{};
    bool recenter{}, snap{}, frustums{}, play{}, pan{};
    float recenter_u{}, recenter_v{};
    bool moved() const { return yaw || pitch || right || down || forward; }
};

class ViewerNavigation {
public:
    ViewerMotion read(bool hovered, float speed, bool first_person,
                      ImVec2 rect_min, ImVec2 rect_size, float orbit_distance) {
        ViewerMotion m;
        const auto& io = ImGui::GetIO();
        const float cam_speed = std::clamp(speed, 0.05f, 20.f);
        if (button_ >= 0 && !ImGui::IsMouseDown(button_)) button_ = -1;
        if (io.WantTextInput || io.AppFocusLost) { button_ = -1; return m; }
        if (hovered && button_ < 0) {
            for (int b : {ImGuiMouseButton_Left, ImGuiMouseButton_Right, ImGuiMouseButton_Middle}) {
                if (!ImGui::IsMouseClicked(b)) continue;
                button_ = b;
                // Left/middle-drag orbit or look; right-drag or Shift+drag pan.
                // No dedicated Ctrl+left-drag dolly gesture.
                mode_ = (b == ImGuiMouseButton_Right || io.KeyShift) ? Pan : Orbit;
                break;
            }
        }
        if (button_ >= 0 && !ImGui::IsMouseClicked(button_)) {
            const auto delta = io.MouseDelta;
            if (mode_ == Pan) {
                const float pan_s = 0.002f * cam_speed;
                m.right = delta.x * pan_s;
                m.down = delta.y * pan_s;
                m.pan = (delta.x != 0.f || delta.y != 0.f);
            }
            if (mode_ == Orbit) {
                const float rot_s = first_person ? 0.003f : 0.005f;
                m.yaw = delta.x * rot_s;
                m.pitch = -delta.y * rot_s;
            }
        }
        if (!hovered) return m;
        const float wheel_step = std::max(0.6f, 0.2f * orbit_distance);
        m.forward += io.MouseWheel * wheel_step * cam_speed;
        const float step = std::min(io.DeltaTime, 0.1f) * cam_speed * (io.KeyShift ? 4.f : 1.f);
        const auto key = [](ImGuiKey k) { return int(ImGui::IsKeyDown(k)); };
        m.right += step * (key(ImGuiKey_D) - key(ImGuiKey_A));
        m.down += step * (key(ImGuiKey_E) - key(ImGuiKey_Q));
        m.forward += step * (key(ImGuiKey_W) - key(ImGuiKey_S));
        m.camera_step = int(ImGui::IsKeyPressed(ImGuiKey_RightArrow)) - int(ImGui::IsKeyPressed(ImGuiKey_LeftArrow));
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && rect_size.x > 0.f && rect_size.y > 0.f) {
            m.recenter = true;
            m.recenter_u = std::clamp((io.MousePos.x - rect_min.x) / rect_size.x, 0.f, 1.f);
            m.recenter_v = std::clamp((io.MousePos.y - rect_min.y) / rect_size.y, 0.f, 1.f);
        }
        m.snap = m.camera_step ||
                 ImGui::IsKeyPressed(ImGuiKey_Home,false) || ImGui::IsKeyPressed(ImGuiKey_R,false);
        m.frustums = ImGui::IsKeyPressed(ImGuiKey_F,false);
        m.play = ImGui::IsKeyPressed(ImGuiKey_Space,false);
        return m;
    }
private:
    int button_ = -1;
    enum { Orbit, Pan } mode_ = Orbit;
};
}
