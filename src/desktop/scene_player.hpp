#pragma once
#include "theme.hpp"
#include <algorithm>
#include <cstdio>
#include <string>

namespace blitz::desktop {
class ScenePlayer {
public:
    int draw(int frame, int frames, bool available, bool& playing, float& rate, bool& loop, bool overlay = true, int* sample_fps = nullptr) const {
        const ImVec2 pos = ImGui::GetWindowPos(), size = ImGui::GetWindowSize();
        int seek = -1;
        const float height = ImGui::GetFrameHeight()+16.f;
        const float width = overlay ? std::min(700.f,size.x-28.f) : ImGui::GetContentRegionAvail().x;
        if (width > 100.f && (!overlay || size.y > height+28.f)) {
            if (overlay) ImGui::SetCursorScreenPos({pos.x+(size.x-width)*.5f,pos.y+size.y-height-14.f});
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{12.f,8.f});
            if (overlay) ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::viewer_glass);
            if (ImGui::BeginChild("ScenePlayback",{width,height},ImGuiChildFlags_Borders,ImGuiWindowFlags_NoScrollbar)) {
                ImGui::BeginDisabled(frames < 2 || !available);
                int selected = frame;
                if (frame_button(false)) selected = (frame+frames-1)%std::max(1,frames);
                ImGui::SameLine();
                if (play_button(playing)) {
                    playing = !playing;
                    if (playing && frame == frames-1) seek = 0;
                }
                ImGui::SameLine();
                if (frame_button(true)) selected = (frame+1)%std::max(1,frames);
                ImGui::SameLine();
                ImGui::Checkbox("Loop", &loop);
                ImGui::SetItemTooltip("Repeat playback from the beginning");
                ImGui::SameLine();
                const float speed_width = ImGui::CalcTextSize("0.25x").x
                    + 2*ImGui::GetStyle().FramePadding.x + ImGui::GetFrameHeight();
                const float gap = ImGui::GetStyle().ItemSpacing.x;
                const float fps_width = ImGui::CalcTextSize("1/8 frame").x + 2*ImGui::GetStyle().FramePadding.x + ImGui::GetFrameHeight();
                const float num_width = 64.f;
                ImGui::SetNextItemWidth(std::max(1.f, ImGui::GetContentRegionAvail().x - num_width - gap - speed_width - gap
                    - (sample_fps ? fps_width + gap : 0.f)));
                int display = selected+1;
                std::string fmt = "Frame %d / "+std::to_string(std::max(1,frames));
                if (sample_fps && *sample_fps < 0) {
                    const int divisions = -*sample_fps;
                    char caption[64];
                    std::snprintf(caption,sizeof(caption),"Frame %.8g / %d",
                        1. + double(selected)/divisions, 1 + (frames-1)/divisions);
                    fmt = caption;
                }
                ImGui::SliderInt("##Frame",&display,1,std::max(1,frames),fmt.c_str(),ImGuiSliderFlags_AlwaysClamp);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(num_width);
                if (ImGui::InputInt("##FrameInput", &display, 0, 0))
                    display = std::clamp(display, 1, std::max(1, frames));
                if (display != frame+1 && frames > 0) {
                    playing = false;
                    seek = display-1;
                }
                ImGui::SameLine();
                char speed[16];
                std::snprintf(speed,sizeof(speed),"%.2gx",rate);
                ImGui::SetNextItemWidth(speed_width);
                if (ImGui::BeginCombo("##Playback speed",speed)) {
                    for (float option : {.25f, .5f, 1.f, 1.5f, 2.f, 4.f, 8.f}) {
                        char label[16];
                        std::snprintf(label,sizeof(label),"%.2gx",option);
                        const bool current = rate == option;
                        if (ImGui::Selectable(label,current)) rate = option;
                        if (current) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                if (sample_fps) {
                    ImGui::SameLine();
                    const auto sample_label = [](int value) -> std::string {
                        if (value == -1) return "1 frame";
                        return std::string("1/") + std::to_string(-value) + " frame";
                    };
                    const auto text = sample_label(*sample_fps);
                    ImGui::SetNextItemWidth(fps_width);
                    if (ImGui::BeginCombo("##Preview frame interval", text.c_str())) {
                        for (int fps : {-1, -2, -4, -8}) {
                            const auto label = sample_label(fps);
                            const bool current = fps == *sample_fps;
                            if (ImGui::Selectable(label.c_str(), current)) *sample_fps = fps;
                            if (current) ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::SetItemTooltip("Choose the interval between preview samples in source frames");
                }
                ImGui::EndDisabled();
            }
            ImGui::EndChild();
            if (overlay) ImGui::PopStyleColor();
            ImGui::PopStyleVar();
        }
        return seek;
    }

private:
    static bool play_button(bool playing) {
        const float h = ImGui::GetFrameHeight();
        const bool pressed = theme::button("##PlayPause", {1.25f*h,h});
        const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
        const float x = (lo.x+hi.x)*.5f, y = (lo.y+hi.y)*.5f, r = ImGui::GetFontSize()*.36f;
        auto* draw = ImGui::GetWindowDrawList();
        const auto color = ImGui::GetColorU32(ImGuiCol_Text);
        if (playing) {
            draw->AddRectFilled({x-r,y-r},{x-r*.25f,y+r},color);
            draw->AddRectFilled({x+r*.25f,y-r},{x+r,y+r},color);
        } else {
            draw->AddTriangleFilled({x-r*.7f,y-r},{x+r,y},{x-r*.7f,y+r},color);
        }
        ImGui::SetItemTooltip("%s", playing ? "Pause" : "Play");
        return pressed;
    }

    static bool frame_button(bool next) {
        const float height = ImGui::GetFrameHeight();
        const bool pressed = theme::button(next ? "##NextFrame" : "##PreviousFrame", {1.25f*height,height});
        const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
        const float x = (lo.x+hi.x)*.5f, y = (lo.y+hi.y)*.5f;
        const float radius = ImGui::GetFontSize()*.34f;
        const float dx = next ? radius : -radius;
        auto* draw = ImGui::GetWindowDrawList();
        const auto color = ImGui::GetColorU32(ImGuiCol_Text);
        draw->AddTriangleFilled({x-dx,y-radius},{x+.48f*dx,y},{x-dx,y+radius},color);
        const float bar = x+.85f*dx;
        draw->AddRectFilled({bar-radius*.15f,y-radius},{bar+radius*.15f,y+radius},color);
        ImGui::SetItemTooltip("%s",next ? "Next frame" : "Previous frame");
        return pressed;
    }
};
}
