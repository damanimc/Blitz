#pragma once

#include "imgui.h"
#include <windows.h>

namespace blitz::desktop::theme {
inline constexpr ImVec4 background{16.f/255.f, 17.f/255.f, 19.f/255.f, 1.f};
inline constexpr ImVec4 viewer_glass{.08f, .08f, .08f, .82f};
void initialize(HINSTANCE instance);
void heading(const char* text, float size = 20.f);
bool primary_button(const char* label, const ImVec2& size);
bool action_button(const char* label, bool primary = false);
bool button(const char* label, const ImVec2& size = ImVec2(0.f, 0.f));
bool small_button(const char* label);
bool numeric_float(const char* label, float& value, float low, float high,
                   const char* format = "%.3f", ImGuiSliderFlags flags = 0, const char* input_format = nullptr);
bool numeric_int(const char* label, int& value, int low, int high,
                 const char* format = "%d", ImGuiSliderFlags flags = 0);
}
