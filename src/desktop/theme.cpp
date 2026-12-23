#include "theme.hpp"
#include <algorithm>

namespace blitz::desktop::theme {
namespace {
ImFont* semibold{};

ImFont* resource_font(HINSTANCE instance, int id, float size) {
    const HRSRC resource = FindResourceW(instance, MAKEINTRESOURCEW(id), RT_RCDATA);
    if (!resource) return nullptr;
    const DWORD bytes = SizeofResource(instance, resource);
    const HGLOBAL loaded = LoadResource(instance, resource);
    void* data = loaded ? LockResource(loaded) : nullptr;
    if (!data || !bytes) return nullptr;
    ImFontConfig config;
    config.FontDataOwnedByAtlas = false;
    return ImGui::GetIO().Fonts->AddFontFromMemoryTTF(data, int(bytes), size, &config);
}
}

void initialize(HINSTANCE instance) {
    ImGui::StyleColorsDark();
    auto& io = ImGui::GetIO();
    ImFont* regular = resource_font(instance, 101, 15.f);
    semibold = resource_font(instance, 102, 15.f);
    if (regular) io.FontDefault = regular;
    if (!semibold) semibold = regular;

    auto& s = ImGui::GetStyle();
    s.WindowPadding = ImVec2(12.f, 12.f);
    s.FramePadding = ImVec2(10.f, 6.f);
    s.ButtonTextAlign = ImVec2(.5f, .5f);
    s.ItemSpacing = ImVec2(9.f, 9.f);
    s.ItemInnerSpacing = ImVec2(7.f, 6.f);
    s.WindowRounding = 0.f;
    s.TabBarBorderSize = 0.f;
    s.ChildRounding = 10.f;
    s.FrameRounding = 6.f;
    s.PopupRounding = 8.f;
    s.ScrollbarRounding = 8.f;
    s.GrabRounding = 6.f;
    s.WindowBorderSize = 0.f;
    s.ChildBorderSize = 1.f;
    s.FrameBorderSize = 0.f;
    s.PopupBorderSize = 1.f;
    s.ScrollbarSize = 11.f;
    s.Colors[ImGuiCol_Text] = ImVec4(.95f, .94f, .97f, 1.f);
    s.Colors[ImGuiCol_TextDisabled] = ImVec4(.55f, .53f, .60f, 1.f);
    s.Colors[ImGuiCol_WindowBg] = background;
    s.Colors[ImGuiCol_ChildBg] = ImVec4(.108f, .108f, .108f, 1.f);
    s.Colors[ImGuiCol_PopupBg] = ImVec4(.115f, .115f, .115f, 1.f);
    s.Colors[ImGuiCol_TitleBg] = ImVec4(.10f, .10f, .10f, 1.f);
    s.Colors[ImGuiCol_TitleBgActive] = ImVec4(.15f, .15f, .15f, 1.f);
    s.Colors[ImGuiCol_TitleBgCollapsed] = ImVec4(.10f, .10f, .10f, 1.f);
    s.Colors[ImGuiCol_ModalWindowDimBg] = ImVec4(.01f, .01f, .015f, .72f);
    s.Colors[ImGuiCol_Border] = ImVec4(.19f, .19f, .19f, 1.f);
    s.Colors[ImGuiCol_Separator] = ImVec4(.18f, .18f, .18f, 1.f);
    s.Colors[ImGuiCol_FrameBg] = ImVec4(.078f, .078f, .078f, 1.f);
    s.Colors[ImGuiCol_FrameBgHovered] = ImVec4(.15f, .15f, .15f, 1.f);
    s.Colors[ImGuiCol_FrameBgActive] = ImVec4(.20f, .20f, .20f, 1.f);
    s.Colors[ImGuiCol_Button] = ImVec4(.165f, .165f, .165f, 1.f);
    s.Colors[ImGuiCol_ButtonHovered] = ImVec4(.215f, .215f, .215f, 1.f);
    s.Colors[ImGuiCol_ButtonActive] = ImVec4(.26f, .26f, .26f, 1.f);
    s.Colors[ImGuiCol_Header] = ImVec4(.17f, .17f, .17f, 1.f);
    s.Colors[ImGuiCol_HeaderHovered] = ImVec4(.22f, .22f, .22f, 1.f);
    s.Colors[ImGuiCol_HeaderActive] = ImVec4(.39f, .24f, .56f, 1.f);
    s.Colors[ImGuiCol_CheckMark] = ImVec4(.80f, .67f, 1.f, 1.f);
    s.Colors[ImGuiCol_PlotHistogram] = ImVec4(.56f, .35f, .82f, 1.f);
    s.Colors[ImGuiCol_SliderGrab] = ImVec4(.68f, .48f, .94f, 1.f);
    s.Colors[ImGuiCol_SliderGrabActive] = ImVec4(.82f, .69f, 1.f, 1.f);
    s.Colors[ImGuiCol_CheckboxSelectedBg] = ImVec4(.36f, .22f, .54f, 1.f);
    s.Colors[ImGuiCol_SeparatorHovered] = ImVec4(.49f, .34f, .68f, 1.f);
    s.Colors[ImGuiCol_SeparatorActive] = ImVec4(.65f, .46f, .86f, 1.f);
    s.Colors[ImGuiCol_ScrollbarBg] = ImVec4(0.f, 0.f, 0.f, 0.f);
    s.Colors[ImGuiCol_ScrollbarGrab] = ImVec4(.26f, .26f, .26f, 1.f);
    s.Colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(.35f, .35f, .35f, 1.f);
    s.Colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(.44f, .44f, .44f, 1.f);
    s.Colors[ImGuiCol_ResizeGrip] = ImVec4(.36f, .25f, .48f, .5f);
    s.Colors[ImGuiCol_ResizeGripHovered] = ImVec4(.48f, .30f, .68f, .8f);
    s.Colors[ImGuiCol_ResizeGripActive] = ImVec4(.60f, .40f, .82f, 1.f);
    s.Colors[ImGuiCol_TextSelectedBg] = ImVec4(.48f, .30f, .68f, .6f);
    s.Colors[ImGuiCol_NavCursor] = ImVec4(.80f, .67f, 1.f, 1.f);
    s.Colors[ImGuiCol_TextLink] = ImVec4(.80f, .67f, 1.f, 1.f);
    s.Colors[ImGuiCol_TabHovered] = ImVec4(.23f, .23f, .23f, 1.f);
    s.Colors[ImGuiCol_Tab] = ImVec4(.15f, .15f, .15f, 1.f);
    s.Colors[ImGuiCol_TabSelected] = ImVec4(.27f, .17f, .39f, 1.f);
    s.Colors[ImGuiCol_TabSelectedOverline] = ImVec4(.76f, .59f, 1.f, 1.f);
}

bool action_button(const char* label, bool primary) {
    const float width = ImGui::GetContentRegionAvail().x;
    const ImVec2 size(std::max(0.f,width), 38.f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.f, 8.f));
    const bool pressed = primary ? primary_button(label,size) : button(label,size);
    ImGui::PopStyleVar();
    return pressed;
}

bool button(const char* label, const ImVec2& size) {
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.f, 6.f));
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(.5f, .5f));
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopStyleVar(2);
    return pressed;
}

bool small_button(const char* label) {
    const ImVec2 text = ImGui::CalcTextSize(label);
    const ImVec2 minimum(text.x + 20.f, text.y + 12.f);
    return button(label, minimum);
}
void heading(const char* text, float size) {
    ImGui::PushFont(semibold, size);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
}

bool primary_button(const char* label, const ImVec2& size) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(.38f, .23f, .61f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(.49f, .31f, .74f, 1.f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(.31f, .18f, .51f, 1.f));
    ImGui::PushFont(semibold, 0.f);
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopFont();
    ImGui::PopStyleColor(3);
    return pressed;
}

bool numeric_float(const char* label, float& value, float low, float high,
                   const char* format, ImGuiSliderFlags flags, const char* input_format) {
    ImGui::PushID(label);
    if (label && label[0] && (label[0] != '#' || label[1] != '#'))
        ImGui::TextUnformatted(label);
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float field = std::min(105.f, ImGui::GetContentRegionAvail().x * 0.38f);
    ImGui::SetNextItemWidth(std::max(70.f, ImGui::GetContentRegionAvail().x - field - spacing));
    bool changed = ImGui::SliderFloat("##slider", &value, low, high, format, flags);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(field);
    changed |= ImGui::InputFloat("##number", &value, 0.f, 0.f, input_format ? input_format : format);
    if (changed) value = std::clamp(value, low, high);
    ImGui::PopID();
    return changed;
}

bool numeric_int(const char* label, int& value, int low, int high,
                 const char* format, ImGuiSliderFlags flags) {
    ImGui::PushID(label);
    if (label && label[0] && (label[0] != '#' || label[1] != '#'))
        ImGui::TextUnformatted(label);
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float field = std::min(100.f, ImGui::GetContentRegionAvail().x * 0.36f);
    ImGui::SetNextItemWidth(std::max(65.f, ImGui::GetContentRegionAvail().x - field - spacing));
    bool changed = ImGui::SliderInt("##slider", &value, low, high, format, flags);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(field);
    changed |= ImGui::InputInt("##number", &value, 0, 0);
    if (changed) value = std::clamp(value, low, high);
    ImGui::PopID();
    return changed;
}
}
