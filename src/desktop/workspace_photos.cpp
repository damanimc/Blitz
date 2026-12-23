#include "workspace.hpp"
#include "theme.hpp"

#include "imgui.h"
#include <algorithm>

namespace blitz::desktop {

void Workspace::draw_photos() {
    ImGui::BeginDisabled(process_.running());
    if (theme::action_button(input_photos_.empty() ? "Choose photos" : "Replace photos"))
        start_photo_reconstruction(true);
    if (!input_photos_.empty() && theme::action_button("Add photos"))
        start_photo_reconstruction(true, true);
    if (theme::action_button(input_photos_.empty() ? "Choose photo folder" : "Replace with photo folder"))
        start_photo_reconstruction(false);
    if (!input_photos_.empty() && theme::action_button("Add photo folder"))
        start_photo_reconstruction(false, true);
    ImGui::Text("%zu photos", input_photos_.size());
    ImGui::BeginChild("Selected photos", ImVec2(0.f, 220.f), ImGuiChildFlags_Borders);
    ImGuiListClipper clipper;
    int remove_photo = -1;
    int move_from = -1;
    int move_to = -1;
    clipper.Begin(int(input_photos_.size()));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            ImGui::PushID(i);
            if (theme::small_button("Remove"))
                remove_photo = i;
            ImGui::SameLine();
            ImGui::BeginDisabled(i == 0);
            if (theme::small_button("Up")) { move_from = i; move_to = i - 1; }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(i + 1 == int(input_photos_.size()));
            if (theme::small_button("Down")) { move_from = i; move_to = i + 1; }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Selectable(utf8(input_photos_[i].filename().wstring()).c_str(), selected_photo_ == i))
                select_photo(i);
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    if (remove_photo >= 0) {
        input_photos_.erase(input_photos_.begin() + remove_photo);
        if (selected_photo_ == remove_photo) {
            selected_photo_ = -1;
            photo_preview_.reset();
            photo_preview_error_.clear();
        } else if (selected_photo_ > remove_photo) {
            --selected_photo_;
        }
    } else if (move_from >= 0) {
        std::swap(input_photos_[move_from], input_photos_[move_to]);
        if (selected_photo_ == move_from)
            selected_photo_ = move_to;
        else if (selected_photo_ == move_to)
            selected_photo_ = move_from;
    }
    ImGui::TextWrapped("Select overlapping photos, then reconstruct their cameras and geometry.");
    const char* camera_models[] = {"Simple radial", "Pinhole", "OpenCV"};
    ImGui::TextUnformatted("Camera model");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::Combo("##photo camera model", &photo_camera_model_, camera_models, IM_ARRAYSIZE(camera_models)))
        autosave_project();
    ImGui::TextWrapped("Simple radial is recommended for unknown lenses. Focal metadata is used automatically when available and remains refinable.");
    const char* feature_methods[] = {"SIFT", "LoMa-B128 (COLMAP)", "LoMa-B128 (PyTorch / TRT)"};
    bool pose_settings_changed = ImGui::Combo("Camera features", &pose_feature_method_, feature_methods, IM_ARRAYSIZE(feature_methods));
    if (pose_settings_changed)
        colmap_executable_.clear();
    pose_settings_changed |= draw_pose_cache_settings();
    if (pose_feature_method_ == 2) {
        pose_settings_changed |= theme::numeric_int("Feature count", reconstruction_features_, 1024, 32768, "%d features");
    }
    if (pose_settings_changed)
        autosave_project();
    const char* matching_modes[] = {"Match all photo pairs", "Match an ordered sequence"};
    ImGui::TextUnformatted("Photo matching");
    ImGui::SetNextItemWidth(-1.f);
    ImGui::Combo("##photo matching", &photo_matching_, matching_modes, IM_ARRAYSIZE(matching_modes));
    if (photo_matching_ == 1)
        ImGui::TextWrapped("Use the list controls to order photos so neighboring views overlap.");
    ImGui::BeginDisabled(input_photos_.size() < 2);
    if (theme::action_button("Reconstruct photos")) {
        const auto photos = input_photos_;
        reconstruct_photos(photos, {});
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void Workspace::select_photo(int index) {
    if (index < 0 || index >= int(input_photos_.size()))
        return;
    selected_photo_ = index;
    photo_preview_.reset();
    photo_preview_error_.clear();
    if (!photo_preview_.load_photo(device_, input_photos_[index]))
        photo_preview_error_ = "Unable to preview this photo.";
}

void Workspace::draw_photo_preview() {
    ImGui::TextUnformatted("Photo preview");
    ImGui::Spacing();
    if (selected_photo_ < 0 || selected_photo_ >= int(input_photos_.size())) {
        ImGui::TextWrapped("Select a photo from the list to preview it.");
    } else if (!photo_preview_error_.empty()) {
        ImGui::TextWrapped("%s", photo_preview_error_.c_str());
    } else if (photo_preview_.image) {
        ImGui::TextWrapped("%s", utf8(input_photos_[selected_photo_].filename().wstring()).c_str());
        const auto available = ImGui::GetContentRegionAvail();
        const float scale = std::min({available.x / photo_preview_.width,
                                      available.y / photo_preview_.height, 1.f});
        if (scale > 0)
            ImGui::Image((ImTextureID)photo_preview_.image.Get(),
                         ImVec2(photo_preview_.width * scale, photo_preview_.height * scale));
    }
}

}
