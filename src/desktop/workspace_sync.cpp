#include "workspace.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;

void remove_if_present(const fs::path& path) {
    if (!path.empty()) {
        std::error_code error;
        fs::remove(path, error);
    }
}
}

bool Workspace::has_synced_timeline() const {
    return sync_complete_ && sync_end_ > sync_start_ && !input_videos_.empty() &&
           calibration_times_.size() == input_videos_.size();
}

double Workspace::clip_camera_offset(int camera) const {
    return camera == 0 ? 0. : (sync_start_ + sync_end_) * .5 - calibration_times_[camera];
}

void Workspace::review_synced_clips() {
    clip_all_cameras_ = true;
    clip_camera_ = clip_sheet_page_ = 0;
    if (trim_) {
        clip_start_ = std::max(clip_start_,sync_start_);
        clip_end_ = std::min(clip_end_,sync_end_);
        trim_ = clip_end_ > clip_start_;
    }
    request_clip_probe();
    clip_time_ = trim_ ? clip_start_ : sync_start_;
}

void Workspace::draw_trim_range(double fps) {
    const double span = sync_end_ - sync_start_;
    const double step = std::min(1./fps,span);
    const auto origin = ImGui::GetCursorScreenPos();
    const float width = std::max(12.f,ImGui::GetContentRegionAvail().x);
    const float left = origin.x+4.f, right = origin.x+width-4.f;
    const auto pixel = [&](double t) { return left + float((t-sync_start_)/span)*(right-left); };
    const double in = trim_ ? clip_start_ : sync_start_;
    const double out = trim_ ? clip_end_ : sync_end_;
    ImGui::BeginDisabled(process_.running());
    ImGui::InvisibleButton("##Trim range",{width,16.f});
    const auto handle_id = ImGui::GetID("##Trim handle");
    const float mouse = ImGui::GetIO().MousePos.x;
    const auto edited_id = ImGui::GetID("##Trim changed");
    if (ImGui::IsItemActivated()) ImGui::GetStateStorage()->SetBool(edited_id,false);
    if (ImGui::IsItemActivated())
        ImGui::GetStateStorage()->SetBool(handle_id,std::abs(mouse-pixel(in)) <= std::abs(mouse-pixel(out)));
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left,1.f)) {
        const double t = sync_start_ + std::round(std::clamp((mouse-left)/(right-left),0.f,1.f)*span*fps)/fps;
        const bool moving_in = ImGui::GetStateStorage()->GetBool(handle_id);
        clip_start_ = moving_in ? std::clamp(t,sync_start_,std::max(sync_start_,out-step)) : in;
        clip_end_ = moving_in ? out : std::clamp(t,std::min(sync_end_,in+step),sync_end_);
        trim_ = true;
        ImGui::GetStateStorage()->SetBool(edited_id,true);
        clip_playing_ = false;
        clip_time_ = moving_in ? clip_start_ : std::max(clip_start_,clip_end_-step);
        request_clip_frame();
    }
    if (ImGui::IsItemDeactivated() && ImGui::GetStateStorage()->GetBool(edited_id))
        invalidate_reconstruction();
    ImGui::SetItemTooltip("Drag the left or right end to trim the synchronized clip");
    auto* draw = ImGui::GetWindowDrawList();
    const float y = origin.y+8.f;
    const auto color = ImGui::GetColorU32(ImGuiCol_SliderGrab);
    draw->AddLine({left,y},{right,y},ImGui::GetColorU32(ImGuiCol_FrameBg),5.f);
    const float x0 = pixel(trim_ ? clip_start_ : sync_start_), x1 = pixel(trim_ ? clip_end_ : sync_end_);
    draw->AddLine({x0,y},{x1,y},color,5.f);
    for (const float x : {x0,x1}) draw->AddRectFilled({x-3.f,y-7.f},{x+3.f,y+7.f},color,2.f);
    const float cursor = pixel(std::clamp(clip_time_,sync_start_,sync_end_));
    draw->AddLine({cursor,y-6.f},{cursor,y+6.f},ImGui::GetColorU32(ImGuiCol_Text),1.f);
    ImGui::EndDisabled();
}

void Workspace::start_sync() {
    if (process_.running()) return;
    if (frame_selection_pending_) {
        status_ = "Import the selected camera folders before synchronizing.";
        return;
    }
    if (input_videos_.size() < 2) {
        status_ = "Choose at least two camera videos or import two camera folders.";
        return;
    }
    if ((sync_mode_ == 3 && (manual_offsets_.size() != input_videos_.size() ||
        !std::all_of(manual_offsets_.begin(), manual_offsets_.end(), [](double v) { return std::isfinite(v); }))) ||
        (trim_ && (!std::isfinite(clip_start_) || !std::isfinite(clip_end_) || clip_start_ < 0 || clip_end_ <= clip_start_)) ||
        (override_fps_ && (!std::isfinite(fps_) || fps_ <= 0 || fps_ > 240)) ||
        (hold_out_ && (holdout_ < 0 || size_t(holdout_) >= input_videos_.size()))) {
        status_ = "Check synchronization, clip interval, frame rate, and camera index.";
        return;
    }
    wchar_t directory[MAX_PATH]{}, filename[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"blz", 0, filename)) {
        status_ = "Unable to create a temporary synchronization file.";
        return;
    }
    sync_file_ = filename;
    remove_if_present(sync_file_);
    invalidate_prepared_capture();
    const wchar_t* modes[] = {L"aligned", L"timecode", L"audio", L"manual", L"auto", L"visual"};
    std::vector<std::wstring> args{L"align-media", sync_file_.wstring(), modes[sync_mode_],
        L"-", L"-"};
    if (sync_mode_ == 3) args.push_back(format_manual_offsets());
    for (const auto& video : input_videos_) args.push_back(video.wstring());
    syncing_ = start_job(Stage::source, "Synchronization", cli_, args);
    if (!syncing_) { remove_if_present(sync_file_); sync_file_.clear(); }
    status_ = syncing_ ? "Synchronizing capture" : "Unable to start synchronization. See the log.";
}


void Workspace::finish_sync() {
    syncing_ = false;
    std::ifstream alignment(sync_file_);
    std::string tag;
    int version{};
    double start{}, end{};
    std::vector<double> times;
    if (process_.exit_code() == 0 && alignment >> tag >> version >> start >> end &&
        tag == "BLITZ_ALIGNMENT" && version == 1 && std::isfinite(start) &&
        std::isfinite(end) && end > start) {
        double time{};
        while (alignment >> time) times.push_back(time);
    }
    alignment.close();
    remove_if_present(sync_file_);
    remove_if_present(fs::path(sync_file_.wstring() + L".pending"));
    sync_file_.clear();
    if (times.size() == input_videos_.size() && times.size() >= 2 &&
        std::all_of(times.begin(), times.end(), [](double time) { return std::isfinite(time) && time >= 0; })) {
        calibration_times_ = std::move(times);
        sync_start_ = start;
        sync_end_ = end;
        sync_complete_ = true;
        review_synced_clips();
        status_ = "Review the synchronized cameras and set the clip in and out points.";
        autosave_project();
    } else {
        const auto& log = process_.log();
        auto end = log.size();
        while (end > 0 && (log[end - 1] == '\n' || log[end - 1] == '\r'))
            --end;
        const auto newline = end == 0 ? std::string::npos : log.find_last_of('\n', end - 1);
        std::string detail = newline == std::string::npos
            ? log.substr(0, end) : log.substr(newline + 1, end - newline - 1);
        if (detail.size() > 280)
            detail = detail.substr(detail.size() - 280);
        status_ = detail.empty()
            ? "Synchronization did not complete. Check the capture and log."
            : std::string("Synchronization failed: ") + detail;
        log_expanded_ = true;
    }
    closing_ = close_after_job_;
}

} // namespace blitz::desktop
