#include "workspace.hpp"
#include "theme.hpp"
#include "../render/path.hpp"

#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>

namespace blitz::desktop {

void Workspace::write_path(std::ostream& out) const {
    out << "BLITZ_PATH_1 " << path_frames_ << ' ' << path_keys_.size() << '\n';
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (const auto& [frame,c] : path_keys_) {
        out << frame << ' ' << c.width << ' ' << c.height << ' ' << c.fx << ' ' << c.fy << ' ' << c.cx << ' ' << c.cy;
        for (float x : c.world_to_camera) out << ' ' << x;
        out << '\n';
    }
}

void Workspace::read_path(std::istream& in) {
    int frames{}, count{};
    if (!(in >> frames >> count) || frames < 2 || frames > 100000 || count < 0 || count > frames) return;
    std::map<int,Camera> keys;
    for (int i=0; i<count; ++i) {
        int frame{};
        Camera c{};
        if (!(in >> frame >> c.width >> c.height >> c.fx >> c.fy >> c.cx >> c.cy) ||
            frame < 1 || frame > frames || c.width < 1 || c.height < 1 || c.width > 16384 || c.height > 16384 ||
            !(c.fx > 0 && c.fy > 0) || !std::isfinite(c.fx+c.fy+c.cx+c.cy)) return;
        for (auto& x : c.world_to_camera) if (!(in >> x) || !std::isfinite(x)) return;
        if (!keys.emplace(frame,c).second) return;
    }
    path_frames_ = frames;
    path_keys_ = std::move(keys);
}

std::filesystem::path Workspace::make_video_cameras() {
    std::vector<CameraSample> samples;
    if (path_keys_.empty()) samples = export_camera_track();
    else {
        if (path_keys_.size() < 2) throw std::runtime_error("Add a second camera keyframe to export the path.");
        std::vector<CameraSample> keys;
        if (path_keys_.begin()->first > 1) keys.push_back({path_keys_.begin()->second,0.f});
        for (const auto& [frame,camera] : path_keys_)
            keys.push_back({camera,float(frame-1)/(path_frames_-1)});
        if (path_keys_.rbegin()->first < path_frames_) keys.push_back({keys.back().camera,1.f});
        samples = sample_camera_path(keys,path_frames_);
    }
    GUID guid{};
    wchar_t name[40]{};
    if (FAILED(CoCreateGuid(&guid)) || !StringFromGUID2(guid,name,40))
        throw std::runtime_error("Unable to allocate a temporary camera sequence.");
    const auto file = std::filesystem::temp_directory_path()/(std::wstring(L"blitz-path-")+name+L".json");
    try { save_cameras(file,samples); }
    catch (...) { std::error_code error; std::filesystem::remove(file,error); throw; }
    return file;
}

void Workspace::draw_camera_path() {
    int frames = path_frames_;
    ImGui::SetNextItemWidth(135.f);
    if (ImGui::InputInt("Path frames",&frames)) {
        path_frames_ = std::clamp(frames,path_keys_.empty() ? 2 : std::max(2,path_keys_.rbegin()->first),100000);
        if (!preview_path_.empty()) stop_live_preview();
        autosave_project();
    }
    int frame = 1 + int(std::lround(playback_.time*(path_frames_-1)));
    if (theme::numeric_int("##Path timeline", frame, 1, path_frames_, "Frame %d")) {
        set_scene_playing(false);
        playback_.time = float(frame-1)/(path_frames_-1);
        live_dirty_ = true;
    }
    const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    for (const auto& [key,camera] : path_keys_) {
        const float x = lo.x + 5.f + (hi.x-lo.x-10.f)*(key-1)/(path_frames_-1);
        ImGui::GetWindowDrawList()->AddCircleFilled({x,hi.y-2.f},2.5f,ImGui::GetColorU32(ImGuiCol_CheckMark));
    }
    const bool keyed = path_keys_.count(frame) != 0;
    try {
        if (theme::button(keyed ? "Replace keyframe" : "Add keyframe")) {
            const auto track = export_camera_track();
            const auto sample = std::min_element(track.begin(),track.end(),[&](const auto& a,const auto& b) {
                return std::abs(a.time-playback_.time) < std::abs(b.time-playback_.time);
            });
            if (!path_keys_.empty() && (sample->camera.width != path_keys_.begin()->second.width ||
                sample->camera.height != path_keys_.begin()->second.height))
                throw std::runtime_error("Choose a camera with the same resolution as the other keyframes.");
            path_keys_[frame] = sample->camera;
            if (!preview_path_.empty()) stop_live_preview();
            autosave_project();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!keyed);
        const bool remove = theme::button("Remove keyframe");
        ImGui::EndDisabled();
        if (remove) {
            path_keys_.erase(frame);
            if (!preview_path_.empty()) stop_live_preview();
            autosave_project();
        }
        ImGui::BeginDisabled(path_keys_.size() < 2);
        const bool toggle = theme::button(preview_path_.empty() ? "Preview path" : "Exit path preview");
        ImGui::EndDisabled();
        if (toggle) {
            if (!preview_path_.empty()) stop_live_preview();
            else {
                const auto file = make_video_cameras();
                stop_live_preview();
                before_path_preview_ = {view_,free_view_,first_person_,orbit_yaw_,orbit_pitch_,orbit_roll_,
                                        free_fov_,orbit_distance_,pan_x_,pan_y_,dolly_};
                preview_path_ = file;
                snap_scene_camera(0);
                start_live_preview();
                if (!live_preview_) stop_live_preview();
            }
        }
    } catch (const std::exception& e) {
        status_ = e.what();
    }
}
}
