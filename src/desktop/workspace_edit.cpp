#include "workspace.hpp"
#include "theme.hpp"
#include "../capture/dataset.hpp"
#include "../core/json.hpp"
#include "../effects/timeline.hpp"
#include "../render/cameras.hpp"
#include "../render/path.hpp"

#include "imgui.h"
#include "imgui_stdlib.h"

#include <shobjidl.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;

constexpr ImVec4 kAccent{.76f, .60f, 1.f, 1.f};
constexpr ImVec4 kDim{.68f, .68f, .71f, 1.f};

bool numeric_float(const char* label, float& value, float low, float high,
                   const char* format = "%.3f", ImGuiSliderFlags flags = 0) {
    return blitz::desktop::theme::numeric_float(label, value, low, high, format, flags);
}

bool numeric_int(const char* label, int& value, int low, int high) {
    return blitz::desktop::theme::numeric_int(label, value, low, high);
}

bool file_exists(const fs::path& p) {
    if (p.empty()) return false;
    std::error_code ec;
    return fs::is_regular_file(p, ec);
}

fs::path resolve_u8_path(const std::string& raw, const fs::path& base_dir) {
    if (raw.empty()) return {};
    const fs::path p(wide(raw));
    std::error_code ec;
    if (p.is_absolute() || base_dir.empty())
        return fs::absolute(p, ec).lexically_normal();
    return fs::absolute(base_dir / p, ec).lexically_normal();
}

fs::path edit_file_dialog(HWND parent, bool saving, const wchar_t* label,
                          const wchar_t* pattern, const wchar_t* extension, bool folder = false) {
    Microsoft::WRL::ComPtr<IFileDialog> box;
    const auto id = saving ? CLSID_FileSaveDialog : CLSID_FileOpenDialog;
    if (FAILED(CoCreateInstance(id, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&box))))
        return {};
    const COMDLG_FILTERSPEC filters[] = {{label, pattern}, {L"All files", L"*.*"}};
    if (!folder) {
        box->SetFileTypes(2, filters);
        box->SetDefaultExtension(extension);
    }
    FILEOPENDIALOGOPTIONS options{};
    if (SUCCEEDED(box->GetOptions(&options)))
        box->SetOptions(options | FOS_FORCEFILESYSTEM | (folder ? FOS_PICKFOLDERS : 0));
    if (FAILED(box->Show(parent)))
        return {};
    Microsoft::WRL::ComPtr<IShellItem> result;
    if (FAILED(box->GetResult(&result)))
        return {};
    PWSTR raw{};
    if (FAILED(result->GetDisplayName(SIGDN_FILESYSPATH, &raw)))
        return {};
    fs::path path(raw);
    CoTaskMemFree(raw);
    return path;
}

fs::path find_saved_cameras(const fs::path& run_dir) {
    if (run_dir.empty()) return {};
    const auto json_cam = run_dir / "cameras.json";
    if (file_exists(json_cam)) return json_cam;
    const auto legacy_cam = run_dir / "cameras.blitzcam";
    return file_exists(legacy_cam) ? legacy_cam : fs::path{};
}

int count_cam_views(const fs::path& file) {
    if (file.empty()) return 0;
    if (blitz::is_camera_file(file)) {
        try { return int(blitz::load_cameras(file).size()); } catch (...) { return 0; }
    }
    std::ifstream in(file, std::ios::binary);
    if (!in) return 0;
    if (blitz::json::starts_with_json(in)) {
        try {
            bool has_bin = false;
            const auto root = blitz::json::parse_stream(in, &has_bin);
            if (root.is_object()) {
                if (const auto* views = root.find("views"); views && views->is_array())
                    return int(views->as_array().size());
            }
        } catch (...) {}
    }
    return 0;
}

blitz::effects::SceneBackend backend_from_renderer_index(int idx) {
    using blitz::effects::SceneBackend;
    switch (idx) {
    case 1: return SceneBackend::blitz_ray_global;
    case 2: return SceneBackend::blitz_ray_sorted;
    case 3: return SceneBackend::blitz_ellipsoid;
    default: return SceneBackend::blitz_splat;
    }
}

int renderer_index_from_backend(blitz::effects::SceneBackend b, int fallback) {
    using blitz::effects::SceneBackend;
    switch (b) {
    case SceneBackend::blitz_splat: return 0;
    case SceneBackend::blitz_ray_global: return 1;
    case SceneBackend::blitz_ray_sorted: return 2;
    case SceneBackend::blitz_ellipsoid: return 3;
    default: return fallback;
    }
}

bool icontains(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    return it != haystack.end();
}

} // namespace

void Workspace::ensure_edit_synced() {
    if (edit_.scenes.empty()) {
        blitz::effects::SceneSource s;
        s.id = "primary";
        edit_.scenes.push_back(std::move(s));
    }
    if (edit_.shots.empty()) {
        blitz::effects::EditShot shot;
        shot.scene_id = edit_.scenes.front().id;
        shot.duration = 3.0;
        edit_.shots.push_back(std::move(shot));
    }
    active_edit_shot_ = std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1);
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::effects::migrate_legacy_speed_ramp(shot.ramp, shot.duration, edit_.output.fps);
    active_retime_point_ = std::clamp(active_retime_point_, 0,
        std::max(0, int(shot.ramp.points.size()) - 1));
    if (shot.scene_id.empty() || !edit_.find_scene(shot.scene_id))
        shot.scene_id = edit_.scenes.front().id;
    active_edit_key_ = shot.keyframes.empty()
        ? 0
        : std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1);

    auto& primary = edit_.scenes.front();
    if (!output_.empty()) {
        const auto trained = render_scene_path();
        if (file_exists(trained) && primary.path.empty()) {
            primary.path = utf8(trained.wstring());
            primary.backend = backend_from_renderer_index(renderer_index_);
        }
        if (primary.cameras_path.empty()) {
            const auto run_dir = fs::path(wide(output_));
            const auto cam = find_saved_cameras(run_dir);
            if (!cam.empty())
                primary.cameras_path = utf8(cam.wstring());
            else if (!dataset_.empty() && file_exists(fs::path(wide(dataset_))))
                primary.cameras_path = dataset_;
        }
    }
    if (primary.backend != blitz::effects::SceneBackend::auto_detect) {
        renderer_index_ = renderer_index_from_backend(primary.backend, renderer_index_);
    }
    if (std::isfinite(edit_.output.fps) && edit_.output.fps > 0.0)
        video_fps_ = edit_.output.fps;
    edit_.output.include_camera_audio = export_camera_audio_;
    if (render_inspector_width_ == 360.0f && edit_.inspector_width != 360.0f)
        render_inspector_width_ = edit_.inspector_width;
}

bool Workspace::has_active_edit_scene() const {
    return file_exists(active_edit_scene_path());
}

std::filesystem::path Workspace::active_edit_scene_path() const {
    const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
    if (!edit_.scenes.empty()) {
        const std::string& sid = (!edit_.shots.empty() && active_edit_shot_ >= 0 &&
                                  active_edit_shot_ < int(edit_.shots.size()))
            ? edit_.shots[std::size_t(active_edit_shot_)].scene_id
            : edit_.scenes.front().id;
        const auto* sc = edit_.find_scene(sid);
        if (!sc) sc = &edit_.scenes.front();
        if (!sc->path.empty()) {
            const auto p = resolve_u8_path(sc->path, base);
            if (file_exists(p)) return p;
        }
    }
    if (!output_.empty()) {
        const auto p = render_scene_path();
        if (file_exists(p)) return p;
    }
    return {};
}

std::wstring Workspace::active_edit_cameras_arg() const {
    const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
    if (!edit_.scenes.empty()) {
        const std::string& sid = (!edit_.shots.empty() && active_edit_shot_ >= 0 &&
                                  active_edit_shot_ < int(edit_.shots.size()))
            ? edit_.shots[std::size_t(active_edit_shot_)].scene_id
            : edit_.scenes.front().id;
        const auto* sc = edit_.find_scene(sid);
        if (!sc) sc = &edit_.scenes.front();
        if (!sc->cameras_path.empty()) {
            const auto p = resolve_u8_path(sc->cameras_path, base);
            if (file_exists(p)) return p.wstring();
        }
    }
    if (!output_.empty()) {
        const auto cam = find_saved_cameras(fs::path(wide(output_)));
        if (!cam.empty()) return cam.wstring();
    }
    const auto model = active_edit_scene_path();
    if (!model.empty()) {
        const auto adj = find_saved_cameras(model.parent_path());
        if (!adj.empty()) return adj.wstring();
    }
    if (!dataset_.empty()) {
        const auto ds = resolve_u8_path(dataset_, base);
        if (file_exists(ds)) return ds.wstring();
    }
    return L"-";
}

std::wstring Workspace::active_edit_backend_arg() const {
    const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
    if (!edit_.scenes.empty()) {
        const std::string& sid = (!edit_.shots.empty() && active_edit_shot_ >= 0 &&
                                  active_edit_shot_ < int(edit_.shots.size()))
            ? edit_.shots[std::size_t(active_edit_shot_)].scene_id
            : edit_.scenes.front().id;
        const auto* sc = edit_.find_scene(sid);
        if (!sc) sc = &edit_.scenes.front();
        const auto resolved = blitz::effects::resolve_scene_backend(*sc, base);
        return wide(blitz::effects::backend_name(resolved));
    }
    return wide(blitz::effects::backend_name(backend_from_renderer_index(renderer_index_)));
}

void Workspace::sync_live_optics_session() {
    ensure_edit_synced();
    if (stage_ != Stage::render) {
        blitz::effects::OpticsState state{};
        state.enabled = false;
        state.finishing_enabled = false;
        blitz::json::Value doc;
        doc["lens"] = blitz::effects::optics_lens_to_json(state);
        doc["post"] = blitz::effects::optics_post_to_json(state);
        doc["preview_width"] = 0;
        render_session_.set_optics(blitz::json::dumps(doc, 0));
        live_dirty_ = true;
        return;
    }
    const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    const double local_t = std::clamp(double(playback_.time), 0.0, 1.0) * std::max(0.01, shot.duration);

    const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
    blitz::effects::OpticsState state = shot.optics;
    std::optional<blitz::effects::FrameState> evaluated;
    try {
        const auto* scene = edit_.find_scene(shot.scene_id);
        if (scene)
            evaluated = blitz::effects::evaluate_shot_frame(
                edit_, shot, blitz::effects::resolve_capture_times(*scene, base), local_t,
                edit_.output.width, edit_.output.height);
        if (evaluated) state = evaluated->optics;
    } catch (const std::exception& e) {
        if (live_preview_)
            status_ = std::string("Live timeline evaluation: ") + e.what();
    }
    if (!live_optics_preview_) {
        state.enabled = false;
        state.finishing_enabled = false;
    }
    blitz::json::Value doc;
    doc["lens"] = blitz::effects::optics_lens_to_json(state);
    doc["post"] = blitz::effects::optics_post_to_json(state);
    doc["preview_width"] = live_fast_resolution_ ? std::max(64, edit_.output.preview_width) : 0;
    doc["output_width"] = edit_.output.width;
    doc["output_height"] = edit_.output.height;
    doc["sensor_width_mm"] = shot.sensor_width_mm;
    if (const auto* sc = edit_.find_scene(shot.scene_id))
        doc["metres_per_unit"] = sc->metres_per_unit;
    if (evaluated && previewing_edit_shot_) {
        doc["evaluated_source_time"] = evaluated->source_time;
        doc["evaluated_focus_m"] = evaluated->focus_m;
        doc["evaluated_shutter_seconds"] = evaluated->shutter_seconds;
        doc["evaluated_motion_blur_samples"] = evaluated->motion_blur_samples;
        doc["evaluated_dynamic_motion_blur"] = evaluated->dynamic_motion_blur;
    }

    if (evaluated && previewing_edit_shot_) {
        blitz::json::Value frame;
        frame["focal_mm"] = evaluated->focal_mm;
        frame["vertical_fov_deg"] = evaluated->vertical_fov_deg;
        frame["focus_m"] = evaluated->focus_m;
        frame["source_time"] = evaluated->source_time;
        frame["snapped_capture"] = evaluated->snapped_capture;
        frame["shutter_seconds"] = evaluated->shutter_seconds;
        frame["motion_blur_samples"] = evaluated->motion_blur_samples;
        frame["dynamic_motion_blur"] = evaluated->dynamic_motion_blur;
        blitz::json::Value camera;
        camera["width"] = edit_.output.width;
        camera["height"] = edit_.output.height;
        camera["fx"] = double(evaluated->camera.fx);
        camera["fy"] = double(evaluated->camera.fy);
        camera["cx"] = double(evaluated->camera.cx);
        camera["cy"] = double(evaluated->camera.cy);
        blitz::json::Array c2w;
        for (double value : evaluated->c2w) c2w.emplace_back(value);
        camera["c2w"] = std::move(c2w);
        frame["camera"] = std::move(camera);
        doc["frame"] = std::move(frame);
    }

    if (const auto* wave = evaluated ? &evaluated->wave : nullptr;
        live_optics_preview_ && wave && *wave) {
        const auto& ew = **wave;
            blitz::json::Value wv;
            wv["enabled"] = true;
            {
                blitz::json::Array ctr;
                ctr.emplace_back(ew.center[0]);
                ctr.emplace_back(ew.center[1]);
                ctr.emplace_back(ew.center[2]);
                wv["center"] = std::move(ctr);
            }
            wv["radius"] = double(ew.radius);
            wv["age"] = double(ew.age);
            wv["sphere_min"] = double(ew.sphere_min);
            wv["sphere_max"] = double(ew.sphere_max);
            wv["overshoot"] = double(ew.overshoot);
            wv["particles"] = double(ew.particles);
            wv["particle_drift"] = double(ew.particle_drift);
            doc["wave"] = std::move(wv);
    }
    if (const auto* t3d = evaluated ? &evaluated->text3d : nullptr; t3d && *t3d) {
        const auto& et = **t3d;
        blitz::json::Value t3;
        t3["enabled"] = true;
        t3["text"] = et.text;
        t3["font"] = et.font;
        t3["bold"] = et.bold;
        {
            blitz::json::Array ctr, rv, uv, cl, gc;
            for (int i = 0; i < 3; ++i) {
                ctr.emplace_back(double(et.center[i]));
                rv.emplace_back(double(et.right[i]));
                uv.emplace_back(double(et.up[i]));
                cl.emplace_back(double(et.color[i]));
                gc.emplace_back(double(et.glow_color[i]));
            }
            t3["center"] = std::move(ctr);
            t3["right"] = std::move(rv);
            t3["up"] = std::move(uv);
            t3["color"] = std::move(cl);
            t3["glow_color"] = std::move(gc);
        }
        t3["height_world"] = double(et.height_world);
        t3["glow_strength"] = double(et.glow_strength);
        t3["glow_radius"] = double(et.glow_radius);
        t3["alpha"] = double(et.alpha);
        t3["depth_test"] = et.depth_test;
        t3["depth_feather"] = double(et.depth_feather);
        t3["reveal_chars"] = et.reveal_chars;
        doc["text3d"] = std::move(t3);
    }
    render_session_.set_optics(blitz::json::dumps(doc, 0));
    live_dirty_ = true;
}

void Workspace::capture_viewport_keyframe(bool replace_selected) {
    ensure_edit_synced();
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::Camera current{};
    bool have_cam = false;
    try {
        const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
        const auto* scene = edit_.find_scene(shot.scene_id);
        if (previewing_edit_shot_ && scene && (!shot.keyframes.empty() || !shot.imported_poses.empty())) {
            const auto evaluated = blitz::effects::evaluate_shot_frame(
                edit_, shot, blitz::effects::resolve_capture_times(*scene, base),
                double(playback_.time) * shot.duration,
                edit_.output.width, edit_.output.height);
            current = evaluated.camera;
            have_cam = true;
        } else if (!render_rig_cameras_.empty()) {
            const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
            current = blitz::move_camera(blitz::roll_camera(
                blitz::orbit_camera(render_rig_cameras_[std::size_t(slot)], orbit_yaw_, orbit_pitch_,
                                    rotation_distance(), render_down_),
                orbit_roll_), pan_x_, pan_y_, dolly_);
            blitz::set_vertical_fov(current, preview_fov());
            have_cam = true;
        } else {
            const auto track = export_camera_track();
            if (!track.empty()) {
                const auto sample = std::min_element(track.begin(), track.end(), [&](const auto& a, const auto& b) {
                    return std::abs(a.time - playback_.time) < std::abs(b.time - playback_.time);
                });
                current = sample->camera;
                have_cam = true;
            }
        }
    } catch (...) {}

    if (!have_cam) {
        blitz::Camera base{};
        base.width = edit_.output.width;
        base.height = edit_.output.height;
        base.fx = float(edit_.output.width * 35.0 / 36.0);
        base.fy = base.fx;
        base.cx = edit_.output.width * 0.5f;
        base.cy = edit_.output.height * 0.5f;
        base.world_to_camera[0] = 1.f;
        base.world_to_camera[5] = 1.f;
        base.world_to_camera[10] = 1.f;
        base.world_to_camera[11] = 2.5f;
        const blitz::CameraAxis down{0.f, 1.f, 0.f};
        current = blitz::move_camera(blitz::roll_camera(
            blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_, rotation_distance(), down), orbit_roll_),
            pan_x_, pan_y_, dolly_);
        blitz::set_vertical_fov(current, preview_fov());
    }

    const double at = std::clamp(double(playback_.time), 0.0, 1.0) * std::max(0.05, shot.duration);
    const double focus_dist = std::max(0.1, orbit_distance_);
    auto kf = blitz::effects::keyframe_from_camera(current, at, focus_dist, shot.sensor_width_mm);
    if (current.fy > 0.0f && current.height > 0 && edit_.output.width > 0 && edit_.output.height > 0) {
        const double vfov_deg = 2.0 * std::atan(0.5 * double(current.height) / double(current.fy)) *
                                (180.0 / 3.14159265358979323846);
        if (std::isfinite(vfov_deg) && vfov_deg >= 5.0 && vfov_deg <= 170.0) {
            kf.focal_mm = blitz::effects::vertical_fov_to_focal_length(
                vfov_deg, shot.sensor_width_mm, edit_.output.width, edit_.output.height);
        }
    }
    const int focal_idx = blitz::effects::find_optical_parameter("focal_mm");
    if (focal_idx >= 0 && shot.optics.overridden[std::size_t(focal_idx)])
        kf.focal_mm = std::clamp(double(shot.optics.values[std::size_t(focal_idx)]), 8.0, 300.0);
    shot.imported_poses.clear();
    int existing_index = -1;
    const double frame_tolerance = std::max(1e-4, 0.5 / std::max(1.0, edit_.output.fps));
    for (int i = 0; i < int(shot.keyframes.size()); ++i) {
        if (std::abs(shot.keyframes[std::size_t(i)].at - at) <= frame_tolerance) {
            existing_index = i;
            break;
        }
    }
    if (replace_selected && !shot.keyframes.empty() &&
        active_edit_key_ >= 0 && active_edit_key_ < int(shot.keyframes.size())) {
        existing_index = active_edit_key_;
    }
    if (existing_index >= 0) {
        kf.at = shot.keyframes[std::size_t(existing_index)].at;
        shot.keyframes[std::size_t(existing_index)] = std::move(kf);
        active_edit_key_ = existing_index;
    } else {
        shot.keyframes.push_back(std::move(kf));
        std::sort(shot.keyframes.begin(), shot.keyframes.end(),
                  [](const auto& a, const auto& b) { return a.at < b.at; });
        for (int i = 0; i < int(shot.keyframes.size()); ++i) {
            if (std::abs(shot.keyframes[std::size_t(i)].at - at) < 1e-4) {
                active_edit_key_ = i;
                break;
            }
        }
    }
    if (previewing_edit_shot_)
        sync_live_optics_session();
    live_dirty_ = true;
    autosave_project();
}

void Workspace::jump_viewport_to_keyframe(int key_index) {
    ensure_edit_synced();
    const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    if (key_index < 0 || key_index >= int(shot.keyframes.size())) return;
    set_scene_playing(false);
    playback_.time = float(std::clamp(shot.keyframes[std::size_t(key_index)].at / std::max(0.01, shot.duration), 0.0, 1.0));
    live_dirty_ = true;
}

void Workspace::delete_selected_edit_keyframe() {
    ensure_edit_synced();
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    if (shot.keyframes.empty() || active_edit_key_ < 0 ||
        active_edit_key_ >= int(shot.keyframes.size()))
        return;
    shot.keyframes.erase(shot.keyframes.begin() + active_edit_key_);
    active_edit_key_ = std::clamp(
        active_edit_key_, 0, std::max(0, int(shot.keyframes.size()) - 1));
    if (previewing_edit_shot_) stop_live_preview();
    live_dirty_ = true;
    autosave_project();
}

void Workspace::apply_rig_motion_to_shot() {
    ensure_edit_synced();
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::Camera current{};
    bool have_cam = false;
    try {
        const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
        const auto* scene = edit_.find_scene(shot.scene_id);
        if (previewing_edit_shot_ && scene && (!shot.keyframes.empty() || !shot.imported_poses.empty())) {
            const auto evaluated = blitz::effects::evaluate_shot_frame(
                edit_, shot, blitz::effects::resolve_capture_times(*scene, base),
                double(playback_.time) * shot.duration,
                edit_.output.width, edit_.output.height);
            current = evaluated.camera;
            have_cam = true;
        } else if (!render_rig_cameras_.empty()) {
            const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
            current = blitz::move_camera(blitz::roll_camera(
                blitz::orbit_camera(render_rig_cameras_[std::size_t(slot)], orbit_yaw_, orbit_pitch_,
                                    rotation_distance(), render_down_),
                orbit_roll_), pan_x_, pan_y_, dolly_);
            blitz::set_vertical_fov(current, preview_fov());
            have_cam = true;
        } else {
            const auto track = export_camera_track();
            if (!track.empty()) {
                const auto sample = std::min_element(track.begin(), track.end(), [&](const auto& a, const auto& b) {
                    return std::abs(a.time - playback_.time) < std::abs(b.time - playback_.time);
                });
                current = sample->camera;
                have_cam = true;
            }
        }
    } catch (...) {}

    if (!have_cam) {
        blitz::Camera base{};
        base.width = edit_.output.width;
        base.height = edit_.output.height;
        base.fx = float(edit_.output.width * 35.0 / 36.0);
        base.fy = base.fx;
        base.cx = edit_.output.width * 0.5f;
        base.cy = edit_.output.height * 0.5f;
        base.world_to_camera[0] = 1.f;
        base.world_to_camera[5] = 1.f;
        base.world_to_camera[10] = 1.f;
        base.world_to_camera[11] = 2.5f;
        current = blitz::move_camera(blitz::roll_camera(
            blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_, rotation_distance(), {0.f, 1.f, 0.f}), orbit_roll_),
            pan_x_, pan_y_, dolly_);
        blitz::set_vertical_fov(current, preview_fov());
    }

    const double focus_dist = std::max(0.1, orbit_distance_);
    const auto start_kf = blitz::effects::keyframe_from_camera(current, 0.0, focus_dist, shot.sensor_width_mm);
    const auto kind = static_cast<blitz::effects::MotionKind>(std::clamp(edit_motion_kind_, 0, 7));
    try {
        shot.keyframes = blitz::effects::generate_motion_keys(
            kind, start_kf, std::max(0.1, shot.duration),
            double(edit_motion_amount_), shot.up);
        shot.imported_poses.clear();
        active_edit_key_ = 0;
        orbit_yaw_ = orbit_pitch_ = orbit_roll_ = 0.f;
        pan_x_ = pan_y_ = dolly_ = 0.;
        orbit_distance_ = focus_dist;
        scene_navigation_ = {};
        live_dirty_ = true;
        if (previewing_edit_shot_) stop_live_preview();
        autosave_project();
        status_ = std::string("Generated ") + blitz::effects::motion_name(kind) + " camera motion.";
    } catch (const std::exception& e) {
        status_ = e.what();
    }
}

void Workspace::exit_edit_shot_preview_in_place() {
    if (!previewing_edit_shot_)
        return;
    previewing_edit_shot_ = false;
    free_view_ = true;
    scene_navigation_ = {};
    if (!edit_.shots.empty() && !render_rig_cameras_.empty()) {
        try {
            const auto& shot = edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
            if (const auto* scene = edit_.find_scene(shot.scene_id);
                scene && (!shot.keyframes.empty() || !shot.imported_poses.empty())) {
                const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
                const auto evaluated = blitz::effects::evaluate_shot_frame(
                    edit_, shot, blitz::effects::resolve_capture_times(*scene, base),
                    double(playback_.time) * shot.duration,
                    edit_.output.width, edit_.output.height);
                const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
                const blitz::Camera& rig = render_rig_cameras_[std::size_t(slot)];
                const double rad2deg = 180.0 / 3.14159265358979323846;
                using Vec = std::array<double, 3>;
                auto dot3 = [](const Vec& a, const Vec& b) {
                    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                };
                auto cross3 = [](const Vec& a, const Vec& b) -> Vec {
                    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
                };
                auto norm3 = [&](const Vec& v) -> Vec {
                    const double len = std::sqrt(dot3(v, v));
                    return len > 1e-12 ? Vec{v[0] / len, v[1] / len, v[2] / len} : Vec{0.0, 0.0, 1.0};
                };
                const Vec d = norm3({double(render_down_[0]), double(render_down_[1]), double(render_down_[2])});
                const Vec u0{double(rig.world_to_camera[4]), double(rig.world_to_camera[5]), double(rig.world_to_camera[6])};
                const Vec f0{double(rig.world_to_camera[8]), double(rig.world_to_camera[9]), double(rig.world_to_camera[10])};
                const Vec ft{double(evaluated.camera.world_to_camera[8]), double(evaluated.camera.world_to_camera[9]), double(evaluated.camera.world_to_camera[10])};
                const Vec rt{double(evaluated.camera.world_to_camera[0]), double(evaluated.camera.world_to_camera[1]), double(evaluated.camera.world_to_camera[2])};
                const double A = dot3(f0, d);
                const double B = -dot3(u0, d);
                const double C = dot3(ft, d);
                const double R = std::hypot(A, B);
                const double phi = std::atan2(B, A);
                const double cval = R > 1e-12 ? std::clamp(C / R, -1.0, 1.0) : 0.0;
                const double ac = std::acos(cval);
                double best_err = 1e30;
                float best_yaw = 0.0f, best_pitch = 0.0f;
                for (double cand_p : {phi + ac, phi - ac}) {
                    const double p = std::atan2(std::sin(cand_p), std::cos(cand_p));
                    const Vec fp{std::cos(p) * f0[0] - std::sin(p) * u0[0],
                                 std::cos(p) * f0[1] - std::sin(p) * u0[1],
                                 std::cos(p) * f0[2] - std::sin(p) * u0[2]};
                    const Vec fp_h_raw{fp[0] - dot3(fp, d) * d[0], fp[1] - dot3(fp, d) * d[1], fp[2] - dot3(fp, d) * d[2]};
                    const Vec ft_h_raw{ft[0] - dot3(ft, d) * d[0], ft[1] - dot3(ft, d) * d[1], ft[2] - dot3(ft, d) * d[2]};
                    double y = 0.0;
                    if (dot3(fp_h_raw, fp_h_raw) > 1e-10 && dot3(ft_h_raw, ft_h_raw) > 1e-10) {
                        const Vec fp_h = norm3(fp_h_raw);
                        const Vec ft_h = norm3(ft_h_raw);
                        y = std::atan2(dot3(cross3(d, fp_h), ft_h), dot3(fp_h, ft_h));
                    }
                    const float y_deg = float(y * rad2deg);
                    const float p_deg = float(p * rad2deg);
                    const blitz::Camera test_yp = blitz::orbit_camera(rig, y_deg, p_deg, 0.0, render_down_);
                    const double dx = double(test_yp.world_to_camera[8]) - ft[0];
                    const double dy = double(test_yp.world_to_camera[9]) - ft[1];
                    const double dz = double(test_yp.world_to_camera[10]) - ft[2];
                    const double err = dx * dx + dy * dy + dz * dz;
                    if (err < best_err) {
                        best_err = err;
                        best_yaw = y_deg;
                        best_pitch = p_deg;
                    }
                }
                const blitz::Camera yp = blitz::orbit_camera(rig, best_yaw, best_pitch, rotation_distance(), render_down_);
                const Vec rx{double(yp.world_to_camera[0]), double(yp.world_to_camera[1]), double(yp.world_to_camera[2])};
                const Vec uy{double(yp.world_to_camera[4]), double(yp.world_to_camera[5]), double(yp.world_to_camera[6])};
                const float roll_deg = float(std::atan2(dot3(rt, uy), dot3(rt, rx)) * rad2deg);
                const blitz::Camera orbited = blitz::roll_camera(yp, roll_deg);
                orbit_yaw_ = best_yaw;
                orbit_pitch_ = best_pitch;
                orbit_roll_ = roll_deg;
                pan_x_ = double(orbited.world_to_camera[3]) - double(evaluated.camera.world_to_camera[3]);
                pan_y_ = double(orbited.world_to_camera[7]) - double(evaluated.camera.world_to_camera[7]);
                dolly_ = double(orbited.world_to_camera[11]) - double(evaluated.camera.world_to_camera[11]);
            }
        } catch (...) {}
    }
    sync_live_optics_session();
    live_dirty_ = true;
}

void Workspace::toggle_edit_shot_preview() {
    if (!preview_path_.empty()) {
        stop_live_preview();
        start_live_preview();
        return;
    }
    if (previewing_edit_shot_) {
        exit_edit_shot_preview_in_place();
        status_ = "Exited camera path view.";
        return;
    }
    ensure_edit_synced();
    const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    if (shot.keyframes.empty() && shot.imported_poses.empty()) {
        status_ = "Add keyframes, generate a camera move, or import a camera path first.";
        return;
    }
    try {
        before_path_preview_ = {view_, free_view_, first_person_, orbit_yaw_, orbit_pitch_, orbit_roll_,
                                free_fov_, orbit_distance_, pan_x_, pan_y_, dolly_};
        previewing_edit_shot_ = true;
        free_view_ = false;
        scene_navigation_ = {};
        if (!live_preview_) {
            start_live_preview();
            if (!live_preview_) {
                previewing_edit_shot_ = false;
                return;
            }
        } else {
            sync_live_optics_session();
            live_dirty_ = true;
        }
        status_ = "Camera path view active (press 0 / Numpad 0 to toggle).";
    } catch (const std::exception& e) {
        previewing_edit_shot_ = false;
        status_ = e.what();
    }
}

std::filesystem::path Workspace::write_temp_edit_job_file() {
    ensure_edit_synced();
    auto job_copy = edit_;
    const auto active_model = active_edit_scene_path();
    if (active_model.empty() || !file_exists(active_model))
        throw std::runtime_error("Choose a trained scene before exporting.");

    auto& primary = job_copy.scenes.front();
    if (primary.path.empty())
        primary.path = utf8(active_model.wstring());

    // If the active shot has no keyframes/imported poses yet, bake the current viewport camera track (or legacy path_keys_)!
    auto& shot0 = job_copy.shots[std::size_t(active_edit_shot_)];
    if (shot0.keyframes.empty() && shot0.imported_poses.empty()) {
        if (!path_keys_.empty() && path_keys_.size() >= 2) {
            std::vector<blitz::CameraSample> keys;
            if (path_keys_.begin()->first > 1) keys.push_back({path_keys_.begin()->second, 0.f});
            for (const auto& [frame, cam] : path_keys_)
                keys.push_back({cam, float(frame - 1) / float(std::max(1, path_frames_ - 1))});
            if (path_keys_.rbegin()->first < path_frames_) keys.push_back({keys.back().camera, 1.f});
            const auto sampled = blitz::sample_camera_path(keys, path_frames_);
            blitz::effects::import_camera_samples(job_copy, sampled, active_edit_shot_);
        } else {
            try {
                const auto track = export_camera_track();
                if (track.size() >= 2)
                    blitz::effects::import_camera_samples(job_copy, track, active_edit_shot_);
                else if (track.size() == 1) {
                    const double focus_d = std::max(0.1, rotation_distance() - dolly_);
                    shot0.keyframes.push_back(blitz::effects::keyframe_from_camera(track[0].camera, 0.0, focus_d, shot0.sensor_width_mm));
                    shot0.keyframes.push_back(blitz::effects::keyframe_from_camera(track[0].camera, shot0.duration, focus_d, shot0.sensor_width_mm));
                }
            } catch (...) {
                blitz::Camera base{};
                base.width = job_copy.output.width;
                base.height = job_copy.output.height;
                base.fx = float(job_copy.output.width * 35.0 / 36.0);
                base.fy = base.fx;
                base.cx = job_copy.output.width * 0.5f;
                base.cy = job_copy.output.height * 0.5f;
                base.world_to_camera[0] = 1.f;
                base.world_to_camera[5] = 1.f;
                base.world_to_camera[10] = 1.f;
                base.world_to_camera[11] = 2.5f;
                const auto cam = blitz::move_camera(blitz::roll_camera(
                    blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_, rotation_distance(), {0.f, 1.f, 0.f}), orbit_roll_),
                    pan_x_, pan_y_, dolly_);
                auto framed_cam = cam;
                blitz::set_vertical_fov(framed_cam, preview_fov());
                const double focus_d = std::max(0.1, rotation_distance() - dolly_);
                shot0.keyframes.push_back(blitz::effects::keyframe_from_camera(framed_cam, 0.0, focus_d, shot0.sensor_width_mm));
                shot0.keyframes.push_back(blitz::effects::keyframe_from_camera(framed_cam, shot0.duration, focus_d, shot0.sensor_width_mm));
            }
        }
    }

    if (job_copy.output.include_camera_audio && job_copy.output.audio_file.empty() && !prepared_dataset_.empty()) {
        const auto prepared = fs::absolute(prepared_dataset_);
        const auto automatic = prepared.parent_path() / (prepared.stem().wstring() + L".frames") / L"source_audio.m4a";
        if (file_exists(automatic))
            job_copy.output.audio_file = utf8(automatic.wstring());
    }

    const fs::path base_dir = project_.empty() ? active_model.parent_path() : project_.parent_path();
    for (auto& sc : job_copy.scenes) {
        if (!sc.path.empty()) sc.path = utf8(resolve_u8_path(sc.path, base_dir).wstring());
        if (!sc.cameras_path.empty()) sc.cameras_path = utf8(resolve_u8_path(sc.cameras_path, base_dir).wstring());
        if (!sc.capture_times_file.empty()) sc.capture_times_file = utf8(resolve_u8_path(sc.capture_times_file, base_dir).wstring());
    }
    if (!job_copy.output.audio_file.empty())
        job_copy.output.audio_file = utf8(resolve_u8_path(job_copy.output.audio_file, base_dir).wstring());
    for (auto& sh : job_copy.shots) {
        if (!sh.keyframes.empty()) {
            if (sh.keyframes.front().at > 1e-6) {
                auto first = sh.keyframes.front();
                first.at = 0.0;
                sh.keyframes.insert(sh.keyframes.begin(), first);
            } else {
                sh.keyframes.front().at = 0.0;
            }
            if (sh.keyframes.back().at < sh.duration - 1e-5) {
                auto last = sh.keyframes.back();
                last.at = sh.duration;
                sh.keyframes.push_back(last);
            } else {
                sh.keyframes.back().at = sh.duration;
            }
        }
        if (!sh.transition.mask_file.empty())
            sh.transition.mask_file = utf8(resolve_u8_path(sh.transition.mask_file, base_dir).wstring());
    }

    GUID guid{};
    wchar_t name[40]{};
    if (FAILED(CoCreateGuid(&guid)) || !StringFromGUID2(guid, name, 40))
        throw std::runtime_error("Unable to create temporary edit render specification.");
    const auto temp_file = fs::temp_directory_path() / (std::wstring(L"blitz-edit-job-") + name + L".json");
    blitz::effects::save_edit_project_file(temp_file, job_copy);
    return temp_file;
}

void Workspace::start_edit_video_export(bool quick_preview) {
    ensure_edit_synced();
    if (!has_active_edit_scene()) {
        status_ = "Choose or train a scene before exporting video.";
        return;
    }
    const auto selected = edit_file_dialog(window_, true,
        quick_preview ? L"Quick preview MP4" : L"Final MP4 video", L"*.mp4", L"mp4");
    if (selected.empty())
        return;
    try {
        std::error_code ec;
        if (!edit_job_file_.empty()) fs::remove(edit_job_file_, ec);
        edit_job_file_ = write_temp_edit_job_file();
    } catch (const std::exception& e) {
        status_ = e.what();
        return;
    }
    video_output_ = selected;
    stop_live_preview();
    const std::wstring cmd = quick_preview ? L"edit-preview" : L"edit-render";
    const char* label = quick_preview ? "Quick preview export" : "Final video export";
    if (start_job(Stage::render, label, cli_, {cmd, edit_job_file_.wstring(), L"--output", selected.wstring()})) {
        video_stage_ = quick_preview ? VideoStage::edit_preview : VideoStage::edit_final;
        status_ = quick_preview ? "Exporting quick pinhole preview MP4..." : "Rendering final optical MP4...";
    } else {
        std::error_code ec;
        fs::remove(edit_job_file_, ec);
        edit_job_file_.clear();
        status_ = "Unable to start video export. See the log.";
    }
}

void Workspace::start_edit_still_render() {
    ensure_edit_synced();
    if (!has_active_edit_scene()) {
        status_ = "Choose or train a scene before rendering an image.";
        return;
    }
    const auto selected = image_format_ == 0
        ? edit_file_dialog(window_, true, L"PNG image", L"*.png", L"png")
        : edit_file_dialog(window_, true, L"JPEG image", L"*.jpg;*.jpeg", L"jpg");
    if (selected.empty())
        return;
    auto ext = selected.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
    if ((image_format_ == 0 && ext != L".png") ||
        (image_format_ == 1 && ext != L".jpg" && ext != L".jpeg")) {
        status_ = "Choose a filename matching the selected image format.";
        return;
    }
    try {
        std::error_code ec;
        if (!edit_job_file_.empty()) fs::remove(edit_job_file_, ec);
        edit_job_file_ = write_temp_edit_job_file();
    } catch (const std::exception& e) {
        status_ = e.what();
        return;
    }
    const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    const double t_sec = std::clamp(double(playback_.time), 0.0, 1.0) * std::max(0.01, shot.duration);
    preview_file_ = selected;
    scene_render_displayed_ = false;
    stop_live_preview();
    if (start_job(Stage::render, "Image render", cli_,
                  {L"edit-frame", edit_job_file_.wstring(), selected.wstring(),
                   L"--shot", std::to_wstring(active_edit_shot_),
                   L"--time", std::to_wstring(t_sec)})) {
        status_ = "Rendering still image...";
    } else {
        std::error_code ec;
        fs::remove(edit_job_file_, ec);
        edit_job_file_.clear();
        status_ = "Unable to start image render. See the log.";
    }
}

void Workspace::draw_edit_scene() {
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    auto* scene = edit_.find_scene(shot.scene_id);
    if (!scene) scene = &edit_.scenes.front();

    // Active Scene & Renderer Adapter
    if (ImGui::CollapsingHeader("Scene & Renderer", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto active_path = active_edit_scene_path();
        if (!active_path.empty())
            ImGui::TextColored(kDim, "%s", active_path.filename().u8string().c_str());
        else
            ImGui::TextColored(kDim, "No trained scene selected");

        if (theme::small_button("Open external model...")) {
            const auto chosen = edit_file_dialog(window_, false, L"Blitz model",
                                                 L"*.ply;*.blitz", L"ply");
            if (!chosen.empty()) {
                scene->path = utf8(chosen.wstring());
                scene->backend = blitz::effects::SceneBackend::auto_detect;
                const auto adj = find_saved_cameras(chosen.parent_path());
                if (!adj.empty()) scene->cameras_path = utf8(adj.wstring());
                else scene->cameras_path.clear();
                stop_live_preview();
                autosave_project();
            }
        }
        if (!output_.empty() && file_exists(render_scene_path())) {
            ImGui::SameLine();
            if (theme::small_button("Use trained project scene")) {
                scene->path = utf8(render_scene_path().wstring());
                scene->backend = backend_from_renderer_index(renderer_index_);
                const auto cam = find_saved_cameras(fs::path(wide(output_)));
                scene->cameras_path = cam.empty() ? dataset_ : utf8(cam.wstring());
                stop_live_preview();
                autosave_project();
            }
        }

        int renderer = renderer_index_from_backend(scene->backend, -1);
        if (draw_renderer_controls(renderer, true)) {
            scene->backend = renderer < 0 ? blitz::effects::SceneBackend::auto_detect : backend_from_renderer_index(renderer);
            if (scene->backend != blitz::effects::SceneBackend::auto_detect) {
                renderer_index_ = renderer_index_from_backend(scene->backend, renderer_index_);
                live_dirty_ = true;
            }
            if (scene->backend == blitz::effects::SceneBackend::auto_detect)
                stop_live_preview();
            autosave_project();
        }
    }
}

void Workspace::draw_edit_camera_and_shots() {
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];

    // Shots & Keyframes
    if (ImGui::CollapsingHeader("Shots & Keyframes", ImGuiTreeNodeFlags_DefaultOpen)) {
        std::string shot_label = "Shot " + std::to_string(active_edit_shot_ + 1) +
                                 " (" + std::to_string(int(std::lround(shot.duration * edit_.output.fps))) + "f)";
        ImGui::SetNextItemWidth(145.f);
        if (ImGui::BeginCombo("##ActiveShot", shot_label.c_str())) {
            for (int i = 0; i < int(edit_.shots.size()); ++i) {
                const std::string lbl = "Shot " + std::to_string(i + 1);
                if (ImGui::Selectable(lbl.c_str(), active_edit_shot_ == i)) {
                    active_edit_shot_ = i;
                    active_edit_key_ = 0;
                    if (previewing_edit_shot_) stop_live_preview();
                    sync_live_optics_session();
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (theme::small_button("+ Shot")) {
            auto copy = shot;
            copy.transition = {};
            copy.transition.kind = blitz::effects::TransitionKind::crossfade;
            copy.transition.duration_seconds = 0.35;
            edit_.shots.push_back(std::move(copy));
            active_edit_shot_ = int(edit_.shots.size()) - 1;
            active_edit_key_ = 0;
            autosave_project();
        }
        if (edit_.shots.size() > 1) {
            ImGui::SameLine();
            if (theme::small_button("Remove")) {
                edit_.shots.erase(edit_.shots.begin() + active_edit_shot_);
                active_edit_shot_ = std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1);
                active_edit_key_ = 0;
                autosave_project();
                return;
            }
        }

        double dur = shot.duration;
        ImGui::SetNextItemWidth(120.f);
        if (ImGui::InputDouble("Shot duration (s)", &dur, 0.25, 1.0, "%.2f")) {
            dur = std::clamp(dur, 0.1, 600.0);
            if (!shot.keyframes.empty() && shot.duration > 0.0) {
                const double scale = dur / shot.duration;
                for (auto& kf : shot.keyframes) kf.at *= scale;
                for (auto& ip : shot.imported_poses) ip.at *= scale;
            }
            shot.duration = dur;
            if (previewing_edit_shot_) stop_live_preview();
            autosave_project();
        }

        int curve_idx = shot.curve == blitz::effects::CurveKind::linear ? 1 : 0;
        ImGui::SetNextItemWidth(145.f);
        if (ImGui::Combo("Interpolation", &curve_idx, "PCHIP + SLERP\0Linear + SLERP\0")) {
            shot.curve = curve_idx == 1 ? blitz::effects::CurveKind::linear : blitz::effects::CurveKind::pchip;
            if (previewing_edit_shot_) stop_live_preview();
            autosave_project();
        }

        if (theme::button(previewing_edit_shot_ ? "Exit Camera Preview" : "Enter Camera Preview", ImVec2(-1.f, 0.f)))
            toggle_edit_shot_preview();

        if (theme::small_button("Insert Key (I)")) capture_viewport_keyframe(false);
        ImGui::SetItemTooltip("Insert or update the camera pose, framing, and lens at the current frame. Shortcut: I");
        if (!shot.keyframes.empty()) {
            ImGui::SameLine();
            if (theme::small_button("Update Key")) capture_viewport_keyframe(true);
            ImGui::SameLine();
            if (theme::small_button("Clear")) {
                shot.keyframes.clear();
                shot.imported_poses.clear();
                active_edit_key_ = 0;
                if (previewing_edit_shot_) stop_live_preview();
                autosave_project();
            }
        }

        if (!shot.imported_poses.empty()) {
            ImGui::TextColored(kDim, "Imported path active (%zu frames)", shot.imported_poses.size());
        } else if (!shot.keyframes.empty()) {
            active_edit_key_ = std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1);
            ImGui::BeginChild("KeyframeList", ImVec2(0.f, std::min(115.f, float(shot.keyframes.size()) * 24.f + 8.f)),
                              ImGuiChildFlags_Borders);
            for (int k = 0; k < int(shot.keyframes.size()); ++k) {
                ImGui::PushID(k);
                const auto& kf = shot.keyframes[std::size_t(k)];
                char row[96];
                std::snprintf(row, sizeof(row), "#%d  t=%.2fs  %.1fmm  roll=%.1f",
                              k + 1, kf.at, kf.focal_mm, kf.roll);
                if (ImGui::Selectable(row, active_edit_key_ == k)) {
                    active_edit_key_ = k;
                    jump_viewport_to_keyframe(k);
                }
                ImGui::PopID();
            }
            ImGui::EndChild();

            auto& sel = shot.keyframes[std::size_t(active_edit_key_)];
            bool kf_edited = false;
            bool key_deleted = false;
            double selected_time = sel.at;
            ImGui::Spacing();
            ImGui::TextColored(kAccent, "Key %d", active_edit_key_ + 1);
            ImGui::Separator();
            if (!ImGui::BeginTable("SelectedKeyProperties", 2,
                                   ImGuiTableFlags_SizingStretchProp |
                                   ImGuiTableFlags_NoSavedSettings))
                return;
            ImGui::TableSetupColumn("Property", ImGuiTableColumnFlags_WidthFixed, 112.f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
            auto next_property = [](const char* label) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(label);
                ImGui::TableNextColumn();
                ImGui::SetNextItemWidth(-FLT_MIN);
            };

            next_property("Time (s)");
            if (ImGui::InputDouble("##KeyTime", &sel.at, 0.05, 0.25, "%.3f")) {
                const double minimum = active_edit_key_ > 0
                    ? shot.keyframes[std::size_t(active_edit_key_ - 1)].at + 0.001 : 0.0;
                const double maximum = active_edit_key_ + 1 < int(shot.keyframes.size())
                    ? shot.keyframes[std::size_t(active_edit_key_ + 1)].at - 0.001 : shot.duration;
                sel.at = std::clamp(sel.at, minimum, maximum);
                kf_edited = true;
            }
            next_property("Focal (mm)");
            kf_edited |= ImGui::InputDouble("##KeyFocal", &sel.focal_mm, 1.0, 5.0, "%.1f");
            sel.focal_mm = std::clamp(sel.focal_mm, 8.0, 300.0);
            double fov = blitz::effects::focal_length_to_vertical_fov(
                sel.focal_mm, shot.sensor_width_mm, edit_.output.width, edit_.output.height);
            next_property("FOV (deg)");
            if (ImGui::InputDouble("##KeyFov", &fov, 0.5, 5.0, "%.1f")) {
                sel.focal_mm = blitz::effects::vertical_fov_to_focal_length(
                    std::clamp(fov, 5.0, 170.0), shot.sensor_width_mm,
                    edit_.output.width, edit_.output.height);
                kf_edited = true;
            }
            if (kf_edited && free_view_) {
                free_fov_ = float(blitz::effects::focal_length_to_vertical_fov(
                    sel.focal_mm, shot.sensor_width_mm, edit_.output.width, edit_.output.height));
            }
            next_property("Roll (deg)");
            kf_edited |= ImGui::InputDouble("##KeyRoll", &sel.roll, 1.0, 5.0, "%.1f");
            float position[3]{
                float(sel.position[0]), float(sel.position[1]), float(sel.position[2])
            };
            next_property("Position");
            if (ImGui::InputFloat3("##KeyPosition", position, "%.3f")) {
                sel.position = {position[0], position[1], position[2]};
                kf_edited = true;
            }
            float target[3]{
                float(sel.target[0]), float(sel.target[1]), float(sel.target[2])
            };
            next_property("Target");
            if (ImGui::InputFloat3("##KeyTarget", target, "%.3f")) {
                sel.target = {target[0], target[1], target[2]};
                kf_edited = true;
            }
            next_property("Orientation");
            kf_edited |= ImGui::Checkbox("Aim at target", &sel.aim);
            if (!sel.aim) {
                float rotation[4]{
                    float(sel.rotation[0]), float(sel.rotation[1]),
                    float(sel.rotation[2]), float(sel.rotation[3])
                };
                next_property("Rotation (wxyz)");
                if (ImGui::InputFloat4("##KeyRotation", rotation, "%.3f")) {
                    sel.rotation = {rotation[0], rotation[1], rotation[2], rotation[3]};
                    kf_edited = true;
                }
            }
            next_property("Focus");
            bool explicit_focus = sel.has_focus;
            if (ImGui::Checkbox("Explicit", &explicit_focus)) {
                sel.has_focus = explicit_focus;
                kf_edited = true;
            }
            if (sel.has_focus) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(100.f);
                kf_edited |= ImGui::InputDouble("##KeyFocus", &sel.focus_m, 0.05, 0.5, "%.3f m");
                sel.focus_m = std::max(0.01, sel.focus_m);
            }
            ImGui::EndTable();

            ImGui::Spacing();
            if (theme::small_button("Delete key (Del)")) {
                delete_selected_edit_keyframe();
                kf_edited = true;
                key_deleted = true;
            }
            if (!key_deleted) {
                ImGui::SameLine();
                if (ImGui::Checkbox("Optics key", &sel.own_optics)) {
                    if (sel.own_optics)
                        sel.optics = shot.optics;
                    kf_edited = true;
                }
                selected_time = sel.at;
            }
            if (kf_edited) {
                if (!key_deleted) {
                    std::sort(shot.keyframes.begin(), shot.keyframes.end(),
                              [](const auto& a, const auto& b) { return a.at < b.at; });
                    auto found = std::find_if(shot.keyframes.begin(), shot.keyframes.end(),
                                              [selected_time](const auto& key) {
                                                  return std::abs(key.at - selected_time) < 1e-9;
                                              });
                    if (found != shot.keyframes.end())
                        active_edit_key_ = int(std::distance(shot.keyframes.begin(), found));
                }
                if (previewing_edit_shot_) stop_live_preview();
                live_dirty_ = true;
                autosave_project();
            }
        }
    }

    // Camera Rig Movements & Path Import
    if (ImGui::CollapsingHeader("Camera Movements & Import", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* motions[] = {
            "Dolly (Forward / Back)",
            "Truck (Left / Right)",
            "Boom / Jib (Up / Down)",
            "Pan (Yaw Target)",
            "Tilt (Pitch Target)",
            "Roll (Dutch Angle)",
            "Orbit (Around Target)",
            "Focal-Length Zoom"
        };
        ImGui::SetNextItemWidth(-1.f);
        ImGui::Combo("##MotionPreset", &edit_motion_kind_, motions, IM_ARRAYSIZE(motions));
        const bool angular = (edit_motion_kind_ >= 3 && edit_motion_kind_ <= 6);
        const bool zoom = (edit_motion_kind_ == 7);
        const char* unit_fmt = angular ? "Amount: %.1f deg" : (zoom ? "Zoom delta: %+.2fx" : "Distance: %+.2f m");
        ImGui::SetNextItemWidth(-1.f);
        ImGui::DragFloat("##MotionAmount", &edit_motion_amount_,
                         angular ? 1.0f : 0.05f,
                         angular ? -360.f : (zoom ? -0.8f : -20.f),
                         angular ? 360.f : (zoom ? 4.0f : 20.f),
                         unit_fmt);
        if (theme::button("Generate Camera Move from Current View", ImVec2(-1.f, 0.f)))
            apply_rig_motion_to_shot();

        if (theme::button("Import Camera Path JSON...", ImVec2(-1.f, 0.f))) {
            const auto path = edit_file_dialog(window_, false, L"Camera path JSON",
                                               L"*.json;*.blitzcam", L"json");
            if (!path.empty()) {
                try {
                    if (blitz::is_camera_file(path)) {
                        blitz::effects::import_camera_samples(edit_, blitz::load_cameras(path), active_edit_shot_);
                    } else {
                        std::ifstream in(path, std::ios::binary);
                        if (!in) throw std::runtime_error("Cannot open camera path file.");
                        blitz::effects::import_camera_path(edit_, blitz::json::parse_stream(in), active_edit_shot_);
                    }
                    active_edit_key_ = 0;
                    if (previewing_edit_shot_) stop_live_preview();
                    autosave_project();
                    status_ = "Imported camera path.";
                } catch (const std::exception& e) {
                    status_ = std::string("Camera import failed: ") + e.what();
                }
            }
        }
    }
}

void Workspace::draw_edit_timeline() {
    ensure_edit_synced();
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::effects::migrate_legacy_speed_ramp(shot.ramp, shot.duration, edit_.output.fps);
    ImGui::BeginChild("EditTimeline", ImVec2(0.0f, edit_timeline_minimized_ ? 36.0f : 230.0f),
                      ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);

    if (theme::small_button(edit_timeline_minimized_ ? "Expand" : "Minimize"))
        edit_timeline_minimized_ = !edit_timeline_minimized_;
    ImGui::SameLine();
    if (theme::small_button(playback_.playing ? "Pause" : "Play"))
        set_scene_playing(!playback_.playing);
    ImGui::SameLine();
    double current_seconds = double(playback_.time) * shot.duration;
    ImGui::SetNextItemWidth(95.0f);
    if (ImGui::InputDouble("Time (s)", &current_seconds, 1.0 / edit_.output.fps,
                           0.25, "%.3f")) {
        playback_.time = float(std::clamp(current_seconds / shot.duration, 0.0, 1.0));
        live_dirty_ = true;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("Frame %d / %d",
        int(std::lround(double(playback_.time) * std::max(0, blitz::effects::shot_frame_count(shot, edit_.output.fps) - 1))) + 1,
        blitz::effects::shot_frame_count(shot, edit_.output.fps));
    ImGui::SameLine();
    if (ImGui::Checkbox("Camera", &edit_camera_track_visible_)) {}
    ImGui::SameLine();
    if (ImGui::Checkbox("Optics", &edit_optics_track_visible_)) {}
    ImGui::SameLine();
    if (theme::small_button("Insert Key (I)"))
        capture_viewport_keyframe(false);
    ImGui::SetItemTooltip("Insert or update camera and optics at the playhead.");
    ImGui::SameLine();
    if (theme::small_button(previewing_edit_shot_ ? "Exit Camera (0)" : "Preview Camera (0)"))
        toggle_edit_shot_preview();
    ImGui::SetItemTooltip("Toggle camera path preview (0 / Numpad 0).");
    if (edit_timeline_minimized_) {
        ImGui::EndChild();
        return;
    }
    ImGui::SameLine();
    if (theme::small_button("Reverse")) {
        std::swap(shot.source.start, shot.source.end);
        shot.source.remap = true;
        autosave_project();
        live_dirty_ = true;
    }
    const bool compact_header = ImGui::GetContentRegionAvail().x < 650.0f;
    if (!compact_header)
        ImGui::SameLine();
    else
        ImGui::NewLine();
    bool source_changed = false;
    ImGui::SetNextItemWidth(compact_header ? 92.0f : 75.0f);
    source_changed |= ImGui::InputDouble("In##source", &shot.source.start, 0.01, 0.1, "%.2f");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(compact_header ? 92.0f : 75.0f);
    source_changed |= ImGui::InputDouble("Out##source", &shot.source.end, 0.01, 0.1, "%.2f");
    ImGui::SameLine();
    source_changed |= ImGui::Checkbox("Freeze", &shot.source.has_freeze);
    if (shot.source.has_freeze) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(75.0f);
        source_changed |= ImGui::InputDouble("At##freeze", &shot.source.freeze_at, 0.01, 0.1, "%.2f");
    }
    ImGui::SameLine();
    source_changed |= ImGui::Checkbox("Snap captures", &shot.source.snap_capture);
    if (source_changed) {
        shot.source.remap = true;
        live_dirty_ = true;
        autosave_project();
    }
    static int camera_drag_key = -1;
    static int optics_drag_key = -1;
    static bool camera_scrubbing = false;
    static bool optics_scrubbing = false;
    if (active_edit_key_ >= int(shot.keyframes.size())) {
        camera_drag_key = -1;
        optics_drag_key = -1;
    }
    auto draw_track = [&](const char* name, bool visible, bool optics) {
        int& drag_key = optics ? optics_drag_key : camera_drag_key;
        bool& scrubbing = optics ? optics_scrubbing : camera_scrubbing;
        const float label_width = 68.0f;
        ImGui::TextUnformatted(name);
        ImGui::SameLine(label_width);
        const ImVec2 start = ImGui::GetCursorScreenPos();
        const ImVec2 size(ImGui::GetContentRegionAvail().x, 25.0f);
        const std::string track_id = std::string(name) + "Track";
        ImGui::InvisibleButton(track_id.c_str(), size);
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(start, ImVec2(start.x + size.x, start.y + size.y),
                            visible ? IM_COL32(42, 42, 49, 255) : IM_COL32(26, 26, 29, 255));
        if (visible) {
            for (int i = 0; i < int(shot.keyframes.size()); ++i) {
                const auto& key = shot.keyframes[std::size_t(i)];
                if (optics && !key.own_optics) continue;
                const float x = start.x + float(key.at / shot.duration) * size.x;
                const float y = start.y + size.y * 0.5f;
                const bool selected = !optics && i == active_edit_key_;
                draw->AddQuadFilled(
                    ImVec2(x, y - 6.0f), ImVec2(x + 6.0f, y),
                    ImVec2(x, y + 6.0f), ImVec2(x - 6.0f, y),
                    optics ? IM_COL32(101, 220, 170, 255) : IM_COL32(196, 139, 255, 255));
                if (selected)
                    draw->AddQuad(ImVec2(x, y - 8.0f), ImVec2(x + 8.0f, y),
                                  ImVec2(x, y + 8.0f), ImVec2(x - 8.0f, y),
                                  IM_COL32(255, 236, 158, 255), 1.5f);
            }
        }
        const float current_x = start.x + playback_.time * size.x;
        draw->AddLine(ImVec2(current_x, start.y - 2.0f),
                      ImVec2(current_x, start.y + size.y + 2.0f),
                      IM_COL32(255, 230, 120, 255), 1.5f);
        if (ImGui::IsItemHovered()) {
            const float t = std::clamp((ImGui::GetIO().MousePos.x - start.x) / size.x, 0.0f, 1.0f);
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                int nearest_key = -1;
                double nearest_distance = 1e9;
                for (int i = 0; i < int(shot.keyframes.size()); ++i) {
                    if (optics && !shot.keyframes[std::size_t(i)].own_optics)
                        continue;
                    const double d = std::abs(shot.keyframes[std::size_t(i)].at / shot.duration - t);
                    if (d < nearest_distance) {
                        nearest_distance = d;
                        nearest_key = i;
                    }
                }
                if (nearest_key >= 0 && nearest_distance < 0.018) {
                    drag_key = nearest_key;
                    scrubbing = false;
                    active_edit_key_ = nearest_key;
                    playback_.time = float(shot.keyframes[std::size_t(nearest_key)].at / shot.duration);
                } else {
                    drag_key = -1;
                    scrubbing = true;
                    set_scene_playing(false);
                    playback_.time = t;
                }
                live_dirty_ = true;
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                playback_.time = t;
                int nearest_key = -1;
                double nearest_distance = 1e9;
                for (int i = 0; i < int(shot.keyframes.size()); ++i) {
                    const double d = std::abs(shot.keyframes[std::size_t(i)].at / shot.duration - t);
                    if (d < nearest_distance) {
                        nearest_distance = d;
                        nearest_key = i;
                    }
                }
                if (nearest_key >= 0 && nearest_distance < 0.018) {
                    active_edit_key_ = nearest_key;
                    if (optics) {
                        auto& key = shot.keyframes[std::size_t(active_edit_key_)];
                        key.own_optics = true;
                        key.optics = shot.optics;
                    }
                } else {
                    capture_viewport_keyframe(false);
                    if (optics && active_edit_key_ < int(shot.keyframes.size())) {
                        auto& key = shot.keyframes[std::size_t(active_edit_key_)];
                        key.own_optics = true;
                        key.optics = shot.optics;
                    }
                }
                autosave_project();
                live_dirty_ = true;
            }
            ImGui::SetTooltip(optics
                ? "Scrub. Drag an optics diamond. Right-click to add/update an optics key."
                : "Scrub. Drag a camera diamond. Right-click to add/update a camera key.");
        }
        if (scrubbing && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            playback_.time = std::clamp(
                (ImGui::GetIO().MousePos.x - start.x) / size.x, 0.0f, 1.0f);
            live_dirty_ = true;
        }
        if (scrubbing && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            scrubbing = false;
        if (drag_key >= 0 && drag_key < int(shot.keyframes.size())) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
                ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                edit_timeline_scrubbing_ = true;
                auto& key = shot.keyframes[std::size_t(drag_key)];
                const double minimum = drag_key > 0
                    ? shot.keyframes[std::size_t(drag_key - 1)].at + 0.001 : 0.0;
                const double maximum = drag_key + 1 < int(shot.keyframes.size())
                    ? shot.keyframes[std::size_t(drag_key + 1)].at - 0.001 : shot.duration;
                const double at = std::clamp(
                    double((ImGui::GetIO().MousePos.x - start.x) / size.x) * shot.duration,
                    minimum, maximum);
                key.at = at;
                playback_.time = float(at / shot.duration);
                active_edit_key_ = drag_key;
                live_dirty_ = true;
                if (previewing_edit_shot_)
                    sync_live_optics_session();
            }
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                const double selected_time = shot.keyframes[std::size_t(drag_key)].at;
                std::sort(shot.keyframes.begin(), shot.keyframes.end(),
                          [](const auto& a, const auto& b) { return a.at < b.at; });
                const auto found = std::find_if(
                    shot.keyframes.begin(), shot.keyframes.end(),
                    [selected_time](const auto& key) {
                        return std::abs(key.at - selected_time) < 1e-9;
                    });
                if (found != shot.keyframes.end())
                    active_edit_key_ = int(std::distance(shot.keyframes.begin(), found));
                drag_key = -1;
                autosave_project();
            }
        }
        edit_timeline_scrubbing_ =
            camera_drag_key >= 0 || optics_drag_key >= 0 ||
            camera_scrubbing || optics_scrubbing;
    };
    draw_track("Camera", edit_camera_track_visible_, false);
    draw_track("Optics", edit_optics_track_visible_, true);

    ImGui::TextUnformatted("Retime");
    ImGui::SameLine(68.0f);
    auto& points = shot.ramp.points;
    const ImVec2 graph_min = ImGui::GetCursorScreenPos();
    const ImVec2 graph_size(ImGui::GetContentRegionAvail().x, 78.0f);
    ImGui::SetNextItemAllowOverlap();
    ImGui::InvisibleButton("##RetimeGraph", graph_size);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(graph_min, ImVec2(graph_min.x + graph_size.x, graph_min.y + graph_size.y),
                        IM_COL32(30, 31, 37, 255));
    const auto y_for_speed = [&](double speed) {
        const double clamped = std::clamp(speed, -4.0, 4.0);
        return graph_min.y + graph_size.y * float(0.5 - clamped / 8.0);
    };
    draw->AddLine(ImVec2(graph_min.x, y_for_speed(0.0)),
                  ImVec2(graph_min.x + graph_size.x, y_for_speed(0.0)),
                  IM_COL32(92, 92, 102, 180));
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto& a = points[i - 1];
        const auto& b = points[i];
        for (int segment = 0; segment < 12; ++segment) {
            const double u0 = segment / 12.0;
            const double u1 = (segment + 1) / 12.0;
            auto speed_at = [&](double u) {
                return a.interpolation == blitz::effects::RetimeInterpolation::linear
                    ? a.speed + (b.speed - a.speed) * u
                    : a.speed + (b.speed - a.speed) * u * u * (3.0 - 2.0 * u);
            };
            draw->AddLine(
                ImVec2(graph_min.x + float((a.at + (b.at - a.at) * u0) * graph_size.x),
                       y_for_speed(speed_at(u0))),
                ImVec2(graph_min.x + float((a.at + (b.at - a.at) * u1) * graph_size.x),
                       y_for_speed(speed_at(u1))),
                IM_COL32(110, 184, 255, 255), 2.0f);
        }
    }
    bool graph_changed = false;
    for (int i = 0; i < int(points.size()); ++i) {
        const ImVec2 center(
            graph_min.x + float(points[std::size_t(i)].at) * graph_size.x,
            y_for_speed(points[std::size_t(i)].speed));
        draw->AddCircleFilled(center, active_retime_point_ == i ? 5.5f : 4.0f,
                              IM_COL32(255, 196, 103, 255));
        ImGui::SetCursorScreenPos(ImVec2(center.x - 7.0f, center.y - 7.0f));
        ImGui::InvisibleButton(("point" + std::to_string(i)).c_str(), ImVec2(14.0f, 14.0f));
        if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            active_retime_point_ = i;
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            auto& point = points[std::size_t(i)];
            point.at = i == 0 ? 0.0 : i + 1 == int(points.size()) ? 1.0 :
                std::clamp((ImGui::GetIO().MousePos.x - graph_min.x) / graph_size.x,
                           float(points[std::size_t(i - 1)].at + 0.005),
                           float(points[std::size_t(i + 1)].at - 0.005));
            point.speed = std::clamp(
                (0.5 - (ImGui::GetIO().MousePos.y - graph_min.y) / graph_size.y) * 8.0,
                -4.0, 4.0);
            graph_changed = true;
        }
    }
    ImGui::SetCursorScreenPos(ImVec2(graph_min.x, graph_min.y + graph_size.y));
    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
        ImGui::IsMouseHoveringRect(graph_min,
            ImVec2(graph_min.x + graph_size.x, graph_min.y + graph_size.y))) {
        const double at = std::clamp(
            double((ImGui::GetIO().MousePos.x - graph_min.x) / graph_size.x), 0.001, 0.999);
        if (std::none_of(points.begin(), points.end(), [&](const auto& p) {
                return std::abs(p.at - at) < 0.01;
            })) {
            points.push_back({at, 1.0, blitz::effects::RetimeInterpolation::ease_in_out});
            std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.at < b.at; });
            for (int i = 0; i < int(points.size()); ++i)
                if (std::abs(points[std::size_t(i)].at - at) < 1e-12) active_retime_point_ = i;
            graph_changed = true;
        }
    }
    if (!points.empty()) {
        active_retime_point_ = std::clamp(active_retime_point_, 0, int(points.size()) - 1);
        auto& selected = points[std::size_t(active_retime_point_)];
        const float control_width = ImGui::GetContentRegionAvail().x < 560.0f ? 90.0f : 110.0f;
        ImGui::SetNextItemWidth(control_width);
        if (ImGui::InputDouble("Time##retime", &selected.at, 0.01, 0.1, "%.3f")) {
            selected.at = active_retime_point_ == 0 ? 0.0 :
                active_retime_point_ + 1 == int(points.size()) ? 1.0 :
                std::clamp(selected.at, points[std::size_t(active_retime_point_ - 1)].at + 0.001,
                           points[std::size_t(active_retime_point_ + 1)].at - 0.001);
            graph_changed = true;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(control_width);
        if (ImGui::InputDouble("Speed##retime", &selected.speed, 0.05, 0.25, "%.2fx")) {
            selected.speed = std::clamp(selected.speed, -8.0, 8.0);
            graph_changed = true;
        }
        ImGui::SameLine();
        int interpolation = selected.interpolation == blitz::effects::RetimeInterpolation::linear ? 0 : 1;
        ImGui::SetNextItemWidth(120.0f);
        if (ImGui::Combo("Curve##retime", &interpolation, "Linear\0Ease in/out\0")) {
            selected.interpolation = interpolation == 0
                ? blitz::effects::RetimeInterpolation::linear
                : blitz::effects::RetimeInterpolation::ease_in_out;
            graph_changed = true;
        }
        if (active_retime_point_ > 0 && active_retime_point_ + 1 < int(points.size())) {
            ImGui::SameLine();
            if (theme::small_button("Delete point")) {
                points.erase(points.begin() + active_retime_point_);
                active_retime_point_ = std::clamp(active_retime_point_ - 1, 0, int(points.size()) - 1);
                graph_changed = true;
            }
        }
    }
    if (graph_changed) {
        if (previewing_edit_shot_ || live_preview_)
            sync_live_optics_session();
        live_dirty_ = true;
        autosave_project();
    }
    ImGui::EndChild();
}

void Workspace::draw_edit_optics() {
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::effects::OpticsState* key_optics = nullptr;
    if (!shot.keyframes.empty()) {
        active_edit_key_ = std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1);
        auto& key = shot.keyframes[std::size_t(active_edit_key_)];
        if (key.own_optics)
            key_optics = &key.optics;
    }
    auto& opt = key_optics ? *key_optics : shot.optics;
    bool changed = false;
    if (key_optics)
        ImGui::TextColored(kAccent, "Editing optics key %d", active_edit_key_ + 1);
    else
        ImGui::TextColored(kDim, "Editing shot-level optics (fallback)");

    if (ImGui::Checkbox("Live optical preview in viewport", &live_optics_preview_))
        sync_live_optics_session();
    ImGui::SameLine();
    if (ImGui::Checkbox("Fast resolution", &live_fast_resolution_))
        sync_live_optics_session();
    ImGui::SetItemTooltip("Use the configured preview width while animating the camera.");
    changed |= ImGui::Checkbox("Enable optical bokeh & lens model", &opt.enabled);

    ImGui::SetNextItemWidth(105.f);
    if (ImGui::InputInt("Preview samples", &opt.preview_samples, 1, 4)) {
        opt.preview_samples = std::clamp(opt.preview_samples, 1, 128);
        changed = true;
    }
    ImGui::SetNextItemWidth(105.f);
    if (ImGui::InputInt("Final samples", &opt.samples, 4, 16)) {
        opt.samples = std::clamp(opt.samples, 1, 512);
        changed = true;
    }

    ImGui::Separator();
    ImGui::TextColored(kAccent, "Lens, Aperture & Physical Scale");

    auto* scene_src = edit_.find_scene(shot.scene_id);
    const int focal_idx = blitz::effects::find_optical_parameter("focal_mm");
    const int fstop_idx = blitz::effects::find_optical_parameter("f_number");
    const int scale_idx = blitz::effects::find_optical_parameter("scene_unit_scale");
    const int focus_idx = blitz::effects::find_optical_parameter("focus_m");

    const bool has_kf_focal = !shot.keyframes.empty() && shot.imported_poses.empty();
    float cur_focal_mm = 35.0f;
    if (focal_idx >= 0 && opt.overridden[std::size_t(focal_idx)]) {
        cur_focal_mm = opt.values[std::size_t(focal_idx)];
    } else if (has_kf_focal) {
        cur_focal_mm = float(shot.keyframes[std::size_t(active_edit_key_)].focal_mm);
    } else {
        cur_focal_mm = float(blitz::effects::vertical_fov_to_focal_length(
            std::clamp(double(free_fov_), 5.0, 170.0),
            shot.sensor_width_mm, edit_.output.width, edit_.output.height));
    }
    cur_focal_mm = std::clamp(cur_focal_mm, 8.0f, 300.0f);

    auto apply_focal_change = [&](float target_focal_mm) {
        target_focal_mm = std::clamp(target_focal_mm, 8.0f, 300.0f);
        const double ratio = double(target_focal_mm) / std::max(1.0, double(cur_focal_mm));
        if (std::abs(ratio - 1.0) < 1e-5)
            return;
        free_fov_ = float(blitz::effects::focal_length_to_vertical_fov(
            double(target_focal_mm), shot.sensor_width_mm, edit_.output.width, edit_.output.height));
        if (!free_view_ && !has_kf_focal)
            free_view_ = true;

        if (dolly_zoom_lock_) {
            const double d_old = std::max(0.05, orbit_distance_);
            const double d_new = d_old * ratio;
            apply_scene_dolly(d_old - d_new);
        }

        if (has_kf_focal && !(focal_idx >= 0 && opt.overridden[std::size_t(focal_idx)])) {
            const double prev_kf_focal = shot.keyframes[std::size_t(active_edit_key_)].focal_mm;
            bool uniform_focal = true;
            for (const auto& k : shot.keyframes) {
                if (std::abs(k.focal_mm - prev_kf_focal) > 0.1)
                    uniform_focal = false;
            }
            auto update_key = [&](blitz::effects::EditKeyframe& k) {
                const double k_ratio = double(target_focal_mm) / std::max(1.0, k.focal_mm);
                k.focal_mm = double(target_focal_mm);
                if (dolly_zoom_lock_ && k.aim) {
                    for (int a = 0; a < 3; ++a)
                        k.position[a] = k.target[a] + (k.position[a] - k.target[a]) * k_ratio;
                    if (k.has_focus)
                        k.focus_m = std::max(0.01, k.focus_m * k_ratio);
                }
            };
            if (uniform_focal) {
                for (auto& k : shot.keyframes)
                    update_key(k);
            } else {
                update_key(shot.keyframes[std::size_t(active_edit_key_)]);
            }
        } else if (focal_idx >= 0) {
            opt.set_parameter(focal_idx, target_focal_mm, true);
        }

        if (dolly_zoom_lock_ && !opt.auto_focus && focus_idx >= 0) {
            const float next_focus = std::clamp(opt.values[std::size_t(focus_idx)] * float(ratio), 0.01f, 10000.0f);
            opt.set_parameter(focus_idx, next_focus, true);
        }
        cur_focal_mm = target_focal_mm;
        changed = true;
    };

    float ui_focal = cur_focal_mm;
    if (numeric_float("Focal length (mm)", ui_focal, 12.0f, 200.0f, "%.1f mm",
                      ImGuiSliderFlags_Logarithmic)) {
        apply_focal_change(ui_focal);
    }
    ImGui::TextColored(kDim, "Primes:");
    for (float prime : {24.0f, 35.0f, 50.0f, 85.0f, 135.0f}) {
        ImGui::SameLine();
        char plbl[16];
        std::snprintf(plbl, sizeof(plbl), "%.0fmm", prime);
        if (theme::small_button(plbl))
            apply_focal_change(prime);
    }
    if (focal_idx >= 0 && opt.overridden[std::size_t(focal_idx)] && has_kf_focal) {
        ImGui::SameLine();
        if (theme::small_button("Use keyframes")) {
            opt.overridden[std::size_t(focal_idx)] = false;
            changed = true;
        }
    }
    ImGui::Checkbox("Lock subject framing (Dolly-Zoom)", &dolly_zoom_lock_);
    ImGui::SetItemTooltip("Automatically dollies the camera forward or back when changing focal length so the subject keeps constant screen size while background perspective and bokeh scale naturally.");

    float cur_fstop = fstop_idx >= 0 ? opt.values[std::size_t(fstop_idx)] : 1.8f;
    if (fstop_idx >= 0) {
        float fs_val = cur_fstop;
        if (numeric_float("Aperture (f/)", fs_val, 0.5f, 22.0f, "f/%.2f",
                          ImGuiSliderFlags_Logarithmic)) {
            opt.set_parameter(fstop_idx, fs_val, true);
            cur_fstop = fs_val;
            changed = true;
        }
        ImGui::TextColored(kDim, "Stops:");
        for (float stop : {1.2f, 1.8f, 2.8f, 5.6f, 11.0f}) {
            ImGui::SameLine();
            char slbl[16];
            std::snprintf(slbl, sizeof(slbl), "f/%.1g", stop);
            if (theme::small_button(slbl)) {
                opt.set_parameter(fstop_idx, stop, true);
                cur_fstop = stop;
                changed = true;
            }
        }
    }

    double eff_mpu = (scale_idx >= 0 && opt.overridden[std::size_t(scale_idx)])
        ? double(opt.values[std::size_t(scale_idx)])
        : (scene_src ? scene_src->metres_per_unit : 1.0);
    eff_mpu = std::clamp(eff_mpu, 1e-4, 1e4);

    float ui_mpu = float(eff_mpu);
    if (numeric_float("Scene scale (m/unit)", ui_mpu, 0.02f, 20.0f, "%.3f m/u",
                      ImGuiSliderFlags_Logarithmic)) {
        eff_mpu = std::clamp(double(ui_mpu), 1e-4, 1e4);
        if (scene_src)
            scene_src->metres_per_unit = eff_mpu;
        if (scale_idx >= 0 && opt.overridden[std::size_t(scale_idx)])
            opt.overridden[std::size_t(scale_idx)] = false;
        changed = true;
    }
    ImGui::SetItemTooltip("COLMAP reconstructions have arbitrary unitless scale. Set how many real-world metres equal 1 scene unit (or click a subject distance preset below) so f-stops match real photography.");

    const double est_subj_units = (!opt.auto_focus && focus_idx >= 0 && opt.overridden[std::size_t(focus_idx)])
        ? std::max(0.05, double(opt.values[std::size_t(focus_idx)]))
        : std::max(0.05, orbit_distance_);
    ImGui::TextColored(kDim, "Subject dist:");
    for (const auto& [lbl, target_m] : {std::pair{"0.6m", 0.6}, std::pair{"1.5m", 1.5},
                                        std::pair{"3m", 3.0}, std::pair{"8m", 8.0}}) {
        ImGui::SameLine();
        if (theme::small_button(lbl)) {
            eff_mpu = std::clamp(target_m / est_subj_units, 1e-4, 1e4);
            if (scene_src)
                scene_src->metres_per_unit = eff_mpu;
            if (scale_idx >= 0)
                opt.overridden[std::size_t(scale_idx)] = false;
            changed = true;
        }
    }
    ImGui::SameLine();
    if (theme::small_button("1:1")) {
        eff_mpu = 1.0;
        if (scene_src)
            scene_src->metres_per_unit = 1.0;
        if (scale_idx >= 0)
            opt.overridden[std::size_t(scale_idx)] = false;
        changed = true;
    }

    {
        const double subj_m = est_subj_units * eff_mpu;
        const double pupil_mm = double(cur_focal_mm) / std::max(0.1, double(cur_fstop));
        const double vfov = blitz::effects::focal_length_to_vertical_fov(
            double(cur_focal_mm), shot.sensor_width_mm, edit_.output.width, edit_.output.height);
        const double hfov = 2.0 * std::atan(shot.sensor_width_mm / (2.0 * double(cur_focal_mm))) * (180.0 / 3.14159265358979323846);
        ImGui::TextColored(kDim, "Focus ~%.2f m (%.2f u)  |  Pupil %.1f mm  |  FOV %.0fx%.0f deg",
                           subj_m, est_subj_units, pupil_mm, hfov, vfov);
    }

    ImGui::Spacing();
    changed |= ImGui::Checkbox("Autofocus", &opt.auto_focus);
    if (opt.auto_focus) {
        ImGui::SetNextItemWidth(175.f);
        changed |= ImGui::Combo("Autofocus mode", &opt.autofocus_mode,
                                "Center spot (optical axis)\0Target point (u,v)\0Wide subject (foreground)\0Camera target (keyframe)\0");
        if (opt.autofocus_mode == 1) {
            changed |= numeric_float("Target u", opt.autofocus_target[0], 0.0f, 1.0f, "%.3f");
            changed |= numeric_float("Target v", opt.autofocus_target[1], 0.0f, 1.0f, "%.3f");
            const bool pick_clicked = picking_autofocus_target_
                ? theme::primary_button("Click viewport to set target (Esc)", ImVec2(-1.f, 0.f))
                : theme::button("Pick target in viewport", ImVec2(-1.f, 0.f));
            if (pick_clicked)
                picking_autofocus_target_ = !picking_autofocus_target_;
        } else {
            picking_autofocus_target_ = false;
        }
        if (opt.autofocus_mode != 3)
            changed |= numeric_float("Focus smoothing", opt.autofocus_smoothing, 0.0f, 0.95f, "%.2f");
        float min_focus_m = float(double(opt.autofocus_min_m) * eff_mpu);
        float max_focus_m = float(double(opt.autofocus_max_m) * eff_mpu);
        bool lim_changed = numeric_float("Minimum focus (m)", min_focus_m, 0.02f, 100.0f, "%.2f m");
        lim_changed |= numeric_float("Maximum focus (m)", max_focus_m, 0.1f, 10000.0f, "%.1f m");
        if (lim_changed) {
            const float min_u = float(double(min_focus_m) / eff_mpu);
            const float max_u = float(double(max_focus_m) / eff_mpu);
            opt.autofocus_min_m = std::min(min_u, max_u * 0.999f);
            opt.autofocus_max_m = std::max(max_u, opt.autofocus_min_m * 1.001f);
            changed = true;
        }
    } else if (focus_idx >= 0) {
        float fm_metres = float(double(opt.values[std::size_t(focus_idx)]) * eff_mpu);
        if (numeric_float("Focus distance (m)", fm_metres, 0.03f, 1000.f, "%.3f m",
                          ImGuiSliderFlags_Logarithmic)) {
            opt.set_parameter(focus_idx, float(double(fm_metres) / eff_mpu), true);
            changed = true;
        }
    }

    ImGui::Separator();
    ImGui::TextColored(kAccent, "Lens Library (69 Profiles)");

    // Build unique family list once
    static const std::vector<std::string> families = [] {
        std::vector<std::string> list{"All Families"};
        for (const auto& p : blitz::effects::optical_profiles) {
            if (std::find(list.begin(), list.end(), p.family) == list.end())
                list.push_back(p.family);
        }
        return list;
    }();
    edit_profile_family_ = std::clamp(edit_profile_family_, 0, int(families.size()) - 1);
    ImGui::SetNextItemWidth(135.f);
    ImGui::SetNextWindowSizeConstraints(
        ImVec2(135.f, 0.f),
        ImVec2(std::max(180.f, ImGui::GetContentRegionAvail().x), 10000.f));
    if (ImGui::BeginCombo("##ProfileFamily", families[std::size_t(edit_profile_family_)].c_str())) {
        for (int i = 0; i < int(families.size()); ++i) {
            if (ImGui::Selectable(families[std::size_t(i)].c_str(), edit_profile_family_ == i))
                edit_profile_family_ = i;
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1.f);
    ImGui::InputTextWithHint("##ProfileSearch", "Filter profiles...", &edit_profile_filter_);

    const auto& cur_prof = blitz::effects::optical_profiles[
        std::size_t(std::clamp(opt.profile_index, 0, blitz::effects::optical_profile_count - 1))];
    ImGui::SetNextItemWidth(-1.f);
    ImGui::SetNextWindowSizeConstraints(
        ImVec2(std::min(260.f, ImGui::GetContentRegionAvail().x), 0.f),
        ImVec2(std::max(260.f, ImGui::GetContentRegionAvail().x), 10000.f));
    if (ImGui::BeginCombo("##OpticalProfile", cur_prof.name)) {
        for (int i = 0; i < blitz::effects::optical_profile_count; ++i) {
            const auto& p = blitz::effects::optical_profiles[std::size_t(i)];
            if (edit_profile_family_ > 0 && families[std::size_t(edit_profile_family_)] != p.family)
                continue;
            if (!edit_profile_filter_.empty() &&
                !icontains(p.name, edit_profile_filter_) &&
                !icontains(p.id, edit_profile_filter_) &&
                !icontains(p.tagline, edit_profile_filter_))
                continue;
            const std::string label = std::string(p.name) + "  [" + p.family + "]";
            if (ImGui::Selectable(label.c_str(), opt.profile_index == i)) {
                opt.apply_profile(i, true);
                opt.enabled = true;
                changed = true;
            }
            if (ImGui::IsItemHovered() && p.tagline && *p.tagline)
                ImGui::SetTooltip("%s (%s)", p.tagline, p.id);
        }
        ImGui::EndCombo();
    }
    if (cur_prof.tagline && *cur_prof.tagline)
        ImGui::TextColored(kDim, "%s", cur_prof.tagline);
    if (theme::small_button("Reset Parameter Overrides")) {
        opt.apply_profile(opt.profile_index, true);
        changed = true;
    }

    ImGui::Separator();
    ImGui::TextColored(kAccent, "Camera & Lens Parameters (58)");

    static const std::vector<std::string> categories = [] {
        std::vector<std::string> cats;
        for (const auto& f : blitz::effects::optical_fields) {
            if (std::find(cats.begin(), cats.end(), f.category) == cats.end())
                cats.push_back(f.category);
        }
        return cats;
    }();

    for (const auto& cat : categories) {
        if (!ImGui::CollapsingHeader(cat.c_str())) continue;
        for (int i = 0; i < blitz::effects::optical_parameter_count; ++i) {
            const auto& f = blitz::effects::optical_fields[std::size_t(i)];
            if (cat != f.category) continue;
            ImGui::PushID(i);
            float val = opt.values[std::size_t(i)];
            bool item_changed = false;
            const std::string_view fname(f.name);
            if (fname == "focal_mm" || fname == "f_number" || fname == "scene_unit_scale" || fname == "focus_m") {
                ImGui::PopID();
                continue;
            }
            if (fname == "prism_mode") {
                int mode = std::clamp(int(std::lround(val)), 0, 14);
                ImGui::SetNextItemWidth(-1.f);
                if (ImGui::Combo(f.label, &mode, blitz::effects::prism_mode_names, 15)) {
                    val = float(mode);
                    item_changed = true;
                }
            } else if (fname == "creative_mode") {
                int mode = std::clamp(int(std::lround(val)), 0, 4);
                ImGui::SetNextItemWidth(-1.f);
                if (ImGui::Combo(f.label, &mode, blitz::effects::creative_mode_names, 5)) {
                    val = float(mode);
                    item_changed = true;
                }
            } else if (f.kind == blitz::effects::FieldKind::boolean) {
                bool b = val >= 0.5f;
                if (ImGui::Checkbox(f.label, &b)) {
                    val = b ? 1.0f : 0.0f;
                    item_changed = true;
                }
            } else if (f.kind == blitz::effects::FieldKind::choice && f.choice_count > 0) {
                int c = std::clamp(int(std::lround(val)), 0, f.choice_count - 1);
                if (ImGui::Combo(f.label, &c, f.choices, f.choice_count)) {
                    val = float(c);
                    item_changed = true;
                }
            } else if (f.kind == blitz::effects::FieldKind::integer) {
                int iv = int(std::lround(val));
                if (numeric_int(f.label, iv, int(f.low), int(f.high))) {
                    val = float(iv);
                    item_changed = true;
                }
            } else {
                item_changed = numeric_float(f.label, val, f.low, f.high, "%.3f");
            }
            if (item_changed) {
                opt.set_parameter(i, std::clamp(val, f.low, f.high), true);
                changed = true;
            }
            ImGui::PopID();
        }
    }

    if (changed) {
        sync_live_optics_session();
        autosave_project();
    }
}

void Workspace::draw_edit_finishing_and_fx() {
    auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
    blitz::effects::OpticsState* key_optics = nullptr;
    if (!shot.keyframes.empty()) {
        active_edit_key_ = std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1);
        auto& key = shot.keyframes[std::size_t(active_edit_key_)];
        if (key.own_optics)
            key_optics = &key.optics;
    }
    auto& opt = key_optics ? *key_optics : shot.optics;
    bool optics_changed = false;
    bool timeline_changed = false;

    // 1. Finishing Controls (32)
    if (ImGui::CollapsingHeader("Optical Finishing (32 Controls)", ImGuiTreeNodeFlags_DefaultOpen)) {
        optics_changed |= ImGui::Checkbox("Enable finishing pass", &opt.finishing_enabled);
        optics_changed |= numeric_float("Exposure (EV)", opt.exposure, -4.0f, 4.0f, "%+.2f EV");

        static const std::vector<std::string> post_cats = [] {
            std::vector<std::string> cats;
            for (const auto& f : blitz::effects::finishing_fields) {
                if (std::find(cats.begin(), cats.end(), f.category) == cats.end())
                    cats.push_back(f.category);
            }
            return cats;
        }();

        for (const auto& cat : post_cats) {
            if (!ImGui::TreeNode(cat.c_str())) continue;
            for (int i = 0; i < blitz::effects::finishing_control_count; ++i) {
                const auto& f = blitz::effects::finishing_fields[std::size_t(i)];
                if (cat != f.category) continue;
                ImGui::PushID(1000 + i);
                float val = opt.finishing[std::size_t(i)];
                bool item_changed = false;
                if (f.kind == blitz::effects::FieldKind::boolean) {
                    bool b = val >= 0.5f;
                    if (ImGui::Checkbox(f.label, &b)) { val = b ? 1.f : 0.f; item_changed = true; }
                } else if (f.kind == blitz::effects::FieldKind::choice && f.choice_count > 0) {
                    int c = std::clamp(int(std::lround(val)), 0, f.choice_count - 1);
                    if (ImGui::Combo(f.label, &c, f.choices, f.choice_count)) { val = float(c); item_changed = true; }
                } else if (f.kind == blitz::effects::FieldKind::integer) {
                    int iv = int(std::lround(val));
                    if (numeric_int(f.label, iv, int(f.low), int(f.high))) { val = float(iv); item_changed = true; }
                } else {
                    item_changed = numeric_float(f.label, val, f.low, f.high, "%.3f");
                }
                if (item_changed) {
                    opt.set_finishing(i, std::clamp(val, f.low, f.high), true);
                    optics_changed = true;
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
    }

    // 2. Gaussian Wave Reveal & Settling Particles
    if (ImGui::CollapsingHeader("Gaussian Wave & Particles", ImGuiTreeNodeFlags_DefaultOpen)) {
        optics_changed |= ImGui::Checkbox("Enable wave reveal", &shot.wave.enabled);
        if (shot.wave.enabled) {
            ImGui::SetNextItemWidth(115.f);
            optics_changed |= ImGui::InputDouble("Wave start (s)", &shot.wave.start, 0.05, 0.2, "%.2f");
            ImGui::SetNextItemWidth(115.f);
            optics_changed |= ImGui::InputDouble("Wave duration (s)", &shot.wave.duration, 0.05, 0.2, "%.2f");
            shot.wave.duration = std::max(0.02, shot.wave.duration);
            optics_changed |= ImGui::Checkbox("Reverse wave", &shot.wave.reverse);
            float ov = float(shot.wave.overshoot);
            if (numeric_float("Scale overshoot", ov, 0.0f, 2.0f, "%.2f")) {
                shot.wave.overshoot = double(ov);
                optics_changed = true;
            }
            float part = float(shot.wave.particles);
            if (numeric_float("Drifting particles", part, 0.0f, 1.0f, "%.2f")) {
                shot.wave.particles = double(part);
                optics_changed = true;
            }
            float drift = float(shot.wave.particle_drift);
            if (numeric_float("Particle drift", drift, 0.0f, 0.5f, "%.3f")) {
                shot.wave.particle_drift = double(drift);
                optics_changed = true;
            }
            ImGui::SetItemTooltip("Particles drift outward ahead of the wave front and settle smoothly into the trained Gaussian geometry.");
        }
    }

    // 2b. Depth-Tested 3D Text Overlay
    if (ImGui::CollapsingHeader("3D Text Overlay", ImGuiTreeNodeFlags_DefaultOpen)) {
        auto& t3 = shot.text3d;
        optics_changed |= ImGui::Checkbox("Enable 3D text", &t3.enabled);
        if (t3.enabled) {
            char buf[512]{};
            std::strncpy(buf, t3.text.c_str(), sizeof(buf) - 1);
            ImGui::TextDisabled("Text (supports multiple lines)");
            if (ImGui::InputTextMultiline("##text3d_content", buf, sizeof(buf), ImVec2(-1.f, 54.f))) {
                t3.text = buf;
                optics_changed = true;
            }
            const char* fonts[] = {"Segoe UI", "Impact", "Arial", "Bahnschrift", "Georgia"};
            int f_idx = 0;
            for (int i = 0; i < IM_ARRAYSIZE(fonts); ++i)
                if (t3.font == fonts[i]) f_idx = i;
            ImGui::SetNextItemWidth(150.f);
            if (ImGui::Combo("Font", &f_idx, fonts, IM_ARRAYSIZE(fonts))) {
                t3.font = fonts[f_idx];
                optics_changed = true;
            }
            ImGui::SameLine();
            optics_changed |= ImGui::Checkbox("Bold", &t3.bold);

            optics_changed |= ImGui::Checkbox("Depth-tested (behind dancer)", &t3.depth_test);
            ImGui::SetItemTooltip("Occludes 3D text naturally behind 4DGS Gaussians that are closer to the camera.");
            if (t3.depth_test) {
                optics_changed |= numeric_float("Depth feather", t3.depth_feather, 0.0f, 0.15f, "%.3f");
            }

            optics_changed |= ImGui::Checkbox("Manual 3D position", &t3.has_position);
            if (!t3.has_position) {
                float hoff = float(t3.horizontal_offset);
                if (numeric_float("Left / Right offset", hoff, -25.0f, 25.0f, "%.2f")) {
                    t3.horizontal_offset = double(hoff);
                    optics_changed = true;
                }
                float voff = float(t3.vertical_offset);
                if (numeric_float("Up / Down offset", voff, -25.0f, 25.0f, "%.2f")) {
                    t3.vertical_offset = double(voff);
                    optics_changed = true;
                }
                float doff = float(t3.depth_offset);
                if (numeric_float("Depth behind subject", doff, -0.40f, 0.80f, "%.3f")) {
                    t3.depth_offset = double(doff);
                    optics_changed = true;
                }
            } else {
                float px = float(t3.position[0]), py = float(t3.position[1]), pz = float(t3.position[2]);
                bool moved = false;
                moved |= numeric_float("Pos X (3D)", px, -200.f, 200.f, "%.2f");
                moved |= numeric_float("Pos Y (3D)", py, -200.f, 200.f, "%.2f");
                moved |= numeric_float("Pos Z (3D)", pz, -200.f, 200.f, "%.2f");
                if (moved) {
                    t3.position = {double(px), double(py), double(pz)};
                    optics_changed = true;
                }
                ImGui::TextDisabled("Tip: drag the RGB 3D gizmo arrows in the viewport!");
            }
            if (ImGui::Button("Place Behind Subject")) {
                if (!shot.keyframes.empty()) {
                    const auto& kf = shot.keyframes[std::size_t(std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1))];
                    double dx = kf.target[0] - kf.position[0];
                    double dy = kf.target[1] - kf.position[1];
                    double dz = kf.target[2] - kf.position[2];
                    const double d = std::max(0.1, std::sqrt(dx * dx + dy * dy + dz * dz));
                    dx /= d; dy /= d; dz /= d;
                    const double push = std::max(0.05, t3.depth_offset > 0.0 ? t3.depth_offset : 0.08) * d;
                    t3.position = {kf.target[0] + dx * push, kf.target[1] + dy * push, kf.target[2] + dz * push};
                    t3.has_position = true;
                    optics_changed = true;
                }
            }

            float hw = float(t3.height_world);
            if (numeric_float("Text size (0=auto)", hw, 0.0f, 30.0f, "%.2f")) {
                t3.height_world = double(hw);
                optics_changed = true;
            }
            optics_changed |= ImGui::Checkbox("Face camera", &t3.face_camera);
            if (!t3.face_camera) {
                float ry = float(t3.rotation_deg[0]), rp = float(t3.rotation_deg[1]), rr = float(t3.rotation_deg[2]);
                bool rchg = false;
                rchg |= numeric_float("Yaw (deg)", ry, -180.f, 180.f, "%.1f");
                rchg |= numeric_float("Pitch (deg)", rp, -90.f, 90.f, "%.1f");
                rchg |= numeric_float("Roll (deg)", rr, -180.f, 180.f, "%.1f");
                if (rchg) {
                    t3.rotation_deg = {double(ry), double(rp), double(rr)};
                    optics_changed = true;
                }
            }

            optics_changed |= ImGui::ColorEdit3("Text color", t3.color.data());
            optics_changed |= ImGui::ColorEdit3("Glow color", t3.glow_color.data());
            optics_changed |= numeric_float("Glow strength", t3.glow_strength, 0.0f, 2.5f, "%.2f");
            optics_changed |= numeric_float("Glow radius", t3.glow_radius, 0.0f, 60.0f, "%.1f");
            optics_changed |= numeric_float("Opacity", t3.opacity, 0.0f, 1.0f, "%.2f");

            ImGui::SetNextItemWidth(115.f);
            optics_changed |= ImGui::InputDouble("Text start (s)", &t3.start, 0.05, 0.2, "%.2f");
            ImGui::SetNextItemWidth(115.f);
            optics_changed |= ImGui::InputDouble("Text end (s, <=0 full)", &t3.end, 0.05, 0.2, "%.2f");
            const char* anims[] = {"None", "Pop-Up", "Typewriter", "Fade"};
            int anim_i = std::clamp(int(t3.animation), 0, 3);
            ImGui::SetNextItemWidth(150.f);
            if (ImGui::Combo("Animation", &anim_i, anims, IM_ARRAYSIZE(anims))) {
                t3.animation = static_cast<blitz::effects::Text3DAnimation>(anim_i);
                t3.pop_animation = (t3.animation == blitz::effects::Text3DAnimation::pop_up);
                optics_changed = true;
            }
            if (t3.animation != blitz::effects::Text3DAnimation::none) {
                float ad = float(t3.anim_duration);
                if (numeric_float("Anim duration (s)", ad, 0.05f, 3.0f, "%.2f")) {
                    t3.anim_duration = double(ad);
                    t3.pop_duration = double(ad);
                    optics_changed = true;
                }
            }
        }
    }

    // 3. Motion Blur
    if (ImGui::CollapsingHeader("Motion Blur")) {
        float shut = float(shot.motion_blur.shutter);
        if (numeric_float("Shutter fraction", shut, 0.0f, 1.0f, "%.2f")) {
            shot.motion_blur.shutter = double(shut);
            timeline_changed = true;
        }
        ImGui::SetNextItemWidth(110.f);
        if (ImGui::InputInt("Subframe samples", &shot.motion_blur.samples, 1, 4)) {
            shot.motion_blur.samples = std::clamp(shot.motion_blur.samples, 1, 64);
            timeline_changed = true;
        }
        if (ImGui::Checkbox("Dynamic 4D motion blur", &shot.motion_blur.dynamic)) {
            if (shot.motion_blur.dynamic) shot.source.snap_capture = false;
            timeline_changed = true;
        }
    }

    // 4. Transitions
    if (ImGui::CollapsingHeader("Shot Transitions", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (active_edit_shot_ == 0 && edit_.shots.size() == 1)
            ImGui::TextColored(kDim, "Add a second shot in Camera & Shots to render incoming transitions.");
        const char* trans_names[] = {
            "Cut",
            "Crossfade",
            "Wipe",
            "Iris",
            "Mask (Grayscale Image)",
            "Zoom",
            "Warp",
            "Morph (Image-Space Landmarks)"
        };
        int tk = std::clamp(int(shot.transition.kind), 0, IM_ARRAYSIZE(trans_names) - 1);
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::Combo("Transition", &tk, trans_names, IM_ARRAYSIZE(trans_names))) {
            shot.transition.kind = static_cast<blitz::effects::TransitionKind>(tk);
            if (shot.transition.kind != blitz::effects::TransitionKind::cut &&
                shot.transition.duration_seconds <= 0.0 && shot.transition.frames <= 0)
                shot.transition.duration_seconds = 0.4;
            timeline_changed = true;
        }
        if (shot.transition.kind != blitz::effects::TransitionKind::cut) {
            ImGui::SetNextItemWidth(115.f);
            if (ImGui::InputDouble("Transition (s)", &shot.transition.duration_seconds, 0.05, 0.2, "%.2f")) {
                shot.transition.duration_seconds = std::clamp(shot.transition.duration_seconds, 0.05, 10.0);
                shot.transition.frames = 0;
                timeline_changed = true;
            }
            if (shot.transition.kind == blitz::effects::TransitionKind::wipe) {
                int dir = std::clamp(int(shot.transition.direction), 0, 3);
                if (ImGui::Combo("Wipe direction", &dir, "Right\0Left\0Down\0Up\0")) {
                    shot.transition.direction = static_cast<blitz::effects::WipeDirection>(dir);
                    timeline_changed = true;
                }
            } else if (shot.transition.kind == blitz::effects::TransitionKind::mask) {
                if (theme::small_button("Choose mask image...")) {
                    const auto m = edit_file_dialog(window_, false, L"Mask image", L"*.png;*.jpg;*.jpeg;*.pgm;*.ppm;*.bmp", L"png");
                    if (!m.empty()) {
                        shot.transition.mask_file = utf8(m.wstring());
                        timeline_changed = true;
                    }
                }
                if (!shot.transition.mask_file.empty())
                    ImGui::TextColored(kDim, "%s", fs::path(wide(shot.transition.mask_file)).filename().u8string().c_str());
            } else if (shot.transition.kind == blitz::effects::TransitionKind::morph) {
                ImGui::TextColored(kDim, "2D image-space landmark pairs (normalized 0..1):");
                if (shot.transition.landmarks.size() < 32 && theme::small_button("+ Landmark Pair")) {
                    shot.transition.landmarks.push_back({});
                    timeline_changed = true;
                }
                for (int li = 0; li < int(shot.transition.landmarks.size()); ++li) {
                    ImGui::PushID(2000 + li);
                    auto& lm = shot.transition.landmarks[std::size_t(li)];
                    float coords[4]{float(lm.from[0]), float(lm.from[1]), float(lm.to[0]), float(lm.to[1])};
                    bool landmark_changed = false;
                    for (int axis = 0; axis < 4; ++axis) {
                        ImGui::PushID(axis);
                        ImGui::SetNextItemWidth(62.0f);
                        landmark_changed |= ImGui::InputFloat("##LMNumber", &coords[axis], 0.0f, 0.0f, "%.2f");
                        coords[axis] = std::clamp(coords[axis], 0.0f, 1.0f);
                        if (axis != 3) ImGui::SameLine();
                        ImGui::PopID();
                    }
                    if (landmark_changed) {
                        lm.from = {coords[0], coords[1]};
                        lm.to = {coords[2], coords[3]};
                        timeline_changed = true;
                    }
                    ImGui::SameLine();
                    if (theme::small_button("X")) {
                        shot.transition.landmarks.erase(shot.transition.landmarks.begin() + li);
                        timeline_changed = true;
                        ImGui::PopID();
                        break;
                    }
                    ImGui::PopID();
                }
            }
        }
    }

    if (optics_changed) {
        // Always refresh live viewport immediately in real time (even if live_optics_preview_ is off!)
        sync_live_optics_session();
        live_dirty_ = true;
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
            autosave_project();
    } else if (timeline_changed) {
        live_dirty_ = true;
        autosave_project();
    }
}

void Workspace::draw_edit_framing_and_export() {
    auto& out = edit_.output;
    bool changed = false;

    ImGui::TextColored(kAccent, "Framing & Output");
    const char* aspects[] = {
        "Landscape (16:9 - 1920x1080)",
        "Portrait (9:16 - 1080x1920)",
        "Square (1:1 - 1080x1080)",
        "Social (4:5 - 1080x1350)",
        "Cinema (2.39:1 - 1920x804)",
        "Custom Dimensions"
    };
    int asp = std::clamp(int(out.aspect), 0, IM_ARRAYSIZE(aspects) - 1);
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::Combo("##AspectPreset", &asp, aspects, IM_ARRAYSIZE(aspects))) {
        out.aspect = static_cast<blitz::effects::AspectPreset>(asp);
        if (out.aspect != blitz::effects::AspectPreset::custom) {
            const auto [w, h] = blitz::effects::aspect_dimensions(out.aspect);
            out.width = w;
            out.height = h;
        }
        changed = true;
    }

    int dims[2]{out.width, out.height};
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::InputInt2("Width x Height", dims)) {
        out.width = std::clamp((dims[0] / 2) * 2, 64, 7680);
        out.height = std::clamp((dims[1] / 2) * 2, 64, 4320);
        out.aspect = blitz::effects::detect_aspect(out.width, out.height);
        changed = true;
    }
    ImGui::SetNextItemWidth(120.f);
    if (ImGui::InputInt("Preview width", &out.preview_width, 60, 180)) {
        out.preview_width = std::clamp((out.preview_width / 2) * 2, 128, 3840);
        changed = true;
        if (live_fast_resolution_) sync_live_optics_session();
    }
    ImGui::SetNextItemWidth(120.f);
    if (ImGui::InputDouble("Frame rate (FPS)", &out.fps, 1.0, 10.0, "%.3f")) {
        out.fps = std::clamp(out.fps, 1.0, 240.0);
        video_fps_ = out.fps;
        changed = true;
    }
    ImGui::TextColored(kDim, "FPS:");
    for (double preset_fps : {24.0, 30.0, 60.0, 120.0}) {
        ImGui::SameLine();
        char flbl[16];
        std::snprintf(flbl, sizeof(flbl), "%.0f", preset_fps);
        if (theme::small_button(flbl)) {
            out.fps = preset_fps;
            video_fps_ = out.fps;
            changed = true;
        }
    }
    if (!edit_.shots.empty()) {
        auto& active_shot = edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
        const int sample_values[] = {1, 2, 4, 8, 0};
        const char* sample_labels[] = {"1 frame", "1/2 frame", "1/4 frame", "1/8 frame", "Continuous"};
        int current_sample = 4;
        if (active_shot.source.snap_capture) {
            current_sample = 0;
            for (int i = 0; i < 4; ++i) {
                if (active_shot.source.sample_subdivisions == sample_values[i]) {
                    current_sample = i;
                    break;
                }
            }
        }
        ImGui::SetNextItemWidth(120.f);
        if (ImGui::Combo("Sample rate", &current_sample, sample_labels, IM_ARRAYSIZE(sample_labels))) {
            const int chosen = sample_values[current_sample];
            if (chosen == 0) {
                active_shot.source.snap_capture = false;
            } else {
                active_shot.source.snap_capture = true;
                active_shot.source.sample_subdivisions = chosen;
                active_shot.motion_blur.dynamic = false;
            }
            live_dirty_ = true;
            changed = true;
        }
        ImGui::SetItemTooltip("Choose the interval between source samples in capture frames (matching the viewer player bar), or Continuous for un-snapped interpolation");
    }
    ImGui::SetNextItemWidth(120.f);
    if (numeric_int("H.264 CRF", out.crf, 10, 30)) changed = true;

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextColored(kAccent, "Audio");
    const bool has_camera_audio = !prepared_dataset_.empty() && [&] {
        const auto prepared = fs::absolute(prepared_dataset_);
        return file_exists(prepared.parent_path() / (prepared.stem().wstring() + L".frames") / L"source_audio.m4a");
    }();
    if (has_camera_audio) {
        if (live_preview_ && ImGui::Checkbox("Play camera audio in preview", &live_audio_sync_)) {
            if (live_audio_sync_) start_live_audio();
            else stop_live_audio();
        }
        if (live_preview_ && live_audio_sync_ && live_audio_.ready() &&
            theme::small_button(live_audio_muted_ ? "Unmute" : "Mute")) {
            live_audio_muted_ = !live_audio_muted_;
            if (live_audio_muted_) live_audio_.pause();
            else if (playback_.playing) live_audio_.play(playback_.time * playback_.duration);
        }
        if (ImGui::Checkbox("Include camera audio in exports", &export_camera_audio_)) {
            out.include_camera_audio = export_camera_audio_;
            changed = true;
        }
    }
    if (theme::small_button("Choose audio track...")) {
        const auto aud = edit_file_dialog(window_, false, L"Audio file", L"*.wav;*.m4a;*.mp3;*.aac;*.flac", L"m4a");
        if (!aud.empty()) {
            out.audio_file = utf8(aud.wstring());
            changed = true;
        }
    }
    if (!out.audio_file.empty()) {
        ImGui::SameLine();
        if (theme::small_button("Clear audio")) {
            out.audio_file.clear();
            changed = true;
        }
        ImGui::TextColored(kDim, "%s", fs::path(wide(out.audio_file)).filename().u8string().c_str());
    }

    if (changed) autosave_project();

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextColored(kAccent, "Export");

    if (theme::action_button("Export Quick Preview (MP4)", false))
        start_edit_video_export(true);
    ImGui::SetItemTooltip("Exports reduced-resolution MP4 using preview optics sample counts while preserving lens and finishing effects.");

    if (theme::action_button("Export Final Video (MP4)", true))
        start_edit_video_export(false);
    ImGui::SetItemTooltip("Exports full-resolution MP4 with optics, finishing, Gaussian waves, motion blur, transitions, and companion .camera-path.json + .render.json.");

    ImGui::Spacing();
    ImGui::SetNextItemWidth(100.f);
    ImGui::Combo("Still format", &image_format_, "PNG\0JPEG\0");
    if (theme::action_button("Render Still Frame", false))
        start_edit_still_render();

    if (!output_.empty() && file_exists(render_scene_path())) {
        if (theme::action_button("Export Static Gaussian PLY", false))
            start_ply_export();
    }
}

} // namespace blitz::desktop
