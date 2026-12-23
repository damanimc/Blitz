#include "effects/renderer.hpp"
#include "effects/adapter.hpp"
#include "effects/optics_cuda.hpp"
#include "effects/text3d_cuda.hpp"
#include "effects/timeline.hpp"
#include "effects/transitions_cuda.hpp"
#include "capture/lens_validity.hpp"
#include "capture/media.hpp"
#include "capture/mf_media.hpp"
#include "render/ppm.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace blitz::effects {
namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

std::filesystem::path u8_path(std::string_view utf8) {
    if (utf8.empty())
        return {};
#ifdef _WIN32
    return std::filesystem::u8path(utf8.begin(), utf8.end());
#else
    return std::filesystem::path(utf8);
#endif
}

std::string path_to_u8(const std::filesystem::path& p) {
    return p.empty() ? std::string{} : p.generic_u8string();
}

std::filesystem::path resolve_path(const std::filesystem::path& base_dir, std::string_view raw) {
    if (raw.empty())
        return {};
    const auto p = u8_path(raw);
    if (p.is_absolute() || base_dir.empty())
        return p.lexically_normal();
    return (base_dir / p).lexically_normal();
}

std::pair<int, int> compute_target_dimensions(const EditProject& project, bool preview, int width_override) {
    const int base_w = project.output.width;
    const int base_h = project.output.height;
    if (width_override <= 0 && !preview)
        return {base_w, base_h};
    const int target_w_raw = width_override > 0
        ? width_override
        : std::min(base_w, project.output.preview_width);
    const int w = std::clamp((target_w_raw / 2) * 2, 16, 16384);
    const int h = std::clamp(static_cast<int>(std::llround(double(base_h) * double(w) / double(base_w) / 2.0)) * 2,
                             16, 16384);
    return {w, h};
}

struct DeviceFrameBuf {
    float* ptr = nullptr;
    std::size_t floats = 0;

    explicit DeviceFrameBuf(std::size_t n = 0) {
        if (n > 0) allocate(n);
    }
    ~DeviceFrameBuf() {
        if (ptr) cudaFree(ptr);
    }
    DeviceFrameBuf(const DeviceFrameBuf&) = delete;
    DeviceFrameBuf& operator=(const DeviceFrameBuf&) = delete;
    DeviceFrameBuf(DeviceFrameBuf&& o) noexcept : ptr(o.ptr), floats(o.floats) {
        o.ptr = nullptr;
        o.floats = 0;
    }
    DeviceFrameBuf& operator=(DeviceFrameBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr;
            floats = o.floats;
            o.ptr = nullptr;
            o.floats = 0;
        }
        return *this;
    }

    void allocate(std::size_t n) {
        if (n > floats) {
            if (ptr) cudaFree(ptr);
            ptr = nullptr;
            floats = n;
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)), "Allocate GPU frame buffer");
        }
    }
};

#ifdef _WIN32
std::wstring quote_arg(const std::wstring& arg) {
    std::wstring res = L"\"";
    std::size_t slashes = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') { ++slashes; continue; }
        res.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        res += ch;
    }
    res.append(2 * slashes, L'\\');
    return res + L'"';
}

std::wstring wide_from_u8(std::string_view s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(std::size_t(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), needed);
    return out;
}

std::string probe_ffmpeg_h264_encoder(const std::filesystem::path& ffmpeg_exe, const std::string& requested) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE read_pipe = nullptr, write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0) ||
        !SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0)) {
        if (read_pipe) CloseHandle(read_pipe);
        if (write_pipe) CloseHandle(write_pipe);
        return requested;
    }
    std::wstring cmd = quote_arg(ffmpeg_exe.wstring()) + L" -hide_banner -encoders";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_pipe;
    si.hStdError = write_pipe;
    PROCESS_INFORMATION pi{};
    std::string output;
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(write_pipe);
        write_pipe = nullptr;
        char buf[16384];
        DWORD n = 0;
        while (ReadFile(read_pipe, buf, sizeof(buf), &n, nullptr) && n > 0)
            output.append(buf, n);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hProcess);
    }
    if (write_pipe) CloseHandle(write_pipe);
    CloseHandle(read_pipe);

    if (!requested.empty() && requested != "auto" &&
        output.find(" " + requested + " ") != std::string::npos)
        return requested;
    if (output.find(" libx264 ") != std::string::npos) return "libx264";
    if (output.find(" h264_mf ") != std::string::npos) return "h264_mf";
    if (output.find(" h264_nvenc ") != std::string::npos) return "h264_nvenc";
    return requested.empty() ? "libx264" : requested;
}

class FfmpegPipeEncoder {
public:
    FfmpegPipeEncoder(const std::filesystem::path& ffmpeg_exe,
                      const std::filesystem::path& output_mp4,
                      int width, int height, double fps,
                      const std::string& requested_encoder, int crf) {
        const std::string encoder = probe_ffmpeg_h264_encoder(ffmpeg_exe, requested_encoder);
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE child_in = nullptr, child_err = nullptr;
        if (!CreatePipe(&child_in, &stdin_write_, &sa, 4 * 1024 * 1024) ||
            !CreatePipe(&stderr_read_, &child_err, &sa, 0) ||
            !SetHandleInformation(stdin_write_, HANDLE_FLAG_INHERIT, 0) ||
            !SetHandleInformation(stderr_read_, HANDLE_FLAG_INHERIT, 0)) {
            if (child_in) CloseHandle(child_in);
            if (child_err) CloseHandle(child_err);
            close_all();
            throw std::runtime_error("Unable to create FFmpeg video encoder pipes");
        }

        std::wostringstream cmd;
        cmd.imbue(std::locale::classic());
        cmd << quote_arg(ffmpeg_exe.wstring())
            << L" -v error -y -f rawvideo -pix_fmt rgb24 -s " << width << L'x' << height
            << L" -r " << std::setprecision(10) << fps
            << L" -i - -an -c:v " << wide_from_u8(encoder);
        if (encoder == "libx264" || encoder == "libx265") {
            cmd << L" -crf " << crf << L" -preset fast";
        } else if (encoder == "h264_mf") {
            const int mf_quality = std::clamp(100 - std::max(0, crf - 10) * 2, 55, 100);
            cmd << L" -rate_control quality -quality " << mf_quality << L" -scenario archive";
        } else if (encoder == "h264_nvenc" || encoder == "hevc_nvenc") {
            cmd << L" -cq " << crf;
        }
        cmd << L" -pix_fmt yuv420p -movflags +faststart " << quote_arg(output_mp4.wstring());
        std::wstring cmd_str = cmd.str();

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = child_in;
        si.hStdOutput = child_err;
        si.hStdError = child_err;
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(nullptr, cmd_str.data(), nullptr, nullptr, TRUE,
                            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            CloseHandle(child_in);
            CloseHandle(child_err);
            close_all();
            throw std::runtime_error("Unable to launch FFmpeg video encoder: " + ffmpeg_exe.generic_u8string());
        }
        process_ = pi.hProcess;
        CloseHandle(pi.hThread);
        CloseHandle(child_in);
        CloseHandle(child_err);
    }

    ~FfmpegPipeEncoder() {
        if (process_) {
            TerminateProcess(process_, 1);
            WaitForSingleObject(process_, 2000);
        }
        close_all();
    }

    void write_frame(const std::uint8_t* rgb, std::size_t bytes) {
        std::size_t off = 0;
        while (off < bytes) {
            const DWORD chunk = DWORD(std::min<std::size_t>(bytes - off, 1u << 22));
            DWORD written = 0;
            if (!WriteFile(stdin_write_, rgb + off, chunk, &written, nullptr) || written == 0)
                throw std::runtime_error("FFmpeg video encoder pipe closed early: " + drain_err());
            off += written;
        }
    }

    void finish() {
        if (stdin_write_) {
            CloseHandle(stdin_write_);
            stdin_write_ = nullptr;
        }
        if (process_) {
            WaitForSingleObject(process_, INFINITE);
            DWORD code = 1;
            GetExitCodeProcess(process_, &code);
            const std::string err = drain_err();
            CloseHandle(process_);
            process_ = nullptr;
            close_all();
            if (code != 0)
                throw std::runtime_error("FFmpeg video encoding failed: " + err);
        }
    }

private:
    HANDLE process_ = nullptr;
    HANDLE stdin_write_ = nullptr;
    HANDLE stderr_read_ = nullptr;

    void close_all() {
        if (stdin_write_) { CloseHandle(stdin_write_); stdin_write_ = nullptr; }
        if (stderr_read_) { CloseHandle(stderr_read_); stderr_read_ = nullptr; }
        if (process_) { CloseHandle(process_); process_ = nullptr; }
    }

    std::string drain_err() {
        if (!stderr_read_) return {};
        std::string out;
        DWORD avail = 0;
        char buf[4096];
        while (PeekNamedPipe(stderr_read_, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD got = 0;
            if (!ReadFile(stderr_read_, buf, DWORD(std::min<std::size_t>(avail, sizeof(buf))), &got, nullptr) || !got)
                break;
            out.append(buf, got);
        }
        return out;
    }
};

void mux_audio_track(const std::filesystem::path& ffmpeg_exe,
                     const std::filesystem::path& video_mp4,
                     const std::filesystem::path& audio_source,
                     double audio_start_sec,
                     double audio_gain,
                     double duration_sec) {
    std::error_code ec;
    if (audio_source.empty() || !std::filesystem::is_regular_file(audio_source, ec))
        return;
    const auto tmp_audio = std::filesystem::path(video_mp4.wstring() + L".audio.mp4");
    std::wostringstream cmd;
    cmd.imbue(std::locale::classic());
    cmd << quote_arg(ffmpeg_exe.wstring()) << L" -v error -y -i " << quote_arg(video_mp4.wstring());
    if (audio_start_sec > 0.0)
        cmd << L" -ss " << std::setprecision(9) << audio_start_sec;
    cmd << L" -i " << quote_arg(audio_source.wstring())
        << L" -filter:a \"volume=" << std::setprecision(6) << audio_gain
        << L",apad=whole_dur=" << std::setprecision(9) << duration_sec
        << L",atrim=duration=" << duration_sec << L"\" -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest "
        << quote_arg(tmp_audio.wstring());
    std::wstring cmd_str = cmd.str();

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd_str.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
        return;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code == 0 && std::filesystem::is_regular_file(tmp_audio, ec)) {
        MoveFileExW(tmp_audio.c_str(), video_mp4.c_str(), MOVEFILE_REPLACE_EXISTING);
    } else {
        std::filesystem::remove(tmp_audio, ec);
    }
}
#endif

std::filesystem::path resolve_ffmpeg(const EditProject& project, const std::filesystem::path& base_dir) {
    if (!project.runtime.ffmpeg.empty() && project.runtime.ffmpeg != "ffmpeg") {
        const auto p = resolve_path(base_dir, project.runtime.ffmpeg);
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec))
            return p;
    }
    try {
        return find_ffmpeg();
    } catch (...) {
        return {};
    }
}

} // namespace

void write_single_frame_image(const std::filesystem::path& output_path,
                              const SingleFrameOutput& frame) {
    std::filesystem::create_directories(output_path.parent_path());
    auto ext = output_path.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
    if (ext == L".png" || ext == L".jpg" || ext == L".jpeg") {
        std::vector<unsigned char> bgr(frame.rgb.size());
        for (std::size_t i = 0; i + 2 < frame.rgb.size(); i += 3) {
            bgr[i + 0] = frame.rgb[i + 2];
            bgr[i + 1] = frame.rgb[i + 1];
            bgr[i + 2] = frame.rgb[i + 0];
        }
        write_rectified_frame(output_path, frame.width, frame.height, bgr,
                              ext == L".png" ? FrameFormat::png : FrameFormat::jpeg);
        return;
    }
    std::vector<float> f32(frame.rgb.size());
    for (std::size_t i = 0; i < frame.rgb.size(); ++i)
        f32[i] = float(frame.rgb[i]) * (1.0f / 255.0f);
    write_ppm(output_path, frame.width, frame.height, f32);
}

SingleFrameOutput render_edit_single_frame(const EditProject& project,
                                           const std::filesystem::path& base_dir,
                                           const std::filesystem::path& engine_dir,
                                           int frame_index,
                                           bool preview,
                                           bool use_preview_samples,
                                           int width_override) {
    validate_edit_project(project, base_dir, true);
    const auto plan = build_timeline_plan(project);
    if (plan.empty())
        throw std::invalid_argument("Edit project produces zero timeline frames");
    const int idx = std::clamp(frame_index, 0, static_cast<int>(plan.size()) - 1);
    const auto& step = plan[std::size_t(idx)];
    const auto [w, h] = compute_target_dimensions(project, preview, width_override);

    std::map<std::string, std::vector<double>> capture_map;
    for (const auto& s : project.scenes)
        capture_map[s.id] = resolve_capture_times(s, base_dir);

    GpuOpticsEngine optics_engine;
    std::string active_id;
    std::unique_ptr<SceneAdapter> active_adapter;
    auto get_adapter = [&](const std::string& sid) -> SceneAdapter& {
        if (active_id != sid || !active_adapter) {
            active_adapter.reset();
            const auto* sc = project.find_scene(sid);
            if (!sc) throw std::runtime_error("Missing scene: " + sid);
            active_adapter = create_scene_adapter(*sc, project.runtime, base_dir, engine_dir);
            active_id = sid;
        }
        return *active_adapter;
    };

    auto resolve_shot_autofocus = [&](int shot_idx, int target_shot_frame, double local_t,
                                      SceneAdapter& adapter, FrameState& center) -> bool {
        if (!center.optics.enabled || !center.optics.auto_focus || center.optics.autofocus_mode == 3)
            return false;
        const auto& shot = project.shots[std::size_t(shot_idx)];
        const auto& caps = capture_map.at(shot.scene_id);
        AutofocusController af_ctrl;
        const int warmup_start = (center.optics.autofocus_smoothing > 0.0f && target_shot_frame > 0)
            ? std::max(0, target_shot_frame - 24)
            : target_shot_frame;
        for (int sf = warmup_start; sf < target_shot_frame; ++sf) {
            const double st_t = static_cast<double>(sf) / project.output.fps;
            const auto prev_center = evaluate_shot_frame(project, shot, caps, st_t, w, h);
            const auto measured = adapter.measure_autofocus(
                prev_center.camera, prev_center.source_time,
                prev_center.wave ? &(*prev_center.wave) : nullptr, prev_center.optics);
            af_ctrl.update_diopters(measured, prev_center.focus_m, prev_center.optics);
        }
        (void)local_t;
        const auto measured = adapter.measure_autofocus(
            center.camera, center.source_time, center.wave ? &(*center.wave) : nullptr, center.optics);
        center.focus_m = af_ctrl.update_diopters(measured, center.focus_m, center.optics);
        return true;
    };

    GpuText3DRenderer text3d_renderer;
    DeviceFrameBuf d_depth_single;
    auto eval_shot = [&](int shot_idx, int shot_frame, double local_t, int f_idx, float* d_dst) -> LensRenderResult {
        const auto& shot = project.shots[std::size_t(shot_idx)];
        const auto* scene = project.find_scene(shot.scene_id);
        const auto& caps = capture_map.at(shot.scene_id);
        SceneAdapter& adapter = get_adapter(shot.scene_id);
        auto center = evaluate_shot_frame(project, shot, caps, local_t, w, h);
        const bool splat_af = resolve_shot_autofocus(shot_idx, shot_frame, local_t, adapter, center);
        auto lres = optics_engine.render_frame(
            [&](const Camera& cam, double st, const EvaluatedWave* wv, float* d_tile) {
                return adapter.render_tile(cam, st, wv, d_tile);
            },
            center, w, h, scene->metres_per_unit, shot.sensor_width_mm,
            [&](double dt) {
                auto sub = evaluate_shot_frame(project, shot, caps, local_t + dt, w, h);
                if (splat_af)
                    sub.focus_m = center.focus_m;
                return sub;
            },
            center.shutter_seconds, center.motion_blur_samples, center.dynamic_motion_blur,
            f_idx, false, use_preview_samples, d_dst, nullptr,
            [&](const Camera& cam, double st, const EvaluatedWave* wv, float foc, float ap_r,
                const ThinLensSample* smps, int sc, float* d_out) {
                return adapter.render_thin_lens(cam, st, wv, foc, ap_r, smps, sc, d_out);
            });
        if (center.text3d) {
            const float* depth_ptr = nullptr;
            if (center.text3d->depth_test) {
                d_depth_single.allocate(std::size_t(w) * h);
                if (adapter.render_depth(center.camera, center.source_time,
                                         center.wave ? &(*center.wave) : nullptr, d_depth_single.ptr))
                    depth_ptr = d_depth_single.ptr;
            }
            text3d_renderer.composite(d_dst, depth_ptr, w, h, center.camera, center.c2w, *center.text3d);
        }
        return lres;
    };

    const std::size_t rgb_floats = std::size_t(w) * h * 3;
    DeviceFrameBuf d_cur(rgb_floats);
    LensRenderResult res{};

    if (step.in_transition && step.shot_index > 0) {
        DeviceFrameBuf d_out(rgb_floats), d_in(rgb_floats), d_mask;
        const int prev_idx = step.shot_index - 1;
        const auto& prev_shot = project.shots[std::size_t(prev_idx)];
        const int prev_last_frame = std::max(0, shot_frame_count(prev_shot, project.output.fps) - 1);
        const double prev_t = double(prev_last_frame) / project.output.fps;
        eval_shot(prev_idx, prev_last_frame, prev_t, std::max(0, idx - step.shot_frame - 1), d_out.ptr);
        res = eval_shot(step.shot_index, step.shot_frame, step.local_time, idx, d_in.ptr);

        const auto& tr = project.shots[std::size_t(step.shot_index)].transition;
        if (tr.kind == TransitionKind::mask) {
            const auto host_mask = load_grayscale_mask(resolve_path(base_dir, tr.mask_file), w, h);
            d_mask.allocate(host_mask.size());
            check_cuda(cudaMemcpy(d_mask.ptr, host_mask.data(), host_mask.size() * sizeof(float), cudaMemcpyHostToDevice),
                       "Upload transition mask");
        }
        blend_transition_cuda(d_out.ptr, d_in.ptr, d_cur.ptr, w, h, tr, step.transition_phase, d_mask.ptr);
    } else {
        res = eval_shot(step.shot_index, step.shot_frame, step.local_time, idx, d_cur.ptr);
    }

    std::uint8_t* d_u8 = nullptr;
    const std::size_t byte_count = std::size_t(w) * h * 3;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_u8), byte_count), "Allocate frame u8 buffer");
    SingleFrameOutput out;
    out.width = w;
    out.height = h;
    out.lens_coverage = res.lens_coverage;
    out.rgb.resize(byte_count);
    try {
        convert_rgb_f32_to_u8_cuda(d_cur.ptr, d_u8, w, h);
        check_cuda(cudaMemcpy(out.rgb.data(), d_u8, byte_count, cudaMemcpyDeviceToHost),
                   "Download rendered RGB frame");
    } catch (...) {
        cudaFree(d_u8);
        throw;
    }
    cudaFree(d_u8);
    return out;
}

EditRenderReceipt render_edit_video(const EditProject& project,
                                    const std::filesystem::path& base_dir,
                                    const std::filesystem::path& engine_dir,
                                    const EditRenderOptions& options,
                                    std::ostream* progress_log) {
    const auto t_start = std::chrono::steady_clock::now();
    validate_edit_project(project, base_dir, true);
    const auto plan = build_timeline_plan(project);
    if (plan.empty())
        throw std::invalid_argument("Edit project produces zero timeline frames");

    const auto [w, h] = compute_target_dimensions(project, options.preview, options.width_override);
    std::filesystem::path out_file = !options.output_override.empty()
        ? std::filesystem::absolute(options.output_override)
        : resolve_path(base_dir, project.output.file);
    if (options.preview && options.output_override.empty()) {
        const auto ext = out_file.has_extension() ? out_file.extension().wstring() : L".mp4";
        out_file = out_file.parent_path() / (out_file.stem().wstring() + L"-preview" + ext);
    }
    if (!out_file.has_extension())
        out_file.replace_extension(".mp4");
    std::filesystem::create_directories(out_file.parent_path());

    const int first = std::max(0, options.first_frame.value_or(0));
    const int max_frames = options.frame_limit.value_or(static_cast<int>(plan.size()));
    if (first >= static_cast<int>(plan.size()) || max_frames <= 0)
        throw std::invalid_argument("No frames selected for rendering");
    const int total_to_render = std::min(max_frames, static_cast<int>(plan.size()) - first);

    const auto ffmpeg_exe = resolve_ffmpeg(project, base_dir);
    const auto partial_mp4 = std::filesystem::path(out_file.wstring() + L".partial.mp4");

    std::map<std::string, std::vector<double>> capture_map;
    for (const auto& s : project.scenes)
        capture_map[s.id] = resolve_capture_times(s, base_dir);

    GpuOpticsEngine optics_engine;
    std::string active_id;
    std::unique_ptr<SceneAdapter> active_adapter;
    json::Value models_meta((json::Object{}));

    auto get_adapter = [&](const std::string& sid) -> SceneAdapter& {
        if (active_id != sid || !active_adapter) {
            active_adapter.reset();
            const auto* sc = project.find_scene(sid);
            if (!sc) throw std::runtime_error("Missing scene: " + sid);
            active_adapter = create_scene_adapter(*sc, project.runtime, base_dir, engine_dir);
            active_id = sid;
            json::Value m;
            m["path"] = sc->path;
            m["backend"] = active_adapter->backend_label();
            m["primitives"] = static_cast<int>(active_adapter->primitive_count());
            m["iteration"] = active_adapter->iteration();
            models_meta[sid] = std::move(m);
        }
        return *active_adapter;
    };

    const std::size_t rgb_floats = std::size_t(w) * h * 3;
    const std::size_t rgb_bytes = rgb_floats;
    DeviceFrameBuf d_cur(rgb_floats), d_prev_last(rgb_floats), d_in(rgb_floats), d_mask;
    bool has_prev_last = false;
    int prev_last_shot = -1;
    int loaded_mask_shot = -1;

    struct AsyncFrameWriter {
        enum { kSlots = 2 };
        std::size_t bytes = 0;
        std::uint8_t* d_u8[kSlots]{};
        std::uint8_t* h_buf[kSlots]{};
        bool pinned[kSlots]{};
        cudaEvent_t render_done[kSlots]{};
        cudaEvent_t d2h_done[kSlots]{};
        cudaStream_t d2h_stream = nullptr;
        std::function<void(const std::uint8_t*, std::size_t)> write_fn;

        std::mutex mtx;
        std::condition_variable cv;
        bool slot_busy[kSlots]{};
        std::deque<int> queue;
        bool stopping = false;
        std::exception_ptr error;
        int next_slot = 0;
        std::thread worker;

        AsyncFrameWriter(std::size_t frame_bytes,
                         std::function<void(const std::uint8_t*, std::size_t)> cb)
            : bytes(frame_bytes), write_fn(std::move(cb)) {
            check_cuda(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking),
                       "Create async D2H CUDA stream");
            for (int i = 0; i < kSlots; ++i) {
                check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_u8[i]), bytes),
                           "Allocate video encode u8 GPU buffer");
                if (cudaMallocHost(reinterpret_cast<void**>(&h_buf[i]), bytes) == cudaSuccess) {
                    pinned[i] = true;
                } else {
                    cudaGetLastError();
                    h_buf[i] = new std::uint8_t[bytes];
                    pinned[i] = false;
                }
                check_cuda(cudaEventCreateWithFlags(&render_done[i], cudaEventDisableTiming),
                           "Create render_done CUDA event");
                check_cuda(cudaEventCreateWithFlags(&d2h_done[i], cudaEventDisableTiming),
                           "Create d2h_done CUDA event");
            }
            worker = std::thread([this]() { run_worker(); });
        }

        void run_worker() {
            while (true) {
                int slot = -1;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() { return !queue.empty() || stopping; });
                    if (queue.empty())
                        break;
                    slot = queue.front();
                    queue.pop_front();
                }
                try {
                    check_cuda(cudaEventSynchronize(d2h_done[slot]), "Sync async D2H frame copy");
                    if (write_fn)
                        write_fn(h_buf[slot], bytes);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (!error)
                        error = std::current_exception();
                    slot_busy[slot] = false;
                    stopping = true;
                    cv.notify_all();
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    slot_busy[slot] = false;
                }
                cv.notify_all();
            }
        }

        std::uint8_t* acquire_device_buffer(int& out_slot) {
            const int slot = next_slot;
            next_slot = (next_slot + 1) % kSlots;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return !slot_busy[slot] || error != nullptr; });
                if (error)
                    std::rethrow_exception(error);
                slot_busy[slot] = true;
            }
            out_slot = slot;
            return d_u8[slot];
        }

        void submit(int slot) {
            check_cuda(cudaEventRecord(render_done[slot], nullptr), "Record render_done event");
            check_cuda(cudaStreamWaitEvent(d2h_stream, render_done[slot], 0), "Wait render_done on D2H stream");
            check_cuda(cudaMemcpyAsync(h_buf[slot], d_u8[slot], bytes, cudaMemcpyDeviceToHost, d2h_stream),
                       "Async download encoded RGB frame");
            check_cuda(cudaEventRecord(d2h_done[slot], d2h_stream), "Record d2h_done event");
            {
                std::lock_guard<std::mutex> lk(mtx);
                queue.push_back(slot);
            }
            cv.notify_all();
        }

        void finish() {
            if (worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stopping = true;
                }
                cv.notify_all();
                worker.join();
            }
            if (error) {
                auto e = error;
                error = nullptr;
                std::rethrow_exception(e);
            }
        }

        ~AsyncFrameWriter() {
            if (worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stopping = true;
                }
                cv.notify_all();
                worker.join();
            }
            for (int i = 0; i < kSlots; ++i) {
                if (d2h_done[i]) cudaEventDestroy(d2h_done[i]);
                if (render_done[i]) cudaEventDestroy(render_done[i]);
                if (h_buf[i]) {
                    if (pinned[i]) cudaFreeHost(h_buf[i]);
                    else delete[] h_buf[i];
                }
                if (d_u8[i]) cudaFree(d_u8[i]);
            }
            if (d2h_stream) cudaStreamDestroy(d2h_stream);
        }
    };

    json::Array camera_path_frames;
    json::Array receipt_frames;
    int rendered = 0;

    try {
#ifdef _WIN32
        std::unique_ptr<FfmpegPipeEncoder> ff_encoder;
        std::unique_ptr<blitz::mf::Mp4Writer> mf_encoder;
        if (!ffmpeg_exe.empty()) {
            ff_encoder = std::make_unique<FfmpegPipeEncoder>(
                ffmpeg_exe, partial_mp4, w, h, project.output.fps,
                project.output.encoder, project.output.crf);
        } else {
            mf_encoder = std::make_unique<blitz::mf::Mp4Writer>();
            if (!mf_encoder->open(partial_mp4, w, h, project.output.fps))
                throw std::runtime_error("Native Media Foundation H.264 encoder failed to open output");
        }
        AsyncFrameWriter async_writer(rgb_bytes, [&](const std::uint8_t* ptr, std::size_t n) {
            if (ff_encoder)
                ff_encoder->write_frame(ptr, n);
            else if (!mf_encoder->write_frame(ptr, n))
                throw std::runtime_error("Native Media Foundation H.264 frame write failed");
        });
#else
        AsyncFrameWriter async_writer(rgb_bytes, nullptr);
#endif
        std::map<int, AutofocusController> shot_af_controllers;
        std::map<int, int> shot_last_frame;
        GpuText3DRenderer text3d_renderer;
        DeviceFrameBuf d_depth_vid;
        auto eval_shot = [&](int shot_idx, int shot_frame, double local_t, int f_idx, float* d_dst, FrameState* out_state) -> LensRenderResult {
            const auto& shot = project.shots[std::size_t(shot_idx)];
            const auto* scene = project.find_scene(shot.scene_id);
            const auto& caps = capture_map.at(shot.scene_id);
            SceneAdapter& adapter = get_adapter(shot.scene_id);
            auto center = evaluate_shot_frame(project, shot, caps, local_t, w, h);
            bool splat_af = false;
            if (center.optics.enabled && center.optics.auto_focus && center.optics.autofocus_mode != 3) {
                auto& af_ctrl = shot_af_controllers[shot_idx];
                auto it_last = shot_last_frame.find(shot_idx);
                if (it_last != shot_last_frame.end() && shot_frame != it_last->second + 1 && shot_frame != it_last->second)
                    af_ctrl.reset();
                shot_last_frame[shot_idx] = shot_frame;
                const auto measured = adapter.measure_autofocus(
                    center.camera, center.source_time, center.wave ? &(*center.wave) : nullptr, center.optics);
                center.focus_m = af_ctrl.update_diopters(measured, center.focus_m, center.optics);
                splat_af = true;
            }
            if (out_state) *out_state = center;
            auto lres = optics_engine.render_frame(
                [&](const Camera& cam, double st, const EvaluatedWave* wv, float* d_tile) {
                    return adapter.render_tile(cam, st, wv, d_tile);
                },
                center, w, h, scene->metres_per_unit, shot.sensor_width_mm,
                [&](double dt) {
                    auto sub = evaluate_shot_frame(project, shot, caps, local_t + dt, w, h);
                    if (splat_af)
                        sub.focus_m = center.focus_m;
                    return sub;
                },
                center.shutter_seconds, center.motion_blur_samples, center.dynamic_motion_blur,
                f_idx, false, options.use_preview_samples, d_dst, nullptr,
                [&](const Camera& cam, double st, const EvaluatedWave* wv, float foc, float ap_r,
                    const ThinLensSample* smps, int sc, float* d_out) {
                    return adapter.render_thin_lens(cam, st, wv, foc, ap_r, smps, sc, d_out);
                });
            if (center.text3d) {
                const float* depth_ptr = nullptr;
                if (center.text3d->depth_test) {
                    d_depth_vid.allocate(std::size_t(w) * h);
                    if (adapter.render_depth(center.camera, center.source_time,
                                             center.wave ? &(*center.wave) : nullptr, d_depth_vid.ptr))
                        depth_ptr = d_depth_vid.ptr;
                }
                text3d_renderer.composite(d_dst, depth_ptr, w, h, center.camera, center.c2w, *center.text3d);
            }
            return lres;
        };

        for (int idx = first; idx < first + total_to_render; ++idx) {
            const auto f_t0 = std::chrono::steady_clock::now();
            const auto& step = plan[std::size_t(idx)];
            FrameState center_state{};
            LensRenderResult lres{};

            if (step.in_transition && step.shot_index > 0) {
                const int prev_shot_idx = step.shot_index - 1;
                if (!has_prev_last || prev_last_shot != prev_shot_idx) {
                    const auto& prev_shot = project.shots[std::size_t(prev_shot_idx)];
                    const int prev_last_frame = std::max(0, shot_frame_count(prev_shot, project.output.fps) - 1);
                    const double prev_t = double(prev_last_frame) / project.output.fps;
                    eval_shot(prev_shot_idx, prev_last_frame, prev_t, std::max(0, idx - step.shot_frame - 1), d_prev_last.ptr, nullptr);
                    has_prev_last = true;
                    prev_last_shot = prev_shot_idx;
                }
                lres = eval_shot(step.shot_index, step.shot_frame, step.local_time, idx, d_in.ptr, &center_state);
                const auto& tr = project.shots[std::size_t(step.shot_index)].transition;
                if (tr.kind == TransitionKind::mask && loaded_mask_shot != step.shot_index) {
                    const auto host_mask = load_grayscale_mask(resolve_path(base_dir, tr.mask_file), w, h);
                    d_mask.allocate(host_mask.size());
                    check_cuda(cudaMemcpy(d_mask.ptr, host_mask.data(), host_mask.size() * sizeof(float), cudaMemcpyHostToDevice),
                               "Upload transition mask");
                    loaded_mask_shot = step.shot_index;
                }
                blend_transition_cuda(d_prev_last.ptr, d_in.ptr, d_cur.ptr, w, h, tr,
                                      step.transition_phase, d_mask.ptr);
            } else {
                lres = eval_shot(step.shot_index, step.shot_frame, step.local_time, idx, d_cur.ptr, &center_state);
            }

            // Hold last frame of shot if the next shot begins with a transition
            if (step.shot_frame == step.shot_total_frames - 1 &&
                step.shot_index + 1 < static_cast<int>(project.shots.size()) &&
                project.shots[std::size_t(step.shot_index + 1)].transition.kind != TransitionKind::cut) {
                check_cuda(cudaMemcpy(d_prev_last.ptr, d_cur.ptr, rgb_floats * sizeof(float), cudaMemcpyDeviceToDevice),
                           "Save outgoing frame for next shot transition");
                has_prev_last = true;
                prev_last_shot = step.shot_index;
            }

            int write_slot = 0;
            std::uint8_t* slot_d_u8 = async_writer.acquire_device_buffer(write_slot);
            convert_rgb_f32_to_u8_cuda(d_cur.ptr, slot_d_u8, w, h);
            async_writer.submit(write_slot);
            ++rendered;

            // Record camera path entry (OpenGL c2w for blitz-camera-path v1)
            {
                json::Value cf;
                cf["frame"] = step.global_frame;
                cf["time"] = double(step.global_frame) / project.output.fps;
                json::Array c2w_gl;
                c2w_gl.reserve(12);
                for (int r = 0; r < 3; ++r) {
                    c2w_gl.emplace_back(center_state.c2w[r * 4 + 0]);
                    c2w_gl.emplace_back(-center_state.c2w[r * 4 + 1]);
                    c2w_gl.emplace_back(-center_state.c2w[r * 4 + 2]);
                    c2w_gl.emplace_back(center_state.c2w[r * 4 + 3]);
                }
                cf["c2w"] = std::move(c2w_gl);
                json::Array intr;
                intr.emplace_back(double(center_state.camera.fx));
                intr.emplace_back(double(center_state.camera.fy));
                intr.emplace_back(double(center_state.camera.cx));
                intr.emplace_back(double(center_state.camera.cy));
                cf["intrinsics"] = std::move(intr);
                cf["projection"] = "perspective";
                cf["focal_mm"] = center_state.focal_mm;
                cf["vertical_fov_deg"] = center_state.vertical_fov_deg;
                cf["focus_depth"] = center_state.focus_m;
                cf["source_time"] = center_state.source_time;
                cf["lens"] = optics_lens_to_json(center_state.optics);
                cf["post"] = optics_post_to_json(center_state.optics);
                camera_path_frames.push_back(std::move(cf));
            }

            const double frame_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - f_t0).count();
            {
                json::Value ev;
                ev["frame"] = step.global_frame;
                ev["shot"] = step.shot_index;
                ev["model_time"] = center_state.source_time;
                ev["time_mode"] = center_state.snapped_capture ? "capture" : "continuous";
                ev["seconds"] = std::round(frame_sec * 10000.0) / 10000.0;
                if (!options.preview)
                    ev["lens_coverage"] = lres.lens_coverage;
                receipt_frames.push_back(std::move(ev));
            }

            if (progress_log) {
                *progress_log << "Render frame " << rendered << "/" << total_to_render
                              << " (shot " << step.shot_index << ", t=" << std::fixed << std::setprecision(4)
                              << center_state.source_time << ", " << std::setprecision(3) << frame_sec << " s)\n"
                              << std::flush;
            }
        }

        async_writer.finish();
#ifdef _WIN32
        if (ff_encoder)
            ff_encoder->finish();
        else if (mf_encoder && !mf_encoder->finish())
            throw std::runtime_error("Native Media Foundation H.264 finalize failed");
        if (!options.first_frame.has_value() && !options.frame_limit.has_value()) {
            const double total_dur = double(rendered) / project.output.fps;
            if (!project.output.audio_file.empty()) {
                if (!ffmpeg_exe.empty())
                    mux_audio_track(ffmpeg_exe, partial_mp4, resolve_path(base_dir, project.output.audio_file),
                                    project.output.audio_start, project.output.audio_gain, total_dur);
                else
                    std::cerr << "Warning: audio muxing skipped (FFmpeg not installed).\n";
            } else if (project.output.include_camera_audio && !options.prepared_camera_audio.empty()) {
                if (!ffmpeg_exe.empty())
                    mux_audio_track(ffmpeg_exe, partial_mp4, options.prepared_camera_audio,
                                    0.0, 1.0, total_dur);
                else
                    std::cerr << "Warning: camera audio muxing skipped (FFmpeg not installed).\n";
            }
        }
        if (!MoveFileExW(partial_mp4.c_str(), out_file.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            throw std::runtime_error("Unable to publish final rendered MP4 to " + path_to_u8(out_file));
        }
#endif
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(partial_mp4, ec);
        throw;
    }

    const double total_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Write companion .camera-path.json
    const auto cam_path_file = std::filesystem::path(out_file).replace_extension(".camera-path.json");
    {
        json::Value cp;
        cp["format"] = "blitz-camera-path";
        cp["version"] = 1;
        cp["coordinate_system"] = "OpenGL camera-to-world; +X right, +Y up, -Z forward";
        cp["width"] = w;
        cp["height"] = h;
        cp["fps"] = project.output.fps;
        cp["frames"] = std::move(camera_path_frames);
        std::ofstream out(cam_path_file, std::ios::binary | std::ios::trunc);
        json::dump(out, cp, 2);
        out.put('\n');
    }

    // Write companion .render.json provenance receipt
    const auto receipt_file = std::filesystem::path(out_file).replace_extension(".render.json");
    {
        json::Value rec;
        rec["schema"] = "blitz-edit-render-provenance-v1";
        rec["preview"] = options.preview;
        rec["output"] = path_to_u8(out_file);
        rec["camera_path"] = path_to_u8(cam_path_file);
        rec["width"] = w;
        rec["height"] = h;
        rec["fps"] = project.output.fps;
        rec["rendered_frames"] = rendered;
        rec["elapsed_seconds"] = total_elapsed;
        rec["models"] = std::move(models_meta);
        rec["frames"] = std::move(receipt_frames);
        std::ofstream out(receipt_file, std::ios::binary | std::ios::trunc);
        json::dump(out, rec, 2);
        out.put('\n');
    }

    EditRenderReceipt receipt{};
    receipt.video_path = out_file;
    receipt.camera_path_json = cam_path_file;
    receipt.receipt_json = receipt_file;
    receipt.rendered_frames = rendered;
    receipt.width = w;
    receipt.height = h;
    receipt.fps = project.output.fps;
    receipt.elapsed_seconds = total_elapsed;
    receipt.preview = options.preview;
    return receipt;
}

void render_edit_interactive(const SceneSource& scene,
                             const EditRuntime& runtime,
                             const std::vector<CameraSample>& rig_cameras,
                             const std::filesystem::path& base_dir,
                             const std::filesystem::path& engine_dir,
                             std::istream& commands,
                             std::ostream& frames) {
    if (rig_cameras.empty())
        throw std::invalid_argument("Interactive render needs at least one camera");
    const auto down = rig_down_axis(rig_cameras);
    auto adapter = create_scene_adapter(scene, runtime, base_dir, engine_dir);
    GpuOpticsEngine optics_engine;
    OpticsState live_optics{};
    std::optional<EvaluatedWave> live_wave;
    std::optional<FrameState> live_frame;
    double live_sensor_width_mm = 36.0;
    double live_metres_per_unit = scene.metres_per_unit;
    std::optional<double> live_source_time;
    std::optional<double> live_focus_m;
    double live_shutter_seconds = 0.0;
    int live_motion_blur_samples = 1;
    bool live_dynamic_motion_blur = false;
    int preview_width_cap = 0;
    int live_output_w = 0;
    int live_output_h = 0;

    DeviceFrameBuf d_rgb;
    DeviceFrameBuf d_depth_live;
    GpuText3DRenderer live_text3d_renderer;
    std::optional<EvaluatedText3D> live_text3d;
    std::uint8_t* d_u8 = nullptr;
    std::size_t u8_cap = 0;
    std::vector<std::uint8_t> host_bytes;
    AutofocusController live_af_controller;
    int last_af_mode = -1;
    bool last_was_timeline = false;
    double last_af_source_time = -1e9;
    std::array<double, 3> last_af_cam_pos{0.0, 0.0, 0.0};
    bool has_last_af_cam = false;

    frames << "READY " << rig_cameras.size() << '\n' << std::flush;
    std::string line;
    while (std::getline(commands, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "Q")
            break;
        if (line.rfind("OPTICS ", 0) == 0) {
            try {
                const auto doc = json::parse(line.substr(7));
                live_optics = optics_from_json(doc.find("lens"), doc.find("post"));
                preview_width_cap = doc.find("preview_width") ? doc.at("preview_width").as_int_or(0) : 0;
                live_output_w = doc.find("output_width") ? doc.at("output_width").as_int_or(0) : 0;
                live_output_h = doc.find("output_height") ? doc.at("output_height").as_int_or(0) : 0;
                live_sensor_width_mm = doc.find("sensor_width_mm")
                    ? doc.at("sensor_width_mm").as_number_or(36.0) : 36.0;
                if (doc.find("metres_per_unit")) {
                    const double mpu = doc.at("metres_per_unit").as_number_or(scene.metres_per_unit);
                    if (std::isfinite(mpu) && mpu > 1e-9 && mpu < 1e9)
                        live_metres_per_unit = mpu;
                }
                live_source_time.reset();
                live_focus_m.reset();
                if (doc.find("evaluated_source_time"))
                    live_source_time = doc.at("evaluated_source_time").as_number();
                if (doc.find("evaluated_focus_m"))
                    live_focus_m = doc.at("evaluated_focus_m").as_number();
                live_shutter_seconds = doc.find("evaluated_shutter_seconds")
                    ? doc.at("evaluated_shutter_seconds").as_number_or(0.0) : 0.0;
                live_motion_blur_samples = doc.find("evaluated_motion_blur_samples")
                    ? doc.at("evaluated_motion_blur_samples").as_int_or(1) : 1;
                live_dynamic_motion_blur = doc.find("evaluated_dynamic_motion_blur")
                    ? doc.at("evaluated_dynamic_motion_blur").as_bool_or(false) : false;
                live_frame.reset();
                if (const auto* fr = doc.find("frame"); fr && fr->is_object()) {
                    const auto* camera = fr->find("camera");
                    if (!camera || !camera->is_object())
                        throw std::invalid_argument("Evaluated frame requires camera");
                    const auto* raw_c2w = camera->find("c2w");
                    if (!raw_c2w || !raw_c2w->is_array() || raw_c2w->as_array().size() != 12)
                        throw std::invalid_argument("Evaluated camera requires a 3x4 c2w matrix");
                    FrameState state{};
                    for (int i = 0; i < 12; ++i)
                        state.c2w[i] = raw_c2w->as_array()[i].as_number();
                    const int width = camera->at("width").as_int();
                    const int height = camera->at("height").as_int();
                    state.camera = camera_from_c2w(
                        state.c2w, camera->at("fx").as_number(), camera->at("fy").as_number(),
                        camera->at("cx").as_number(), camera->at("cy").as_number(), width, height);
                    state.focal_mm = fr->at("focal_mm").as_number();
                    state.vertical_fov_deg = fr->find("vertical_fov_deg")
                        ? fr->at("vertical_fov_deg").as_number_or(0.0) : 0.0;
                    state.focus_m = fr->at("focus_m").as_number();
                    state.source_time = fr->at("source_time").as_number();
                    state.snapped_capture = fr->find("snapped_capture")
                        ? fr->at("snapped_capture").as_bool_or(true) : true;
                    state.shutter_seconds = fr->find("shutter_seconds")
                        ? fr->at("shutter_seconds").as_number_or(0.0) : 0.0;
                    state.motion_blur_samples = fr->find("motion_blur_samples")
                        ? fr->at("motion_blur_samples").as_int_or(1) : 1;
                    state.dynamic_motion_blur = fr->find("dynamic_motion_blur")
                        ? fr->at("dynamic_motion_blur").as_bool_or(false) : false;
                    state.target = {
                        state.c2w[3] + state.c2w[2] * state.focus_m,
                        state.c2w[7] + state.c2w[6] * state.focus_m,
                        state.c2w[11] + state.c2w[10] * state.focus_m
                    };
                    state.optics = live_optics;
                    live_frame = std::move(state);
                }
                live_wave.reset();
                if (const auto* wv = doc.find("wave"); wv && wv->is_object() && wv->find("enabled") && wv->at("enabled").as_bool_or(false)) {
                    EvaluatedWave ew{};
                    if (const auto* ctr = wv->find("center"); ctr && ctr->is_array() && ctr->as_array().size() == 3) {
                        ew.center = {
                            float(ctr->as_array()[0].as_number()),
                            float(ctr->as_array()[1].as_number()),
                            float(ctr->as_array()[2].as_number())
                        };
                    }
                    ew.radius = float(wv->find("radius") ? wv->at("radius").as_number_or(2.5) : 2.5);
                    ew.age = float(wv->find("age") ? wv->at("age").as_number_or(0.16) : 0.16);
                    ew.sphere_min = float(wv->find("sphere_min") ? wv->at("sphere_min").as_number_or(0.002) : 0.002);
                    ew.sphere_max = float(wv->find("sphere_max") ? wv->at("sphere_max").as_number_or(0.008) : 0.008);
                    ew.overshoot = float(wv->find("overshoot") ? wv->at("overshoot").as_number_or(0.48) : 0.48);
                    ew.particles = float(wv->find("particles") ? wv->at("particles").as_number_or(0.0) : 0.0);
                    ew.particle_drift = float(wv->find("particle_drift") ? wv->at("particle_drift").as_number_or(0.08) : 0.08);
                    live_wave = ew;
                    if (live_frame)
                        live_frame->wave = ew;
                }
                live_text3d.reset();
                if (const auto* t3 = doc.find("text3d"); t3 && t3->is_object() && t3->find("enabled") && t3->at("enabled").as_bool_or(false)) {
                    EvaluatedText3D et{};
                    if (const auto* tx = t3->find("text"); tx && tx->is_string()) et.text = tx->as_string();
                    if (const auto* fn = t3->find("font"); fn && fn->is_string()) et.font = fn->as_string();
                    if (const auto* bd = t3->find("bold"); bd && bd->is_bool()) et.bold = bd->as_bool();
                    if (const auto* ctr = t3->find("center"); ctr && ctr->is_array() && ctr->as_array().size() == 3)
                        et.center = {float(ctr->as_array()[0].as_number()), float(ctr->as_array()[1].as_number()), float(ctr->as_array()[2].as_number())};
                    if (const auto* rv = t3->find("right"); rv && rv->is_array() && rv->as_array().size() == 3)
                        et.right = {float(rv->as_array()[0].as_number()), float(rv->as_array()[1].as_number()), float(rv->as_array()[2].as_number())};
                    if (const auto* uv = t3->find("up"); uv && uv->is_array() && uv->as_array().size() == 3)
                        et.up = {float(uv->as_array()[0].as_number()), float(uv->as_array()[1].as_number()), float(uv->as_array()[2].as_number())};
                    et.height_world = float(t3->find("height_world") ? t3->at("height_world").as_number_or(1.0) : 1.0);
                    if (const auto* cl = t3->find("color"); cl && cl->is_array() && cl->as_array().size() == 3)
                        et.color = {float(cl->as_array()[0].as_number()), float(cl->as_array()[1].as_number()), float(cl->as_array()[2].as_number())};
                    if (const auto* gc = t3->find("glow_color"); gc && gc->is_array() && gc->as_array().size() == 3)
                        et.glow_color = {float(gc->as_array()[0].as_number()), float(gc->as_array()[1].as_number()), float(gc->as_array()[2].as_number())};
                    et.glow_strength = float(t3->find("glow_strength") ? t3->at("glow_strength").as_number_or(0.85) : 0.85);
                    et.glow_radius = float(t3->find("glow_radius") ? t3->at("glow_radius").as_number_or(22.0) : 22.0);
                    et.alpha = float(t3->find("alpha") ? t3->at("alpha").as_number_or(1.0) : 1.0);
                    if (const auto* dt = t3->find("depth_test"); dt && dt->is_bool()) et.depth_test = dt->as_bool();
                    et.depth_feather = float(t3->find("depth_feather") ? t3->at("depth_feather").as_number_or(0.025) : 0.025);
                    if (const auto* rc = t3->find("reveal_chars")) et.reveal_chars = int(rc->as_number());
                    live_text3d = et;
                    if (live_frame)
                        live_frame->text3d = et;
                }
            } catch (const std::exception& e) {
                frames << "ERROR 0 " << e.what() << '\n' << std::flush;
            }
            continue;
        }

        std::istringstream req(line);
        char kind{};
        std::uint64_t id{};
        std::size_t selected{};
        double time{}, yaw{}, pitch{}, distance{}, pan_x{}, pan_y{}, dolly{}, roll{}, fov{};
        int renderer{};
        if (!(req >> kind >> id >> selected >> time >> yaw >> pitch >> distance >> pan_x >> pan_y >> dolly >> renderer) ||
            kind != 'R' || selected >= rig_cameras.size() || !std::isfinite(time) ||
            !std::isfinite(yaw) || !std::isfinite(pitch) || !std::isfinite(distance) || distance < 0.0 ||
            !std::isfinite(pan_x) || !std::isfinite(pan_y) || !std::isfinite(dolly)) {
            frames << "ERROR " << id << " Invalid render request\n" << std::flush;
            continue;
        }
        if (req >> roll) {
            if (!std::isfinite(roll)) {
                frames << "ERROR " << id << " Invalid render request\n" << std::flush;
                continue;
            }
            if (req >> fov) {
                if (!(fov == 0.0 || (fov >= 5.0 && fov <= 170.0))) {
                    frames << "ERROR " << id << " Invalid render request\n" << std::flush;
                    continue;
                }
            }
        }

        Camera cam;
        if (live_frame) {
            cam = move_camera(
                roll_camera(orbit_camera(live_frame->camera, yaw, pitch, distance, down), roll),
                pan_x, pan_y, dolly);
        } else {
            cam = move_camera(
                roll_camera(orbit_camera(rig_cameras[selected].camera, yaw, pitch, distance, down), roll),
                pan_x, pan_y, dolly);
        }
        adapter->set_blitz_renderer(renderer);
        set_vertical_fov(cam, fov);
        const int focal_idx = find_optical_parameter("focal_mm");
        if (!live_frame && focal_idx >= 0 && live_optics.overridden[std::size_t(focal_idx)] &&
            live_sensor_width_mm > 0.0) {
            const double aspect_fy = (cam.fx > 1e-6f) ? (double(cam.fy) / double(cam.fx)) : 1.0;
            const double ovr_focal = std::clamp(double(live_optics.values[std::size_t(focal_idx)]), 4.0, 600.0);
            cam.fx = static_cast<float>((ovr_focal / live_sensor_width_mm) * double(cam.width));
            cam.fy = static_cast<float>(double(cam.fx) * aspect_fy);
        }
        if (preview_width_cap >= 64 && cam.width > preview_width_cap) {
            const double scale = double(preview_width_cap) / double(cam.width);
            cam.width = (preview_width_cap / 2) * 2;
            cam.height = std::max(16, (static_cast<int>(std::lround(cam.height * scale)) / 2) * 2);
            cam.fx = float(cam.fx * scale);
            cam.fy = float(cam.fy * scale);
            cam.cx = float(cam.cx * scale);
            cam.cy = float(cam.cy * scale);
        }

        FrameState st = live_frame ? *live_frame : FrameState{};
        if (live_frame)
            st.c2w = c2w_from_camera(cam);
        const double free_fallback_focus = std::max(0.05, distance - dolly);
        if (!live_frame) {
            st.c2w = c2w_from_camera(cam);
            st.focal_mm = double(cam.fx) / std::max(1, cam.width) * live_sensor_width_mm;
            st.focus_m = (!live_optics.auto_focus && live_optics.overridden[find_optical_parameter("focus_m")])
                ? double(live_optics.parameter("focus_m"))
                : (live_optics.auto_focus && live_optics.autofocus_mode == 3
                    ? live_focus_m.value_or(free_fallback_focus)
                    : free_fallback_focus);
            st.target = {
                st.c2w[3] + st.c2w[2] * st.focus_m,
                st.c2w[7] + st.c2w[6] * st.focus_m,
                st.c2w[11] + st.c2w[10] * st.focus_m
            };
            st.source_time = live_source_time.value_or(time);
        }
        st.camera = cam;
        st.optics = live_optics;
        if (live_wave && !live_frame) {
            auto ew = *live_wave;
            if (ew.center[0] == 0.f && ew.center[1] == 0.f && ew.center[2] == 0.f)
                ew.center = {float(st.target[0]), float(st.target[1]), float(st.target[2])};
            st.wave = ew;
        }
        if (live_optics.enabled && !live_optics.finishing_enabled ? true : live_optics.enabled) {
            if (st.optics.auto_focus && st.optics.autofocus_mode != 3) {
                const bool is_timeline = live_frame.has_value();
                const std::array<double, 3> cam_pos{st.c2w[3], st.c2w[7], st.c2w[11]};
                const double jump_sq = has_last_af_cam
                    ? ((cam_pos[0] - last_af_cam_pos[0]) * (cam_pos[0] - last_af_cam_pos[0]) +
                       (cam_pos[1] - last_af_cam_pos[1]) * (cam_pos[1] - last_af_cam_pos[1]) +
                       (cam_pos[2] - last_af_cam_pos[2]) * (cam_pos[2] - last_af_cam_pos[2]))
                    : 0.0;
                if (!has_last_af_cam || last_af_mode != st.optics.autofocus_mode ||
                    last_was_timeline != is_timeline || jump_sq > 4.0 ||
                    std::abs(st.source_time - last_af_source_time) > 0.2) {
                    live_af_controller.reset();
                }
                last_af_mode = st.optics.autofocus_mode;
                last_was_timeline = is_timeline;
                last_af_source_time = st.source_time;
                last_af_cam_pos = cam_pos;
                has_last_af_cam = true;

                Camera af_cam = st.camera;
                if (!live_frame && live_output_w > 0 && live_output_h > 0 && af_cam.width > 0 && af_cam.height > 0) {
                    const double out_aspect = double(live_output_w) / double(live_output_h);
                    const double cam_aspect = double(af_cam.width) / double(af_cam.height);
                    if (std::abs(out_aspect - cam_aspect) > 1e-3) {
                        const double scale_y = double(live_output_h) / double(af_cam.height);
                        af_cam.width = live_output_w;
                        af_cam.height = live_output_h;
                        const int f_idx = find_optical_parameter("focal_mm");
                        if (f_idx >= 0 && st.optics.overridden[std::size_t(f_idx)] && live_sensor_width_mm > 0.0) {
                            const double ovr_focal = std::clamp(double(st.optics.values[std::size_t(f_idx)]), 4.0, 600.0);
                            af_cam.fx = static_cast<float>((ovr_focal / live_sensor_width_mm) * double(af_cam.width));
                            af_cam.fy = af_cam.fx;
                        } else {
                            af_cam.fx = static_cast<float>(double(af_cam.fx) * scale_y);
                            af_cam.fy = static_cast<float>(double(af_cam.fy) * scale_y);
                        }
                        af_cam.cx = af_cam.width * 0.5f;
                        af_cam.cy = af_cam.height * 0.5f;
                    }
                }
                const auto measured = adapter->measure_autofocus(
                    af_cam, st.source_time, st.wave ? &(*st.wave) : nullptr, st.optics);
                st.focus_m = live_af_controller.update_diopters(measured, st.focus_m, st.optics);
            }
        }

        const std::size_t n3 = std::size_t(cam.width) * cam.height * 3;
        d_rgb.allocate(n3);
        if (n3 > u8_cap) {
            if (d_u8) cudaFree(d_u8);
            u8_cap = n3;
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_u8), u8_cap), "Allocate interactive u8 buffer");
        }

        optics_engine.render_frame(
            [&](const Camera& tcam, double ts, const EvaluatedWave* wv, float* d_tile) {
                return adapter->render_tile(tcam, ts, wv, d_tile);
            },
            st, cam.width, cam.height, live_metres_per_unit, live_sensor_width_mm,
            nullptr, live_shutter_seconds, live_motion_blur_samples,
            live_dynamic_motion_blur, 0,
            /*bypass_aperture_and_blur=*/!live_optics.enabled && !live_optics.finishing_enabled,
            /*use_preview_samples=*/true,
            d_rgb.ptr, nullptr,
            [&](const Camera& tcam, double ts, const EvaluatedWave* wv, float foc, float ap_r,
                const ThinLensSample* smps, int sc, float* d_out) {
                return adapter->render_thin_lens(tcam, ts, wv, foc, ap_r, smps, sc, d_out);
            });

        const auto active_text3d = st.text3d ? st.text3d : live_text3d;
        if (active_text3d) {
            const float* depth_ptr = nullptr;
            if (active_text3d->depth_test) {
                d_depth_live.allocate(std::size_t(cam.width) * cam.height);
                if (adapter->render_depth(st.camera, st.source_time,
                                          st.wave ? &(*st.wave) : nullptr, d_depth_live.ptr))
                    depth_ptr = d_depth_live.ptr;
            }
            live_text3d_renderer.composite(d_rgb.ptr, depth_ptr, cam.width, cam.height, st.camera, st.c2w, *active_text3d);
        }

        convert_rgb_f32_to_u8_cuda(d_rgb.ptr, d_u8, cam.width, cam.height);
        host_bytes.resize(n3);
        check_cuda(cudaMemcpy(host_bytes.data(), d_u8, n3, cudaMemcpyDeviceToHost),
                   "Download interactive frame");

        frames << "FRAME " << id << ' ' << cam.width << ' ' << cam.height << ' ' << host_bytes.size() << '\n';
        frames.write(reinterpret_cast<const char*>(host_bytes.data()), std::streamsize(host_bytes.size()));
        frames.flush();
        if (!frames)
            break;
    }
    if (d_u8)
        cudaFree(d_u8);
}

} // namespace blitz::effects
