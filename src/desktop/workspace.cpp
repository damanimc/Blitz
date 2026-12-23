#include "workspace.hpp"
#include "../core/gaussians.hpp"
#include "../core/json.hpp"
#include "../training/checkpoint_sh.hpp"
#include "training_output.hpp"
#include "theme.hpp"
#include "mask_editor.hpp"
#include "frustum_overlay.hpp"
#include "../capture/dataset.hpp"
#include "../capture/colmap.hpp"
#include "../capture/bootstrap.hpp"
#include "../capture/media.hpp"
#include "../reconstruction/pose_options.hpp"
#include "../core/natural_order.hpp"
#include "../render/cameras.hpp"
#include "../effects/timeline.hpp"

#include "imgui.h"
#include "imgui_stdlib.h"

#include <dxgi.h>
#include <shobjidl.h>
#include <shellapi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cwctype>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;

bool tool_on_path(const wchar_t* name) {
    return SearchPathW(nullptr,name,nullptr,0,nullptr,nullptr) != 0;
}

fs::path find_colmap();

void draw_dependency_setup() {
    if (!ImGui::IsPopupOpen("Set up tools")) return;
    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, ImVec2(.5f,.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(480.f,viewport->WorkSize.x-24.f),0.f), ImGuiCond_Always);
    if (!ImGui::BeginPopupModal("Set up tools",nullptr,ImGuiWindowFlags_AlwaysAutoResize))
        return;
    static std::string message;
    auto open = [&](const wchar_t* target, const wchar_t* arguments = nullptr) {
        if (reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr,L"open",target,arguments,nullptr,SW_SHOWNORMAL)) <= 32)
            message = "Could not open the installer or browser.";
        else
            message = "Complete the installation, then restart Blitz to refresh tool detection.";
    };
    static bool opt_trt = true;
    static bool opt_colmap = true;
    static bool opt_models = true;
    static bool status_loaded = false;
    static blitz::bootstrap::ToolStatus env_status;
    wchar_t exe_buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
    const fs::path exe_dir = fs::path(exe_buf).parent_path();
    const fs::path cli_exe = fs::is_regular_file(exe_dir / L"engine" / L"blitz-cli.exe")
        ? (exe_dir / L"engine" / L"blitz-cli.exe")
        : (exe_dir / L"blitz-cli.exe");
    if (!status_loaded) {
        env_status = blitz::bootstrap::inspect_environment(cli_exe.parent_path());
        status_loaded = true;
    }
    ImGui::TextWrapped("Standard MP4/H.264 video I/O runs natively via Windows Media Foundation (no FFmpeg needed). "
                       "Click below to automatically install the isolated reconstruction engine (Python 3.11, CUDA PyTorch, COLMAP, and models) — no PowerShell, winget, or admin rights required.");
    ImGui::Spacing();
    ImGui::Checkbox("Install TensorRT 10.x acceleration", &opt_trt);
    ImGui::Checkbox("Install COLMAP (for SIFT poses / import)", &opt_colmap);
    ImGui::Checkbox("Prefetch non-gated reconstruction models", &opt_models);
    if (theme::action_button("Install Reconstruction Engine", true)) {
        std::wstring args = L"setup";
        if (!opt_trt) args += L" --no-trt";
        if (!opt_colmap) args += L" --no-colmap";
        if (!opt_models) args += L" --no-models";
        open(cli_exe.c_str(), args.c_str());
        status_loaded = false;
    }
    ImGui::SameLine();
    if (theme::button("Refresh status"))
        status_loaded = false;
    ImGui::Spacing();
    ImGui::Text("Video I/O: Native Media Foundation (OK)%s",
                env_status.ffmpeg_found ? " + FFmpeg" : "");
    ImGui::Text("Python: %s | PyTorch CUDA: %s",
                env_status.python_ready ? "found" : "missing",
                env_status.torch_cuda_ready ? "OK" : "missing");
    ImGui::Text("COLMAP: %s", env_status.colmap_ready ? "found" : "missing");
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::TextUnformatted("Optional reconstruction and mask models");
    const auto env_defaults = blitz::load_environment_defaults();
    const auto appdata = blitz::blitz_appdata_directory();
    std::error_code ec;
    const bool has_ufm = (!env_defaults.ufm_weights.empty() && fs::is_regular_file(env_defaults.ufm_weights / L"model.safetensors", ec)) ||
                         (!env_defaults.ufm_weights_560.empty() && fs::is_regular_file(env_defaults.ufm_weights_560 / L"model.safetensors", ec));
    const bool has_loma = !appdata.empty() && fs::is_regular_file(appdata / L"models" / L"LoMa" / L"loma_B128.pth", ec);
    const bool has_roma = !appdata.empty() && fs::is_regular_file(appdata / L"models" / L"romav2.pt", ec);
    const bool has_trt = (!env_defaults.trt_cache.empty() && fs::is_directory(env_defaults.trt_cache, ec)) ||
                         (!appdata.empty() && fs::is_directory(appdata / L"trt-cache", ec));
    ImGui::Text("UFM-Refine: %s | LoMa-B128: %s | RoMa v2: %s | TRT cache: %s",
                has_ufm ? "local" : "auto/HF",
                has_loma ? "found" : "missing",
                has_roma ? "found" : "missing",
                has_trt ? "found" : "first run");
    if (theme::button("LoMa code and weights"))
        open(L"https://github.com/davnords/LoMa");
    ImGui::SameLine();
    if (theme::button("UFM code and weights"))
        open(L"https://huggingface.co/infinity1096/UFM-Refine");
    ImGui::SameLine();
    if (theme::button("RoMa v2"))
        open(L"https://github.com/Parskatt/RoMaV2");
    if (theme::button("SAM model"))
        open(L"https://huggingface.co/facebook/sam-vit-base");
    ImGui::TextWrapped("Prefetch weights with: python tools/download_models.py --list (see docs/MODELS.md). "
                       "TensorRT engines are built locally per GPU and never downloaded. "
                       "UFM weights are CC BY-NC-SA 4.0 (HF card: CC BY-NC 4.0, non-commercial); "
                       "RoMa v2 code is MIT and uses DINOv3 under Meta's separate DINOv3 License. "
                       "Review each model license before use or redistribution.");
    if (!message.empty())
        ImGui::TextWrapped("%s",message.c_str());
    if (theme::button("Close"))
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}
constexpr std::string_view training_settings_prefix = "BLITZ_TRAINING_";
constexpr int training_settings_version = 44;
constexpr const wchar_t* render_modes[]{L"splat",L"ray-global",L"ray-sorted",L"ellipsoid"};
constexpr int spectral_ramp_resolution_index = 6;
constexpr int ellipsoid_renderer_index = 3;

int trained_renderer(const fs::path& scene, int fallback) {
    std::ifstream model(scene, std::ios::binary);
    char header[8]{};
    if (!model.read(header, sizeof(header))) return fallback;
    if (std::string_view(header, 5) == "BLITZ" && header[7] == '\n') {
        int version{};
        const auto parsed = std::from_chars(header + 5, header + 7, version);
        if (parsed.ptr == header + 7 && version >= 49 && version <= 96)
            return ellipsoid_renderer_index;
    }
    std::ifstream metrics(scene.parent_path() / "metrics.json");
    for (std::string line; std::getline(metrics, line);) {
        std::istringstream field(line);
        std::string key, value;
        char colon{};
        if (!(field >> std::quoted(key)) || key != "training_renderer") continue;
        if (field >> colon >> std::quoted(value) && colon == ':') {
            for (int i = 0; i < int(std::size(render_modes)); ++i)
                if (std::wstring(value.begin(), value.end()) == render_modes[i]) return i;
        }
        break;
    }
    return fallback;
}

void property_label(const char* label) {
    const float field_x = ImGui::GetCursorPosX() + ImGui::CalcTextSize("Primitive cap").x
                        + 2.f * ImGui::GetStyle().ItemInnerSpacing.x;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine();
    ImGui::SetCursorPosX(field_x);
    ImGui::SetNextItemWidth(-1.f);
}

} // namespace

bool Workspace::draw_renderer_controls(int& renderer, bool allow_auto) {
    int primitive = renderer < 0 ? 2 : renderer == ellipsoid_renderer_index ? 1 : 0;
    property_label("Primitive");
    const char* primitives[] = {"Gaussian", "Epanechnikov", "Auto-detect"};
    bool changed = ImGui::Combo("##Primitive", &primitive, primitives, allow_auto ? 3 : 2);
    if (changed)
        renderer = primitive == 2 ? -1 : primitive == 1 ? ellipsoid_renderer_index : 0;
    if (primitive == 2)
        return changed;
    if (primitive) {
        property_label("Renderer");
        ImGui::TextUnformatted("Ray-based overlap");
        return changed;
    }

    int method = renderer == 0 ? 0 : 1;
    property_label("Renderer");
    if (ImGui::Combo("##Renderer", &method, "Screen-space splatting (EWA)\0Ray-based splatting\0")) {
        renderer = method;
        changed = true;
    }
    if (method == 1) {
        int compositing = renderer - 1;
        property_label("Compositing");
        if (ImGui::Combo("##Compositing", &compositing,
                "Global depth sort\0Hybrid transparency (sorted tail)\0")) {
            renderer = compositing + 1;
            changed = true;
        }
    }
    return changed;
}

namespace {
int read_training_settings_version(std::string_view tag) {
    if (tag.substr(0,training_settings_prefix.size()) != training_settings_prefix)
        return 0;
    tag.remove_prefix(training_settings_prefix.size());
    if (tag.empty() || tag.front() == '0')
        return 0;
    int version{};
    const auto end = tag.data()+tag.size();
    const auto result = std::from_chars(tag.data(),end,version);
    return result.ec == std::errc{} && result.ptr == end &&
        version >= 1 && version <= training_settings_version ? version : 0;
}

fs::path dialog(HWND parent, bool saving, const wchar_t* label,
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

std::vector<fs::path> select_media(HWND parent, bool video) {
    Microsoft::WRL::ComPtr<IFileOpenDialog> box;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&box))))
        return {};
    const COMDLG_FILTERSPEC filters[] = {
        {video ? L"Videos" : L"Images", video ? L"*.mp4;*.mov;*.mkv;*.avi;*.m4v;*.mts;*.m2ts" :
                                              L"*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp"},
        {L"All files", L"*.*"}
    };
    box->SetFileTypes(2, filters);
    FILEOPENDIALOGOPTIONS options{};
    if (SUCCEEDED(box->GetOptions(&options)))
        box->SetOptions(options | FOS_FORCEFILESYSTEM | FOS_ALLOWMULTISELECT | FOS_FILEMUSTEXIST);
    if (FAILED(box->Show(parent)))
        return {};
    Microsoft::WRL::ComPtr<IShellItemArray> items;
    if (FAILED(box->GetResults(&items)))
        return {};
    DWORD count{};
    if (FAILED(items->GetCount(&count)))
        return {};
    std::vector<fs::path> paths;
    for (DWORD i = 0; i < count; ++i) {
        Microsoft::WRL::ComPtr<IShellItem> item;
        PWSTR raw{};
        if (FAILED(items->GetItemAt(i, &item)) ||
            FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw)))
            return {};
        paths.emplace_back(raw);
        CoTaskMemFree(raw);
    }
    return paths;
}

std::vector<fs::path> select_camera_folders(HWND parent) {
    Microsoft::WRL::ComPtr<IFileOpenDialog> box;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&box))))
        return {};
    FILEOPENDIALOGOPTIONS options{};
    if (SUCCEEDED(box->GetOptions(&options)))
        box->SetOptions(options | FOS_FORCEFILESYSTEM | FOS_PICKFOLDERS | FOS_ALLOWMULTISELECT);
    box->SetTitle(L"Select camera frame folders");
    if (FAILED(box->Show(parent))) return {};
    Microsoft::WRL::ComPtr<IShellItemArray> items;
    DWORD count{};
    if (FAILED(box->GetResults(&items)) || FAILED(items->GetCount(&count))) return {};
    std::vector<fs::path> paths;
    for (DWORD i = 0; i < count; ++i) {
        Microsoft::WRL::ComPtr<IShellItem> item;
        PWSTR raw{};
        if (FAILED(items->GetItemAt(i, &item)) || FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw)))
            return {};
        paths.emplace_back(raw);
        CoTaskMemFree(raw);
    }
    return paths;
}

fs::path find_program(const wchar_t* name) {
    std::wstring buffer(32768, L'\0');
    const auto length = SearchPathW(nullptr, name, nullptr, DWORD(buffer.size()), buffer.data(), nullptr);
    return length && length < buffer.size() ? fs::path(buffer.substr(0, length)) : fs::path{};
}

fs::path find_colmap() {
    std::wstring buffer(32768, L'\0');
    auto length = SearchPathW(nullptr, L"colmap.exe", nullptr, DWORD(buffer.size()), buffer.data(), nullptr);
    if (length && length < buffer.size())
        return fs::path(buffer.substr(0, length));
    length = SearchPathW(nullptr, L"COLMAP.bat", nullptr, DWORD(buffer.size()), buffer.data(), nullptr);
    if (length && length < buffer.size()) {
        const auto candidate = fs::path(buffer.substr(0, length)).parent_path() / "bin" / "colmap.exe";
        std::error_code error;
        if (fs::is_regular_file(candidate, error))
            return candidate;
    }
    return {};
}

fs::path absolute(const std::string& text) {
    if (text.empty())
        return {};
    const auto decoded = wide(text);
    if (decoded.empty())
        return {};
    std::error_code error;
    const auto path = fs::absolute(decoded, error);
    return error ? fs::path{} : path.lexically_normal();
}

std::wstring precise_number(double value) {
    std::wostringstream result;
    result.imbue(std::locale::classic());
    result << std::setprecision(17) << value;
    return result.str();
}

bool read_regular_file(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

bool archive_not_older_than(const fs::path& artifact, const fs::path& dependency) {
    if (dependency.empty() || !read_regular_file(dependency))
        return true;
    std::error_code a_err, d_err;
    const auto a_time = fs::last_write_time(artifact, a_err);
    const auto d_time = fs::last_write_time(dependency, d_err);
    if (a_err || d_err)
        return true;
    return a_time >= d_time;
}

fs::path saved_dense_archive(const fs::path& parent) {
    const auto filtered = parent / L"dense-filtered.bin";
    std::error_code error;
    const auto raw_time = fs::last_write_time(parent / L"dense.bin", error);
    if (!error && read_regular_file(filtered)) {
        const auto filt_time = fs::last_write_time(filtered, error);
        if (!error && filt_time >= raw_time)
            return filtered;
    } else if (read_regular_file(filtered)) {
        return filtered;
    }
    for (const auto name : {L"dense.bin", L"dense.blitzdata", L"raw-owners.blitzdata"}) {
        const auto path = parent / name;
        if (read_regular_file(path)) return path;
    }
    return {};
}

fs::path existing_init_archive(const fs::path& parent) {
    for (const auto name : {L"init.bin", L"init.blitzdata"}) {
        const auto path = parent / name;
        if (read_regular_file(path))
            return path;
    }
    return {};
}

fs::path fresh_init_archive(const fs::path& parent) {
    const auto init_file = existing_init_archive(parent);
    if (init_file.empty())
        return {};
    if (!archive_not_older_than(init_file, saved_dense_archive(parent)))
        return {};
    return init_file;
}

fs::path fresh_knn_sidecar(const fs::path& init_file) {
    const auto knn = init_file.parent_path() / L"init.knn.bin";
    if (!read_regular_file(knn))
        return {};
    if (!archive_not_older_than(knn, init_file))
        return {};
    if (!archive_not_older_than(knn, saved_dense_archive(init_file.parent_path())))
        return {};
    return knn;
}

fs::path reconstruction_python(const fs::path& selected, const fs::path& engine, std::string* source_label = nullptr) {
    return blitz::resolve_reconstruction_python(selected, engine, source_label);
}

bool media_extension(const fs::path& path, const std::vector<std::wstring>& extensions) {
    auto extension = path.extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(), std::towlower);
    return std::find(extensions.begin(), extensions.end(), extension) != extensions.end();
}

const std::vector<std::wstring> video_extensions{L".mp4", L".mov", L".mkv", L".avi", L".m4v", L".mts", L".m2ts"};
const std::vector<std::wstring> photo_extensions{L".jpg", L".jpeg", L".png", L".tif", L".tiff", L".bmp"};

std::vector<fs::path> media_in_folder(const fs::path& folder, const std::vector<std::wstring>& extensions,
                                      std::error_code& error) {
    std::vector<fs::path> paths;
    for (fs::directory_iterator item(folder, error), end; !error && item != end; item.increment(error)) {
        const bool regular = item->is_regular_file(error);
        if (error)
            break;
        if (regular && media_extension(item->path(), extensions))
            paths.push_back(item->path());
    }
    std::sort(paths.begin(), paths.end(), blitz::natural_less);
    return paths;
}

fs::path reserve_reconstruction_directory(const fs::path& destination, std::error_code& error) {
    const auto base = destination.stem().wstring() + L".reconstruction";
    for (int attempt = 0; attempt < 10000; ++attempt) {
        const auto suffix = attempt == 0 ? std::wstring{} : L"-" + std::to_wstring(attempt);
        const auto candidate = destination.parent_path() / (base + suffix);
        error.clear();
        if (fs::create_directory(candidate, error))
            return candidate;
        if (error)
            return {};
    }
    error = std::make_error_code(std::errc::file_exists);
    return {};
}

int count_views(const fs::path& file) {
    if (blitz::is_camera_file(file)) {
        try {
            return int(blitz::load_cameras(file).size());
        } catch (...) {
            return 0;
        }
    }
    std::ifstream input(file, std::ios::binary);
    if (!input) return 0;
    if (blitz::json::starts_with_json(input)) {
        try {
            bool has_bin = false;
            const auto root = blitz::json::parse_stream(input, &has_bin);
            if (!root.is_object()) return 0;
            if (const auto* views = root.find("views"); views && views->is_array())
                return int(views->as_array().size());
            return 0;
        } catch (...) {
            return 0;
        }
    }
    std::string tag;
    int version{}, count{};
    if (!(input >> tag >> version) || version != 1)
        return 0;
    if (tag == "BLITZ_CAMERAS")
        return (input >> count) && count > 0 ? count : 0;
    if (tag != "BLITZ_DATASET")
        return 0;
    std::string line;
    while (std::getline(input, line)) {
        const auto begin = line.find_first_not_of(" \t");
        if (begin != std::string::npos && line.compare(begin, 5, "view ") == 0)
            ++count;
    }
    return count;
}

int count_training_views(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) return 0;
    if (blitz::json::starts_with_json(input)) {
        try {
            bool has_bin = false;
            const auto root = blitz::json::parse_stream(input, &has_bin);
            if (!root.is_object()) return 0;
            const auto* views = root.find("views");
            if (!views || !views->is_array()) return 0;
            int count = 0;
            for (const auto& v : views->as_array()) {
                if (!v.is_object()) continue;
                const auto* ho = v.find("held_out");
                const bool held = ho ? (ho->is_bool() ? ho->as_bool() : ho->as_int_or(0) != 0) : false;
                if (!held) ++count;
            }
            return count;
        } catch (...) {
            return 0;
        }
    }
    std::string tag;
    int version{};
    if (!(input >> tag >> version) || version != 1 || tag != "BLITZ_DATASET")
        return 0;
    std::string line;
    int count = 0;
    while (std::getline(input, line)) {
        const auto begin = line.find_first_not_of(" \t");
        if (begin == std::string::npos || line.compare(begin, 5, "view ") != 0)
            continue;
        std::istringstream row(line.substr(begin + 5));
        std::string path;
        double timestamp = 0.;
        int held_out = 0;
        if ((row >> std::quoted(path) >> timestamp >> held_out) && held_out == 0)
            ++count;
    }
    return count;
}

int camera_group_size(const fs::path& file) {
    try {
        const auto cameras = blitz::load_cameras(file);
        return blitz::camera_rig_size(cameras);
    } catch (const std::exception&) {
        return 0;
    }
}

fs::path saved_cameras_file(const fs::path& run_dir) {
    const auto json_cam = run_dir / "cameras.json";
    if (read_regular_file(json_cam)) return json_cam;
    const auto legacy_cam = run_dir / "cameras.blitzcam";
    return read_regular_file(legacy_cam) ? legacy_cam : json_cam;
}

std::vector<float> camera_frame_times(const fs::path& file, int group) {
    if (group < 1 || !blitz::is_camera_file(file)) return {};
    try {
        const auto cameras = blitz::load_cameras(file);
        std::vector<float> times;
        for (std::size_t index=0;index<cameras.size();index+=std::size_t(group))
            times.push_back(cameras[index].time);
        return std::is_sorted(times.begin(),times.end()) ? times : std::vector<float>{};
    } catch (...) { return {}; }
}

int render_camera_group(const fs::path& source, int hint, int total) {
    const int detected = blitz::is_camera_file(source) ? camera_group_size(source) : 0;
    if (hint > 1 && total % hint == 0 && (detected <= 1 || detected == hint))
        return hint;
    return detected > 0 ? detected : std::max(1,hint);
}

std::size_t query_gpu_vram_bytes(ID3D11Device* device) {
    static std::size_t cached = 0;
    static bool queried = false;
    if (queried) return cached;
    queried = true;
    if (!device) return 0;
    Microsoft::WRL::ComPtr<IDXGIDevice> dxgi_device;
    Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi_device))) &&
        SUCCEEDED(dxgi_device->GetAdapter(&adapter)) &&
        SUCCEEDED(adapter->GetDesc(&desc))) {
        cached = std::size_t(desc.DedicatedVideoMemory);
    }
    return cached;
}

void draw_cap_vram_warning(ID3D11Device* device, int cap, bool offload_adam, bool offload_gaussians,
                           int temporal_window, int adam_cache_mib) {
    const std::size_t vram = query_gpu_vram_bytes(device);
    if (vram == 0 || cap <= 0) return;
    const bool gaussians_offloaded = offload_gaussians && temporal_window > 0;
    if (offload_adam && gaussians_offloaded) {
        if (adam_cache_mib > 0 && double(adam_cache_mib) / 1024.0 > (double(vram) / (1024.0 * 1024.0 * 1024.0)) * 0.85) {
            ImGui::TextColored(
                ImVec4(1.0f, 0.78f, 0.28f, 1.0f),
                "Warning: GPU Adam cache (%d MiB) may OOM on %.1f GB VRAM.",
                adam_cache_mib, double(vram) / (1024.0 * 1024.0 * 1024.0));
        }
        return;
    }
    const std::size_t bytes_per_gaussian =
        (offload_adam ? 0 : 220) + (gaussians_offloaded ? 0 : 140);
    const double est_gb = double(cap) * double(bytes_per_gaussian) / (1024.0 * 1024.0 * 1024.0);
    const double vram_gb = double(vram) / (1024.0 * 1024.0 * 1024.0);
    if (est_gb > vram_gb * 0.85) {
        ImGui::TextColored(
            ImVec4(1.0f, 0.78f, 0.28f, 1.0f),
            "Warning: %d Gaussians (~%.1f GB est.) may OOM on %.1f GB VRAM%s.",
            cap, est_gb, vram_gb,
            (offload_adam || gaussians_offloaded) ? "" : " (enable offloading under Memory)");
    }
}

void draw_image(const Preview& preview, const char* empty, bool fill = false) {
    const ImVec2 room = ImGui::GetContentRegionAvail();
    const ImVec2 origin = ImGui::GetCursorPos();
    if (room.x <= 0 || room.y <= 0)
        return;
    if (preview.image) {
        if (fill) {
            const float scale = std::max(room.x / preview.width, room.y / preview.height);
            const ImVec2 margin{(1.f - room.x/(preview.width*scale))*.5f, (1.f - room.y/(preview.height*scale))*.5f};
            ImGui::Image(ImTextureRef(reinterpret_cast<ImTextureID>(preview.image.Get())), room,
                         margin, ImVec2(1.f-margin.x, 1.f-margin.y));
            return;
        }
        const float scale = std::min(room.x / preview.width, room.y / preview.height);
        const ImVec2 size{preview.width * scale, preview.height * scale};
        ImGui::SetCursorPos(ImVec2(origin.x + (room.x - size.x)*.5f, origin.y + (room.y - size.y)*.5f));
        ImGui::Image(ImTextureRef(reinterpret_cast<ImTextureID>(preview.image.Get())), size);
    } else {
        ImGui::SetCursorPos(ImVec2(origin.x + std::max(0.f, (room.x - ImGui::CalcTextSize(empty).x)*.5f),
                                   origin.y + std::max(0.f, (room.y - ImGui::GetTextLineHeight())*.5f)));
        ImGui::TextColored(ImVec4(.68f, .68f, .71f, 1.f), "%s", empty);
    }
}

void remove_if_present(const fs::path& path) {
    if (!path.empty()) {
        std::error_code error;
        fs::remove(path, error);
    }
}

struct JobProgress {
    int done{}, total{};
    double rate{};
    const char* phase{};
};

JobProgress job_progress(std::string_view log, bool training) {
    // Ignore partial writes at the end of the pipe.
    auto end = log.rfind('\n');
    while (end != std::string_view::npos && end > 0) {
        const auto previous = log.rfind('\n',end-1);
        const auto start = previous == std::string_view::npos ? 0 : previous+1;
        auto line = log.substr(start,end-start);
        end = previous;
        JobProgress progress;
        bool camera = false;
        if (!training) {
            for (const auto prefix : {"Dense frame ", "Generated depth frame ", "Depth frame ", "Subframe ", "Importing camera ", "Render frame "}) {
                if (line.substr(0,std::strlen(prefix)) == prefix) {
                    camera = prefix == std::string_view("Importing camera ");
                    progress.phase = camera ? "Import ETA" : "Frame processing ETA";
                    line.remove_prefix(std::strlen(prefix));
                    break;
                }
            }
            if (!progress.phase) continue;
        }
        const auto limit = line.data()+line.size();
        const auto first = std::from_chars(line.data(),limit,progress.done);
        const std::string_view separator = camera ? " of " : "/";
        if (first.ec != std::errc{} || std::string_view(first.ptr,limit-first.ptr).substr(0,separator.size()) != separator) continue;
        if (std::from_chars(first.ptr+separator.size(),limit,progress.total).ec != std::errc{} ||
            progress.total <= 0 || progress.done > progress.total || progress.done < 0) continue;
        if (camera) --progress.done; // The import worker announces each camera before starting it.
        if (training) {
            progress.phase = "Iteration ETA";
            const auto units = line.find(" it/s");
            if (units != std::string_view::npos) {
                const auto space = line.rfind(' ',units-1);
                if (space != std::string_view::npos)
                    std::from_chars(line.data()+space+1,line.data()+units,progress.rate);
            }
        }
        return progress;
    }
    return {};
}

std::string clock_text(double seconds) {
    const auto n = static_cast<long long>(seconds);
    char text[48];
    std::snprintf(text,sizeof(text),"%lld:%02lld:%02lld",n/3600,n/60%60,n%60);
    return text;
}

constexpr ImVec4 accent{.76f, .60f, 1.f, 1.f};
constexpr ImVec4 dim{.68f, .68f, .71f, 1.f};

}

Workspace::Workspace(HWND window, ID3D11Device* device, fs::path cli)
    : window_(window), device_(device), cli_(std::move(cli)) {
    apply_init_defaults();
    apply_training_defaults();
    recent_projects_ = load_recent_projects();
}

Workspace::~Workspace() {
    stop_live_preview();
    remove_if_present(control_file_);
    if (!control_file_.empty()) {
        auto ownership = control_file_;
        ownership += L".output";
        remove_if_present(ownership);
    }
    remove_if_present(training_view_file_);
    remove_if_present(frame_import_control_);
    remove_if_present(partition_preview_file_);
    remove_if_present(sync_file_);
    if (!sync_file_.empty()) remove_if_present(fs::path(sync_file_.wstring() + L".pending"));
    if (comparison_slot_ >= 0)
        remove_if_present(preview_file_);
    clip_stream_.stop();
    clip_process_.stop();
    frame_scan_process_.stop();
    if (!process_.running()) {
        remove_if_present(export_cameras_);
        remove_if_present(scene_preview_file_);
        remove_if_present(edit_job_file_);
    }
    for (int i = 0; i < 100 && clip_process_.running(); ++i) {
        clip_process_.poll();
        if (clip_process_.running())
            Sleep(10);
    }
    remove_if_present(clip_frame_file_);
    for (int i = 0; i < 100 && frame_scan_process_.running(); ++i) {
        frame_scan_process_.poll();
        if (frame_scan_process_.running()) Sleep(10);
    }
    remove_if_present(frame_scan_file_);
}

void Workspace::open_project() {
    if (mask_editor_ && mask_editor_->busy()) {
        status_ = "Cancel or finish mask propagation before changing projects.";
        return;
    }
    if (mask_editor_ && mask_editor_->dirty()) {
        status_ = "Save or discard the current mask edit before opening another project.";
        return;
    }
    const auto selected = dialog(window_, false, L"Blitz projects", L"*.blitz;*.blitzproject;*.json;*.ply", L"blitz");
    if (selected.empty())
        return;
    open_project_file(selected);
}

void Workspace::open_project_file(const fs::path& selected) {
    if (selected.empty())
        return;
    {
        auto ext = selected.extension().wstring();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
        if (ext == L".ply") {
            reset_project();
            ensure_edit_synced();
            edit_.scenes[0].path = utf8(fs::absolute(selected).wstring());
            edit_.scenes[0].backend = blitz::effects::SceneBackend::auto_detect;
            const auto adj_cam = saved_cameras_file(selected.parent_path());
            if (read_regular_file(adj_cam))
                edit_.scenes[0].cameras_path = utf8(adj_cam.wstring());
            stage_ = Stage::render;
            status_ = "Model opened in Render / Edit.";
            return;
        }
    }
    std::ifstream in(selected, std::ios::binary);
    if (!in) {
        status_ = "Unable to open this Blitz project.";
        return;
    }
    // Strip UTF-8 BOM if present.
    unsigned char bom[3]{};
    in.read(reinterpret_cast<char*>(bom), 3);
    if (!(in.gcount() == 3 && bom[0] == 0xEF && bom[1] == 0xBB && bom[2] == 0xBF)) {
        in.clear();
        in.seekg(0);
    }
    auto resolve = [&](const std::string& path) {
        if (path.empty())
            return std::string{};
        const fs::path p(wide(path));
        return utf8((p.is_absolute() ? p : selected.parent_path() / p).lexically_normal().wstring());
    };
    if (blitz::json::starts_with_json(in)) {
        blitz::json::Value root;
        try {
            root = blitz::json::parse_stream(in);
        } catch (...) {
            status_ = "Unable to read this Blitz project.";
            return;
        }
        if (root.is_object() &&
            ((root.find("format") && root.at("format").as_string_or() != "blitz_project") ||
             (!root.find("steps") && (root.find("shots") || root.find("scenes") || root.find("model"))))) {
            try {
                auto imported = blitz::effects::edit_project_from_json(root, selected.parent_path());
                reset_project();
                edit_ = std::move(imported);
                ensure_edit_synced();
                stage_ = Stage::render;
                status_ = "Edit project opened in Render / Edit.";
                return;
            } catch (const std::exception& e) {
                status_ = std::string("Unable to open edit project: ") + e.what();
                return;
            }
        }
        if (!root.is_object() ||
            (root.find("format") && root.at("format").as_string_or() != "blitz_project") ||
            root.at("version").as_int_or(0) != 1) {
            status_ = "Unable to read this Blitz project.";
            return;
        }
        const int j_steps = root.at("steps").as_int_or(0);
        const int j_cap = root.at("cap").as_int_or(0);
        const int j_view = root.at("view").as_int_or(-1);
        if (j_steps < 1 || j_cap < 1 || j_view < 0) {
            status_ = "Unable to read this Blitz project.";
            return;
        }
        reset_project();
        project_ = selected;
        dataset_ = resolve(root.find("dataset") ? root.at("dataset").as_string_or() : "");
        output_ = resolve(root.find("output") ? root.at("output").as_string_or() : "");
        steps_ = j_steps;
        cap_ = j_cap;
        view_ = j_view;
        comparison_view_ = j_view;
        photo_project_ = root.find("photo_project") ? root.at("photo_project").as_bool_or(false) : false;
        stage_ = dataset_.empty() ? Stage::reconstruction : Stage::training;
        if (!output_.empty() && read_regular_file(render_scene_path()))
            stage_ = Stage::render;
        if (const auto* st = root.find("stage")) {
            const int saved_stage = st->as_int_or(int(stage_));
            if (saved_stage >= int(Stage::source) && saved_stage <= int(Stage::masking))
                stage_ = static_cast<Stage>(saved_stage);
        }
        if (const auto* cap_obj = root.find("capture"); cap_obj && cap_obj->is_object()) {
            capture_source_ = resolve(cap_obj->find("source") ? cap_obj->at("source").as_string_or() : "");
            capture_output_ = resolve(cap_obj->find("output") ? cap_obj->at("output").as_string_or() : "");
            sync_mode_ = std::clamp(cap_obj->find("sync_mode") ? cap_obj->at("sync_mode").as_int_or(0) : 0, 0, 5);
            trim_ = cap_obj->find("trim") ? cap_obj->at("trim").as_bool_or(false) : false;
            clip_start_ = cap_obj->find("clip_start") ? cap_obj->at("clip_start").as_number_or(0.0) : 0.0;
            clip_end_ = cap_obj->find("clip_end") ? cap_obj->at("clip_end").as_number_or(0.0) : 0.0;
            override_fps_ = cap_obj->find("override_fps") ? cap_obj->at("override_fps").as_bool_or(false) : false;
            fps_ = cap_obj->find("fps") ? cap_obj->at("fps").as_number_or(fps_) : fps_;
            hold_out_ = cap_obj->find("hold_out") ? cap_obj->at("hold_out").as_bool_or(false) : false;
            holdout_ = cap_obj->find("holdout") ? cap_obj->at("holdout").as_int_or(0) : 0;
            capture_resolution_index_ = std::clamp(cap_obj->find("resolution_index") ? cap_obj->at("resolution_index").as_int_or(0) : 0, 0, 3);
            capture_png_ = cap_obj->find("png") ? cap_obj->at("png").as_bool_or(false) : false;
            capture_clock_ = cap_obj->find("clock") ? cap_obj->at("clock").as_bool_or(true) : true;
            if (const auto* vids = cap_obj->find("videos"); vids && vids->is_array() && vids->as_array().size() <= 256) {
                for (const auto& v : vids->as_array())
                    input_videos_.emplace_back(wide(resolve(v.as_string_or())));
                manual_offsets_.assign(input_videos_.size(), 0.0);
                if (const auto* offs = cap_obj->find("manual_offsets"); offs && offs->is_array() && offs->as_array().size() == input_videos_.size()) {
                    std::vector<double> parsed;
                    bool ok = true;
                    for (const auto& ov : offs->as_array()) {
                        const double val = ov.as_number_or(0.0);
                        if (!std::isfinite(val)) ok = false;
                        parsed.push_back(val);
                    }
                    if (ok && (parsed.empty() || parsed.front() == 0.0))
                        manual_offsets_ = std::move(parsed);
                }
                if (!input_videos_.empty()) {
                    clip_camera_ = 0;
                    request_clip_probe();
                }
            }
        }
        if (const auto* rec_obj = root.find("recovery"); rec_obj && rec_obj->is_object()) {
            photo_images_ = fs::path(wide(resolve(rec_obj->find("photo_images") ? rec_obj->at("photo_images").as_string_or() : "")));
            photo_workspace_ = fs::path(wide(resolve(rec_obj->find("photo_workspace") ? rec_obj->at("photo_workspace").as_string_or() : "")));
            prepared_dataset_ = fs::path(wide(resolve(rec_obj->find("prepared_dataset") ? rec_obj->at("prepared_dataset").as_string_or() : "")));
            colmap_source_ = fs::path(wide(resolve(rec_obj->find("colmap_source") ? rec_obj->at("colmap_source").as_string_or() : "")));
            reconstruction_needs_retry_ = rec_obj->find("needs_retry") ? rec_obj->at("needs_retry").as_bool_or(false) : false;
            if (dataset_.empty() && read_regular_file(prepared_dataset_) && count_views(prepared_dataset_) > 0) {
                dataset_ = utf8(prepared_dataset_.wstring());
                if (output_.empty())
                    output_ = utf8((prepared_dataset_.parent_path() / (prepared_dataset_.stem().wstring() + L"-run")).wstring());
                stage_ = Stage::reconstruction;
                reconstruction_needs_retry_ = false;
            }
            if (reconstruction_needs_retry_)
                stage_ = Stage::reconstruction;
        }
        if (const auto* tr = root.find("training"); tr && tr->is_object()) {
            auto gb = [&](const char* k, bool d) { return tr->find(k) ? tr->at(k).as_bool_or(d) : d; };
            auto gi = [&](const char* k, int d) { return tr->find(k) ? tr->at(k).as_int_or(d) : d; };
            auto gf = [&](const char* k, float d) { return tr->find(k) ? static_cast<float>(tr->at(k).as_number_or(d)) : d; };
            resolution_index_ = std::clamp(gi("resolution_index", resolution_index_), 0, spectral_ramp_resolution_index);
            ssim_weight_ = std::clamp(gf("ssim_weight", ssim_weight_), 0.f, 1.f);
            initial_model_ = resolve(tr->find("initial_model") ? tr->at("initial_model").as_string_or() : "");
            training_checkpoint_ = resolve(tr->find("checkpoint") ? tr->at("checkpoint").as_string_or() : "");
            save_checkpoint_ = gb("save_checkpoint", save_checkpoint_);
            custom_resolution_ = std::max(1, gi("custom_resolution", custom_resolution_));
            ramp_start_divisor_ = std::clamp(gi("ramp_start_divisor", ramp_start_divisor_), 0, 64);
            if (ramp_start_divisor_ == 1) ramp_start_divisor_ = 0;
            checkpoint_minutes_ = tr->find("checkpoint_minutes") ? std::max(0.0, tr->at("checkpoint_minutes").as_number_or(checkpoint_minutes_)) : checkpoint_minutes_;
            near_camera_pruning_ = gb("near_camera_pruning", near_camera_pruning_);
            temporal_nyquist_ = gb("temporal_nyquist", temporal_nyquist_);
            temporal_nyquist_mode_ = std::clamp(gi("temporal_nyquist_mode", temporal_nyquist_mode_), 0, 3);
            temporal_nyquist_scale_ = std::clamp(gf("temporal_nyquist_scale", temporal_nyquist_scale_), .1f, 4.f);
            spatial_antialiasing_ = gb("spatial_antialiasing", spatial_antialiasing_);
            spatial_nyquist_ = gb("spatial_nyquist", spatial_nyquist_);
            spatial_nyquist_scale_ = std::clamp(gf("spatial_nyquist_scale", spatial_nyquist_scale_), .1f, 4.f);
            color_correction_ = gb("color_correction", color_correction_);
            color_auto_select_ = gb("color_auto_select", color_auto_select_);
            motion_spawning_ = gb("motion_spawning", motion_spawning_);
            neighbor_motion_score_ = gb("neighbor_motion_score", neighbor_motion_score_);
            spawning_rounds_ = std::clamp(gi("spawning_rounds", spawning_rounds_), 1, 64);
            spawning_budget_mode_ = std::clamp(gi("spawning_budget_mode", spawning_budget_mode_), 0, 1);
            spawning_timestamp_fraction_ = std::clamp(gf("spawning_timestamp_fraction", spawning_timestamp_fraction_), 0.001f, 1.f);
            spawning_settings_.load(*tr, resolve);
            spawning_fraction_ = std::clamp(gf("spawning_fraction", spawning_fraction_), .1f, 1.f);
            densify_from_ = std::max(1, gi("densify_from", densify_from_));
            densify_fraction_ = std::clamp(gf("densify_fraction", densify_fraction_), .1f, 1.f);
            ramp_fraction_ = std::clamp(gf("ramp_fraction", ramp_fraction_), .1f, 1.f);
            offload_adam_ = gb("offload_adam", offload_adam_);
            offload_gaussians_ = gb("offload_gaussians", offload_gaussians_);
            adam_cache_mib_ = std::clamp(gi("adam_cache_mib", adam_cache_mib_), 0, 8192);
            temporal_window_ = std::clamp(gi("temporal_window", temporal_window_), 0, 1'000'000);
            temporal_capture_groups_ = gb("temporal_capture_groups", temporal_capture_groups_);
            adaptive_init_ = gb("adaptive_init", adaptive_init_);
            quantize_sh_ = gb("quantize_sh", quantize_sh_);
            bf16_sh_ = gb("bf16_sh", bf16_sh_);
            ppisp_ = gb("ppisp", ppisp_);
            screen_densification_ = gb("screen_densification", screen_densification_);
            population_recycling_ = gb("population_recycling", population_recycling_);
            gpu_split_selection_ = gb("gpu_split_selection", gpu_split_selection_);
            velocity_constraints_ = gb("velocity_constraints", velocity_constraints_);
            export_pruning_ = gi("export_pruning", export_pruning_);
            post_growth_pruning_ = gi("post_growth_pruning", post_growth_pruning_);
            depth_geometry_pruning_ = gb("depth_geometry_pruning", depth_geometry_pruning_);
            opacity_prune_period_ = std::max(0, gi("opacity_prune_period", opacity_prune_period_));
            validated_prune_interval_ = std::max(0, gi("validated_prune_interval", validated_prune_interval_));
            anisotropy_weight_ = gf("anisotropy_weight", anisotropy_weight_);
            effective_rank_weight_ = gf("effective_rank_weight", effective_rank_weight_);
            shape_warmup_ = std::max(0, gi("shape_warmup", shape_warmup_));
            depth_distortion_ = gf("depth_distortion", depth_distortion_);
            rgb_distortion_ = gf("rgb_distortion", rgb_distortion_);
            normal_distortion_ = gf("normal_distortion", normal_distortion_);
            distortion_warmup_ = std::max(0, gi("distortion_warmup", distortion_warmup_));
            observation_clock_ = gb("observation_clock", observation_clock_);
            gaussian_dropout_ = gf("gaussian_dropout", gaussian_dropout_);
            sh_dropout_ = gf("sh_dropout", sh_dropout_);
            dropout_steps_ = std::max(0, gi("dropout_steps", dropout_steps_));
            compress_scene_ = gb("compress_scene", compress_scene_);
            projection_mode_ = gi("projection_mode", projection_mode_);
            normal_thickness_ = gf("normal_thickness", normal_thickness_);
            extent_scaled_rates_ = gb("extent_scaled_rates", extent_scaled_rates_);
            sh_degree_ = gi("sh_degree", sh_degree_);
            depth_supervision_ = gf("depth_supervision", depth_supervision_);
            visibility_supervision_ = gf("visibility_supervision", visibility_supervision_);
            normal_supervision_ = gf("normal_supervision", normal_supervision_);
            normal_mode_ = gi("normal_mode", normal_mode_);
            training_renderer_index_ = std::clamp(gi("renderer_index", training_renderer_index_), 0, int(std::size(render_modes)) - 1);
            const int loaded_core = gi("ray_core_size", 0);
            ray_core_size_ = (loaded_core == 4 || loaded_core == 8 || loaded_core == 16) ? loaded_core : 0;
            ray_core_ramp_ = gb("ray_core_ramp", ray_core_ramp_);
            core_distortion_ = gf("core_distortion", core_distortion_);
            core_color_variance_ = gf("core_color_variance", core_color_variance_);
            ellipsoid_opacity_regularizer_ = gf("ellipsoid_opacity_regularizer", ellipsoid_opacity_regularizer_);
            ellipsoid_scale_regularizer_ = gf("ellipsoid_scale_regularizer", ellipsoid_scale_regularizer_);
            core_reg_interval_ = std::clamp(gi("core_reg_interval", core_reg_interval_), 1, 1024);
            quadratic_growth_ = gb("quadratic_growth", true);
            densify_growth_ = gf("densify_growth", densify_growth_);
        }
        if (const auto* ph = root.find("photos"); ph && ph->is_object()) {
            photo_camera_model_ = std::clamp(ph->find("camera_model") ? ph->at("camera_model").as_int_or(photo_camera_model_) : photo_camera_model_, 0, 2);
            photo_matching_ = std::clamp(ph->find("matching") ? ph->at("matching").as_int_or(photo_matching_) : photo_matching_, 0, 1);
            if (const auto* imgs = ph->find("images"); imgs && imgs->is_array() && imgs->as_array().size() <= 10000) {
                for (const auto& p : imgs->as_array())
                    input_photos_.emplace_back(wide(resolve(p.as_string_or())));
            }
        }
        if (const auto* fr = root.find("frames"); fr && fr->is_object()) {
            frame_folder_source_ = fs::path(wide(resolve(fr->find("folder_source") ? fr->at("folder_source").as_string_or() : "")));
            if (const auto* ffps = fr->find("fps"); ffps && ffps->is_number()) {
                const double v = ffps->as_number();
                if (std::isfinite(v) && v > 0 && v <= 240) frame_import_fps_ = v;
            }
            input_from_frames_ = fr->find("from_frames") ? fr->at("from_frames").as_bool_or(false) : false;
            if (const auto* sel = fr->find("selected_folders"); sel && sel->is_array() && sel->as_array().size() <= 256) {
                std::vector<fs::path> folders;
                for (const auto& f : sel->as_array())
                    folders.emplace_back(wide(resolve(f.as_string_or())));
                if (!folders.empty()) {
                    select_frame_folders(folders);
                    if (frame_selected_folders_.empty()) {
                        frame_selected_folders_ = std::move(folders);
                        import_source_kind_ = 1;
                        frame_scan_error_ = "One of the selected camera folders is unavailable.";
                    }
                }
            }
            if (frame_selected_folders_.empty() && !frame_folder_source_.empty())
                select_frame_folder(frame_folder_source_);
            frame_selection_pending_ = fr->find("selection_pending") ? fr->at("selection_pending").as_bool_or(false) : false;
            frame_use_shared_range_ = fr->find("use_shared_range") ? fr->at("use_shared_range").as_bool_or(true) : true;
        }
        source_prepared_ = !dataset_.empty() && read_regular_file(absolute(dataset_)) && count_views(absolute(dataset_)) > 0;
        reconstruction_confirmed_ = source_prepared_ && (stage_ == Stage::training || stage_ == Stage::render);
        if (const auto* wf = root.find("workflow"); wf && wf->is_object()) {
            if (const auto* sp = wf->find("source_prepared"))
                source_prepared_ = source_prepared_ && sp->as_bool_or(source_prepared_);
            if (const auto* rc = wf->find("reconstruction_confirmed"))
                reconstruction_confirmed_ = source_prepared_ && rc->as_bool_or(reconstruction_confirmed_);
            if (const auto* mf = wf->find("mask_folder"))
                mask_folder_ = fs::path(wide(resolve(mf->as_string_or())));
            if (const auto* msm = wf->find("mask_sam_model"))
                mask_sam_model_ = fs::path(wide(resolve(msm->as_string_or())));
            if (const auto* mm = wf->find("mask_model"))
                mask_model_ = std::clamp(int(mm->as_number_or(0)), 0, 3);
            if (const auto* mt = wf->find("mask_threshold"))
                mask_threshold_ = std::clamp(float(mt->as_number_or(0.45)), 0.05f, 0.95f);
            if (const auto* md = wf->find("mask_dilate"))
                mask_dilate_ = std::clamp(int(md->as_number_or(4)), -25, 40);
            if (const auto* mfh = wf->find("mask_fill_holes"))
                mask_fill_holes_ = mfh->as_bool_or(true);
            if (const auto* mkl = wf->find("mask_keep_largest"))
                mask_keep_largest_ = mkl->as_bool_or(false);
            if (const auto* mi = wf->find("mask_invert"))
                mask_invert_ = mi->as_bool_or(false);
            if (const auto* ms = wf->find("mask_stride"))
                mask_stride_ = std::clamp(int(ms->as_number_or(1)), 1, 16);
            if (const auto* mad = wf->find("mask_apply_dense"))
                mask_apply_dense_ = mad->as_bool_or(true);
            if (const auto* mai = wf->find("mask_apply_init"))
                mask_apply_init_ = mai->as_bool_or(true);
            if (const auto* mat = wf->find("mask_apply_train"))
                mask_apply_train_ = mat->as_bool_or(true);
        }
        sync_complete_ = source_prepared_;
        if (const auto* cap_obj = root.find("capture"); cap_obj && cap_obj->is_object()) {
            const bool synced = cap_obj->find("sync_complete") ? cap_obj->at("sync_complete").as_bool_or(false) : false;
            const double start = cap_obj->find("sync_start") ? cap_obj->at("sync_start").as_number_or(0.0) : 0.0;
            const double end = cap_obj->find("sync_end") ? cap_obj->at("sync_end").as_number_or(0.0) : 0.0;
            std::vector<double> times;
            bool valid = std::isfinite(start) && std::isfinite(end);
            if (const auto* ct = cap_obj->find("calibration_times"); ct && ct->is_array() && ct->as_array().size() <= 256) {
                for (const auto& tv : ct->as_array()) {
                    const double t = tv.as_number_or(-1.0);
                    if (!std::isfinite(t) || t < 0.0) valid = false;
                    times.push_back(t);
                }
            }
            if (valid && synced && times.size() == input_videos_.size() && times.size() >= 2) {
                sync_complete_ = true;
                sync_start_ = start;
                sync_end_ = end;
                calibration_times_ = std::move(times);
            } else if (!source_prepared_) {
                sync_complete_ = false;
            }
        }
        if (const auto* rec = root.find("reconstruction"); rec && rec->is_object()) {
            reconstruction_features_ = std::clamp(rec->find("features") ? rec->at("features").as_int_or(reconstruction_features_) : reconstruction_features_, 1024, 32768);
            reconstruction_matching_ = std::clamp(rec->find("matching") ? rec->at("matching").as_int_or(reconstruction_matching_) : reconstruction_matching_, 0, 1);
            reconstruction_dense_ = rec->find("dense") ? rec->at("dense").as_bool_or(reconstruction_dense_) : reconstruction_dense_;
            reconstruction_dense_resolution_ = std::clamp(rec->find("dense_resolution") ? rec->at("dense_resolution").as_int_or(reconstruction_dense_resolution_) : reconstruction_dense_resolution_, 256, 2000);
            studio_sift_ = rec->find("studio_sift") && rec->at("studio_sift").as_bool_or(false);
            pose_feature_method_ = std::clamp(rec->find("pose_feature_method") ? rec->at("pose_feature_method").as_int_or(pose_feature_method_) : pose_feature_method_, 0, 2);
            video_camera_model_ = std::clamp(rec->find("video_camera_model") ? rec->at("video_camera_model").as_int_or(video_camera_model_) : video_camera_model_, 0, 2);
            if (const auto* lc = rec->find("loma_cache"); lc && lc->is_object()) {
                pose_cache_ = {
                    lc->find("enabled") ? lc->at("enabled").as_bool_or(false) : false,
                    fs::path(wide(resolve(lc->find("weights") ? lc->at("weights").as_string_or() : ""))),
                    fs::path(wide(resolve(lc->find("engines") ? lc->at("engines").as_string_or() : "")))
                };
            }
        }
        if (const auto* ds = root.find("dense"); ds && ds->is_object()) {
            dense_.method = ds->find("method") ? ds->at("method").as_int_or(dense_.method) : dense_.method;
            dense_.frame_step = std::max(1, ds->find("frame_step") ? ds->at("frame_step").as_int_or(dense_.frame_step) : dense_.frame_step);
            dense_.spatial_neighbors = std::clamp(
                ds->find("spatial_neighbors") ? ds->at("spatial_neighbors").as_int_or(dense_.spatial_neighbors)
                                              : dense_.spatial_neighbors,
                -1, 7);
            dense_.exposure_selection = ds->find("exposure_selection") ? ds->at("exposure_selection").as_int_or(dense_.exposure_selection) : dense_.exposure_selection;
            dense_.motion = ds->find("motion") ? ds->at("motion").as_int_or(dense_.motion) : dense_.motion;
            dense_.exposure_gap_ms = ds->find("exposure_gap_ms") ? static_cast<float>(ds->at("exposure_gap_ms").as_number_or(dense_.exposure_gap_ms)) : dense_.exposure_gap_ms;
            dense_.depth_edge_percent = ds->find("depth_edge_percent") ? static_cast<float>(ds->at("depth_edge_percent").as_number_or(dense_.depth_edge_percent)) : dense_.depth_edge_percent;
            dense_.knn_after = ds->find("knn_after") ? ds->at("knn_after").as_bool_or(dense_.knn_after) : dense_.knn_after;
            dense_.use_trt = ds->find("use_trt") ? ds->at("use_trt").as_bool_or(dense_.use_trt) : dense_.use_trt;
            dense_.roma_refine = ds->find("roma_refine") ? ds->at("roma_refine").as_bool_or(dense_.roma_refine) : dense_.roma_refine;
            dense_.temporal_window_2 = ds->find("temporal_window_2") ? ds->at("temporal_window_2").as_bool_or(dense_.temporal_window_2) : dense_.temporal_window_2;
            dense_.trt_resize = ds->find("trt_resize") ? ds->at("trt_resize").as_int_or(dense_.trt_resize) : dense_.trt_resize;
            dense_.motion_init = ds->find("motion_init") ? ds->at("motion_init").as_bool_or(dense_.motion_init) : dense_.motion_init;
            dense_.fusion = ds->find("fusion") ? ds->at("fusion").as_bool_or(dense_.fusion) : dense_.fusion;
            dense_.generate_depth = ds->find("generate_depth") ? ds->at("generate_depth").as_bool_or(dense_.generate_depth) : dense_.generate_depth;
            dense_.save_depth = ds->find("save_depth") ? ds->at("save_depth").as_bool_or(dense_.save_depth) : dense_.save_depth;
            dense_.cross_view_filter = ds->find("cross_view_filter") ? ds->at("cross_view_filter").as_bool_or(dense_.cross_view_filter) : dense_.cross_view_filter;
            dense_.projected_ownership = ds->find("projected_ownership") ? ds->at("projected_ownership").as_bool_or(dense_.projected_ownership) : dense_.projected_ownership;
            dense_.verify_depth_color = ds->find("verify_depth_color") ? ds->at("verify_depth_color").as_int_or(dense_.verify_depth_color) : dense_.verify_depth_color;
            dense_.calibrate_colors = ds->find("calibrate_colors") ? ds->at("calibrate_colors").as_bool_or(dense_.calibrate_colors) : dense_.calibrate_colors;
            if (!photo_project_) {
                dense_.ufm_weights = fs::path(wide(resolve(ds->find("ufm_weights") ? ds->at("ufm_weights").as_string_or() : "")));
                dense_.trt_cache = fs::path(wide(resolve(ds->find("trt_cache") ? ds->at("trt_cache").as_string_or() : "")));
            }
            dense_.python = fs::path(wide(resolve(ds->find("python") ? ds->at("python").as_string_or() : "")));
        }
        if (const auto* is = root.find("init"); is && is->is_object()) {
            if (const auto* v = is->find("position_only")) init_position_only_ = v->as_bool_or(false);
            if (const auto* v = is->find("matching_settings")) init_matching_.load(*v);
            init_voxel_multiplier_ = is->find("voxel_multiplier") ? static_cast<float>(is->at("voxel_multiplier").as_number_or(init_voxel_multiplier_)) : init_voxel_multiplier_;
            init_dynamic_voxel_scale_ = is->find("dynamic_voxel_scale") ? static_cast<float>(is->at("dynamic_voxel_scale").as_number_or(init_dynamic_voxel_scale_)) : init_dynamic_voxel_scale_;
            init_static_voxel_scale_ = is->find("static_voxel_scale") ? static_cast<float>(is->at("static_voxel_scale").as_number_or(init_static_voxel_scale_)) : init_static_voxel_scale_;
            init_max_trajectories_ = is->find("max_trajectories") ? is->at("max_trajectories").as_int_or(init_max_trajectories_) : init_max_trajectories_;
            init_occupancy_retirement_ = is->find("occupancy_retirement") ? is->at("occupancy_retirement").as_bool_or(init_occupancy_retirement_) : init_occupancy_retirement_;
        }
        renderer_index_ = training_renderer_index_;
        if (const auto* rnd = root.find("render"); rnd && rnd->is_object()) {
            const int r_idx = rnd->find("renderer_index") ? rnd->at("renderer_index").as_int_or(renderer_index_) : renderer_index_;
            if (r_idx >= 0 && r_idx < int(std::size(render_modes)))
                renderer_index_ = r_idx;
            if (const auto* cp = rnd->find("camera_path"); cp && cp->is_string()) {
                std::istringstream path_in(cp->as_string());
                std::string ptag;
                if (path_in >> ptag && ptag == "BLITZ_PATH_1")
                    read_path(path_in);
            }
        }
        if (!output_.empty())
            renderer_index_ = trained_renderer(render_scene_path(), renderer_index_);
        try {
            edit_ = blitz::effects::edit_project_from_json(root, selected.parent_path());
        } catch (...) {
            edit_ = {};
        }
        ensure_edit_synced();
        if (const auto* tm = root.find("stage_timings"); tm && tm->is_array()) {
            for (const auto& entry : tm->as_array()) {
                if (!entry.is_object()) continue;
                const int sid = entry.at("stage").as_int_or(-1);
                const auto lbl = entry.at("label").as_string_or();
                const long long ms = entry.at("elapsed_ms").as_i64();
                if (sid >= int(Stage::source) && sid <= int(Stage::init) && ms >= 0)
                    stage_timings_[Stage(sid)] = {lbl, 1, 1, 1 + static_cast<ULONGLONG>(ms)};
            }
        }
        if (frame_selection_pending_) {
            sync_complete_ = false;
            source_prepared_ = false;
            reconstruction_confirmed_ = false;
            import_source_kind_ = 1;
        }
        if (!input_videos_.empty() && !input_from_frames_ && !frame_selection_pending_)
            import_source_kind_ = 0;
        if (!stage_available(int(stage_)))
            stage_ = stage_available(int(Stage::render)) ? Stage::render :
                     stage_available(int(Stage::training)) ? Stage::training :
                     stage_available(int(Stage::reconstruction)) ? Stage::reconstruction : Stage::source;
        status_ = "Project opened.";
        if (has_synced_timeline()) review_synced_clips();
        if (source_prepared_ && !dataset_.empty()) {
            prepared_view_count_ = count_views(absolute(dataset_));
            if (prepared_view_count_ > 0) {
                source_prepared_ = true;
                invalidate_cloud();
            }
        }
        std::error_code source_error;
        if (reconstruction_needs_retry_ && photo_project_ && !photo_images_.empty() &&
            !fs::is_directory(photo_images_, source_error))
            status_ = "Photo source folder is unavailable. Choose the photos again.";
        const auto preview_ppm = absolute(output_) / "preview.ppm";
        if (!output_.empty() && read_regular_file(preview_ppm))
            preview_.load(device_, preview_ppm);
        scene_render_displayed_ = false;
        remember_project(recent_projects_, project_);
        return;
    }
    std::string schema, dataset, output;
    int steps{}, cap{}, view{};
    if (!(in >> schema >> std::quoted(dataset) >> std::quoted(output) >> steps >> cap >> view) ||
        schema != "BLITZ_PROJECT_1" || steps < 1 || cap < 1 || view < 0) {
        status_ = "Unable to read this Blitz project.";
        return;
    }
    reset_project();
    capture_clock_ = false; // Projects predating the capture clock used aligned frame indices.
    project_ = selected;
    dataset_ = resolve(dataset);
    output_ = resolve(output);
    steps_ = steps;
    cap_ = cap;
    view_ = view;
    comparison_view_ = view;
    stage_ = dataset_.empty() ? Stage::reconstruction : Stage::training;
    if (!output_.empty() && read_regular_file(render_scene_path()))
        stage_ = Stage::render;
    int saved_stage{};
    std::string capture, prepared;
    if (in >> saved_stage >> photo_project_ >> std::quoted(capture) >> std::quoted(prepared)
           >> sync_mode_ >> trim_ >> clip_start_ >> clip_end_ >> override_fps_ >> fps_
           >> hold_out_ >> holdout_) {
        if (saved_stage >= int(Stage::source) && saved_stage <= int(Stage::init))
            stage_ = static_cast<Stage>(saved_stage);
        capture_source_ = resolve(capture);
        capture_output_ = resolve(prepared);
    }
    sync_mode_ = std::clamp(sync_mode_, 0, 5);
    std::size_t video_count{};
    if (in >> video_count && video_count <= 256) {
        std::vector<fs::path> saved_videos;
        for (std::size_t i = 0; i < video_count; ++i) {
            std::string saved;
            if (!(in >> std::quoted(saved))) {
                saved_videos.clear();
                break;
            }
            saved_videos.push_back(fs::path(wide(resolve(saved))));
        }
        input_videos_ = std::move(saved_videos);
        manual_offsets_.assign(input_videos_.size(), 0.);
        std::size_t count{};
        if (in >> count && count == input_videos_.size()) {
            std::vector<double> offsets(count);
            bool valid = true;
            for (double& value : offsets)
                if (!(in >> value) || !std::isfinite(value))
                    valid = false;
            if (valid && (offsets.empty() || offsets.front() == 0))
                manual_offsets_ = std::move(offsets);
        }
        clip_camera_ = 0;
        request_clip_probe();
    }
    std::string recovery_tag, photo_folder, reconstruction_folder, prepared_file, colmap_folder;
    int retry{};
    if (in >> recovery_tag >> std::quoted(photo_folder) >> std::quoted(reconstruction_folder)
           >> std::quoted(prepared_file) >> retry && recovery_tag == "BLITZ_RECOVERY_1" &&
        (retry == 0 || retry == 1)) {
        if (in >> std::quoted(colmap_folder))
            colmap_source_ = fs::path(wide(resolve(colmap_folder)));
        photo_images_ = fs::path(wide(resolve(photo_folder)));
        photo_workspace_ = fs::path(wide(resolve(reconstruction_folder)));
        prepared_dataset_ = fs::path(wide(resolve(prepared_file)));
        reconstruction_needs_retry_ = retry != 0;
        if (dataset_.empty() && read_regular_file(prepared_dataset_) && count_views(prepared_dataset_) > 0) {
            dataset_ = utf8(prepared_dataset_.wstring());
            if (output_.empty())
                output_ = utf8((prepared_dataset_.parent_path() /
                                (prepared_dataset_.stem().wstring() + L"-run")).wstring());
            stage_ = Stage::reconstruction;
            reconstruction_needs_retry_ = false;
        }
        if (reconstruction_needs_retry_)
            stage_ = Stage::reconstruction;
    }
    std::string settings_tag, initial_model;
    int resolution_index{};
    float ssim_weight{};
    int version{};
    if (in >> settings_tag >> resolution_index >> ssim_weight >> std::quoted(initial_model) &&
        (version = read_training_settings_version(settings_tag)) &&
        resolution_index >= 0 && resolution_index <= spectral_ramp_resolution_index &&
        std::isfinite(ssim_weight) && ssim_weight >= 0 && ssim_weight <= 1) {
        resolution_index_ = resolution_index;
        ssim_weight_ = ssim_weight;
        initial_model_ = resolve(initial_model);
        compress_scene_ = false;
        if (version >= 2) {
            std::string checkpoint;
            int save{}, custom{};
            if (in >> std::quoted(checkpoint) >> save >> custom && (save == 0 || save == 1) && custom > 0) {
                training_checkpoint_ = resolve(checkpoint);
                save_checkpoint_ = save != 0;
                custom_resolution_ = custom;
                if (version >= 3) {
                    double minutes{};
                    if (in >> minutes && std::isfinite(minutes) && minutes >= 0)
                        checkpoint_minutes_ = minutes;
                }
                if (version >= 4) {
                    int near_camera{}, temporal{};
                    if (in >> near_camera >> temporal &&
                        (near_camera == 0 || near_camera == 1) && (temporal == 0 || temporal == 1)) {
                        near_camera_pruning_ = near_camera != 0;
                        temporal_nyquist_ = temporal != 0;
                    }
                }
                if (version >= 5) {
                    int antialiasing{};
                    if (in >> antialiasing && (antialiasing == 0 || antialiasing == 1))
                        spatial_antialiasing_ = antialiasing != 0;
                }
                if (version >= 6) {
                    int floor{};
                    if (in >> floor && (floor == 0 || floor == 1))
                        spatial_nyquist_ = floor != 0;
                }
                if (version >= 7) {
                    int correction{};
                    if (in >> correction && (correction == 0 || correction == 1))
                        color_correction_ = correction != 0;
                }
                if (version >= 8) {
                    int spawning{};
                    if (in >> spawning && (spawning == 0 || spawning == 1))
                        motion_spawning_ = spawning != 0;
                }
                if (version >= 9) {
                    int offload{};
                    if (in >> offload && (offload == 0 || offload == 1))
                        offload_adam_ = offload != 0;
                }
                if (version >= 10) {
                    int cache{}, frames{};
                    if (in >> cache >> frames && cache >= 0 && cache <= 8192 && frames >= 0 && frames <= 1'000'000) {
                        adam_cache_mib_ = cache;
                        temporal_window_ = frames;
                    }
                }
                if (version >= 11) {
                    int adaptive{};
                    if (in >> adaptive && (adaptive == 0 || adaptive == 1))
                        adaptive_init_ = adaptive != 0;
                }
                if (version >= 12) {
                    int quantize{};
                    if (in >> quantize && (quantize == 0 || quantize == 1))
                        quantize_sh_ = quantize != 0;
                }
                if (version >= 13) {
                    int bf16{};
                    if (in >> bf16 && (bf16 == 0 || bf16 == 1))
                        bf16_sh_ = bf16 != 0;
                }
                if (version >= 14) {
                    int isp{};
                    if (in >> isp && (isp == 0 || isp == 1))
                        ppisp_ = isp != 0;
                }
                if (version >= 15) {
                    int screen{};
                    if (in >> screen && (screen == 0 || screen == 1))
                        screen_densification_ = screen != 0;
                }
                if (version >= 16) {
                    int prune{};
                    if (in >> prune && prune >= 0 && prune <= 3)
                        export_pruning_ = prune;
                }
                if (version >= 17) {
                    float anisotropy{}, rank{};
                    int warmup{};
                    if (in >> anisotropy >> rank >> warmup && anisotropy >= 0 && anisotropy <= 1 &&
                        rank >= 0 && rank <= 1 && warmup >= 0) {
                        anisotropy_weight_ = anisotropy;
                        effective_rank_weight_ = rank;
                        shape_warmup_ = warmup;
                    }
                }
                if (version >= 18) {
                    float depth{}, rgb{};
                    int warmup{};
                    if (in >> depth >> rgb >> warmup && depth >= 0 && depth <= 1 &&
                        rgb >= 0 && rgb <= 1 && warmup >= 0) {
                        depth_distortion_ = depth;
                        rgb_distortion_ = rgb;
                        distortion_warmup_ = warmup;
                    }
                }
                if (version >= 19) {
                    float normal{};
                    if (in >> normal && normal >= 0 && normal <= 1)
                        normal_distortion_ = normal;
                }
                if (version >= 20) {
                    int enabled{};
                    if (in >> enabled && (enabled == 0 || enabled == 1))
                        observation_clock_ = enabled != 0;
                }
                if (version >= 21) {
                    int rounds{};
                    if (in >> rounds && rounds >= 1 && rounds <= 64)
                        spawning_rounds_ = rounds;
                }
                if (version >= 22) {
                    int interval{};
                    if (in >> interval && interval >= 0)
                        validated_prune_interval_ = interval;
                }
                if (version >= 23) {
                    float gaussian{}, sh{};
                    int steps{};
                    if (in >> gaussian >> sh >> steps && gaussian >= 0.f && gaussian < 1.f &&
                        sh >= 0.f && sh < 1.f && steps >= 0) {
                        gaussian_dropout_ = gaussian;
                        sh_dropout_ = sh;
                        dropout_steps_ = steps;
                    }
                }
                if (version >= 24) {
                    int compressed{};
                    if (in >> compressed && (compressed == 0 || compressed == 1))
                        compress_scene_ = compressed != 0;
                }
                if (version >= 25) {
                    int projection{};
                    if (in >> projection && projection >= 0 && projection <= 2)
                        projection_mode_ = projection;
                }
                if (version >= 26) {
                    // Older project schemas store the SH ramp and start step here.
                    int legacy_ramp{}, legacy_start{};
                    in >> legacy_ramp >> legacy_start;
                }
                if (version >= 27) {
                    float thickness{};
                    if (in >> thickness && thickness >= 0 && thickness <= 1)
                        normal_thickness_ = thickness;
                }
                if (version >= 28) {
                    int scaled{};
                    if (in >> scaled && (scaled == 0 || scaled == 1))
                        extent_scaled_rates_ = scaled != 0;
                }
                if (version >= 29) {
                    int prune{};
                    if (in >> prune && prune >= 0 && prune <= 2)
                        post_growth_pruning_ = prune;
                }
                if (version >= 30) {
                    int depth_prune{};
                    if (in >> depth_prune && (depth_prune == 0 || depth_prune == 1))
                        depth_geometry_pruning_ = depth_prune != 0;
                }
                if (version >= 32) {
                    int motion_normalized{};
                    if (in >> motion_normalized && (motion_normalized == 0 || motion_normalized == 1))
                        neighbor_motion_score_ = motion_normalized != 0;
                }
                if (version >= 33) {
                    int recycling_growth{};
                    if (in >> recycling_growth && (recycling_growth == 0 || recycling_growth == 1))
                        population_recycling_ = recycling_growth != 0;
                }
                if (version >= 34) {
                    int velocity_constraints{};
                    if (in >> velocity_constraints && (velocity_constraints == 0 || velocity_constraints == 1))
                        velocity_constraints_ = velocity_constraints != 0;
                }
                if (version >= 35) {
                    int device_growth{};
                    if (in >> device_growth && (device_growth == 0 || device_growth == 1))
                        gpu_split_selection_ = device_growth != 0;
                }
                if (version >= 36) {
                    int degree{};
                    if (in >> degree && degree >= -1 && degree <= 3)
                        sh_degree_ = degree;
                }
                if (version >= 37) {
                    float depth{}, visibility{};
                    if (in >> depth >> visibility && depth >= 0.f && depth <= 1.f &&
                        visibility >= 0.f && visibility <= 1.f) {
                        depth_supervision_ = depth;
                        visibility_supervision_ = visibility;
                    }
                }
                if (version >= 38) {
                    float normal{};
                    if (in >> normal && normal >= 0.f && normal <= 1.f)
                        normal_supervision_ = normal;
                }
                if (version >= 39) {
                    int mode{};
                    if (in >> mode && mode >= 0 && mode <= 1)
                        normal_mode_ = mode;
                }
                if (version >= 40) {
                    int offload{};
                    if (in >> offload && (offload == 0 || offload == 1))
                        offload_gaussians_ = offload != 0;
                }
                if (version >= 41) {
                    int renderer{};
                    float distortion{}, variance{}, opacity{}, scale{};
                    if (in >> renderer >> distortion >> variance >> opacity >> scale &&
                        renderer >= 0 && renderer < int(std::size(render_modes)) &&
                        distortion >= 0.f && distortion <= 1.f && variance >= 0.f && variance <= 1.f &&
                        opacity >= 0.f && opacity <= 1.f && scale >= 0.f && scale <= 1.f) {
                        training_renderer_index_ = renderer;
                        core_distortion_ = distortion;
                        core_color_variance_ = variance;
                        ellipsoid_opacity_regularizer_ = opacity;
                        ellipsoid_scale_regularizer_ = scale;
                    }
                }
                if (version >= 42) {
                    int interval{};
                    if (in >> interval && interval >= 1 && interval <= 1024)
                        core_reg_interval_ = interval;
                }
                if (version >= 43) {
                    int automatic{};
                    if (in >> automatic && (automatic == 0 || automatic == 1))
                        color_auto_select_ = automatic != 0;
                }
                if (version >= 44) {
                    float growth{};
                    if (in >> growth && std::isfinite(growth) && growth >= 0.f && growth <= 1.f)
                        densify_growth_ = growth;
                }
            }
        }
    }
    std::string capture_settings_tag;
    int capture_resolution{};
    if (in >> capture_settings_tag >> capture_resolution &&
        (capture_settings_tag == "BLITZ_CAPTURE_SETTINGS_1" ||
         capture_settings_tag == "BLITZ_CAPTURE_SETTINGS_2" ||
         capture_settings_tag == "BLITZ_CAPTURE_SETTINGS_3") &&
        capture_resolution >= 0 && capture_resolution <= 3) {
        capture_resolution_index_ = capture_resolution;
        int png{};
        if (capture_settings_tag != "BLITZ_CAPTURE_SETTINGS_1" && in >> png && (png == 0 || png == 1))
            capture_png_ = png != 0;
        int clock{};
        if (capture_settings_tag == "BLITZ_CAPTURE_SETTINGS_3" && in >> clock && (clock == 0 || clock == 1))
            capture_clock_ = clock != 0;
    }
    std::string photo_tag;
    std::size_t photo_count{};
    if (in >> photo_tag >> photo_count && photo_tag == "BLITZ_PHOTOS_1" && photo_count <= 10000) {
        std::vector<fs::path> photos;
        for (std::size_t i = 0; i < photo_count; ++i) {
            std::string path;
            if (!(in >> std::quoted(path))) {
                photos.clear();
                break;
            }
            photos.emplace_back(wide(resolve(path)));
        }
        input_photos_ = std::move(photos);
    }
    std::string photo_settings_tag;
    int camera_model{}, matching{};
    if (in >> photo_settings_tag >> camera_model >> matching && photo_settings_tag == "BLITZ_PHOTO_SETTINGS_1" &&
        camera_model >= 0 && camera_model <= 2 && matching >= 0 && matching <= 1) {
        photo_camera_model_ = camera_model;
        photo_matching_ = matching;
    }
    std::string frame_tag, frame_folder;
    double frame_fps{};
    if (in >> frame_tag >> std::quoted(frame_folder) >> frame_fps &&
        (frame_tag == "BLITZ_FRAME_IMPORT_1" || frame_tag == "BLITZ_FRAME_IMPORT_2") &&
        std::isfinite(frame_fps) && frame_fps > 0 && frame_fps <= 240) {
        frame_folder_source_ = fs::path(wide(resolve(frame_folder)));
        frame_import_fps_ = frame_fps;
        int from_frames{};
        if (frame_tag == "BLITZ_FRAME_IMPORT_2" && in >> from_frames && (from_frames == 0 || from_frames == 1))
            input_from_frames_ = from_frames != 0;
    }
    source_prepared_ = !dataset_.empty() && read_regular_file(absolute(dataset_)) && count_views(absolute(dataset_)) > 0;
    reconstruction_confirmed_ = source_prepared_ && (stage_ == Stage::training || stage_ == Stage::render);
    std::string workflow_tag;
    int workflow_prepared{}, confirmed{};
    if (in >> workflow_tag >> workflow_prepared >> confirmed && workflow_tag == "BLITZ_WORKFLOW_1" &&
        (workflow_prepared == 0 || workflow_prepared == 1) && (confirmed == 0 || confirmed == 1)) {
        source_prepared_ = source_prepared_ && workflow_prepared != 0;
        reconstruction_confirmed_ = source_prepared_ && confirmed != 0;
    }
    std::string folders_tag;
    std::size_t folder_count{};
    if (in >> folders_tag >> folder_count && folders_tag == "BLITZ_CAMERA_FOLDERS_1" && folder_count <= 256) {
        std::vector<fs::path> folders;
        for (std::size_t i = 0; i < folder_count; ++i) {
            std::string saved;
            if (!(in >> std::quoted(saved))) { folders.clear(); break; }
            folders.emplace_back(wide(resolve(saved)));
        }
        if (!folders.empty()) {
            select_frame_folders(folders);
            if (frame_selected_folders_.empty()) {
                frame_selected_folders_ = std::move(folders);
                import_source_kind_ = 1;
                frame_scan_error_ = "One of the selected camera folders is unavailable.";
            }
        }
    }
    sync_complete_ = source_prepared_;
    std::string sync_tag;
    int synced{};
    std::size_t sync_count{};
    if (in >> sync_tag >> synced >> sync_count &&
        (sync_tag == "BLITZ_SYNC_1" || sync_tag == "BLITZ_SYNC_2") &&
        (synced == 0 || synced == 1) && sync_count <= 256) {
        double start{}, end{};
        bool valid = true;
        if (sync_tag == "BLITZ_SYNC_2")
            valid = bool(in >> start >> end) && std::isfinite(start) && std::isfinite(end) &&
                    (synced == 0 || (start >= 0 && end > start));
        std::vector<double> times(sync_count);
        for (auto& time : times)
            if (!(in >> time) || !std::isfinite(time) || time < 0) valid = false;
        if (valid && synced && times.size() == input_videos_.size() && times.size() >= 2) {
            sync_complete_ = true;
            sync_start_ = start;
            sync_end_ = end;
            calibration_times_ = std::move(times);
        } else if (!source_prepared_) {
            sync_complete_ = false;
        }
    }
    if (frame_selected_folders_.empty() && !frame_folder_source_.empty())
        select_frame_folder(frame_folder_source_);
    std::string selection_tag;
    int selection_pending{}, use_shared{};
    if (in >> selection_tag >> selection_pending &&
        (selection_tag == "BLITZ_FRAME_SELECTION_1" || selection_tag == "BLITZ_FRAME_SELECTION_2") &&
        (selection_pending == 0 || selection_pending == 1)) {
        frame_selection_pending_ = selection_pending != 0;
        if (selection_tag == "BLITZ_FRAME_SELECTION_2" && in >> use_shared && (use_shared == 0 || use_shared == 1))
            frame_use_shared_range_ = use_shared != 0;
    }
    std::string reconstruction_tag;
    int feature_count{}, matching_mode{};
    if (in >> reconstruction_tag >> feature_count >> matching_mode &&
        (reconstruction_tag == "BLITZ_RECONSTRUCTION_1" || reconstruction_tag == "BLITZ_RECONSTRUCTION_2" ||
         reconstruction_tag == "BLITZ_RECONSTRUCTION_3" || reconstruction_tag == "BLITZ_RECONSTRUCTION_4") &&
        feature_count >= 1024 && feature_count <= 32768 && matching_mode >= 0 && matching_mode <= 1) {
        reconstruction_features_ = feature_count;
        reconstruction_matching_ = matching_mode;
        int dense{}, size{};
        if (reconstruction_tag != "BLITZ_RECONSTRUCTION_1" && in >> dense >> size &&
            (dense == 0 || dense == 1) && size >= 256 && size <= 2000) {
            reconstruction_dense_ = dense != 0;
            reconstruction_dense_resolution_ = size;
        }
        if (reconstruction_tag == "BLITZ_RECONSTRUCTION_1" || reconstruction_tag == "BLITZ_RECONSTRUCTION_2")
            pose_feature_method_ = 0;
        int pose_features{};
        if ((reconstruction_tag == "BLITZ_RECONSTRUCTION_3" || reconstruction_tag == "BLITZ_RECONSTRUCTION_4") &&
            in >> pose_features &&
            pose_features >= 0 && pose_features <= 2)
            pose_feature_method_ = pose_features;
        int video_model{};
        if (reconstruction_tag == "BLITZ_RECONSTRUCTION_4" && in >> video_model &&
            video_model >= 0 && video_model <= 2)
            video_camera_model_ = video_model;
    }
    std::string masks_tag, masks_path;
    if (in >> masks_tag >> std::quoted(masks_path) && masks_tag == "BLITZ_MASKS_1")
        mask_folder_ = fs::path(wide(resolve(masks_path)));
    std::string edit_tag, edit_path;
    if (in >> edit_tag >> std::quoted(edit_path) && edit_tag == "BLITZ_EDIT_SCENE_1") {
        // Consume legacy editor state; render exports always use the trained scene.
    }
    std::string windows_tag;
    int group_captures{};
    if (in >> windows_tag >> group_captures && windows_tag == "BLITZ_WINDOWS_1" && (group_captures == 0 || group_captures == 1))
        temporal_capture_groups_ = group_captures != 0;
    std::string prune_tag;
    int prune_period{};
    if (in >> prune_tag >> prune_period && prune_tag == "BLITZ_PERIODIC_PRUNING_1" && prune_period >= 0)
        opacity_prune_period_ = prune_period;
    std::string render_tag;
    int renderer{};
    renderer_index_ = training_renderer_index_;
    if (in >> render_tag >> renderer && render_tag == "BLITZ_RENDER_SETTINGS_1" &&
        renderer >= 0 && renderer < int(std::size(render_modes)))
        renderer_index_ = renderer;
    if (!output_.empty())
        renderer_index_ = trained_renderer(render_scene_path(), renderer_index_);
    std::string pose_cache_tag, pose_weights, pose_engines;
    int use_pose_cache{};
    if (in >> pose_cache_tag >> use_pose_cache >> std::quoted(pose_weights) >> std::quoted(pose_engines) &&
        pose_cache_tag == "BLITZ_LOMA_CACHE_1" && (use_pose_cache == 0 || use_pose_cache == 1)) {
        pose_cache_ = {use_pose_cache != 0, fs::path(wide(resolve(pose_weights))),
                      fs::path(wide(resolve(pose_engines)))};
    }
    dense_ = read_dense_settings(in,selected.parent_path(),photo_project_);
    std::string timing_tag, job_label;
    int stage_id{};
    long long elapsed_ms{};
    while (in >> timing_tag && timing_tag == "BLITZ_STAGE_TIME_1" &&
           in >> stage_id >> std::quoted(job_label) >> elapsed_ms) {
        if (stage_id >= int(Stage::source) && stage_id <= int(Stage::init) && elapsed_ms >= 0)
            stage_timings_[Stage(stage_id)] = {job_label,1,1,1+static_cast<ULONGLONG>(elapsed_ms)};
    }
    if (timing_tag == "BLITZ_PATH_1") read_path(in);
    if (frame_selection_pending_) {
        sync_complete_ = false;
        source_prepared_ = false;
        reconstruction_confirmed_ = false;
        import_source_kind_ = 1;
    }
    if (!input_videos_.empty() && !input_from_frames_ && !frame_selection_pending_)
        import_source_kind_ = 0;
    if (!stage_available(int(stage_)))
        stage_ = stage_available(int(Stage::training)) ? Stage::training :
                 stage_available(int(Stage::reconstruction)) ? Stage::reconstruction : Stage::source;
    status_ = "Project opened.";
    if (has_synced_timeline()) review_synced_clips();
    if (source_prepared_ && !dataset_.empty()) {
        prepared_view_count_ = count_views(absolute(dataset_));
        if (prepared_view_count_ > 0) {
            source_prepared_ = true;
            invalidate_cloud();
        }
    }
    std::error_code source_error;
    if (reconstruction_needs_retry_ && photo_project_ && !photo_images_.empty() &&
        !fs::is_directory(photo_images_, source_error))
        status_ = "Photo source folder is unavailable. Choose the photos again.";
    const auto path = absolute(output_) / "preview.ppm";
    if (!output_.empty() && read_regular_file(path))
        preview_.load(device_, path);
    scene_render_displayed_ = false;
    remember_project(recent_projects_, project_);
}

bool Workspace::save_project() {
    const auto selected = project_.empty() ? dialog(window_, true, L"Blitz projects", L"*.blitz", L"blitz") : project_;
    if (selected.empty())
        return false;
    auto relative = [&](const std::string& path) {
        if (path.empty()) return std::string{};
        const auto full = absolute(path);
        const auto local = full.lexically_relative(selected.parent_path());
        return (local.empty() ? full : local).generic_u8string();
    };
    auto relative_path = [&](const fs::path& p) {
        return p.empty() ? std::string{} : relative(utf8(p.wstring()));
    };
    wchar_t temp_name[MAX_PATH]{};
    if (!GetTempFileNameW(selected.parent_path().c_str(), L"blz", 0, temp_name)) {
        status_ = "Unable to create a temporary project file.";
        return false;
    }
    const fs::path temp(temp_name);
    blitz::json::Value root;
    root["format"] = "blitz_project";
    root["version"] = 1;
    root["dataset"] = relative(dataset_);
    root["output"] = relative(output_);
    root["stage"] = int(stage_);
    root["photo_project"] = photo_project_;
    root["steps"] = steps_;
    root["cap"] = cap_;
    root["view"] = view_;

    blitz::json::Value cap_obj;
    cap_obj["source"] = relative(capture_source_);
    cap_obj["output"] = relative(capture_output_);
    cap_obj["sync_mode"] = sync_mode_;
    cap_obj["trim"] = trim_;
    cap_obj["clip_start"] = clip_start_;
    cap_obj["clip_end"] = clip_end_;
    cap_obj["override_fps"] = override_fps_;
    cap_obj["fps"] = fps_;
    cap_obj["hold_out"] = hold_out_;
    cap_obj["holdout"] = holdout_;
    cap_obj["resolution_index"] = capture_resolution_index_;
    cap_obj["png"] = capture_png_;
    cap_obj["clock"] = capture_clock_;
    blitz::json::Array vids;
    for (const auto& video : input_videos_) vids.emplace_back(relative_path(video));
    cap_obj["videos"] = std::move(vids);
    blitz::json::Array offs;
    for (const auto offset : manual_offsets_) offs.emplace_back(offset);
    cap_obj["manual_offsets"] = std::move(offs);
    cap_obj["sync_complete"] = sync_complete_;
    cap_obj["sync_start"] = sync_start_;
    cap_obj["sync_end"] = sync_end_;
    blitz::json::Array ctimes;
    for (const auto t : calibration_times_) ctimes.emplace_back(t);
    cap_obj["calibration_times"] = std::move(ctimes);
    root["capture"] = std::move(cap_obj);

    blitz::json::Value rec_obj;
    rec_obj["photo_images"] = relative_path(photo_images_);
    rec_obj["photo_workspace"] = relative_path(photo_workspace_);
    rec_obj["prepared_dataset"] = relative_path(prepared_dataset_);
    rec_obj["needs_retry"] = (reconstruction_needs_retry_ || photo_stage_ != PhotoStage::idle || preparing_);
    rec_obj["colmap_source"] = relative_path(colmap_source_);
    root["recovery"] = std::move(rec_obj);

    blitz::json::Value tr;
    tr["resolution_index"] = resolution_index_;
    tr["ssim_weight"] = double(ssim_weight_);
    tr["initial_model"] = relative(initial_model_);
    tr["checkpoint"] = relative(training_checkpoint_);
    tr["save_checkpoint"] = save_checkpoint_;
    tr["custom_resolution"] = custom_resolution_;
    tr["ramp_start_divisor"] = ramp_start_divisor_;
    tr["checkpoint_minutes"] = checkpoint_minutes_;
    tr["near_camera_pruning"] = near_camera_pruning_;
    tr["temporal_nyquist"] = temporal_nyquist_;
    tr["temporal_nyquist_mode"] = temporal_nyquist_mode_;
    tr["temporal_nyquist_scale"] = double(temporal_nyquist_scale_);
    tr["spatial_antialiasing"] = spatial_antialiasing_;
    tr["spatial_nyquist"] = spatial_nyquist_;
    tr["spatial_nyquist_scale"] = double(spatial_nyquist_scale_);
    tr["color_correction"] = color_correction_;
    tr["color_auto_select"] = color_auto_select_;
    tr["motion_spawning"] = motion_spawning_;
    tr["neighbor_motion_score"] = neighbor_motion_score_;
    tr["spawning_rounds"] = spawning_rounds_;
    tr["spawning_budget_mode"] = spawning_budget_mode_;
    tr["spawning_timestamp_fraction"] = double(spawning_timestamp_fraction_);
    spawning_settings_.save(tr, relative);
    tr["spawning_fraction"] = spawning_fraction_;
    tr["densify_from"] = densify_from_;
    tr["densify_fraction"] = densify_fraction_;
    tr["ramp_fraction"] = ramp_fraction_;
    tr["offload_adam"] = offload_adam_;
    tr["offload_gaussians"] = offload_gaussians_;
    tr["adam_cache_mib"] = adam_cache_mib_;
    tr["temporal_window"] = temporal_window_;
    tr["temporal_capture_groups"] = temporal_capture_groups_;
    tr["adaptive_init"] = adaptive_init_;
    tr["quantize_sh"] = quantize_sh_;
    tr["bf16_sh"] = bf16_sh_;
    tr["ppisp"] = ppisp_;
    tr["screen_densification"] = screen_densification_;
    tr["population_recycling"] = population_recycling_;
    tr["gpu_split_selection"] = gpu_split_selection_;
    tr["velocity_constraints"] = velocity_constraints_;
    tr["export_pruning"] = export_pruning_;
    tr["post_growth_pruning"] = post_growth_pruning_;
    tr["depth_geometry_pruning"] = depth_geometry_pruning_;
    tr["opacity_prune_period"] = opacity_prune_period_;
    tr["validated_prune_interval"] = validated_prune_interval_;
    tr["anisotropy_weight"] = double(anisotropy_weight_);
    tr["effective_rank_weight"] = double(effective_rank_weight_);
    tr["shape_warmup"] = shape_warmup_;
    tr["depth_distortion"] = double(depth_distortion_);
    tr["rgb_distortion"] = double(rgb_distortion_);
    tr["normal_distortion"] = double(normal_distortion_);
    tr["distortion_warmup"] = distortion_warmup_;
    tr["observation_clock"] = observation_clock_;
    tr["gaussian_dropout"] = double(gaussian_dropout_);
    tr["sh_dropout"] = double(sh_dropout_);
    tr["dropout_steps"] = dropout_steps_;
    tr["compress_scene"] = compress_scene_;
    tr["projection_mode"] = projection_mode_;
    tr["normal_thickness"] = double(normal_thickness_);
    tr["extent_scaled_rates"] = extent_scaled_rates_;
    tr["sh_degree"] = sh_degree_;
    tr["depth_supervision"] = double(depth_supervision_);
    tr["visibility_supervision"] = double(visibility_supervision_);
    tr["normal_supervision"] = double(normal_supervision_);
    tr["normal_mode"] = normal_mode_;
    tr["renderer_index"] = training_renderer_index_;
    tr["ray_core_size"] = ray_core_size_;
    tr["ray_core_ramp"] = ray_core_ramp_;
    tr["core_distortion"] = double(core_distortion_);
    tr["core_color_variance"] = double(core_color_variance_);
    tr["ellipsoid_opacity_regularizer"] = double(ellipsoid_opacity_regularizer_);
    tr["ellipsoid_scale_regularizer"] = double(ellipsoid_scale_regularizer_);
    tr["core_reg_interval"] = core_reg_interval_;
    tr["quadratic_growth"] = quadratic_growth_;
    tr["densify_growth"] = double(densify_growth_);
    root["training"] = std::move(tr);

    blitz::json::Value ph;
    ph["camera_model"] = photo_camera_model_;
    ph["matching"] = photo_matching_;
    blitz::json::Array pimgs;
    for (const auto& photo : input_photos_) pimgs.emplace_back(relative_path(photo));
    ph["images"] = std::move(pimgs);
    root["photos"] = std::move(ph);

    blitz::json::Value fr;
    fr["folder_source"] = relative_path(frame_folder_source_);
    fr["fps"] = frame_import_fps_;
    fr["from_frames"] = input_from_frames_;
    blitz::json::Array sfolders;
    for (const auto& folder : frame_selected_folders_) sfolders.emplace_back(relative_path(folder));
    fr["selected_folders"] = std::move(sfolders);
    fr["selection_pending"] = frame_selection_pending_;
    fr["use_shared_range"] = frame_use_shared_range_;
    root["frames"] = std::move(fr);

    blitz::json::Value wf;
    wf["source_prepared"] = source_prepared_;
    wf["reconstruction_confirmed"] = reconstruction_confirmed_;
    wf["mask_folder"] = relative_path(mask_folder_);
    wf["mask_sam_model"] = relative_path(mask_sam_model_);
    wf["mask_model"] = mask_model_;
    wf["mask_threshold"] = mask_threshold_;
    wf["mask_dilate"] = mask_dilate_;
    wf["mask_fill_holes"] = mask_fill_holes_;
    wf["mask_keep_largest"] = mask_keep_largest_;
    wf["mask_invert"] = mask_invert_;
    wf["mask_stride"] = mask_stride_;
    wf["mask_apply_dense"] = mask_apply_dense_;
    wf["mask_apply_init"] = mask_apply_init_;
    wf["mask_apply_train"] = mask_apply_train_;
    root["workflow"] = std::move(wf);

    blitz::json::Value rec;
    rec["features"] = reconstruction_features_;
    rec["matching"] = reconstruction_matching_;
    rec["dense"] = reconstruction_dense_;
    rec["dense_resolution"] = reconstruction_dense_resolution_;
    rec["studio_sift"] = studio_sift_;
    rec["pose_feature_method"] = pose_feature_method_;
    rec["video_camera_model"] = video_camera_model_;
    blitz::json::Value lc;
    lc["enabled"] = pose_cache_.enabled;
    lc["weights"] = relative_path(pose_cache_.weights);
    lc["engines"] = relative_path(pose_cache_.engines);
    rec["loma_cache"] = std::move(lc);
    root["reconstruction"] = std::move(rec);

    blitz::json::Value ds;
    ds["method"] = dense_.method;
    ds["frame_step"] = dense_.frame_step;
    ds["spatial_neighbors"] = dense_.spatial_neighbors;
    ds["exposure_selection"] = dense_.exposure_selection;
    ds["motion"] = dense_.motion;
    ds["exposure_gap_ms"] = double(dense_.exposure_gap_ms);
    ds["depth_edge_percent"] = double(dense_.depth_edge_percent);
    ds["knn_after"] = dense_.knn_after;
    ds["use_trt"] = dense_.use_trt;
    ds["roma_refine"] = dense_.roma_refine;
    ds["temporal_window_2"] = dense_.temporal_window_2;
    ds["trt_resize"] = dense_.trt_resize;
    ds["motion_init"] = dense_.motion_init;
    ds["fusion"] = dense_.fusion;
    ds["generate_depth"] = dense_.generate_depth;
    ds["save_depth"] = dense_.save_depth;
    ds["cross_view_filter"] = dense_.cross_view_filter;
    ds["projected_ownership"] = dense_.projected_ownership;
    ds["verify_depth_color"] = dense_.verify_depth_color;
    ds["calibrate_colors"] = dense_.calibrate_colors;
    ds["ufm_weights"] = relative_path(dense_.ufm_weights);
    ds["trt_cache"] = relative_path(dense_.trt_cache);
    ds["python"] = relative_path(dense_.python);
    root["dense"] = std::move(ds);

    blitz::json::Value is;
    is["position_only"] = init_position_only_;
    is["matching_settings"] = init_matching_.json_value();
    is["voxel_multiplier"] = double(init_voxel_multiplier_);
    is["dynamic_voxel_scale"] = double(init_dynamic_voxel_scale_);
    is["static_voxel_scale"] = double(init_static_voxel_scale_);
    is["max_trajectories"] = init_max_trajectories_;
    is["occupancy_retirement"] = init_occupancy_retirement_;
    root["init"] = std::move(is);

    blitz::json::Value rnd;
    rnd["renderer_index"] = renderer_index_;
    if (!path_keys_.empty()) {
        std::ostringstream path_buf;
        write_path(path_buf);
        rnd["camera_path"] = path_buf.str();
    }
    root["render"] = std::move(rnd);
    ensure_edit_synced();
    root["edit"] = blitz::effects::edit_project_to_json(edit_, selected.parent_path());

    blitz::json::Array timings;
    for (const auto& [stage, timing] : stage_timings_) {
        if (timing.end) {
            blitz::json::Value te;
            te["stage"] = int(stage);
            te["label"] = timing.label;
            te["elapsed_ms"] = static_cast<long long>(timing.end - timing.start);
            timings.push_back(std::move(te));
        }
    }
    if (!timings.empty())
        root["stage_timings"] = std::move(timings);

    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    blitz::json::dump(out, root, 2);
    out.put('\n');
    out.close();
    if (!out || !MoveFileExW(temp.c_str(), selected.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        remove_if_present(temp);
        status_ = "Unable to save the Blitz project.";
        return false;
    }
    if (project_.empty()) remember_project(recent_projects_, selected);
    project_ = selected;
    status_ = "Project saved.";
    return true;
}

void Workspace::new_project() {
    if (mask_editor_ && mask_editor_->busy()) {
        status_ = "Cancel or finish mask propagation before changing projects.";
        return;
    }
    if (mask_editor_ && mask_editor_->dirty()) {
        status_ = "Save or discard the current mask edit before creating another project.";
        return;
    }
    const auto selected = dialog(window_, true, L"New Blitz project", L"*.blitz", L"blitz");
    if (selected.empty())
        return;
    std::error_code error;
    if (selected.extension() != L".blitz" || fs::exists(selected, error) || error ||
        !fs::is_directory(selected.parent_path(), error) || error) {
        status_ = "Choose a new .blitz project file in an existing folder.";
        return;
    }
    reset_project();
    project_ = selected;
    stage_ = Stage::source;
    capture_output_ = utf8((selected.parent_path() / L"dataset.json").wstring());
    if (save_project()) {
        remember_project(recent_projects_, selected);
        status_ = "Project created. Choose videos or camera frame folders to import.";
    }
}

void Workspace::autosave_project() {
    if (project_.empty())
        return;
    const auto previous = status_;
    if (!save_project())
        status_ = previous + " Project could not be saved.";
    else
        status_ = previous;
}

void Workspace::invalidate_prepared_capture() {
    const bool was_prepared = sync_complete_ || source_prepared_ || reconstruction_confirmed_;
    sync_complete_ = false;
    sync_start_ = sync_end_ = 0;
    calibration_times_.clear();
    source_prepared_ = false;
    reconstruction_confirmed_ = false;
    prepared_view_count_ = -1;
    reconstruction_needs_retry_ = false;
    if (was_prepared)
        status_ = "Capture settings changed. Synchronize again before continuing.";
    autosave_project();
}

void Workspace::invalidate_reconstruction() {
    const bool was_prepared = source_prepared_ || reconstruction_confirmed_;
    source_prepared_ = false;
    reconstruction_confirmed_ = false;
    prepared_view_count_ = -1;
    if (was_prepared)
        status_ = "Reconstruction settings changed. Run reconstruction again before training.";
    autosave_project();
}

bool Workspace::stage_available(int stage) const {
    if (stage == int(Stage::home) || stage == int(Stage::source)) return true;
    if (stage == int(Stage::render))
        return (!output_.empty() && read_regular_file(render_scene_path())) || has_active_edit_scene();
    const bool prepared_file = !dataset_.empty() && read_regular_file(absolute(dataset_));
    if (stage == int(Stage::masking))
        return sync_complete_ || source_prepared_ || prepared_file || !input_videos_.empty();
    if (stage == int(Stage::reconstruction))
        return sync_complete_ || source_prepared_ || prepared_file;
    if (!(source_prepared_ || prepared_file)) return false;
    if (stage == int(Stage::init))
        return true;
    if (stage == int(Stage::training)) {
        if (reconstruction_confirmed_)
            return true;
        const auto dataset_file = absolute(dataset_);
        const auto parent = dataset_file.parent_path();
        if (dataset_file.filename() == L"init.bin" || dataset_file.filename() == L"init.blitzdata")
            return archive_not_older_than(dataset_file, saved_dense_archive(parent));
        return !fresh_init_archive(parent).empty();
    }
    return false;
}

void Workspace::open_preview() {
    const auto selected = dialog(window_, false, L"RGB previews", L"*.ppm", L"ppm");
    if (!selected.empty()) {
        if (!preview_.load(device_, selected))
            status_ = "Unable to open this P6 PPM image.";
        else {
            scene_render_displayed_ = false;
        }
    }
}

void Workspace::import_sources(const std::vector<fs::path>& sources) {
    if (mask_editor_ && (mask_editor_->dirty() || mask_editor_->busy())) {
        status_ = "Finish the mask edit before importing another source.";
        return;
    }
    if (sources.empty() || process_.running())
        return;
    if (stage_ == Stage::home) {
        status_ = "Create or open a project before importing data.";
        return;
    }
    const auto is_type = [](const fs::path& path, const std::vector<std::wstring>& extensions) {
        return read_regular_file(path) && media_extension(path, extensions);
    };
    if (std::all_of(sources.begin(), sources.end(), [&](const auto& p) { return is_type(p, video_extensions); })) {
        if (sources.size() > 256) {
            status_ = "A project can contain at most 256 camera videos.";
            return;
        }
        for (size_t i = 0; i < sources.size(); ++i) {
            for (size_t j = 0; j < i; ++j) {
                std::error_code error;
                if (fs::equivalent(sources[i], sources[j], error) && !error) {
                    status_ = "Select each camera video only once.";
                    return;
                }
            }
        }
        if (stage_ == Stage::home)
            reset_project();
        invalidate_prepared_capture();
        input_videos_ = sources;
        frame_selection_pending_ = false;
        import_source_kind_ = 0;
        input_from_frames_ = false;
        manual_offsets_.assign(sources.size(), 0.);
        clip_sync_mark_set_ = false;
        clip_camera_ = 0;
        hold_out_ = false;
        request_clip_probe();
        photo_project_ = false;
        stage_ = Stage::source;
        const auto message = std::to_string(sources.size()) + " videos selected.";
        status_ = !project_.empty() && !save_project() ? "Videos selected, but the project could not be saved." : message;
        return;
    }
    if (std::all_of(sources.begin(), sources.end(), [&](const auto& p) { return is_type(p, photo_extensions); })) {
        status_ = "Select the camera folders containing image frames.";
        return;
    }
    if (sources.size() >= 2 && std::all_of(sources.begin(), sources.end(), [](const auto& p) {
            std::error_code error; return fs::is_directory(p, error) && !error;
        })) {
        const auto previous = frame_selected_folders_;
        const auto previous_root = frame_folder_source_;
        select_frame_folders(sources);
        if (previous != frame_selected_folders_ || previous_root != frame_folder_source_) {
            frame_selection_pending_ = true;
            invalidate_prepared_capture();
        }
        autosave_project();
        photo_project_ = false;
        stage_ = Stage::source;
        return;
    }
    if (sources.size() == 1) {
        std::error_code error;
        const auto& folder = sources.front();
        if (fs::is_directory(folder, error) &&
            !fs::exists(folder / "sparse", error) &&
            !fs::exists(folder / "cameras.bin", error) &&
            !fs::exists(folder / "cameras.txt", error)) {
            const auto videos = media_in_folder(folder, video_extensions, error);
            if (error) {
                status_ = "Unable to read the selected folder.";
                return;
            }
            if (!videos.empty()) {
                const auto photos = media_in_folder(folder, photo_extensions, error);
                if (error) {
                    status_ = "Unable to read the selected folder.";
                } else if (!photos.empty()) {
                    status_ = "This folder contains videos and images. Choose a video folder or camera frame folders.";
                } else {
                    import_sources(videos);
                }
                return;
            }
            if (folder != frame_folder_source_ || !frame_selected_folders_.empty()) {
                select_frame_folder(folder);
                frame_selection_pending_ = true;
                invalidate_prepared_capture();
            }
            photo_project_ = false;
            stage_ = Stage::source;
            status_ = "Scanning camera frame folders.";
            return;
        }
        status_ = "Select video files or camera frame folders.";
        return;
    }
    status_ = "Select video files or camera frame folders.";
}

void Workspace::import_video_folder(const fs::path& folder) {
    if (folder.empty() || process_.running())
        return;
    std::error_code error;
    const auto videos = media_in_folder(folder, video_extensions, error);
    if (error)
        status_ = "Unable to read the selected video folder.";
    else if (videos.empty())
        status_ = "No supported videos found in the selected folder.";
    else
        import_sources(videos);
}

void Workspace::start_frame_folder_import() {
    if (process_.running())
        return;
    std::error_code error;
    if (frame_scan_pending_ || frame_scan_process_.running() || frame_folder_summary_.size() < 2 ||
        std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                    [](const auto& camera) { return camera.count == 0; })) {
        status_ = "Wait for camera folder scanning to finish and check the results.";
        return;
    }
    if (frame_use_shared_range_ && shared_frame_count_ < 2) {
        status_ = "No shared consecutive frame range is available. Scan the folders again.";
        return;
    }
    if (project_.empty() || (frame_selected_folders_.empty() &&
        (!fs::is_directory(frame_folder_source_, error) || error)) ||
        !std::isfinite(frame_import_fps_) || frame_import_fps_ <= 0 || frame_import_fps_ > 240) {
        status_ = "Choose camera folders and a frame rate between 0 and 240 fps.";
        return;
    }
    const auto parent = project_.parent_path();
    const auto base = project_.stem().wstring() + L".camera-videos";
    fs::path output;
    for (int i = 0; i < 10000; ++i) {
        const auto candidate = parent / (base + (i ? L"-" + std::to_wstring(i) : L""));
        if (!fs::exists(candidate, error) && !error) {
            output = candidate;
            break;
        }
        if (error) break;
    }
    if (output.empty()) {
        status_ = "Unable to choose a new folder for imported camera videos.";
        return;
    }
    wchar_t directory[MAX_PATH]{}, filename[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"blz", 0, filename)) {
        status_ = "Unable to create a temporary import control file.";
        return;
    }
    frame_import_control_ = filename;
    std::vector<std::wstring> args;
    if (frame_selected_folders_.empty())
        args = {L"import-frame-folders", frame_folder_source_.wstring(), output.wstring()};
    else {
        args = {L"import-camera-folders", output.wstring()};
        for (const auto& folder : frame_selected_folders_)
            args.insert(args.end(), {L"--folder", folder.wstring()});
    }
    args.insert(args.end(), {L"--fps", precise_number(frame_import_fps_), L"--control", frame_import_control_.wstring()});
    if (frame_use_shared_range_)
        args.insert(args.end(), {L"--number-start", std::to_wstring(shared_frame_first_),
                                 L"--number-count", std::to_wstring(shared_frame_count_)});
    if (start_job(Stage::source, "Frame import", cli_, args)) {
        frame_videos_output_ = output;
        frame_importing_ = true;
        frame_cancel_requested_ = false;
        status_ = "Importing camera frame folders";
    } else {
        remove_if_present(frame_import_control_);
        frame_import_control_.clear();
        status_ = "Unable to start frame import. See the log.";
    }
}

void Workspace::cancel_frame_folder_import() {
    if (!frame_importing_ || frame_cancel_requested_ || frame_import_control_.empty())
        return;
    std::ofstream control(frame_import_control_, std::ios::binary | std::ios::trunc);
    control << "stop\n";
    control.close();
    if (!control) {
        status_ = "Unable to request cancellation. See the log.";
        return;
    }
    frame_cancel_requested_ = true;
    status_ = "Cancelling frame import and removing incomplete videos";
}

void Workspace::add_video_sources(const std::vector<fs::path>& sources) {
    if (sources.empty() || process_.running())
        return;
    if (input_from_frames_) {
        status_ = "Replace the imported frame cameras before adding videos.";
        return;
    }
    std::vector<fs::path> additions;
    for (const auto& source : sources) {
        if (!read_regular_file(source) || !media_extension(source, video_extensions)) {
            status_ = "Choose supported video files.";
            return;
        }
        const auto same_file = [&](const fs::path& existing) {
            std::error_code error;
            return fs::equivalent(source, existing, error) && !error;
        };
        if (std::none_of(input_videos_.begin(), input_videos_.end(), same_file) &&
            std::none_of(additions.begin(), additions.end(), same_file))
            additions.push_back(source);
    }
    if (input_videos_.size() + additions.size() > 256) {
        status_ = "A project can contain at most 256 camera videos.";
        return;
    }
    if (additions.empty()) {
        status_ = "These videos are already in the camera list.";
        return;
    }
    const bool first_camera = input_videos_.empty();
    invalidate_prepared_capture();
    input_videos_.insert(input_videos_.end(), additions.begin(), additions.end());
    frame_selection_pending_ = false;
    input_from_frames_ = false;
    manual_offsets_.resize(input_videos_.size(), 0.);
    if (first_camera) {
        clip_camera_ = 0;
        clip_sync_mark_set_ = false;
        request_clip_probe();
    } else if (clip_all_cameras_) {
        clip_preview_.reset();
        request_clip_frame();
    }
    const auto message = std::to_string(additions.size()) + " videos added; " +
                         std::to_string(input_videos_.size()) + " cameras selected.";
    status_ = !project_.empty() && !save_project() ? "Videos added, but the project could not be saved." : message;
}

void Workspace::import_source(const fs::path& source) {
    if (mask_editor_ && (mask_editor_->dirty() || mask_editor_->busy())) {
        status_ = "Finish the mask edit before importing another source.";
        return;
    }
    if (source.empty() || process_.running())
        return;
    std::error_code error;
    if ((source.extension() == L".blitz" || source.extension() == L".blitzproject") && read_regular_file(source)) {
        open_project_file(source);
        return;
    }
    if (!fs::is_directory(source, error)) {
        status_ = "Open a .blitz project file or select a COLMAP dataset folder.";
        return;
    }
    const auto destination = dialog(window_, true, L"Dataset JSON", L"*.json", L"json");
    if (destination.empty())
        return;
    if (destination.extension() != L".json" || fs::exists(destination, error) || error) {
        status_ = "Choose a new dataset .json file.";
        return;
    }
    preparing_ = start_job(Stage::source, "COLMAP import", cli_, {L"import-colmap", source.wstring(), destination.wstring()});
    if (preparing_) {
        if (stage_ == Stage::home)
            reset_project();
        prepared_dataset_ = destination;
        colmap_source_ = source;
        reconstruction_needs_retry_ = false;
        output_.clear();
        photo_project_ = true;
        stage_ = Stage::source;
    }
    status_ = preparing_ ? "Importing calibrated photos" : "Unable to start photo import. See the log.";
}

void Workspace::start_photo_reconstruction(bool select_files, bool add) {
    if (process_.running())
        return;
    std::vector<fs::path> photos;
    fs::path images;
    if (select_files) {
        photos = select_media(window_, false);
        if (photos.empty())
            return;
    } else {
        images = dialog(window_, false, L"Folder containing photos", L"*", L"", true);
        if (images.empty())
            return;
    }
    if (!images.empty()) {
        std::error_code error;
        photos = media_in_folder(images, photo_extensions, error);
        if (error || photos.empty()) {
            status_ = error ? "Unable to read the selected photo folder." :
                              "No supported photos found in the selected folder.";
            return;
        }
    }
    stage_photos(photos, add);
}

void Workspace::stage_photos(const std::vector<fs::path>& photos, bool add) {
    if (photos.empty() || process_.running())
        return;
    if (photos.size() > 10000 || !std::all_of(photos.begin(), photos.end(), [](const auto& path) {
        return read_regular_file(path) && media_extension(path, photo_extensions);
    })) {
        status_ = "Choose up to 10,000 supported photo files.";
        return;
    }
    std::unordered_set<std::wstring> seen;
    const auto key = [](const fs::path& path) {
        std::error_code error;
        auto normalized = fs::weakly_canonical(path, error);
        if (error)
            normalized = path.lexically_normal();
        auto value = normalized.wstring();
        std::transform(value.begin(), value.end(), value.begin(), std::towlower);
        return value;
    };
    std::vector<fs::path> combined = add ? input_photos_ : std::vector<fs::path>{};
    for (const auto& photo : combined)
        seen.insert(key(photo));
    for (const auto& photo : photos)
        if (seen.insert(key(photo)).second)
            combined.push_back(photo);
    if (combined.size() > 10000) {
        status_ = "A project can contain at most 10,000 photos.";
        return;
    }
    if (add && combined.size() == input_photos_.size()) {
        status_ = "These photos are already in the list.";
        return;
    }
    const auto added = combined.size() - (add ? input_photos_.size() : 0);
    if (stage_ == Stage::home)
        reset_project();
    input_photos_ = std::move(combined);
    prepared_view_count_ = -1;
    if (!add) {
        selected_photo_ = -1;
        photo_preview_.reset();
        photo_preview_error_.clear();
    }
    photo_project_ = true;
    stage_ = Stage::source;
    status_ = std::to_string(added) + (add ? " photos added." : " photos selected. Review the list before reconstruction.");
}

void Workspace::reconstruct_photos(const std::vector<fs::path>& photos, const fs::path& image_folder) {
    if (process_.running())
        return;
    if (!photos.empty() && photos.size() < 2) {
        status_ = "Select at least two overlapping photos.";
        return;
    }
    if (!validate_pose_cache())
        return;
    fs::path images = image_folder;
    const auto executable = read_regular_file(colmap_executable_) ? colmap_executable_ : find_colmap();
    if (executable.empty()) {
        status_ = "COLMAP was not found. Choose its executable in Camera poses or install COLMAP on PATH.";
        return;
    }
    const auto destination = dialog(window_, true, L"Dataset JSON", L"*.json", L"json");
    if (destination.empty())
        return;
    std::error_code error;
    if (destination.extension() != L".json" || fs::exists(destination, error) || error) {
        status_ = "Choose a new dataset .json file in an existing folder.";
        return;
    }
    const auto workspace = reserve_reconstruction_directory(destination, error);
    if (workspace.empty()) {
        status_ = "Unable to create a reconstruction folder.";
        return;
    }
    std::vector<fs::path> copied;
    const auto rollback = [&] {
        std::error_code cleanup_error;
        const auto root_status = fs::symlink_status(workspace, cleanup_error);
        if (cleanup_error || fs::is_symlink(root_status) || !fs::is_directory(root_status))
            return false;
        const auto image_status = fs::symlink_status(workspace / "images", cleanup_error);
        if (!cleanup_error && fs::is_directory(image_status) && !fs::is_symlink(image_status)) {
            for (const auto& file : copied)
                fs::remove(file, cleanup_error);
            fs::remove(workspace / "images", cleanup_error);
        }
        cleanup_error.clear();
        fs::remove(workspace / "sparse", cleanup_error);
        cleanup_error.clear();
        return fs::remove(workspace, cleanup_error) && !cleanup_error;
    };
    if (!photos.empty()) {
        images = workspace / "images";
        if (!fs::create_directory(images, error)) {
            status_ = "Unable to create the photo import folder.";
            if (!rollback()) status_ += " Check the reconstruction folder for remaining files.";
            return;
        }
        for (size_t i = 0; i < photos.size(); ++i) {
            std::wostringstream name_stream;
            name_stream << std::setw(6) << std::setfill(L'0') << i << photos[i].extension().wstring();
            const auto name = name_stream.str();
            const auto target = images / name;
            if (!fs::copy_file(photos[i], target, fs::copy_options::none, error)) {
                status_ = "Unable to copy a selected photo into the reconstruction folder.";
                if (!rollback()) status_ += " Check the reconstruction folder for remaining files.";
                return;
            }
            copied.push_back(target);
        }
    }
    if (!fs::create_directory(workspace / "sparse", error)) {
        status_ = "Unable to create the reconstruction directory.";
        if (!rollback()) status_ += " Check the reconstruction folder for remaining files.";
        return;
    }
    const auto existing_project = photo_project_ ? project_ : fs::path{};
    const auto staged_photos = input_photos_;
    const auto camera_model = photo_camera_model_;
    const auto matching = photo_matching_;
    const auto pose_features = pose_feature_method_;
    const auto pose_cache = pose_cache_;
    const auto dense_settings = photo_project_ ? dense_ : DenseSettings{};
    const auto feature_count = reconstruction_features_;
    reset_project();
    project_ = existing_project;
    input_photos_ = staged_photos;
    photo_camera_model_ = camera_model;
    photo_matching_ = matching;
    pose_feature_method_ = pose_features;
    pose_cache_ = pose_cache;
    dense_ = dense_settings;
    reconstruction_features_ = feature_count;
    photo_images_ = images;
    colmap_executable_ = executable;
    prepared_dataset_ = destination;
    photo_workspace_ = workspace;
    reconstruction_cancelled_ = false;
    reconstruction_needs_retry_ = false;
    photo_stage_ = PhotoStage::features;
    photo_project_ = true;
    stage_ = Stage::reconstruction;
    advance_photo_reconstruction();
}

std::wstring Workspace::format_manual_offsets() const {
    std::wostringstream result;
    result.imbue(std::locale::classic());
    result << std::setprecision(17);
    for (std::size_t i = 0; i < manual_offsets_.size(); ++i) {
        if (i)
            result << L',';
        result << manual_offsets_[i];
    }
    return result.str();
}


void Workspace::start_video_reconstruction(bool run_dense_after) {
    dense_after_preparation_ = false;
    if (!validate_pose_cache())
        return;
    if (input_videos_.size() < 2) {
        status_ = "Choose at least two camera videos.";
        return;
    }
    if (sync_mode_ == 3 && (manual_offsets_.size() != input_videos_.size() ||
        !std::all_of(manual_offsets_.begin(), manual_offsets_.end(),
                     [](double value) { return std::isfinite(value); }))) {
        status_ = "Check the manual camera offsets.";
        return;
    }
    auto destination = absolute(capture_output_);
    std::error_code dir_error;
    if (destination.empty() && !project_.empty()) {
        destination = project_.parent_path() / L"dataset.json";
    } else if (!destination.empty() &&
               (fs::is_directory(destination, dir_error) ||
                (destination.extension() != L".json" && destination.extension() != L".blitzdata"))) {
        destination = !project_.empty() ? (project_.parent_path() / L"dataset.json") : (destination / L"dataset.json");
    }
    if (destination.empty() || (destination.extension() != L".json" && destination.extension() != L".blitzdata")) {
        status_ = "Choose a dataset .json output file.";
        return;
    }
    if ((trim_ && (!std::isfinite(clip_start_) || !std::isfinite(clip_end_) ||
                   clip_start_ < 0 || clip_end_ <= clip_start_)) ||
        (override_fps_ && (!std::isfinite(fps_) || fps_ <= 0 || fps_ > 240)) ||
        (hold_out_ && (holdout_ < 0 || size_t(holdout_) >= input_videos_.size()))) {
        status_ = "Check the clip interval, frame rate, and camera index.";
        return;
    }
    const auto executable = read_regular_file(colmap_executable_) ? colmap_executable_ : find_colmap();
    if (executable.empty()) {
        status_ = "COLMAP was not found. Choose its executable in Camera poses or install COLMAP on PATH.";
        return;
    }
    std::wstring buffer(32768, L'\0');
    const auto length = SearchPathW(nullptr, L"ffmpeg.exe", nullptr, DWORD(buffer.size()),
                                    buffer.data(), nullptr);
    if (!length || length >= buffer.size()) {
        status_ = "FFmpeg was not found on PATH.";
        return;
    }
    std::error_code error;
    // A prepared capture and all of its downstream archives share one directory.
    bool existing_capture = false;
    for (const auto& artifact : {destination, destination.parent_path() / (destination.stem().wstring() + L".frames"),
                                 destination.parent_path() / L"dense.bin", destination.parent_path() / L"init.bin"}) {
        existing_capture |= fs::exists(artifact, error);
        if (error) {
            status_ = "Unable to access the dataset folder.";
            return;
        }
    }
    const auto workspace = reserve_reconstruction_directory(destination, error);
    if (workspace.empty()) {
        status_ = "Unable to create a reconstruction folder.";
        return;
    }
    if (existing_capture) destination = workspace / destination.filename();
    if (!fs::create_directory(workspace / "images", error) ||
        !fs::create_directory(workspace / "sparse", error)) {
        std::error_code cleanup_error;
        fs::remove(workspace / "images", cleanup_error);
        cleanup_error.clear();
        fs::remove(workspace / "sparse", cleanup_error);
        cleanup_error.clear();
        fs::remove(workspace, cleanup_error);
        status_ = "Unable to create the reconstruction folders.";
        return;
    }
    source_prepared_ = false;
    reconstruction_confirmed_ = false;
    scene_render_displayed_ = false;
    autosave_project();
    ffmpeg_ = fs::path(buffer.substr(0, length));
    photo_workspace_ = workspace;
    photo_images_ = workspace / "images";
    colmap_executable_ = executable;
    calibration_dataset_ = workspace / "calibration.json";
    prepared_dataset_ = destination;
    reconstructing_video_ = true;
    reconstruction_cancelled_ = false;
    reconstruction_needs_retry_ = false;
    video_index_ = 0;
    photo_stage_ = calibration_times_.size() == input_videos_.size() ? PhotoStage::extracting : PhotoStage::aligning;
    stage_ = Stage::reconstruction;
    dense_after_preparation_ = advance_photo_reconstruction() && run_dense_after;
}

bool Workspace::advance_photo_reconstruction(bool continuing) {
    const auto database = photo_workspace_ / "database.db";
    const auto images = photo_images_.wstring();
    const auto features = pose_feature_method_ == 1 ? blitz::PoseFeatures::loma_b128 : blitz::PoseFeatures::sift;
    const auto sparse = (photo_workspace_ / "sparse").wstring();
    const auto undistorted = (photo_workspace_ / "undistorted").wstring();
    std::vector<std::wstring> args;
    fs::path registered, executable = colmap_executable_;
    if (photo_stage_ == PhotoStage::validating || photo_stage_ == PhotoStage::undistorting || photo_stage_ == PhotoStage::capture ||
        (photo_stage_ == PhotoStage::importing && !reconstructing_video_)) {
        registered = blitz::registered_colmap_model(sparse);
        if (registered.empty()) {
            photo_stage_ = PhotoStage::idle;
            reconstruction_needs_retry_ = true;
            status_ = "Camera mapping produced no registered model.";
            return false;
        }
    }
    switch (photo_stage_) {
    case PhotoStage::aligning: {
        executable = cli_;
        const wchar_t* modes[] = {L"aligned", L"timecode", L"audio", L"manual", L"auto", L"visual"};
        args = {L"align-media", (photo_workspace_ / "alignment.txt").wstring(), modes[sync_mode_],
                trim_ ? precise_number(clip_start_) : L"-",
                trim_ ? precise_number(clip_end_) : L"-"};
        if (sync_mode_ == 3)
            args.push_back(format_manual_offsets());
        for (const auto& video : input_videos_)
            args.push_back(video.wstring());
        status_ = "Aligning camera videos";
        break;
    }
    case PhotoStage::extracting: {
        executable = cli_;
        const double rate = override_fps_ ? fps_ : (clip_fps_ > 0 ? clip_fps_ : 30.);
        const double start = trim_ ? clip_start_ : sync_start_;
        const int frames = std::max(1, int(std::round(((trim_ ? clip_end_ : sync_end_) - start) * rate)));
        calibration_frames_.clear();
        for (int part = 1; part <= 5; ++part) {
            const int frame = int(int64_t(frames) * part / 6);
            if (calibration_frames_.empty() || calibration_frames_.back() != frame)
                calibration_frames_.push_back(frame);
        }
        // All keyframes are decoded by one concurrent job with the same per-still FFmpeg seek.
        blitz::json::Array stills;
        for (size_t camera = 0; camera < input_videos_.size(); ++camera) {
            std::wostringstream folder;
            folder << L"camera_" << std::setw(3) << std::setfill(L'0') << camera;
            const auto target = photo_images_ / folder.str();
            std::error_code error;
            fs::create_directories(target,error);
            if (error) {
                photo_stage_ = PhotoStage::idle;
                reconstruction_needs_retry_ = true;
                status_ = "Unable to create the calibration image folder.";
                return false;
            }
            for (const int frame : calibration_frames_) {
                std::wostringstream name;
                name << std::setw(8) << std::setfill(L'0') << frame << L".png";
                const double camera_time = calibration_times_[camera] - (sync_start_+sync_end_)*.5 + start + frame/rate;
                blitz::json::Value still;
                still["video"] = utf8(fs::absolute(input_videos_[camera]).wstring());
                still["seek"] = utf8(precise_number(std::max(0.,camera_time)));
                still["output"] = utf8((target / name.str()).wstring());
                stills.push_back(std::move(still));
            }
        }
        blitz::json::Value request;
        request["stills"] = std::move(stills);
        const auto list = photo_workspace_ / "calibration-keyframes.json";
        {
            std::ofstream out(list, std::ios::binary | std::ios::trunc);
            blitz::json::dump(out, request, 2);
            if (!out) {
                photo_stage_ = PhotoStage::idle;
                reconstruction_needs_retry_ = true;
                status_ = "Unable to save the calibration keyframe list.";
                return false;
            }
        }
        args = {L"extract-stills", list.wstring(), L"--ffmpeg", ffmpeg_.wstring()};
        video_index_ = input_videos_.size()*calibration_frames_.size() - 1;
        status_ = "Extracting " + std::to_string(input_videos_.size()*calibration_frames_.size()) +
                  " calibration keyframes";
        break;
    }
    case PhotoStage::features: {
        const wchar_t* models[] = {L"SIMPLE_RADIAL", L"PINHOLE", L"OPENCV"};
        const auto* model = models[std::clamp(reconstructing_video_ ? video_camera_model_ : photo_camera_model_, 0, 2)];
        fs::path loma_weights, loma_engines;
        const bool use_pose_cache = pose_feature_method_ == 2 && resolved_loma_cache(loma_weights, loma_engines);
        const int count = (use_pose_cache && reconstruction_features_ == default_reconstruction_features)
            ? 2048
            : ((reconstructing_video_ || use_pose_cache)
                ? reconstruction_features_ : (pose_feature_method_ ? default_reconstruction_features : 8192));
        if (reconstructing_video_ && pose_feature_method_ == 0 && studio_sift_) {
            executable = reconstruction_python(dense_.python,cli_.parent_path());
            args = {L"-B",(cli_.parent_path()/"loma_pose.py").wstring(),L"--rig-sift",images,database.wstring(),
                    model,std::to_wstring(count),reconstruction_matching_ == 1 ? L"sequential" : L"exhaustive"};
            photo_stage_ = PhotoStage::matching;
            status_ = "Extracting and matching SIFT features";
            break;
        }
        if (pose_feature_method_ == 2) {
            const auto python = reconstruction_python(dense_.python, cli_.parent_path());
            if (python.empty()) {
                photo_stage_ = PhotoStage::idle;
                reconstruction_needs_retry_ = true;
                status_ = "Python was not found. Choose a reconstruction Python environment or set BLITZ_PYTHON.";
                return false;
            }
            executable = cli_;
            const bool sequential = reconstructing_video_ ? reconstruction_matching_ == 1 : photo_matching_ == 1;
            args = {L"loma-correspondences",images,database.wstring(),L"--python",python.wstring(),
                    L"--camera-model",model,L"--features",std::to_wstring(count),
                    L"--pairs",sequential ? L"sequential" : L"exhaustive"};
            if (reconstructing_video_) {
                blitz::json::Value sources;
                for (size_t i = 0; i < input_videos_.size(); ++i) {
                    std::ostringstream name;
                    name << "camera_" << std::setw(3) << std::setfill('0') << i;
                    for (int frame : calibration_frames_) {
                        std::ostringstream image;
                        image << name.str() << '/' << std::setw(8) << std::setfill('0') << frame << ".png";
                        sources[image.str()] = utf8(fs::absolute(input_videos_[i]).wstring());
                    }
                }
                const auto source_file = photo_workspace_ / "camera-metadata-sources.json";
                std::ofstream out(source_file);
                blitz::json::dump(out, sources, 2);
                out.close();
                if (!out) throw std::runtime_error("Cannot save camera metadata sources");
                args.insert(args.end(), {L"--metadata-sources",source_file.wstring()});
            }
            if (use_pose_cache)
                args.insert(args.end(), {L"--loma-weights", loma_weights.wstring(),
                                         L"--loma-trt-cache", loma_engines.wstring()});
            // This worker completes both feature stages before mapping.
            photo_stage_ = PhotoStage::matching;
            status_ = use_pose_cache ? "Extracting and verifying LoMa-B128 with TensorRT"
                                     : "Extracting and verifying LoMa-B128 correspondences";
            break;
        }
        args = blitz::pose_feature_args(database,photo_images_,model,features,count);
        if (reconstructing_video_) {
            const auto threads = std::to_wstring(std::clamp<unsigned>(std::thread::hardware_concurrency(), 4u, 16u));
            args.insert(args.end(), {L"--ImageReader.single_camera_per_folder", L"1",
                                     L"--FeatureExtraction.num_threads", threads});
        }
        status_ = pose_feature_method_ == 1 ? "Extracting LoMa-B128 features" : "Extracting SIFT features";
        break;
    }
    case PhotoStage::matching:
        args = blitz::pose_match_args(database,features,
                                      reconstructing_video_ ? reconstruction_matching_ == 1 : photo_matching_ == 1);
        if (reconstructing_video_) {
            const auto threads = std::to_wstring(std::clamp<unsigned>(std::thread::hardware_concurrency(), 4u, 16u));
            args.insert(args.end(), {L"--FeatureMatching.num_threads", threads, L"--TwoViewGeometry.max_error", L"2"});
        }
        status_ = pose_feature_method_ == 1 ? "Matching LoMa-B128 features" : "Matching SIFT features";
        break;
    case PhotoStage::mapping:
        args = {L"mapper", L"--database_path", database.wstring(), L"--image_path", images, L"--output_path", sparse,
                L"--Mapper.ba_global_frames_ratio", L"1.5",
                L"--Mapper.ba_global_points_ratio", L"1.5",
                L"--Mapper.ba_local_max_num_iterations", L"15",
                L"--Mapper.ba_global_max_num_iterations", L"30"};
        if (reconstructing_video_) {
            executable = reconstruction_python(dense_.python,cli_.parent_path());
            args = {L"-B",(cli_.parent_path()/"loma_pose.py").wstring(),L"--rig-map",database.wstring(),images,sparse,
                    std::to_wstring(input_videos_.size()*calibration_frames_.size())};
        }
        status_ = "Estimating cameras and geometry";
        break;
    case PhotoStage::validating: {
        executable = reconstruction_python(dense_.python,cli_.parent_path());
        const double rate = override_fps_ ? fps_ : (clip_fps_ > 0 ? clip_fps_ : 30.);
        const double start = trim_ ? clip_start_ : sync_start_;
        const int frames = std::max(1,int(std::round(((trim_ ? clip_end_ : sync_end_)-start)*rate)));
        args = {L"-B", (cli_.parent_path()/"loma_pose.py").wstring(), L"--select-rig", registered.wstring(),
                (photo_workspace_/"rig-selection.json").wstring(), precise_number(rate), std::to_wstring(frames)};
        for (size_t i=0; i<input_videos_.size(); ++i) {
            args.push_back(input_videos_[i].wstring());
            args.push_back(precise_number(calibration_times_[i]-(sync_start_+sync_end_)*.5+start));
        }
        status_ = "Validating static camera poses on held-out frames";
        break;
    }
    case PhotoStage::undistorting:
        args = {L"image_undistorter", L"--image_path", images, L"--input_path",
                registered.wstring(), L"--output_path", undistorted,
                L"--output_type", L"COLMAP"};
        if (reconstructing_video_ && !reconstruction_dense_) {
            // Video rigs without COLMAP stereo only need the undistorted pinhole camera model
            // for capture-from-colmap; skip writing unused full-resolution undistorted PNGs.
            if (const auto python = reconstruction_python(dense_.python,cli_.parent_path()); !python.empty()) {
                executable = python;
                args = {L"-B",(cli_.parent_path()/"loma_pose.py").wstring(),L"--undistort-model",
                        registered.wstring(),undistorted};
            }
        } else if (!reconstructing_video_) {
            // Photo projects need the undistorted images; run our concurrent worker when available.
            if (const auto python = reconstruction_python(dense_.python,cli_.parent_path()); !python.empty()) {
                executable = python;
                args = {L"-B",(cli_.parent_path()/"loma_pose.py").wstring(),L"--undistort",
                        registered.wstring(),images,undistorted};
                std::error_code mask_ec;
                if (!mask_folder_.empty() && fs::is_directory(mask_folder_, mask_ec))
                    args.insert(args.end(), {L"--mask-edits", mask_folder_.wstring()});
            }
        }
        status_ = "Undistorting photos";
        break;
    case PhotoStage::dense_depth:
        args = {L"patch_match_stereo", L"--workspace_path", undistorted, L"--workspace_format", L"COLMAP",
                L"--PatchMatchStereo.max_image_size", std::to_wstring(reconstruction_dense_resolution_),
                L"--PatchMatchStereo.geom_consistency", L"1"};
        status_ = "Estimating dense depth at the calibration moment";
        break;
    case PhotoStage::dense_fusion:
        args = {L"stereo_fusion", L"--workspace_path", undistorted, L"--workspace_format", L"COLMAP",
                L"--input_type", L"geometric", L"--output_path", (photo_workspace_ / "dense.ply").wstring(),
                L"--StereoFusion.max_image_size", std::to_wstring(reconstruction_dense_resolution_)};
        status_ = "Fusing dense geometry";
        break;
    case PhotoStage::importing:
        executable = cli_;
        args = {L"import-colmap", undistorted,
                (reconstructing_video_ ? calibration_dataset_ : prepared_dataset_).wstring()};
        if (!reconstructing_video_)
            args.insert(args.end(),{L"--source-model",registered.wstring()});
        if (reconstructing_video_ && reconstruction_dense_)
            args.insert(args.end(), {L"--dense-points", (photo_workspace_ / "dense.ply").wstring()});
        status_ = "Preparing training dataset";
        break;
    case PhotoStage::capture: {
        executable = cli_;
        const bool direct_model = !read_regular_file(calibration_dataset_) &&
                                  fs::is_directory(photo_workspace_ / "undistorted" / "sparse");
        if (direct_model) {
            args = {L"capture-from-colmap", L"--undistorted-model",
                    (photo_workspace_ / "undistorted" / "sparse").wstring(),
                    (photo_workspace_ / "capture.json").wstring(),
                    L"--source-model", registered.wstring()};
        } else {
            args = {L"capture-from-colmap", calibration_dataset_.wstring(),
                    (photo_workspace_ / "calibration.frames" / "images.txt").wstring(),
                    (photo_workspace_ / "capture.json").wstring(),
                    L"--source-model", registered.wstring()};
        }
        const auto selection = photo_workspace_ / "rig-selection.json";
        if (read_regular_file(selection)) args.insert(args.end(),{L"--rig-selection",selection.wstring()});
        for (const auto& video : input_videos_) args.push_back(video.wstring());
        status_ = "Creating video camera calibration";
        break;
    }
    case PhotoStage::idle:
        return false;
    }
    if (!start_job(Stage::reconstruction, "Camera reconstruction", executable, args, continuing)) {
        dense_after_preparation_ = false;
        photo_stage_ = PhotoStage::idle;
        reconstruction_needs_retry_ = true;
        status_ = "Unable to start reconstruction. See the log.";
        return false;
    }
    return true;
}

const DenseManifest& Workspace::dense_manifest() {
    if (dense_metadata_dataset_ != dataset_) {
        dense_metadata_dataset_ = dataset_;
        std::ifstream manifest(absolute(dataset_),std::ios::binary);
        dense_metadata_ = read_dense_manifest(manifest);
    }
    return dense_metadata_;
}

int Workspace::dense_method_for_dataset() {
    return dense_.resolved_method(dense_.method < 0 && !photo_project_ && source_prepared_ &&
                                  dense_manifest().timed);
}

void Workspace::continue_to_training() {
    reconstruction_confirmed_ = true;
    stage_ = Stage::training;
    autosave_project();
}

void Workspace::start_dense_reconstruction() {
    auto source = absolute(dataset_);
    const auto& metadata = dense_manifest();
    if (metadata.initialized) {
        const auto fallback_json = source.parent_path() / L"dataset.json";
        const auto fallback_legacy = source.parent_path() / L"dataset.blitzdata";
        if (prepared_dataset_ != source && read_regular_file(prepared_dataset_)) {
            source = prepared_dataset_;
        } else if (fallback_json != source && read_regular_file(fallback_json)) {
            source = fallback_json;
        } else if (fallback_legacy != source && read_regular_file(fallback_legacy)) {
            source = fallback_legacy;
        } else {
            status_ = "Original prepared dataset.json not found beside init.bin.";
            return;
        }
    }
    const int method = dense_method_for_dataset();
    const bool depth = method == 3, subframe = method >= 4, roma = method == 2 || method == 6;
    if (subframe && !metadata.timed) {
        status_ = "Timed reconstruction needs multiple frames prepared with Capture exposure timestamps.";
        return;
    }
    const auto env_defaults = blitz::load_environment_defaults();
    const bool preset_980 = method == 1 || method == 4;
    fs::path resolved_ufm_weights = dense_.ufm_weights;
    if (resolved_ufm_weights.empty()) {
        const auto& candidate = preset_980 ? env_defaults.ufm_weights : env_defaults.ufm_weights_560;
        if (!candidate.empty() && read_regular_file(candidate / "config.json") &&
            read_regular_file(candidate / "model.safetensors"))
            resolved_ufm_weights = candidate;
    }
    const bool local_ufm = !roma && !depth && !resolved_ufm_weights.empty();
    if (local_ufm && (!read_regular_file(resolved_ufm_weights / "config.json") ||
                      !read_regular_file(resolved_ufm_weights / "model.safetensors"))) {
        status_ = "The UFM checkpoint folder needs config.json and model.safetensors.";
        return;
    }
    fs::path resolved_trt_cache = dense_.trt_cache;
    if (resolved_trt_cache.empty())
        resolved_trt_cache = env_defaults.trt_cache;
    if (resolved_trt_cache.empty() && subframe && !roma) {
        if (const auto appdata = blitz::blitz_appdata_directory(); !appdata.empty()) {
            std::error_code mk_ec;
            fs::create_directories(appdata / L"trt-cache", mk_ec);
            if (!mk_ec)
                resolved_trt_cache = appdata / L"trt-cache";
        }
    }
    std::error_code trt_err;
    const bool use_trt = subframe && !roma && !resolved_trt_cache.empty() && fs::is_directory(resolved_trt_cache, trt_err);
    fs::path cache;
    int first_frame{};
    if (depth) {
        const auto& entry = depth_first_file_;
        if (!read_regular_file(entry)) {
            status_ = "Choose the first depth frame under Paths & Environment before running the depth matcher.";
            return;
        }
        try {
            const auto stem = entry.stem().wstring();
            std::size_t read{};
            first_frame = std::stoi(stem,&read);
            if (first_frame < 0 || read != stem.size())
                throw std::invalid_argument("Invalid depth frame");
        } catch (const std::exception&) {
            status_ = "Choose a numbered depth frame, such as 000000.npz.";
            return;
        }
        cache = entry.parent_path();
    }
    const auto python = reconstruction_python(dense_.python,cli_.parent_path());
    if (python.empty()) {
        status_ = "Python was not found. Choose a reconstruction Python environment or set BLITZ_PYTHON.";
        return;
    }
    std::error_code error;
    const fs::path destination = source.parent_path() / L"dense.bin";
    std::vector<std::wstring> args{L"reconstruct-dense", source.wstring(), destination.wstring(),
                                   L"--python", python.wstring(), L"--method", depth ? L"depth" : (roma ? L"roma" : L"ufm"),
                                   L"--preset", method == 1 || method == 4 ? L"980" : L"560",
                                   L"--roma-setting",
                                   dense_.roma_setting == 0 ? L"turbo" :
                                   dense_.roma_setting == 1 ? L"fast" :
                                   dense_.roma_setting == 2 ? L"base" : L"precise",
                                   L"--frame-step", std::to_wstring(dense_.frame_step),
                                   L"--overwrite", L"1"};
    if (!roma && !depth && dense_.roma_refine)
        args.insert(args.end(), {L"--roma-refine", L"1"});
    if (local_ufm)
        args.insert(args.end(), {L"--ufm-weights", resolved_ufm_weights.wstring()});
    if (subframe) {
        args.insert(args.end(), {L"--calibrate-colors", dense_.calibrate_colors ? L"1" : L"0",
                                 L"--verify-depth-color", std::to_wstring(dense_.verify_depth_color),
                                 L"--owner-projection", dense_.projected_ownership ? L"projected" : L"measured",
                                 L"--cross-view-filter", dense_.cross_view_filter ? L"1" : L"0"});
        const wchar_t* motion_modes[] = {L"6dof", L"temporal-knn", L"static"};
        args.insert(args.end(), {L"--subframe-fps", L"auto",
                                 L"--exposure-selection", dense_.exposure_selection ? L"frame-index" : L"nearest",
                                 L"--subframe-motion", motion_modes[dense_.motion]});
        if (dense_.spatial_neighbors >= 0)
            args.insert(args.end(), {L"--spatial-neighbors", std::to_wstring(dense_.spatial_neighbors)});
        if (use_trt)
            args.insert(args.end(), {L"--ufm-trt-cache", resolved_trt_cache.wstring(),
                                     L"--ufm-trt-resize", L"antialias"});
        if (dense_.motion == 0) {
            args.insert(args.end(), {L"--knn-after", dense_.knn_after ? L"1" : L"0"});
            if (dense_.temporal_window_2)
                args.insert(args.end(), {L"--temporal-window", L"2"});
        }
        args.insert(args.end(), {L"--dense-only", L"1", L"--dense-output", destination.wstring(),
                                 L"--max-matches", std::to_wstring(blitz::reconstruction_defaults::max_matches_timed)});
    }
    if (depth)
        args.insert(args.end(), {L"--depth-cache",cache.wstring(), L"--depth-first-frame",std::to_wstring(first_frame)});
    if (!depth && !subframe && dense_.motion_init)
        args.insert(args.end(), {L"--motion-init", L"1"});
    if (!depth && !subframe && dense_.generate_depth)
        args.insert(args.end(), {L"--generate-depth", L"1"});
    if (subframe || (!depth && dense_.generate_depth && dense_.save_depth))
        args.insert(args.end(), {L"--depth-edge-relative", std::to_wstring(dense_.depth_edge_percent / 100.f)});
    if (dense_.save_depth && (depth || subframe || dense_.generate_depth))
        args.insert(args.end(), {L"--save-depth", L"1"});
    if (normal_thickness_ > 0 && !subframe && (depth || dense_.generate_depth))
        args.insert(args.end(), {L"--depth-normals", L"1"});
    if (!depth && !subframe && dense_.fusion)
        args.insert(args.end(), {L"--multi-view-fusion", L"1"});
    {
        std::error_code masks_error;
        if (mask_apply_dense_ && !mask_folder_.empty() && fs::is_directory(mask_folder_, masks_error))
            args.insert(args.end(), {L"--mask-edits", mask_folder_.wstring()});
    }
    if (start_job(Stage::reconstruction, "Dense reconstruction", cli_, args)) {
        reconstruction_confirmed_ = false;
        dense_dataset_ = destination;
        dense_source_ = source;
        status_ = depth ? "Verifying cached depth across training cameras"
                        : subframe ? (roma ? "Reconstructing with RoMa and measured exposure timing"
                                           : "Reconstructing with UFM and measured exposure timing")
                        : (method == 2 ? "Matching synchronized views with RoMa" : "Matching synchronized views with UFM");
    } else {
        status_ = "Unable to start dense reconstruction. See the log.";
    }
}

namespace {
bool has_saved_dense_frames(const fs::path& manifest_path) {
    if (!read_regular_file(manifest_path))
        return false;
    std::ifstream in(manifest_path, std::ios::binary);
    if (blitz::json::starts_with_json(in)) {
        try {
            bool has_bin = false;
            const auto root = blitz::json::parse_stream(in, &has_bin);
            if (!has_bin || !root.is_object()) return false;
            const auto* df = root.find("dense_frames");
            return df && df->is_array() && !df->as_array().empty();
        } catch (...) {
            return false;
        }
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "# binary_payload")
            break;
        const auto pos = line.find_first_not_of(" \t");
        if (pos == std::string::npos)
            continue;
        if (line.compare(pos, 12, "dense_frame ") == 0 || line.compare(pos, 10, "raw_frame ") == 0)
            return true;
    }
    return false;
}
} // namespace

void Workspace::start_init_rebuild() {
    auto current = absolute(dataset_);
    auto source = (!prepared_dataset_.empty() && read_regular_file(prepared_dataset_))
        ? prepared_dataset_
        : (read_regular_file(current.parent_path() / L"dataset.json")
            ? (current.parent_path() / L"dataset.json")
            : (read_regular_file(current.parent_path() / L"dataset.blitzdata")
                ? (current.parent_path() / L"dataset.blitzdata")
                : current));
    const auto dense_source = saved_dense_archive(current.parent_path());
    if (dense_source.empty()) {
        status_ = "No dense reconstruction found beside the dataset. Run Dense reconstruction first.";
        return;
    }
    const auto interpreter = reconstruction_python(dense_.python,cli_.parent_path());
    if (interpreter.empty()) {
        status_ = "Python was not found. Choose a reconstruction Python environment or set BLITZ_PYTHON.";
        return;
    }
    const auto destination = current.parent_path() / L"init.bin";
    std::vector<std::wstring> args{
        L"reconstruct-dense", source.wstring(), destination.wstring(),
        L"--from-dense", dense_source.wstring(),
        L"--overwrite", L"1",
        L"--subframe-motion", init_position_only_ || dense_.motion == 2 ? L"static" : dense_.motion == 1 ? L"temporal-knn" : L"6dof",
        L"--frame-step", std::to_wstring(dense_.frame_step),
        L"--knn-after", L"0",
        L"--occupancy-retirement", init_occupancy_retirement_ ? L"1" : L"0",
        L"--voxel-multiplier", std::to_wstring(init_voxel_multiplier_),
        L"--dynamic-voxel-scale", std::to_wstring(init_dynamic_voxel_scale_),
        L"--static-voxel-scale", std::to_wstring(init_static_voxel_scale_),
        L"--max-trajectories", std::to_wstring(std::max(0, init_max_trajectories_)),
        L"--max-matches", std::to_wstring(blitz::reconstruction_defaults::max_matches_timed)
    };
    std::ostringstream settings_json;
    blitz::json::dump(settings_json, init_matching_.json_value());
    args.insert(args.end(), {L"--init-settings", wide(settings_json.str())});
    {
        std::error_code masks_error;
        if (mask_apply_init_ && !mask_folder_.empty() && fs::is_directory(mask_folder_, masks_error))
            args.insert(args.end(), {L"--mask-edits", mask_folder_.wstring()});
    }
    args.insert(args.end(), {L"--python", interpreter.wstring()});
    if (start_job(Stage::init, "Initialization", cli_, args)) {
        dense_dataset_ = destination;
        dense_source_ = source;
        rebuilding_init_ = true;
        status_ = "Rebuilding Init from dense reconstruction...";
    } else {
        status_ = "Unable to start Init rebuild. See the log.";
    }
}

void Workspace::start_knn_correction() {
    const auto current = absolute(dataset_);
    const auto parent = current.parent_path();
    const auto init_file = fresh_init_archive(parent);
    if (init_file.empty()) {
        status_ = !existing_init_archive(parent).empty()
            ? "Dense reconstruction is newer than init.bin. Rebuild Init first before building KNN-after correction."
            : "Run Init first before building the KNN-after correction.";
        return;
    }
    const auto dense_source = saved_dense_archive(parent);
    if (dense_source.empty()) {
        status_ = "No dense reconstruction found beside init.bin.";
        return;
    }
    const auto interpreter = reconstruction_python(dense_.python, cli_.parent_path());
    if (interpreter.empty()) {
        status_ = "Python was not found. Choose a reconstruction Python environment or set BLITZ_PYTHON.";
        return;
    }
    const auto destination = parent / L"init.knn.bin";
    const std::vector<std::wstring> args{
        L"apply-knn-correction", init_file.wstring(), dense_source.wstring(), destination.wstring(),
        L"--python", interpreter.wstring(),
    };
    if (start_job(Stage::init, "KNN-after correction", cli_, args)) {
        dense_.knn_after = true;
        autosave_project();
        status_ = "Computing non-destructive KNN-after velocity correction (init.knn.bin)...";
    } else {
        status_ = "Unable to start KNN-after correction. See the log.";
    }
}

void Workspace::start_preparation() {
    const auto source = absolute(capture_source_);
    const auto destination = prepared_dataset_;
    if (!read_regular_file(source) || (destination.extension() != L".json" && destination.extension() != L".blitzdata")) {
        status_ = "Choose a capture calibration and a dataset .json output file.";
        return;
    }
    std::error_code error;
    if (fs::exists(destination, error) || error || !fs::is_directory(destination.parent_path(), error)) {
        status_ = "Choose a new dataset file inside an existing folder.";
        return;
    }
    if ((trim_ && (!std::isfinite(clip_start_) || !std::isfinite(clip_end_) ||
                   clip_start_ < 0 || clip_end_ <= clip_start_)) ||
        (override_fps_ && (!std::isfinite(fps_) || fps_ <= 0)) ||
        (hold_out_ && holdout_ < 0)) {
        status_ = "Check the clip interval, frame rate, and camera index.";
        return;
    }
    const wchar_t* modes[] = {L"aligned", L"timecode", L"audio", L"manual", L"auto", L"visual"};
    const bool saved_alignment = sync_complete_ && sync_end_ > sync_start_ &&
                                 calibration_times_.size() == input_videos_.size() && input_videos_.size() >= 2;
    std::vector<std::wstring> args{L"prepare", source.wstring(), destination.wstring(), L"--sync",
                                   saved_alignment ? L"manual" : modes[sync_mode_]};
    if (saved_alignment) {
        // Each calibration time is the synchronized span midpoint in that camera's clock.
        const double midpoint = (sync_start_ + sync_end_) * .5;
        std::wostringstream offsets, start, end;
        offsets.imbue(std::locale::classic());
        start.imbue(std::locale::classic());
        end.imbue(std::locale::classic());
        offsets << std::setprecision(17);
        start << std::setprecision(17) << (trim_ ? clip_start_ : sync_start_);
        end << std::setprecision(17) << (trim_ ? clip_end_ : sync_end_);
        for (std::size_t i = 0; i < calibration_times_.size(); ++i) {
            if (i) offsets << L',';
            offsets << (i == 0 ? 0. : midpoint - calibration_times_[i]);
        }
        args.insert(args.end(), {L"--offsets", offsets.str(), L"--start", start.str(), L"--end", end.str()});
    } else {
        if (sync_mode_ == 3)
            args.insert(args.end(), {L"--offsets", format_manual_offsets()});
        if (trim_)
            args.insert(args.end(), {L"--start", precise_number(clip_start_), L"--end", precise_number(clip_end_)});
    }
    if (override_fps_)
        args.insert(args.end(), {L"--fps", std::to_wstring(fps_)});
    if (capture_resolution_index_ > 0)
        args.insert(args.end(), {L"--resolution-divisor", std::to_wstring(1 << capture_resolution_index_)});
    if (capture_png_)
        args.insert(args.end(), {L"--frame-format", L"png"});
    if (capture_clock_)
        args.insert(args.end(), {L"--capture-clock", L"1"});
    if (hold_out_)
        args.insert(args.end(), {L"--holdout", std::to_wstring(holdout_)});
    prepared_dataset_ = destination;
    preparing_ = start_job(Stage::reconstruction, "Camera reconstruction", cli_, args, true);
    status_ = preparing_ ? "Preparing synchronized capture" : "Unable to start capture preparation. See the log.";
}

void Workspace::choose_training_checkpoint() {
    const auto selected = dialog(window_, false, L"Training checkpoint", L"*.ckpt;*.blitzckpt", L"ckpt");
    if (selected.empty())
        return;
    std::ifstream input(selected, std::ios::binary);
    if (blitz::json::starts_with_json(input)) {
        try {
            bool has_payload = false;
            const auto hdr = blitz::json::parse_stream(input, &has_payload);
            if (!has_payload || !hdr.is_object() ||
                hdr.at("format").as_string_or() != "blitz_checkpoint" ||
                hdr.at("version").as_int_or(0) != 1) {
                status_ = "Unable to read this training checkpoint.";
                return;
            }
            const int steps = hdr.at("steps").as_int();
            const int cap = hdr.at("cap").as_int();
            const int divisor = hdr.at("resolution_divisor").as_int();
            const float ssim = static_cast<float>(hdr.at("ssim_weight").as_number());
            const int completed = hdr.at("completed").as_int();
            const bool clamped_projection = hdr.at("clamped_projection").as_bool();
            const int degree = hdr.at("sh_degree").as_int();
            const int start = hdr.at("sh_start").as_int();
            const bool extent_scaled_rates = hdr.at("extent_scaled_rates").as_bool();
            const bool saved_pruning = hdr.at("saved_pruning").as_bool();
            const int pruning = hdr.at("post_growth_pruning").as_int();
            const bool saved_geometry = hdr.at("saved_geometry").as_bool();
            const bool saved_ramp = hdr.at("saved_ramp").as_bool();
            if (pruning < 0 || pruning > 2 || degree < 1 || degree > blitz::max_sh_degree ||
                start < 0 || start > 100'000'000 || steps < 1 || cap < 1 ||
                divisor < 0 || !std::isfinite(ssim) || ssim < 0 || ssim > 1 ||
                completed < 0 || completed >= steps) {
                status_ = "Unable to read this training checkpoint.";
                return;
            }
            const int divisors[] = {0, 1, 2, 4, 8};
            const auto found = std::find(std::begin(divisors), std::end(divisors), divisor);
            resolution_index_ = saved_ramp ? spectral_ramp_resolution_index
                : found == std::end(divisors) ? 5 : int(found - std::begin(divisors));
            custom_resolution_ = divisor > 0 ? divisor : 1;
            steps_ = steps;
            cap_ = cap;
            ssim_weight_ = ssim;
            projection_mode_ = clamped_projection ? 2 : 1;
            extent_scaled_rates_ = extent_scaled_rates;
            post_growth_pruning_ = saved_pruning ? pruning : 0;
            depth_geometry_pruning_ = saved_geometry;
            sh_degree_ = start == 0 ? -1 : degree;
            initial_model_.clear();
            training_checkpoint_ = utf8(selected.wstring());
            save_checkpoint_ = true;
            status_ = "Checkpoint selected at iteration " + std::to_string(completed) + ".";
            return;
        } catch (...) {
            status_ = "Unable to read this training checkpoint.";
            return;
        }
    }
    char magic[8]{};
    std::uint64_t fingerprint{};
    int steps{}, cap{}, divisor{}, completed{};
    float ssim{};
    input.read(magic, sizeof(magic));
    input.read(reinterpret_cast<char*>(&fingerprint), sizeof(fingerprint));
    input.read(reinterpret_cast<char*>(&steps), sizeof(steps));
    input.read(reinterpret_cast<char*>(&cap), sizeof(cap));
    input.read(reinterpret_cast<char*>(&divisor), sizeof(divisor));
    input.read(reinterpret_cast<char*>(&ssim), sizeof(ssim));
    input.read(reinterpret_cast<char*>(&completed), sizeof(completed));
    const std::string_view version(magic, sizeof(magic));
    bool extent_scaled_rates = version == "BLITZCK6";
    const bool saved_ramp = version == "BLITZCK9" || version == "BLITZCKA";
    bool saved_geometry = version == "BLITZCK8";
    const bool saved_pruning = saved_ramp || saved_geometry || version == "BLITZCK7";
    const bool sh_schedule = saved_pruning || extent_scaled_rates || version == "BLITZCK5";
    bool clamped_projection = version == "BLITZCK3" || version == "BLITZCK4";
    std::uint32_t flags{};
    int start = 1;
    if (sh_schedule) {
        input.seekg(7*sizeof(std::uint64_t),std::ios::cur);
        input.read(reinterpret_cast<char*>(&flags),sizeof(flags));
        input.read(reinterpret_cast<char*>(&start),sizeof(start));
        clamped_projection = flags&2;
        if (saved_pruning)
            extent_scaled_rates = (flags&8) != 0;
        if (saved_ramp)
            saved_geometry = (flags&64) != 0;
    }
    const auto degree = checkpoint_sh_degree(flags);
    flags &= 127u;
    const auto pruning = saved_ramp ? (flags>>4)&3u : flags>>4;
    if (!input || (!sh_schedule && !clamped_projection && version != "BLITZCK1" && version != "BLITZCK2") ||
        (saved_pruning ? (pruning > 2 || (!saved_ramp && !saved_geometry && pruning == 0) ||
                         (saved_ramp && flags > 127)) : flags > 7) ||
        degree < 1 || start < 0 || start > 100'000'000 ||
        steps < 1 || cap < 1 || divisor < 0 ||
        !std::isfinite(ssim) || ssim < 0 || ssim > 1 || completed < 0 || completed >= steps) {
        status_ = "Unable to read this training checkpoint.";
        return;
    }
    const int divisors[] = {0, 1, 2, 4, 8};
    const auto found = std::find(std::begin(divisors), std::end(divisors), divisor);
    resolution_index_ = saved_ramp ? spectral_ramp_resolution_index
        : found == std::end(divisors) ? 5 : int(found - std::begin(divisors));
    custom_resolution_ = divisor > 0 ? divisor : 1;
    steps_ = steps;
    cap_ = cap;
    ssim_weight_ = ssim;
    projection_mode_ = clamped_projection ? 2 : 1;
    extent_scaled_rates_ = extent_scaled_rates;
    post_growth_pruning_ = saved_pruning ? int(pruning) : 0;
    depth_geometry_pruning_ = saved_geometry;
    sh_degree_ = start == 0 ? -1 : degree;
    initial_model_.clear();
    training_checkpoint_ = utf8(selected.wstring());
    save_checkpoint_ = true;
    status_ = "Checkpoint selected at iteration " + std::to_string(completed) + ".";
}

void Workspace::set_orbit_depths(const std::vector<blitz::Camera>& cameras) {
    camera_orbit_depths_.clear();
    camera_local_down_.clear();
    const auto down = blitz::rig_down_axis(cameras);
    rig_world_down_ = down;
    const bool have_cloud = gpu_viewer_ && gpu_viewer_->ready() &&
        gpu_viewer_->source().parent_path() == absolute(dataset_).parent_path();
    for (const auto& camera : cameras) {
        const auto* m = camera.world_to_camera;
        blitz::CameraAxis local{};
        for (int i = 0; i < 3; ++i)
            local[i] = m[4*i]*down[0] + m[4*i+1]*down[1] + m[4*i+2]*down[2];
        camera_local_down_.push_back(local);
        std::vector<double> depths;
        if (have_cloud) {
            const auto& center = gpu_viewer_->scene_center();
            const double depth = m[8]*center[0]+m[9]*center[1]+m[10]*center[2]+m[11];
            if (depth > 0.) depths.push_back(depth);
        }
        if (depths.empty()) {
            // Intersect this optical axis with the other cameras' optical axes in least squares.
            for (const auto& other : cameras) {
                const auto* n = other.world_to_camera;
                const double dot = m[8]*n[8]+m[9]*n[9]+m[10]*n[10];
                if (1.-dot*dot < .01) continue;
                double a = 0., b = 0.;
                for (int k=0; k<3; ++k) {
                    const double delta = m[k]*m[3]+m[4+k]*m[7]+m[8+k]*m[11]
                                       - n[k]*n[3]-n[4+k]*n[7]-n[8+k]*n[11];
                    a += delta*m[8+k];
                    b += delta*n[8+k];
                }
                const double depth = (a-dot*b)/(1.-dot*dot);
                if (depth > 0. && depth*dot-b > 0.) depths.push_back(depth);
            }
        }
        if (depths.empty()) {
            camera_orbit_depths_.push_back(0.);
        } else {
            auto mid = depths.begin()+depths.size()/2;
            std::nth_element(depths.begin(),mid,depths.end());
            camera_orbit_depths_.push_back(*mid);
        }
    }
    std::vector<double> valid_depths;
    for (double d : camera_orbit_depths_)
        if (d > 0.) valid_depths.push_back(d);
    double fallback_depth = 1.;
    if (!valid_depths.empty()) {
        auto mid = valid_depths.begin() + valid_depths.size() / 2;
        std::nth_element(valid_depths.begin(), mid, valid_depths.end());
        fallback_depth = *mid;
    } else if (cameras.size() >= 2) {
        double min_p[3] = {1e30, 1e30, 1e30}, max_p[3] = {-1e30, -1e30, -1e30};
        for (const auto& cam : cameras) {
            const auto* m = cam.world_to_camera;
            for (int k = 0; k < 3; ++k) {
                const double c = -(m[k]*m[3] + m[4+k]*m[7] + m[8+k]*m[11]);
                min_p[k] = std::min(min_p[k], c);
                max_p[k] = std::max(max_p[k], c);
            }
        }
        const double diag = std::sqrt((max_p[0]-min_p[0])*(max_p[0]-min_p[0]) +
                                      (max_p[1]-min_p[1])*(max_p[1]-min_p[1]) +
                                      (max_p[2]-min_p[2])*(max_p[2]-min_p[2]));
        if (std::isfinite(diag) && diag > 1.) fallback_depth = diag;
    }
    for (double& d : camera_orbit_depths_)
        if (d <= 0.) d = fallback_depth;
    if (view_ >= 0 && size_t(view_) < camera_orbit_depths_.size()) orbit_distance_ = camera_orbit_depths_[view_];
}

void Workspace::snap_scene_camera(int camera) {
    view_ = camera;
    free_view_ = false;
    scene_navigation_ = {};
    orbit_yaw_ = orbit_pitch_ = orbit_roll_ = 0.f;
    pan_x_ = pan_y_ = dolly_ = 0.;
    if (camera >= 0 && size_t(camera) < camera_orbit_depths_.size()) orbit_distance_ = camera_orbit_depths_[camera];
    live_dirty_ = true;
}

blitz::CameraAxis Workspace::active_camera_local_down() const {
    if (stage_ == Stage::render && previewing_edit_shot_ && !edit_.shots.empty()) {
        const auto& shot = edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
        if (!shot.keyframes.empty() || !shot.imported_poses.empty()) {
            try {
                const auto* scene = edit_.find_scene(shot.scene_id);
                if (scene) {
                    const fs::path base = project_.empty() ? fs::current_path() : project_.parent_path();
                    const auto evaluated = blitz::effects::evaluate_shot_frame(
                        edit_, shot, blitz::effects::resolve_capture_times(*scene, base),
                        double(playback_.time) * shot.duration,
                        edit_.output.width, edit_.output.height);
                    const auto* m = evaluated.camera.world_to_camera;
                    return {
                        m[0] * rig_world_down_[0] + m[1] * rig_world_down_[1] + m[2] * rig_world_down_[2],
                        m[4] * rig_world_down_[0] + m[5] * rig_world_down_[1] + m[6] * rig_world_down_[2],
                        m[8] * rig_world_down_[0] + m[9] * rig_world_down_[1] + m[10] * rig_world_down_[2]
                    };
                }
            } catch (...) {}
        }
    }
    return view_ >= 0 && size_t(view_) < camera_local_down_.size()
        ? camera_local_down_[view_] : blitz::CameraAxis{0.f, 1.f, 0.f};
}

void Workspace::apply_scene_orbit(float dyaw_deg, float dpitch_deg) {
    const float next_yaw = orbit_yaw_ + dyaw_deg;
    const float next_pitch = std::clamp(orbit_pitch_ + dpitch_deg, -1.45f * 57.2957795f, 1.45f * 57.2957795f);
    if (next_yaw == orbit_yaw_ && next_pitch == orbit_pitch_) return;
    if (pan_x_ != 0. || pan_y_ != 0. || dolly_ != 0.) {
        blitz::Camera base{};
        base.world_to_camera[0] = base.world_to_camera[5] = base.world_to_camera[10] = 1.f;
        const auto down = active_camera_local_down();
        const auto old_cam = blitz::roll_camera(
            blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_, 0., down), orbit_roll_);
        const auto new_cam = blitz::roll_camera(
            blitz::orbit_camera(base, next_yaw, next_pitch, 0., down), orbit_roll_);
        const double p[3] = {pan_x_, pan_y_, dolly_};
        double base_p[3]{};
        for (int j = 0; j < 3; ++j)
            base_p[j] = old_cam.world_to_camera[j] * p[0] +
                        old_cam.world_to_camera[4 + j] * p[1] +
                        old_cam.world_to_camera[8 + j] * p[2];
        pan_x_ = new_cam.world_to_camera[0] * base_p[0] +
                 new_cam.world_to_camera[1] * base_p[1] +
                 new_cam.world_to_camera[2] * base_p[2];
        pan_y_ = new_cam.world_to_camera[4] * base_p[0] +
                 new_cam.world_to_camera[5] * base_p[1] +
                 new_cam.world_to_camera[6] * base_p[2];
        dolly_ = new_cam.world_to_camera[8] * base_p[0] +
                 new_cam.world_to_camera[9] * base_p[1] +
                 new_cam.world_to_camera[10] * base_p[2];
    }
    orbit_yaw_ = next_yaw;
    orbit_pitch_ = next_pitch;
}

void Workspace::apply_scene_dolly(double forward) {
    if (forward == 0.) return;
    if (first_person_) {
        dolly_ += forward;
        return;
    }
    constexpr double min_orbit = 0.05;
    const double d_old = std::max(min_orbit, orbit_distance_);
    const double d_new = std::max(min_orbit, d_old - forward);
    const double delta_d = d_old - d_new;
    if (delta_d != 0.) {
        blitz::Camera base{};
        base.world_to_camera[0] = base.world_to_camera[5] = base.world_to_camera[10] = 1.f;
        const auto down = active_camera_local_down();
        const auto rot = blitz::roll_camera(
            blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_, 0., down), orbit_roll_);
        pan_x_ += double(rot.world_to_camera[2]) * delta_d;
        pan_y_ += double(rot.world_to_camera[6]) * delta_d;
        dolly_ += double(rot.world_to_camera[10]) * delta_d;
        orbit_distance_ = d_new;
    }
    const double remaining = forward - delta_d;
    if (remaining != 0.)
        dolly_ += remaining;
}

void Workspace::set_navigation_mode(bool first_person) {
    if (first_person_ == first_person) return;
    // Compensate for the change of pivot in the rotated camera's local axes.
    blitz::Camera base{};
    base.world_to_camera[0] = base.world_to_camera[5] = base.world_to_camera[10] = 1.f;
    const auto down = active_camera_local_down();
    const auto pivot = blitz::roll_camera(blitz::orbit_camera(base, orbit_yaw_, orbit_pitch_,
                                         std::max(0., orbit_distance_), down), orbit_roll_);
    const double sign = first_person ? -1. : 1.;
    pan_x_ += sign * pivot.world_to_camera[3];
    pan_y_ += sign * pivot.world_to_camera[7];
    dolly_ += sign * pivot.world_to_camera[11];
    first_person_ = first_person;
    live_dirty_ = true;
}

double Workspace::sampled_preview_time() const {
    if (preview_sample_fps_ < 0) {
        const SubframeTimeline grid{live_frame_count_, -preview_sample_fps_, live_camera_times_};
        return grid.at(grid.nearest(playback_.time));
    }
    const double intervals = playback_.duration * preview_sample_fps_;
    if (intervals <= 0. || playback_.time >= 1.f) return playback_.time;
    return std::min(1., std::round(playback_.time * intervals) / intervals);
}

bool Workspace::request_training_view(int camera) {
    if (camera < 0 || std::size_t(camera) >= training_camera_views_.size() || training_view_file_.empty())
        return false;
    auto pending = training_view_file_;
    pending += L".pending";
    std::ofstream stream(pending);
    stream << training_camera_views_[camera] << ' ' << sampled_preview_time() << ' ' << orbit_yaw_ << ' '
           << orbit_pitch_ << ' ' << rotation_distance() << ' ' << orbit_roll_ << ' ' << pan_x_ << ' ' << pan_y_ << ' ' << dolly_ << ' ' << preview_fov() << '\n';
    stream.close();
    if (!stream || !MoveFileExW(pending.c_str(), training_view_file_.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        remove_if_present(pending);
        status_ = "Unable to request this preview camera.";
        return false;
    }
    view_ = camera;
    return true;
}

void Workspace::start_training() {
    if (!stage_available(int(Stage::training))) {
        status_ = "Complete and review reconstruction before training.";
        return;
    }
    fs::path source = absolute(dataset_);
    auto output = absolute(output_);
    if (!read_regular_file(source)) {
        status_ = "Choose a calibrated dataset file.";
        return;
    }
    const auto source_parent = source.parent_path();
    if (source.filename() == L"init.bin" || source.filename() == L"init.blitzdata") {
        if (!archive_not_older_than(source, saved_dense_archive(source_parent))) {
            stage_ = Stage::init;
            status_ = "Dense reconstruction is newer than init.bin. Run Init before training.";
            return;
        }
    } else {
        if (const auto fresh_init = fresh_init_archive(source_parent); !fresh_init.empty()) {
            source = fresh_init;
        } else if (!existing_init_archive(source_parent).empty() || has_saved_dense_frames(source)) {
            stage_ = Stage::init;
            status_ = "Dense reconstruction was updated. Run Init to rebuild trajectories before training.";
            return;
        }
    }
    const int effective_steps = resolved_training_steps();
    if (output.empty() || effective_steps < 1 || cap_ < 1 ||
        !std::isfinite(ssim_weight_) || ssim_weight_ < 0 || ssim_weight_ > 1 ||
        resolution_index_ < 0 || resolution_index_ > spectral_ramp_resolution_index ||
        (resolution_index_ == 5 && custom_resolution_ < 1) ||
        (save_checkpoint_ && (!std::isfinite(checkpoint_minutes_) || checkpoint_minutes_ < 0 ||
                             checkpoint_minutes_ > 1'000'000))) {
        status_ = "Check the output folder and training settings.";
        return;
    }
    if (!training_checkpoint_.empty() && !initial_model_.empty()) {
        status_ = "Choose either an initial scene or a training checkpoint.";
        return;
    }
    const auto checkpoint = absolute(training_checkpoint_);
    if (!training_checkpoint_.empty() && !read_regular_file(checkpoint)) {
        status_ = "Choose an existing training checkpoint.";
        return;
    }
    const auto initial = absolute(initial_model_);
    if (!initial_model_.empty() && !read_regular_file(initial)) {
        status_ = "Choose an existing initial scene.";
        return;
    }
    if (color_correction_ && color_auto_select_) {
        if (!training_checkpoint_.empty()) {
            status_ = "Automatic color selection cannot resume a training checkpoint.";
            return;
        }
        std::ifstream manifest(source, std::ios::binary);
        std::vector<float> held_out_times;
        bool saved_gains = false;
        if (blitz::json::starts_with_json(manifest)) {
            try {
                bool has_bin = false;
                const auto root = blitz::json::parse_stream(manifest, &has_bin);
                if (root.is_object()) {
                    if (const auto* cg = root.find("camera_gains"); cg && cg->is_array() && !cg->as_array().empty())
                        saved_gains = true;
                    if (const auto* views_val = root.find("views"); views_val && views_val->is_array()) {
                        for (const auto& v : views_val->as_array()) {
                            if (!v.is_object()) continue;
                            if (v.find("camera_gain") && v.at("camera_gain").is_array())
                                saved_gains = true;
                            const auto* ho = v.find("held_out");
                            const bool held = ho ? (ho->is_bool() ? ho->as_bool() : ho->as_int_or(0) != 0) : false;
                            if (held && v.find("time"))
                                held_out_times.push_back(static_cast<float>(v.at("time").as_number_or(0.0)));
                        }
                    }
                }
            } catch (...) {}
        } else {
            std::string line;
            while (std::getline(manifest,line)) {
                if (line == "# binary_payload" || line == "# binary_payload\r") break;
                std::istringstream row(line);
                std::string kind;
                row >> kind;
                if (kind == "view") {
                    std::string path;
                    float time{};
                    int held{};
                    if (row >> std::quoted(path) >> time >> held && held == 1) {
                        held_out_times.push_back(time);
                    }
                } else if (kind == "camera_gain") saved_gains = true;
            }
        }
        std::sort(held_out_times.begin(),held_out_times.end());
        held_out_times.erase(std::unique(held_out_times.begin(),held_out_times.end()),held_out_times.end());
        if (saved_gains || held_out_times.size() < 20) {
            status_ = saved_gains ? "Automatic color selection needs a dataset without saved camera gains." :
                                    "Automatic color selection needs at least 20 held-out timestamps.";
            return;
        }
    }
    std::error_code error;
    if (!fs::is_directory(output.parent_path(), error) || error) {
        status_ = "Choose an output folder inside an existing folder.";
        return;
    }
    if (!reserve_training_output(output, status_))
        return;
    const auto name = L".blitz-control-" + std::to_wstring(GetCurrentProcessId()) +
                      L"-" + std::to_wstring(GetTickCount64()) + L".txt";
    control_file_ = output.parent_path() / name;
    training_view_file_ = control_file_;
    training_view_file_ += L".view";
    stop_live_preview();
    training_camera_views_.clear();
    try {
        const auto capture = blitz::load_capture_views(source);
        std::set<std::array<float, 12>> camera_poses;
        for (std::size_t i = 0; i < capture.views.size(); ++i) {
            std::array<float, 12> pose;
            std::copy_n(capture.views[i].camera.world_to_camera, pose.size(), pose.begin());
            if (camera_poses.insert(pose).second)
                training_camera_views_.push_back(i);
        }
        std::vector<blitz::Camera> rig;
        for (auto index : training_camera_views_) rig.push_back(capture.views[index].camera);
        view_ = 0;
        set_orbit_depths(rig);
        live_camera_times_.clear();
        for (size_t i=0; i<capture.views.size(); ++i)
            if (std::equal(capture.views[i].camera.world_to_camera,capture.views[i].camera.world_to_camera+12,
                           capture.views[training_camera_views_.front()].camera.world_to_camera))
                live_camera_times_.push_back(capture.views[i].time);
        std::sort(live_camera_times_.begin(),live_camera_times_.end());
        live_frame_count_ = std::max(1,int(live_camera_times_.size()));
        const double frames = live_frame_count_;
        playback_.duration = std::max(.1, (frames-1.) / std::max(1.,video_fps_));
    } catch (const std::exception&) {
        // The trainer reports any invalid dataset with its normal startup diagnostics.
    }
    snap_scene_camera(0);
    if (!training_camera_views_.empty())
        request_training_view(view_);
    const auto args = training_arguments(source,output,false);
    training_ = start_job(Stage::training, "Training", cli_, args);
    if (training_ && !edit_.scenes.empty()) {
        auto& primary = edit_.scenes.front();
        primary.path.clear();
        primary.cameras_path.clear();
        primary.capture_times_file.clear();
        primary.backend = blitz::effects::SceneBackend::auto_detect;
    }
    discard_training_ = false;
    paused_ = stopping_ = false;
    live_preview_loaded_ = false;
    live_preview_time_ = {};
    preview_.reset();
    scene_render_displayed_ = false;
    showing_comparison_ = false;
    preview_file_ = output / "preview.ppm";
    status_ = training_ ? "Preparing training" : "Unable to start training. See the log.";
    if (training_) {
        active_training_output_ = output;
        autosave_project();
    } else {
        remove_if_present(training_view_file_);
        training_view_file_.clear();
    }
}

std::vector<std::wstring> Workspace::training_arguments(const fs::path& source, const fs::path& output,
                                                      bool partition) const {
    std::vector<std::wstring> args{L"train", source.wstring(), output.wstring(), L"--steps",
                                   std::to_wstring(steps_), L"--cap", std::to_wstring(cap_),
                                   L"--ssim", std::to_wstring(ssim_weight_)};
    if (dense_.knn_after && !init_position_only_ && dense_.motion == 0) {
        const auto knn_sidecar = fresh_knn_sidecar(source);
        if (!knn_sidecar.empty())
            args.insert(args.end(), {L"--knn-correction", knn_sidecar.wstring()});
    }
    const bool splatting = training_renderer_index_ == 0;
    if (training_renderer_index_) {
        args.insert(args.end(),{L"--renderer",render_modes[training_renderer_index_]});
        if (training_renderer_index_ >= 2) {
            if (ray_core_size_)
                args.insert(args.end(),{L"--core-size",std::to_wstring(ray_core_size_)});
            args.insert(args.end(),{L"--core-size-ramp",ray_core_ramp_ ? L"1" : L"0"});
        }
    }
    if (training_renderer_index_ == 4 && (core_distortion_ || core_color_variance_ ||
                                          ellipsoid_opacity_regularizer_ || ellipsoid_scale_regularizer_))
        args.insert(args.end(),{L"--core-distortion-reg",std::to_wstring(core_distortion_),
                                L"--core-color-variance-reg",std::to_wstring(core_color_variance_),
                                L"--core-reg-interval",std::to_wstring(core_reg_interval_),
                                L"--ellipsoid-opacity-reg",std::to_wstring(ellipsoid_opacity_regularizer_),
                                L"--ellipsoid-scale-reg",std::to_wstring(ellipsoid_scale_regularizer_)});
    if (!partition)
        args.insert(args.end(), {L"--control", control_file_.wstring(), L"--preview-interval", L"2"});
    std::error_code masks_error;
    if (mask_apply_train_ && !mask_folder_.empty() && fs::is_directory(mask_folder_,masks_error))
        args.insert(args.end(), {L"--mask-edits", mask_folder_.wstring()});
    if (resolution_index_ == spectral_ramp_resolution_index) {
        args.insert(args.end(), {L"--spectral-resolution-ramp", L"1",
                                 L"--ramp-fraction", std::to_wstring(ramp_fraction_)});
        if (ramp_start_divisor_ >= 2)
            args.insert(args.end(), {L"--ramp-start-divisor", std::to_wstring(ramp_start_divisor_)});
    } else if (resolution_index_ > 0) {
        const int divisor = resolution_index_ == 5 ? custom_resolution_ : 1 << (resolution_index_ - 1);
        args.insert(args.end(), {L"--spectral-resolution-ramp", L"0",
                                 L"--resolution-divisor", std::to_wstring(divisor)});
    } else {
        args.insert(args.end(), {L"--spectral-resolution-ramp", L"0",
                                 L"--ramp-fraction", std::to_wstring(ramp_fraction_)});
        if (ramp_start_divisor_ >= 2)
            args.insert(args.end(), {L"--ramp-start-divisor", std::to_wstring(ramp_start_divisor_)});
    }
    args.insert(args.end(), {L"--densify-schedule", quadratic_growth_ ? L"quadratic" : L"fixed"});
    args.insert(args.end(), {L"--densify-from", std::to_wstring(std::max(1, densify_from_)),
                             L"--densify-fraction", std::to_wstring(densify_fraction_)});
    if (!quadratic_growth_)
        args.insert(args.end(), {L"--densify-growth", std::to_wstring(densify_growth_)});
    if (!partition && !training_checkpoint_.empty())
        args.insert(args.end(), {L"--resume-checkpoint", absolute(training_checkpoint_).wstring()});
    if (near_camera_pruning_)
        args.insert(args.end(), {L"--near-camera-pruning", L"1"});
    const wchar_t* temporal_nyquist_mode_arg = temporal_nyquist_mode_ == 1 ? L"min-gap" :
                                               temporal_nyquist_mode_ == 2 ? L"median-interval" :
                                               temporal_nyquist_mode_ == 3 ? L"1-frame" : L"max-gap";
    args.insert(args.end(), {L"--temporal-nyquist", temporal_nyquist_ ? L"1" : L"0",
                             L"--temporal-nyquist-mode", temporal_nyquist_mode_arg,
                             L"--temporal-nyquist-scale", std::to_wstring(temporal_nyquist_scale_),
                             L"--spatial-nyquist", spatial_nyquist_ ? L"1" : L"0",
                             L"--spatial-nyquist-scale", std::to_wstring(spatial_nyquist_scale_),
                             L"--velocity-constraints", velocity_constraints_ ? L"1" : L"0",
                             L"--rate-schedule", extent_scaled_rates_ ? L"extent-scaled" : L"legacy",
                             L"--color-correction", color_correction_ ? (color_auto_select_ ? L"auto" : L"1") : L"0",
                             L"--population-recycling", population_recycling_ ? L"1" : L"0",
                             L"--gpu-split-selection", (population_recycling_ && gpu_split_selection_) ? L"1" : L"0",
                             L"--quantize-sh", quantize_sh_ ? L"1" : L"0",
                             L"--compress-scene", compress_scene_ ? L"1" : L"0"});
    if (offload_adam_) {
        args.insert(args.end(), {L"--offload-adam", L"1"});
        if (adam_cache_mib_)
            args.insert(args.end(), {L"--adam-cache-mib", std::to_wstring(adam_cache_mib_)});
    }
    if (offload_gaussians_)
        args.insert(args.end(), {L"--offload-gaussians", L"1"});
    if (temporal_window_)
        args.insert(args.end(), {L"--temporal-window", std::to_wstring(temporal_window_)});
    if (temporal_capture_groups_ && (temporal_window_ || offload_gaussians_ || (offload_adam_ && adam_cache_mib_)))
        args.insert(args.end(), {L"--window-grouping", L"exposure"});
    if (spatial_antialiasing_)
        args.insert(args.end(), {L"--spatial-antialiasing", L"1"});
    if (projection_mode_) {
        args.insert(args.end(), {L"--projection", projection_mode_ == 2 ? L"clamped" : L"legacy"});
    } else if (partition || (initial_model_.empty() && training_checkpoint_.empty())) {
        args.insert(args.end(), {L"--projection", L"clamped"});
    }
    if (sh_degree_ >= 0 && training_checkpoint_.empty())
        args.insert(args.end(), {L"--sh-schedule", L"resolution-ramp"});
    if (sh_degree_)
        args.insert(args.end(), {L"--sh-degree", std::to_wstring(std::max(0, sh_degree_))});
    if (ppisp_)
        args.insert(args.end(), {L"--ppisp-train", L"1"});
    if (!population_recycling_ && screen_densification_)
        args.insert(args.end(), {L"--screen-densification", L"1"});
    if (observation_clock_)
        args.insert(args.end(), {L"--observation-clock", L"1"});
    args.insert(args.end(), {L"--anisotropy-weight",std::to_wstring(anisotropy_weight_),
                             L"--erank-weight",std::to_wstring(effective_rank_weight_),
                             L"--shape-warmup",std::to_wstring(shape_warmup_)});
    if (splatting && (depth_supervision_ || visibility_supervision_ || normal_supervision_))
        args.insert(args.end(), {L"--depth-supervision",std::to_wstring(depth_supervision_),
                                 L"--visibility-supervision",std::to_wstring(visibility_supervision_),
                                 L"--normal-supervision",std::to_wstring(normal_supervision_),
                                 L"--normal-mode",normal_mode_ ? L"gaussian" : L"depth"});
    args.insert(args.end(), {L"--depth-distortion-reg",std::to_wstring(depth_distortion_),
                             L"--rgb-distortion-reg",std::to_wstring(rgb_distortion_),
                             L"--distortion-reg-warmup",std::to_wstring(distortion_warmup_)});
    if (splatting && normal_distortion_)
        args.insert(args.end(), {L"--normal-consistency-weight",std::to_wstring(normal_distortion_)});
    if (depth_geometry_pruning_)
        args.insert(args.end(), {L"--depth-geometry-pruning",L"1"});
    args.insert(args.end(), {L"--post-growth-pruning",
                             post_growth_pruning_ == 2 ? L"online" : (splatting && post_growth_pruning_ == 1 ? L"sweep" : L"off")});
    if (splatting && validated_prune_interval_ > 0)
        args.insert(args.end(), {L"--validated-prune-interval",std::to_wstring(validated_prune_interval_)});
    args.insert(args.end(), {L"--opacity-prune-period",std::to_wstring(opacity_prune_period_)});
    if (splatting && (gaussian_dropout_ || sh_dropout_))
        args.insert(args.end(), {L"--gaussian-dropout",std::to_wstring(gaussian_dropout_),
                                L"--sh-dropout",std::to_wstring(sh_dropout_),
                                L"--dropout-steps",std::to_wstring(dropout_steps_)});
    if (export_pruning_ == 1)
        args.insert(args.end(), {L"--aggressive-export-pruning", L"1"});
    else if (splatting && export_pruning_ == 2)
        args.insert(args.end(), {L"--validated-export-pruning", L"1"});
    else if (splatting && export_pruning_ == 3)
        args.insert(args.end(), {L"--sensitivity-export-pruning", L"0.1"});
    if (partition || training_checkpoint_.empty())
        args.insert(args.end(), {L"--bf16-sh", bf16_sh_ ? L"1" : L"0"});
    if (partition || training_checkpoint_.empty())
        args.insert(args.end(), {L"--adaptive-init", adaptive_init_ ? L"1" : L"0"});
    if (normal_thickness_ > 0)
        args.insert(args.end(), {L"--normal-thickness", std::to_wstring(normal_thickness_)});
    args.insert(args.end(), {L"--motion-spawning", motion_spawning_ ? L"1" : L"0"});
    spawning_settings_.append(args, motion_spawning_);
    if (motion_spawning_) {
        args.insert(args.end(), {L"--spawning-fraction", std::to_wstring(spawning_fraction_),
                                 L"--spawning-rounds", std::to_wstring(spawning_rounds_),
                                 L"--spawning-budget", spawning_budget_mode_ == 1 ? L"per-timestamp" : L"divided",
                                 L"--spawning-timestamp-fraction", std::to_wstring(spawning_timestamp_fraction_),
                                 L"--neighbor-motion-score", neighbor_motion_score_ ? L"1" : L"0"});
    }
    if (save_checkpoint_) {
        args.insert(args.end(), {L"--write-checkpoint", L"1"});
        if (checkpoint_minutes_ > 0)
            args.insert(args.end(), {L"--checkpoint-interval", std::to_wstring(checkpoint_minutes_ * 60)});
    }
    if (!partition && !initial_model_.empty())
        args.insert(args.end(), {L"--initial-model", absolute(initial_model_).wstring()});
    return args;
}

std::vector<blitz::CameraSample> Workspace::export_camera_track() {
    const auto source = preview_path_.empty() ? saved_cameras_file(absolute(output_)) : preview_path_;
    const auto samples = blitz::load_cameras(source);
    const int hint = int(input_from_frames_ ? frame_selected_folders_.size() : input_videos_.size());
    const int group = preview_path_.empty() ? render_camera_group(source,hint,int(samples.size())) : 1;
    const auto down = blitz::rig_down_axis(samples);
    std::vector<blitz::CameraSample> track;
    for (size_t i=std::clamp(view_,0,group-1); i<samples.size(); i+=group) {
        auto sample = samples[i];
        sample.camera = blitz::move_camera(blitz::roll_camera(blitz::orbit_camera(
            sample.camera,orbit_yaw_,orbit_pitch_,rotation_distance(),down),orbit_roll_),pan_x_,pan_y_,dolly_);
        blitz::set_vertical_fov(sample.camera,preview_fov());
        track.push_back(sample);
    }
    if (track.empty()) throw std::runtime_error("No saved camera is available for this view.");
    return track;
}

void Workspace::start_rendering() {
    auto source = saved_cameras_file(absolute(output_));
    if (output_.empty() || !read_regular_file(source))
        source = absolute(dataset_);
    const auto model = render_scene_path();
    if (output_.empty() || !read_regular_file(source) || !read_regular_file(model)) {
        status_ = "Choose the original calibrated input and a folder containing scene.ply.";
        return;
    }
    const auto selected = image_format_ == 0
        ? dialog(window_, true, L"PNG image", L"*.png", L"png")
        : dialog(window_, true, L"JPEG image", L"*.jpg;*.jpeg", L"jpg");
    if (selected.empty())
        return;
    auto ext = selected.extension().wstring();
    std::transform(ext.begin(),ext.end(),ext.begin(),::towlower);
    if ((image_format_ == 0 && ext != L".png") || (image_format_ == 1 && ext != L".jpg" && ext != L".jpeg")) {
        status_ = "Choose a filename matching the selected image format.";
        return;
    }
    if (!preview_path_.empty()) source = preview_path_;

    preview_file_ = selected;
    scene_render_displayed_ = false;
    const int total = count_views(source);
    const int hint = int(input_from_frames_ ? frame_selected_folders_.size() : input_videos_.size());
    const int group = source == preview_path_ ? 1 : render_camera_group(source,hint,total);
    const int selected_view = camera_view_at_time(view_,playback_.time,group,total,
                                                 camera_frame_times(source,group));
    const bool started = start_job(Stage::render, "Image render", cli_, {L"render", source.wstring(), model.wstring(), selected.wstring(),
                                               L"--view", std::to_wstring(selected_view),
                                               L"--time", std::to_wstring(playback_.time),
                                               L"--yaw", std::to_wstring(orbit_yaw_),
                                               L"--pitch", std::to_wstring(orbit_pitch_),
                                               L"--roll", std::to_wstring(orbit_roll_),
                                               L"--orbit-distance", std::to_wstring(rotation_distance()),
                                               L"--pan-x", std::to_wstring(pan_x_),
                                               L"--pan-y", std::to_wstring(pan_y_),
                                               L"--dolly", std::to_wstring(dolly_),
                                               L"--fov", std::to_wstring(preview_fov()), L"--renderer", render_modes[renderer_index_]});
    status_ = started ? "Rendering" : "Unable to start rendering. See the log.";
}

void Workspace::start_scene_preview() {
    if (live_preview_) {
        live_dirty_ = true;
        return;
    }
    auto source = saved_cameras_file(absolute(output_));
    if (output_.empty() || !read_regular_file(source))
        source = absolute(dataset_);
    const auto model = render_scene_path();
    if (output_.empty() || !read_regular_file(source) || !read_regular_file(model)) {
        status_ = "Choose a trained scene and its cameras.";
        return;
    }
    if (view_ < 0 || !std::isfinite(playback_.time) || playback_.time < 0.f || playback_.time > 1.f ||
        !std::isfinite(orbit_distance_) || orbit_distance_ <= 0) {
        status_ = "Choose a valid camera, scene time, and orbit distance.";
        return;
    }
    wchar_t directory[MAX_PATH]{}, filename[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"blz", 0, filename)) {
        status_ = "Unable to create a temporary preview.";
        return;
    }
    scene_preview_file_ = filename;
    const int total = count_views(source);
    const int hint = int(input_from_frames_ ? frame_selected_folders_.size() : input_videos_.size());
    const int group = render_camera_group(source,hint,total);
    const int selected_view = camera_view_at_time(view_,playback_.time,group,total,
                                                 camera_frame_times(source,group));
    if (start_job(Stage::render, "Scene preview", cli_, {L"render", source.wstring(), model.wstring(), scene_preview_file_.wstring(),
                              L"--view", std::to_wstring(selected_view), L"--time", std::to_wstring(playback_.time),
                              L"--yaw", std::to_wstring(orbit_yaw_), L"--pitch", std::to_wstring(orbit_pitch_),
                              L"--roll", std::to_wstring(orbit_roll_),
                              L"--orbit-distance", std::to_wstring(rotation_distance()),
                              L"--pan-x", std::to_wstring(pan_x_), L"--pan-y", std::to_wstring(pan_y_),
                              L"--dolly", std::to_wstring(dolly_), L"--fov", std::to_wstring(preview_fov()),
                              L"--renderer", render_modes[renderer_index_]})) {
        rendering_preview_ = true;
        scene_render_displayed_ = false;
        showing_comparison_ = false;
        status_ = "Rendering scene preview";
    } else {
        remove_if_present(scene_preview_file_);
        scene_preview_file_.clear();
        status_ = "Unable to start scene preview. See the log.";
    }
}

void Workspace::start_live_preview() {
    ensure_edit_synced();
    const auto model = active_edit_scene_path();
    const std::wstring cam_arg = !preview_path_.empty() ? preview_path_.wstring() : active_edit_cameras_arg();
    if (model.empty() || !read_regular_file(model) || cam_arg.empty() || process_.running()) {
        status_ = "Live preview needs a trained scene and available cameras.";
        return;
    }
    if (view_ < 0 || !std::isfinite(playback_.time) || playback_.time < 0 || playback_.time > 1 ||
        !std::isfinite(orbit_distance_) || orbit_distance_ <= 0) {
        status_ = "Choose a valid camera, time, and orbit distance.";
        return;
    }
    const auto edit_py = edit_.runtime.python.empty() ? fs::path{} : fs::path(wide(edit_.runtime.python));
    if (!render_session_.start_edit(cli_, cam_arg, model, active_edit_backend_arg(), edit_py)) {
        status_ = "Unable to start live preview: " + render_session_.error();
        return;
    }
    sync_live_optics_session();
    const fs::path source = (cam_arg == L"-") ? fs::path{} : fs::path(cam_arg);
    const int count = source.empty() ? 0 : count_views(source);
    if (previewing_edit_shot_ && count > 0) {
        const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
        live_camera_count_ = 1;
        live_frame_count_ = std::max(2, blitz::effects::shot_frame_count(shot, edit_.output.fps));
        live_total_views_ = count;
        live_camera_times_.clear();
        for (int i = 0; i < live_frame_count_; ++i)
            live_camera_times_.push_back(float(i) / float(live_frame_count_ - 1));
        playback_.duration = std::max(0.01, shot.duration);
    } else
    if (count > 0) {
        const int hint = int(input_from_frames_ ? frame_selected_folders_.size() : input_videos_.size());
        live_camera_count_ = preview_path_.empty() ? render_camera_group(source,hint,count) : 1;
        live_frame_count_ = std::max(1,count/live_camera_count_);
        live_total_views_ = count;
        live_camera_times_ = camera_frame_times(source,live_camera_count_);
        const bool cam_file = blitz::is_camera_file(source);
        live_rig_view_indices_.clear();
        std::vector<blitz::Camera> rig;
        auto collect = [&](const auto& samples) {
            std::set<std::array<float, 12>> seen_poses;
            for (std::size_t idx = 0; idx < samples.size(); ++idx) {
                const auto& sample = samples[idx];
                std::array<float, 12> pose;
                std::copy_n(sample.camera.world_to_camera, pose.size(), pose.begin());
                if (seen_poses.insert(pose).second) {
                    rig.push_back(sample.camera);
                    live_rig_view_indices_.push_back(int(idx));
                }
            }
            if (rig.empty() && !samples.empty()) {
                rig.push_back(samples.front().camera);
                live_rig_view_indices_.push_back(0);
            }
        };
        try {
            if (cam_file) collect(blitz::load_cameras(source));
            else collect(blitz::load_capture_views(source).views);
            if (!rig.empty() && preview_path_.empty()) {
                live_camera_count_ = int(rig.size());
                live_frame_count_ = std::max(1, count / live_camera_count_);
                render_rig_cameras_ = rig;
                render_rig_group_ = int(render_rig_cameras_.size());
                render_down_ = blitz::rig_down_axis(render_rig_cameras_);
            }
            if (cam_file && live_camera_count_ > 0) view_ %= live_camera_count_;
            set_orbit_depths(rig);
        } catch (...) {}
        playback_.duration = std::max(.1,(double(std::max(2,live_frame_count_))-1)/std::max(1.,edit_.output.fps));
    } else {
        live_camera_count_ = 1;
        const double dur = edit_.shots.empty() ? 3.0 : std::max(0.1, edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)].duration);
        live_frame_count_ = std::max(2, int(std::lround(dur * std::max(1.0, edit_.output.fps))));
        live_total_views_ = 1;
        live_camera_times_.clear();
        view_ = 0;
        if (camera_orbit_depths_.empty()) {
            camera_orbit_depths_ = {2.5};
            orbit_distance_ = 2.5;
        }
        playback_.duration = dur;
    }
    live_preview_ = live_dirty_ = true;
    playback_.playing = false;
    playback_.set_playing(false,GetTickCount64()/1000.);
    start_live_audio();
    showing_comparison_ = false;
    status_ = "Loading live scene preview";
}

void Workspace::stop_live_preview() {
    stop_live_audio();
    render_session_.stop();
    const bool was_edit_preview = previewing_edit_shot_;
    previewing_edit_shot_ = false;
    if (!preview_path_.empty()) {
        remove_if_present(preview_path_);
        preview_path_.clear();
        const auto& saved = before_path_preview_;
        snap_scene_camera(saved.camera);
        free_view_ = saved.free;
        first_person_ = saved.first_person;
        orbit_yaw_ = saved.yaw;
        orbit_pitch_ = saved.pitch;
        orbit_roll_ = saved.roll;
        free_fov_ = saved.fov;
        orbit_distance_ = saved.distance;
        pan_x_ = saved.x;
        pan_y_ = saved.y;
        dolly_ = saved.dolly;
    } else if (was_edit_preview) {
        const auto& saved = before_path_preview_;
        snap_scene_camera(saved.camera);
        free_view_ = saved.free;
        first_person_ = saved.first_person;
        orbit_yaw_ = saved.yaw;
        orbit_pitch_ = saved.pitch;
        orbit_roll_ = saved.roll;
        free_fov_ = saved.fov;
        orbit_distance_ = saved.distance;
        pan_x_ = saved.x;
        pan_y_ = saved.y;
        dolly_ = saved.dolly;
    }
    live_preview_ = live_dirty_ = playback_.playing = false;
    live_camera_times_.clear();
    live_rig_view_indices_.clear();
    live_total_views_ = 0;
}

void Workspace::start_live_audio() {
    live_audio_.set_rate(playback_.rate);
    if (!live_audio_sync_ || prepared_dataset_.empty()) return;
    const auto prepared = absolute(prepared_dataset_);
    live_audio_source_ = prepared.parent_path()/(prepared.stem().wstring()+L".frames")/L"source_audio.m4a";
    if (!read_regular_file(live_audio_source_)) {
        live_audio_source_.clear();
        return;
    }
    live_audio_wav_ = live_audio_source_.parent_path()/L"source_audio.wav";
    std::error_code error;
    if (read_regular_file(live_audio_wav_) &&
        fs::last_write_time(live_audio_wav_,error) >= fs::last_write_time(live_audio_source_,error) && !error) {
        if (live_audio_.open(live_audio_wav_)) {
            if (preview_path_.empty()) playback_.duration = live_audio_.duration();
            live_audio_.seek(playback_.time*playback_.duration);
            if (playback_.playing && !live_audio_muted_) live_audio_.play(playback_.time*playback_.duration);
        } else status_ = "Live audio unavailable: " + live_audio_.error();
        return;
    }
    const auto ffmpeg = find_program(L"ffmpeg.exe");
    if (ffmpeg.empty()) {
        status_ = "Live audio needs FFmpeg on PATH.";
        return;
    }
    live_audio_pending_ = live_audio_source_.parent_path()/
        (L"source_audio-"+std::to_wstring(GetCurrentProcessId())+L".pending.wav");
    remove_if_present(live_audio_pending_);
    if (!audio_decode_.start(ffmpeg,{L"-v",L"error",L"-nostdin",L"-y",L"-i",
        live_audio_source_.wstring(),L"-vn",L"-ac",L"2",L"-ar",L"48000",
        L"-c:a",L"pcm_s16le",L"-f",L"wav",live_audio_pending_.wstring()}))
        status_ = "Unable to decode live audio: " + audio_decode_.log();
}

void Workspace::stop_live_audio() {
    live_audio_.close();
    audio_decode_.stop();
    for (int i=0;i<100 && audio_decode_.running();++i) {
        audio_decode_.poll();
        if (audio_decode_.running()) Sleep(10);
    }
    remove_if_present(live_audio_pending_);
    live_audio_pending_.clear();
    live_audio_source_.clear();
    live_audio_wav_.clear();
}

void Workspace::set_scene_playing(bool playing) {
    playback_.set_playing(playing,GetTickCount64()/1000.);
    if (!playing) live_audio_.pause();
    else if (!live_audio_muted_ && live_audio_.ready()) live_audio_.play(playback_.time*playback_.duration);
}

void Workspace::poll_live_audio() {
    if (audio_decode_.poll()) {
        if (audio_decode_.exit_code() == 0 && read_regular_file(live_audio_pending_) &&
            MoveFileExW(live_audio_pending_.c_str(),live_audio_wav_.c_str(),MOVEFILE_REPLACE_EXISTING) &&
            live_audio_.open(live_audio_wav_)) {
            if (preview_path_.empty()) playback_.duration = live_audio_.duration();
            if (playback_.playing && !live_audio_muted_) live_audio_.play(playback_.time*playback_.duration);
            else live_audio_.seek(playback_.time*playback_.duration);
        } else {
            status_ = "Live audio unavailable. Check FFmpeg and the prepared audio.";
        }
        remove_if_present(live_audio_pending_);
        live_audio_pending_.clear();
    }
    if (live_audio_.ready() && playback_.playing && !live_audio_muted_) {
        const double now = GetTickCount64()/1000.;
        if (now-live_audio_check_clock_ >= .5) {
            live_audio_check_clock_ = now;
            const auto position = live_audio_.position();
            const double expected = playback_.time*playback_.duration;
            if (!live_audio_.playing() || !position || std::abs(*position-expected) > .2)
                live_audio_.play(expected);
        }
    }
}

void Workspace::start_video_export() {
    const auto run = absolute(output_);
    const auto model = render_scene_path();
    auto cameras = saved_cameras_file(run);
    if (output_.empty() || !read_regular_file(model) || !read_regular_file(cameras) ||
        !std::isfinite(video_fps_) || video_fps_ <= 0) {
        status_ = "Video export needs a trained scene, a camera sequence, and a valid frame rate.";
        return;
    }
    const auto selected = dialog(window_, true, L"MP4 video", L"*.mp4", L"mp4");
    if (selected.empty())
        return;
    std::error_code error;
    if (fs::exists(selected, error) || error) {
        status_ = "Choose a new MP4 file.";
        return;
    }
    const auto scratch = fs::temp_directory_path(error);
    if (error) {
        status_ = "Unable to access a temporary folder for video frames.";
        return;
    }
    const auto name = L"blitz-video-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                      std::to_wstring(GetTickCount64());
    video_frames_ = scratch / name;
    if (fs::exists(video_frames_, error) || error) {
        status_ = "Unable to reserve a new folder for video frames.";
        return;
    }
    video_audio_export_source_.clear();
    video_audio_export_start_ = 0;
    if (export_camera_audio_ && !prepared_dataset_.empty()) {
        const auto prepared = absolute(prepared_dataset_);
        const auto automatic = prepared.parent_path()/(prepared.stem().wstring()+L".frames")/L"source_audio.m4a";
        if (read_regular_file(automatic)) {
            video_audio_export_source_ = automatic;
            video_audio_export_start_ = 0;
        }
    }
    try {
        export_cameras_ = make_video_cameras();
        cameras = export_cameras_;
    } catch (const std::exception& e) {
        status_ = e.what();
        return;
    }
    video_output_ = selected;
    stop_live_preview();
    if (start_job(Stage::render, "Video export", cli_, {L"render-sequence", cameras.wstring(), model.wstring(), video_frames_.wstring(),
                              L"--renderer", render_modes[renderer_index_]})) {
        video_stage_ = VideoStage::rendering;
        status_ = "Rendering video frames";
    } else {
        clean_video_frames();
        status_ = "Unable to start video export. See the log.";
    }
}

void Workspace::start_ply_export() {
    const auto scene = render_scene_path();
    if (output_.empty() || !read_regular_file(scene)) {
        status_ = "Choose a folder containing a trained scene.";
        return;
    }
    if (!std::isfinite(playback_.time) || playback_.time < 0.f || playback_.time > 1.f) {
        status_ = "Scene time must be between 0 and 1.";
        return;
    }
    const auto output = dialog(window_, true, L"Gaussian splat PLY", L"*.ply", L"ply");
    if (output.empty())
        return;
    if (start_job(Stage::render, "PLY export", cli_, {L"export-ply", scene.wstring(), output.wstring(),
                              L"--time", std::to_wstring(playback_.time)})) {
        export_file_ = output;
        export_stage_ = ExportStage::ply;
        status_ = "Exporting Gaussian splats";
    } else {
        status_ = "Unable to start PLY export. See the log.";
    }
}

void Workspace::clean_video_frames() {
    remove_if_present(export_cameras_);
    export_cameras_.clear();
    std::error_code error;
    const auto status = fs::symlink_status(video_frames_, error);
    if (error || !fs::is_directory(status))
        return;
    for (fs::directory_iterator item(video_frames_, error), end; !error && item != end; item.increment(error)) {
        const auto name = item->path().filename().wstring();
        const bool numbered = name.size() >= 16 && name.compare(0, 6, L"frame_") == 0 &&
            item->path().extension() == L".ppm" &&
            std::all_of(name.begin()+6, name.end()-4, [](wchar_t chr) { return chr >= L'0' && chr <= L'9'; });
        if (numbered)
            remove_if_present(item->path());
    }
    remove_if_present(video_frames_);
}

void Workspace::control(const char* value) {
    auto temp = control_file_;
    temp += L".tmp";
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out << value << '\n';
    out.close();
    if (!out || !MoveFileExW(temp.c_str(), control_file_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        remove_if_present(temp);
        status_ = "Unable to send the training command.";
        return;
    }
    const std::string_view action(value);
    paused_ = action == "pause";
    stopping_ = action == "stop";
    status_ = stopping_ ? "Saving the trained scene" : paused_ ? "Pause requested" : "Training";
}

void Workspace::draw_capture() {
    if (ImGui::BeginTabBar("SyncSidebarTabs", ImGuiTabBarFlags_None)) {
        if (ImGui::BeginTabItem(photo_project_ ? "Photos" : "Sync")) {
            ImGui::Spacing();
    if (frame_importing_) {
        ImGui::BeginDisabled(frame_cancel_requested_);
        if (theme::action_button(frame_cancel_requested_ ? "Cancelling import..." : "Cancel frame import"))
            cancel_frame_folder_import();
        ImGui::EndDisabled();
    }
    if (syncing_ && process_.running() && theme::action_button("Cancel synchronization")) {
        process_.stop();
        status_ = "Cancelling synchronization";
    }
    ImGui::BeginDisabled(process_.running());
    ImGui::RadioButton("Videos", &import_source_kind_, 0);
    ImGui::SameLine();
    if (ImGui::RadioButton("Camera frame folders", &import_source_kind_, 1) &&
        !input_from_frames_ && (!frame_selected_folders_.empty() || !frame_folder_source_.empty())) {
        frame_selection_pending_ = true;
        invalidate_prepared_capture();
    }
    if (import_source_kind_ == 0) {
        if (theme::action_button(input_videos_.empty() ? "Choose video files" : "Replace video files")) {
            const auto selected = select_media(window_, true);
            if (!selected.empty()) import_sources(selected);
        }
        if (!input_videos_.empty() && !input_from_frames_ && theme::action_button("Add camera videos"))
            add_video_sources(select_media(window_, true));
        if (theme::action_button("Choose folder of videos"))
            import_video_folder(dialog(window_, false, L"Folder containing videos", L"*", L"", true));
    } else {
        const auto choose_folders = [&](bool append) {
            const auto before = frame_selected_folders_;
            const auto before_root = frame_folder_source_;
            select_frame_folders(select_camera_folders(window_), append);
            if (before != frame_selected_folders_ || before_root != frame_folder_source_) {
                frame_selection_pending_ = true;
                invalidate_prepared_capture();
                autosave_project();
            }
        };
        if (theme::action_button("Choose camera folders"))
            choose_folders(false);
        if (!frame_selected_folders_.empty() && theme::action_button("Add camera folders"))
            choose_folders(true);
        if (!frame_selected_folders_.empty() || !frame_folder_source_.empty()) {
        if (!frame_folder_source_.empty()) ImGui::TextWrapped("%s", utf8(frame_folder_source_.wstring()).c_str());
        const auto rows = std::max(frame_folder_summary_.size(), frame_selected_folders_.size());
        if (rows) {
            ImGui::Text("%zu camera folder%s", rows, rows == 1 ? "" : "s");
            ImGui::BeginChild("Camera frame folders", ImVec2(0.f, std::min(120.f, rows * ImGui::GetFrameHeightWithSpacing())));
            for (size_t i = 0; i < rows; ++i) {
                ImGui::PushID(int(i));
                const bool editable = i < frame_selected_folders_.size();
                if (editable) {
                    if (theme::small_button("...")) ImGui::OpenPopup("Folder actions");
                    ImGui::SetItemTooltip("%s", frame_selected_folders_[i].u8string().c_str());
                    bool move = false, remove = false;
                    if (ImGui::BeginPopup("Folder actions")) {
                        move = ImGui::MenuItem("Move up", nullptr, false, i > 0);
                        remove = ImGui::MenuItem("Remove folder");
                        ImGui::EndPopup();
                    }
                    if (move || remove) {
                        change_frame_folder(i, remove);
                        ImGui::PopID();
                        break;
                    }
                    ImGui::SameLine();
                }
                if (i < frame_folder_summary_.size()) {
                    const auto& camera = frame_folder_summary_[i];
                    ImGui::TextWrapped("%s: %zu frames%s%s", camera.name.c_str(), camera.count,
                                       i == 0 ? " (reference)" : "", camera.has_gaps ? " (number gaps)" : "");
                    if (camera.count) ImGui::SetItemTooltip("First: %s\nLast: %s",camera.first.c_str(),camera.last.c_str());
                } else {
                    ImGui::TextWrapped("%s%s", frame_selected_folders_[i].filename().u8string().c_str(),
                                       i == 0 ? " (reference)" : "");
                }
                ImGui::PopID();
            }
            ImGui::EndChild();
        }
        if (frame_scan_pending_ || frame_scan_process_.running()) {
            ImGui::TextUnformatted("Scanning camera folders...");
        } else if (!frame_scan_error_.empty()) {
            ImGui::TextWrapped("%s", frame_scan_error_.c_str());
            if (theme::small_button("Scan again")) {
                if (!frame_selected_folders_.empty()) select_frame_folders(frame_selected_folders_);
                else select_frame_folder(frame_folder_source_);
            }
        } else if (!frame_folder_summary_.empty()) {
            const auto count = frame_folder_summary_.front().count;
            if (std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                            [count](const auto& camera) { return camera.count != count; }))
                ImGui::TextWrapped("Frame counts differ. Preparation uses the overlap shared by all cameras.");
            if (std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                            [](const auto& camera) { return camera.count == 0; }))
                ImGui::TextWrapped("Every camera folder must contain supported image frames.");
            if (std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                            [](const auto& camera) { return camera.has_gaps; }))
                ImGui::TextWrapped("Some frame numbers skip or repeat. Check for missing frames before importing.");
            if (std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                            [](const auto& camera) { return camera.numbers_differ; }))
                ImGui::TextWrapped("Frame numbers differ between cameras. Verify synchronization or use the shared numbered range.");
            if (std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                            [](const auto& camera) { return camera.count && !camera.numbered; }))
                ImGui::TextWrapped("Some filenames lack trailing frame numbers. Verify the camera sequences are aligned.");
            if (shared_frame_count_ >= 2) {
                if (ImGui::Checkbox("Use shared numbered frames", &frame_use_shared_range_)) {
                    frame_selection_pending_ = true;
                    invalidate_prepared_capture();
                    autosave_project();
                }
                if (frame_use_shared_range_)
                    ImGui::TextWrapped("Import frame numbers %llu through %llu (%zu per camera). Other source frames remain unchanged.",
                        static_cast<unsigned long long>(shared_frame_first_),
                        static_cast<unsigned long long>(shared_frame_first_ + shared_frame_count_ - 1), shared_frame_count_);
            } else if (frame_use_shared_range_) {
                ImGui::TextWrapped("The saved shared frame range is no longer available.");
                if (theme::small_button("Use filename order instead")) {
                    frame_use_shared_range_ = false;
                    frame_selection_pending_ = true;
                    invalidate_prepared_capture();
                    autosave_project();
                }
            } else if (std::all_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                                   [](const auto& camera) { return camera.numbered; })) {
                ImGui::TextWrapped("No shared run of at least two consecutive frame numbers was found.");
            }
            if (theme::small_button("Rescan folders")) {
                if (!frame_selected_folders_.empty()) select_frame_folders(frame_selected_folders_);
                else select_frame_folder(frame_folder_source_);
            }
        }
        ImGui::SetNextItemWidth(145.f);
        const double previous_fps = frame_import_fps_;
        if (ImGui::InputDouble("Frame rate (fps)", &frame_import_fps_, 1., 10., "%.3f")) {
            if (!std::isfinite(frame_import_fps_) || frame_import_fps_ <= 0 || frame_import_fps_ > 240) {
                frame_import_fps_ = previous_fps;
                status_ = "Frame rate must be greater than zero and at most 240 fps.";
            } else if (frame_import_fps_ != previous_fps) {
                frame_selection_pending_ = true;
                invalidate_prepared_capture();
                autosave_project();
            }
        }
        ImGui::TextWrapped(frame_use_shared_range_ ?
            "The shared numbered range is paired by frame number. Lossless camera videos are saved beside the project." :
            "Frames are paired in filename order from each folder's first frame. Lossless camera videos are saved beside the project.");
        ImGui::BeginDisabled(frame_scan_pending_ || frame_scan_process_.running() || frame_folder_summary_.size() < 2 ||
                             (frame_use_shared_range_ && shared_frame_count_ < 2) ||
                             std::any_of(frame_folder_summary_.begin(), frame_folder_summary_.end(),
                                         [](const auto& camera) { return camera.count == 0; }));
        if (theme::action_button(input_videos_.empty() ? "Import frame folders" : "Import frames and replace videos", true))
            start_frame_folder_import();
        ImGui::EndDisabled();
    }
    }
    ImGui::Spacing();
    if (frame_selection_pending_ && !input_videos_.empty())
        ImGui::TextWrapped("Current camera videos will be replaced when the selected folders are imported.");
    for (std::size_t i = 0; i < input_videos_.size(); ++i) {
        ImGui::PushID(int(i));
        ImGui::TextWrapped("%zu. %s%s", i + 1,
                           utf8(input_videos_[i].filename().wstring()).c_str(),
                           i == 0 ? " (reference)" : "");
        ImGui::BeginDisabled(i == 0);
        if (theme::small_button("Move up"))
            move_video_up(i);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (theme::small_button("Remove")) {
            remove_video(i);
            ImGui::PopID();
            break;
        }
        ImGui::PopID();
    }
    if (input_videos_.empty() || frame_selection_pending_) {
        if (frame_selection_pending_)
            ImGui::TextWrapped("Import the selected camera folders before synchronizing.");
        ImGui::EndDisabled();
    } else {
    ImGui::Spacing();
    ImGui::TextColored(accent, "Timeline");
    bool capture_settings_changed = false;
    const char* labels[] = {"Already synchronized", "Embedded timecode", "Audio correlation", "Manual offsets",
                            "Audio with visual fallback", "Visual motion"};
    ImGui::SetNextItemWidth(-1.f);
    if (input_from_frames_ && (sync_mode_ == 1 || sync_mode_ == 2 || sync_mode_ == 4))
        sync_mode_ = 0;
    if (ImGui::BeginCombo("##synchronization", labels[sync_mode_])) {
        for (int i = 0; i < IM_ARRAYSIZE(labels); ++i) {
            const bool unavailable = input_from_frames_ && (i == 1 || i == 2 || i == 4);
            ImGui::BeginDisabled(unavailable);
            if (ImGui::Selectable(labels[i], sync_mode_ == i) && sync_mode_ != i) {
                sync_mode_ = i;
                capture_settings_changed = true;
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    if (input_from_frames_)
        ImGui::TextWrapped("Frame folders do not contain audio or embedded timecode. Use aligned, manual, or visual motion synchronization.");
    if (sync_mode_ == 3) {
        ImGui::TextWrapped("Offset is when each camera starts on the reference video clock.");
        for (std::size_t i = 1; i < input_videos_.size(); ++i) {
            ImGui::PushID(int(i));
            ImGui::SetNextItemWidth(100.f);
            capture_settings_changed |= ImGui::InputDouble("##offset", &manual_offsets_[i], .01, .1, "%.3f s");
            ImGui::SameLine();
            ImGui::TextWrapped("%s", utf8(input_videos_[i].filename().wstring()).c_str());
            ImGui::PopID();
        }
    }
    const bool alignment_changed = capture_settings_changed;
    capture_settings_changed = false;
    if (ImGui::Checkbox("Trim synchronized clip", &trim_)) {
        if (trim_ && has_synced_timeline()) { clip_start_ = sync_start_; clip_end_ = sync_end_; }
        capture_settings_changed = true;
    }
    if (trim_) {
        ImGui::SetNextItemWidth(145.f);
        capture_settings_changed |= ImGui::InputDouble("In (s)", &clip_start_, .1, 1., "%.3f");
        ImGui::SetNextItemWidth(145.f);
        capture_settings_changed |= ImGui::InputDouble("Out (s)", &clip_end_, .1, 1., "%.3f");
        if (clip_end_ > clip_start_)
            ImGui::TextColored(dim, "%.3f s of footage", clip_end_-clip_start_);
    }
    capture_settings_changed |= ImGui::Checkbox("Override frame rate", &override_fps_);
    if (override_fps_) {
        ImGui::SetNextItemWidth(145.f);
        capture_settings_changed |= ImGui::InputDouble("Frames per second", &fps_, 1., 10., "%.3f");
    }
    const char* capture_resolutions[] = {"Full resolution", "Half resolution", "Quarter resolution", "Eighth resolution"};
    ImGui::TextUnformatted("Prepared frame resolution");
    ImGui::SetNextItemWidth(-1.f);
    capture_settings_changed |= ImGui::Combo("##capture resolution", &capture_resolution_index_, capture_resolutions,
                                             IM_ARRAYSIZE(capture_resolutions));
    capture_settings_changed |= ImGui::Checkbox("Store lossless PNG frames", &capture_png_);
    capture_settings_changed |= ImGui::Checkbox("Capture exposure timestamps", &capture_clock_);
    capture_settings_changed |= ImGui::Checkbox("Hold out a camera", &hold_out_);
    if (hold_out_) {
        ImGui::SetNextItemWidth(145.f);
        capture_settings_changed |= ImGui::InputInt("Camera index", &holdout_);
    }
    if (alignment_changed || capture_settings_changed) {
        if (!alignment_changed && has_synced_timeline()) {
            const double step = std::min(sync_end_-sync_start_,1./(clip_fps_ > 0 ? clip_fps_ : 30.));
            clip_start_ = std::clamp(clip_start_,sync_start_,sync_end_-step);
            clip_end_ = std::clamp(clip_end_,std::min(sync_end_,clip_start_+step),sync_end_);
            invalidate_reconstruction();
        } else invalidate_prepared_capture();
        if (clip_all_cameras_) {
            clip_preview_.reset();
            request_clip_frame();
        }
    }
    ImGui::Spacing();
    if (!input_videos_.empty()) {
        if (theme::action_button(sync_complete_ ? "Synchronize again" : "Synchronize capture", true))
            start_sync();
        if (sync_complete_ && theme::action_button("Continue to reconstruction", true)) {
            stage_ = Stage::reconstruction;
            autosave_project();
        }
    }
    ImGui::EndDisabled();
    }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Mask")) {
            draw_masking();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

void Workspace::request_clip_probe() {
    clip_stream_.stop();
    clip_preview_.reset();
    clip_duration_ = 0;
    clip_fps_ = 0;
    clip_playing_ = false;
    clip_time_ = 0;
    clip_error_.clear();
    clip_probe_pending_ = !input_videos_.empty();
    clip_frame_pending_ = false;
    clip_sheet_page_ = std::clamp(clip_sheet_page_,0,
        std::max(0,int((input_videos_.size()+3)/4)-1));
    clip_source_ = input_videos_.empty() ? fs::path{} : input_videos_[clip_camera_];
}

void Workspace::request_clip_frame() {
    clip_frame_pending_ = true;
    clip_error_.clear();
}

bool Workspace::build_clip_ffmpeg_args(std::vector<std::wstring>& args, bool stream, double fps, std::string& error) const {
    args = {L"-v", L"error", L"-nostdin", L"-an"};
    if (!stream)
        args.insert(args.end(), {L"-y", L"-threads", L"1", L"-filter_threads", L"1"});
    constexpr int tile_width = 320;
    constexpr int tile_height = 180;
    const std::wstring fps_filter = stream ? (L"fps=" + precise_number(fps) + L",") : L"";
    if (clip_all_cameras_) {
        std::vector<double> offsets(input_videos_.size());
        if (sync_complete_ && sync_end_ > sync_start_ &&
            calibration_times_.size() == input_videos_.size()) {
            const double midpoint = (sync_start_ + sync_end_) * .5;
            for (std::size_t i = 0; i < offsets.size(); ++i)
                offsets[i] = midpoint - calibration_times_[i];
        } else if (sync_mode_ == 3 && manual_offsets_.size() == input_videos_.size()) {
            offsets = manual_offsets_;
        }
        if (!std::all_of(offsets.begin(), offsets.end(), [](double value) { return std::isfinite(value); })) {
            error = "Check the camera offsets before comparing feeds.";
            return false;
        }
        const double reference_time = has_synced_timeline() ? clip_time_ : clip_time_ + offsets[clip_camera_];
        if (has_synced_timeline() && (reference_time < sync_start_ || reference_time >= sync_end_)) {
            error = "Choose a time inside the synchronized clip to compare cameras.";
            return false;
        }
        const auto first = std::size_t(clip_sheet_page_) * 4;
        const auto count = std::min<std::size_t>(4, input_videos_.size() - first);
        std::wstring filters, stack, layout;
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto camera = first + slot;
            const auto time = std::max(0., reference_time - offsets[camera]);
            args.insert(args.end(), {L"-ss", precise_number(time), L"-i", input_videos_[camera].wstring()});
            if (!filters.empty()) filters += L';';
            filters += L"[" + std::to_wstring(slot) + L":v]" + fps_filter + L"scale=" + std::to_wstring(tile_width) + L":" +
                       std::to_wstring(tile_height) + L":force_original_aspect_ratio=decrease,"
                       L"pad=" + std::to_wstring(tile_width) + L":" + std::to_wstring(tile_height) +
                       L":(ow-iw)/2:(oh-ih)/2[v" + std::to_wstring(slot) + L"]";
            stack += L"[v" + std::to_wstring(slot) + L"]";
            if (!layout.empty()) layout += L'|';
            layout += std::to_wstring((slot % 2) * tile_width) + L"_" +
                      std::to_wstring((slot / 2) * tile_height);
        }
        if (count > 1)
            filters += L';' + stack + L"xstack=inputs=" + std::to_wstring(count) + L":layout=" + layout +
                       L":fill=black[out]";
        else
            filters += L";[v0]null[out]";
        args.insert(args.end(), {L"-filter_complex", filters, L"-map", L"[out]"});
    } else {
        const double seek_time = std::max(0., clip_time_ - (has_synced_timeline() ? clip_camera_offset(clip_camera_) : 0.));
        args.insert(args.end(), {L"-ss", precise_number(seek_time), L"-i", clip_source_.wstring(),
            L"-vf", fps_filter + L"scale=640:360:force_original_aspect_ratio=decrease"});
    }
    if (stream)
        args.insert(args.end(), {L"-c:v", L"ppm", L"-f", L"image2pipe", L"-"});
    else
        args.insert(args.end(), {L"-frames:v", L"1", L"-c:v", L"ppm", L"-f", L"image2", clip_frame_file_.wstring()});
    return true;
}

void Workspace::poll_clip_preview() {
    if (clip_process_.poll()) {
        if (clip_job_ == ClipJob::probe && clip_job_source_ == clip_source_) {
            try {
                double duration = 0;
                double frame_rate = 0;
                std::istringstream response(clip_process_.log());
                std::string line;
                while (std::getline(response, line)) {
                    if (line.rfind("duration=", 0) == 0 && line != "duration=N/A\r")
                        duration = std::stod(line.substr(9));
                    else if (line.rfind("avg_frame_rate=", 0) == 0) {
                        const auto fraction = line.substr(15);
                        const auto slash = fraction.find('/');
                        if (slash != std::string::npos) {
                            const double numerator = std::stod(fraction.substr(0, slash));
                            const double denominator = std::stod(fraction.substr(slash + 1));
                            if (denominator > 0)
                                frame_rate = numerator / denominator;
                        }
                    }
                }
                if (clip_process_.exit_code() != 0 || !std::isfinite(duration) || duration <= 0)
                    throw std::runtime_error("Invalid duration");
                clip_duration_ = duration;
                clip_fps_ = std::isfinite(frame_rate) && frame_rate > 0 ? frame_rate : 0;
                const double last_frame = std::max(0., duration - (clip_fps_ > 0 ? 1. / clip_fps_ : .001));
                if (!has_synced_timeline()) clip_time_ = std::clamp(clip_time_, 0., last_frame);
                clip_frame_pending_ = true;
            } catch (const std::exception&) {
                clip_error_ = "Unable to read video duration.";
            }
        } else if (clip_job_ == ClipJob::frame) {
            if (!clip_playing_ && clip_job_source_ == clip_source_ && !clip_frame_pending_ &&
                clip_job_all_cameras_ == clip_all_cameras_ &&
                (!clip_all_cameras_ || clip_job_page_ == clip_sheet_page_)) {
                if (clip_process_.exit_code() != 0 || !clip_preview_.load(device_, clip_frame_file_))
                    clip_error_ = "Unable to decode the selected frame.";
            }
            remove_if_present(clip_frame_file_);
            clip_frame_file_.clear();
        }
        clip_job_ = ClipJob::idle;
    }
    if (clip_playing_ && clip_duration_ > 0 && !clip_probe_pending_) {
        if (clip_process_.running() && clip_job_ == ClipJob::frame) {
            clip_process_.stop();
            clip_frame_pending_ = false;
        }
        if (clip_process_.running())
            return;
        const double fps = clip_fps_ > 0 ? clip_fps_ : 30.;
        if (clip_stream_.active() && clip_stream_.failed()) {
            clip_error_ = "Unable to decode the video stream.";
            clip_playing_ = false;
            clip_stream_.stop();
            return;
        }
        const bool need_restart = !clip_stream_.active() ||
            !clip_stream_.matches(clip_source_, clip_all_cameras_, clip_sheet_page_) ||
            clip_time_ < clip_stream_.start_time() - 1e-6;
        if (need_restart) {
            const auto ffmpeg = find_program(L"ffmpeg.exe");
            std::vector<std::wstring> args;
            std::string error;
            if (ffmpeg.empty()) {
                clip_error_ = "FFmpeg is required to preview video.";
                clip_playing_ = false;
                clip_stream_.stop();
                return;
            }
            if (!build_clip_ffmpeg_args(args, true, fps, error)) {
                clip_error_ = error;
                clip_playing_ = false;
                clip_stream_.stop();
                return;
            }
            if (!clip_stream_.start(ffmpeg, args, clip_time_, fps, clip_source_, clip_all_cameras_, clip_sheet_page_)) {
                clip_error_ = "Unable to start video preview.";
                clip_playing_ = false;
                return;
            }
        }
        if (clip_stream_.active()) {
            const long long target = std::max(0LL, static_cast<long long>(std::floor((clip_time_ - clip_stream_.start_time()) * clip_stream_.fps())));
            clip_stream_.advance_to(target);
            int w{}, h{};
            std::vector<unsigned char> rgba;
            if (clip_stream_.take_frame(w, h, rgba))
                clip_preview_.load_rgba(device_, w, h, rgba);
        }
        return;
    }
    if (clip_stream_.active())
        clip_stream_.stop();
    if (clip_process_.running())
        return;
    if (clip_probe_pending_) {
        clip_probe_pending_ = false;
        const auto probe = find_program(L"ffprobe.exe");
        clip_job_source_ = clip_source_;
        if (!probe.empty() && clip_process_.start(probe, {L"-v", L"error", L"-select_streams", L"v:0",
            L"-show_entries", L"format=duration:stream=avg_frame_rate", L"-of",
            L"default=noprint_wrappers=1", clip_source_.wstring()}))
            clip_job_ = ClipJob::probe;
        else
            clip_error_ = "FFprobe is required to preview video.";
    } else if (clip_frame_pending_ && clip_duration_ > 0) {
        clip_frame_pending_ = false;
        const auto ffmpeg = find_program(L"ffmpeg.exe");
        wchar_t directory[MAX_PATH]{}, filename[MAX_PATH]{};
        if (ffmpeg.empty() || !GetTempPathW(MAX_PATH, directory) ||
            !GetTempFileNameW(directory, L"blz", 0, filename)) {
            clip_error_ = "Unable to create a video preview.";
            return;
        }
        clip_frame_file_ = filename;
        clip_job_source_ = clip_source_;
        clip_job_all_cameras_ = clip_all_cameras_;
        clip_job_page_ = clip_sheet_page_;
        std::vector<std::wstring> args;
        std::string error;
        if (!build_clip_ffmpeg_args(args, false, 0., error)) {
            remove_if_present(clip_frame_file_);
            clip_frame_file_.clear();
            clip_error_ = error;
            return;
        }
        if (clip_process_.start(ffmpeg, args)) {
            clip_job_ = ClipJob::frame;
        } else {
            remove_if_present(clip_frame_file_);
            clip_frame_file_.clear();
            clip_error_ = "Unable to start video preview.";
        }
    }
}

void Workspace::draw_clip_preview() {
    if (input_videos_.empty()) {
        ImGui::BeginChild("Viewer empty", ImVec2(0.f, 0.f), ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);
        if (!frame_selected_folders_.empty() || !frame_folder_source_.empty()) {
            if (!clip_preview_.image && !frame_selected_folders_.empty() && !frame_folder_summary_.empty() &&
                !frame_folder_summary_.front().first.empty()) {
                const auto first = frame_selected_folders_.front() / wide(frame_folder_summary_.front().first);
                clip_preview_.load(device_, first);
            }
            ImGui::TextColored(accent, "Camera folders");
            ImGui::SameLine();
            ImGui::TextColored(dim, "%zu FEEDS READY", frame_selected_folders_.size());
            ImGui::TextWrapped("Import the folders to unlock synchronized playback, scrubbing, and sync markers.");
            ImGui::Spacing();
            ImGui::BeginChild("Folder viewer", ImVec2(0.f, -1.f), ImGuiChildFlags_Borders);
            draw_image(clip_preview_, "Waiting for the first camera frame.", true);
            ImGui::EndChild();
        } else {
            ImGui::SetCursorPosY(std::max(24.f, ImGui::GetContentRegionAvail().y * .26f));
            ImGui::TextColored(accent, "No camera feed yet");
            ImGui::Spacing();
            ImGui::TextWrapped("Add camera videos or frame folders to start the live viewer.");
        }
        ImGui::EndChild();
        return;
    }
    const bool synced = has_synced_timeline();
    ImGui::TextColored(dim, synced ? "Synced cameras" : "Camera");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(std::max(75.f,std::min(235.f, ImGui::GetContentRegionAvail().x - 115.f)));
    const auto label = utf8(input_videos_[clip_camera_].filename().wstring());
    if (ImGui::BeginCombo("##Preview camera", label.c_str())) {
        for (int i = 0; i < int(input_videos_.size()); ++i) {
            const auto name = utf8(input_videos_[i].filename().wstring());
            if (ImGui::Selectable(name.c_str(), i == clip_camera_)) {
                clip_camera_ = i;
                clip_sheet_page_ = i/4;
                const double time = clip_time_;
                request_clip_probe();
                if (synced) clip_time_ = time;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("Compare feeds", &clip_all_cameras_)) {
        clip_preview_.reset();
        request_clip_frame();
    }
    if (clip_all_cameras_) {
        const int pages = int((input_videos_.size()+3)/4);
        ImGui::BeginDisabled(clip_sheet_page_ == 0);
        if (theme::small_button("Previous cameras")) {
            --clip_sheet_page_;
            clip_preview_.reset();
            request_clip_frame();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("Page %d of %d",clip_sheet_page_+1,pages);
        ImGui::SameLine();
        ImGui::BeginDisabled(clip_sheet_page_+1 >= pages);
        if (theme::small_button("Next cameras")) {
            ++clip_sheet_page_;
            clip_preview_.reset();
            request_clip_frame();
        }
        ImGui::EndDisabled();

    }
    const float footer = ImGui::GetFrameHeightWithSpacing()*2 + 28.f + (synced ? 16.f + ImGui::GetStyle().ItemSpacing.y : 0.f);
    ImGui::BeginChild("Clip image", ImVec2(0.f,-footer), ImGuiChildFlags_Borders);
    if (!clip_error_.empty()) ImGui::TextWrapped("%s",clip_error_.c_str());
    draw_clip_image();
    ImGui::EndChild();
    ImGui::BeginDisabled(clip_duration_ <= 0);
    const double fps = clip_fps_ > 0 ? clip_fps_ : 30.;
    if (synced) draw_trim_range(fps);
    const double first = synced ? sync_start_ : 0.;
    const double end = synced ? sync_end_ : clip_duration_;
    const double span = std::max(0.,end-first);
    const double last = std::max(first,end - 1./fps);
    const bool use_trim = synced && trim_;
    const double play_first = use_trim ? clip_start_ : first;
    const double play_end = use_trim ? clip_end_ : end;
    const double play_last = std::max(play_first,play_end-1./fps);
    const auto now = ImGui::GetTime();
    if (clip_playing_ && clip_duration_ > 0) {
        const double next = clip_time_ + playback_.rate*std::max(0., now - clip_play_clock_);
        clip_time_ = playback_.loop ? play_first + std::fmod(std::max(0.,next-play_first),play_end-play_first) : std::clamp(next,play_first,play_last);
        if (!playback_.loop && clip_time_ >= play_last) {
            clip_playing_ = false;
            request_clip_frame();
        }
    }
    clip_play_clock_ = now;
    const int frames = std::max(1,int(std::ceil(span*fps)));
    const int frame = std::clamp(int(std::round((clip_time_-first)*fps)),0,frames-1);
    const bool was_playing = clip_playing_;
    const int seek = scene_player_.draw(frame,frames,clip_duration_ > 0,clip_playing_,playback_.rate,playback_.loop,false);
    if (seek >= 0) clip_time_ = std::min(last,first+seek/fps);
    if (!was_playing && clip_playing_ && (clip_time_ < play_first || clip_time_ >= play_last)) {
        clip_time_ = play_first;
        request_clip_frame();
    }
    if (seek >= 0 || (was_playing && !clip_playing_)) request_clip_frame();
    const bool frame_unavailable = clip_playing_ || clip_frame_pending_ || clip_process_.running() || !clip_preview_.image;
    ImGui::BeginDisabled(process_.running() || frame_unavailable);
    if (synced || clip_camera_ == 0) {
        const double in = trim_ ? clip_start_ : first;
        const double out = trim_ ? clip_end_ : end;
        ImGui::BeginDisabled(clip_time_ >= out);
        if (theme::button("Set in")) {
            clip_start_ = clip_time_;
            clip_end_ = out;
            trim_ = true;
            if (synced) invalidate_reconstruction(); else invalidate_prepared_capture();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        const double exclusive_end = std::min(end,clip_time_ + 1./fps);
        ImGui::BeginDisabled(exclusive_end <= in);
        if (theme::button("Set out")) {
            clip_start_ = in;
            clip_end_ = exclusive_end;
            trim_ = true;
            if (synced) invalidate_reconstruction(); else invalidate_prepared_capture();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%.2f - %.2f s",in,out);
        if (trim_) {
            ImGui::SameLine();
            if (theme::small_button("Clear trim")) {
                trim_ = false;
                if (synced) invalidate_reconstruction(); else invalidate_prepared_capture();
            }
        }
    }
    if (!synced) {
        if (clip_camera_ == 0) ImGui::SameLine();
        if (clip_camera_ == 0) {
            if (theme::button("Mark sync moment")) {
                clip_sync_mark_ = clip_time_;
                clip_sync_mark_set_ = true;
            }
        } else {
            ImGui::BeginDisabled(!clip_sync_mark_set_);
            if (theme::button("Match marked moment")) {
                manual_offsets_[clip_camera_] = clip_sync_mark_ - clip_time_;
                sync_mode_ = 3;
                invalidate_prepared_capture();
            }
            ImGui::EndDisabled();
        }
        if (clip_sync_mark_set_) {
            ImGui::SameLine();
            ImGui::TextColored(dim, "Reference %.3f s", clip_sync_mark_);
        }
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void Workspace::draw_clip_image() {
    const auto image_origin = ImGui::GetCursorScreenPos();
    const auto image_room = ImGui::GetContentRegionAvail();
    draw_image(clip_preview_, clip_all_cameras_ ? "Comparing camera feeds..." :
                                          "Select a time to preview the video.", !clip_all_cameras_);
    if (clip_all_cameras_ && clip_preview_.image && clip_preview_.width > 0 && clip_preview_.height > 0) {
        const float scale = std::min(image_room.x/clip_preview_.width,image_room.y/clip_preview_.height);
        const ImVec2 top_left{image_origin.x+(image_room.x-clip_preview_.width*scale)*.5f,
                              image_origin.y+(image_room.y-clip_preview_.height*scale)*.5f};
        const auto first = std::size_t(clip_sheet_page_)*4;
        const auto count = std::min<std::size_t>(4,input_videos_.size()-first);
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto camera = first+slot;
            const auto label = std::to_string(camera+1) + "  " + utf8(input_videos_[camera].filename().wstring());
            const ImVec2 position{top_left.x+float(slot%2)*320.f*scale+7.f,
                                  top_left.y+float(slot/2)*180.f*scale+7.f};
            const ImVec2 size = ImGui::CalcTextSize(label.c_str());
            auto* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(position,ImVec2(position.x+size.x+10.f,position.y+size.y+6.f),
                                IM_COL32(12,11,18,210),4.f);
            draw->AddText(ImVec2(position.x+5.f,position.y+3.f),
                          camera == std::size_t(clip_camera_) ? IM_COL32(218,179,255,255) :
                                                                IM_COL32(240,240,244,255),label.c_str());
        }
    }
}

void Workspace::apply_init_defaults() {
    init_position_only_ = false;
    init_matching_ = {};
    dense_.knn_after = blitz::reconstruction_defaults::knn_after;
    init_voxel_multiplier_ = blitz::reconstruction_defaults::voxel_multiplier;
    init_dynamic_voxel_scale_ = blitz::reconstruction_defaults::dynamic_voxel_scale;
    init_static_voxel_scale_ = blitz::reconstruction_defaults::static_voxel_scale;
    init_max_trajectories_ = blitz::reconstruction_defaults::max_trajectories;
    init_occupancy_retirement_ = blitz::reconstruction_defaults::occupancy_retirement;
}

void Workspace::apply_reconstruction_defaults() {
    reconstruction_features_ = default_reconstruction_features;
    video_camera_model_ = blitz::reconstruction_defaults::camera_model_index;
    studio_sift_ = false;
    pose_feature_method_ = default_pose_feature_method;
    pose_cache_.enabled = PoseCacheSettings{}.enabled;
    reconstruction_matching_ = 0;
    reconstruction_dense_ = false;
    reconstruction_dense_resolution_ = 1000;
    const auto saved_python = dense_.python;
    const auto saved_ufm_weights = dense_.ufm_weights;
    const auto saved_trt_cache = dense_.trt_cache;
    dense_ = {};
    dense_.python = saved_python;
    dense_.ufm_weights = saved_ufm_weights;
    dense_.trt_cache = saved_trt_cache;
}

int Workspace::training_view_count() {
    if (dataset_.empty()) {
        cached_train_views_dataset_.clear();
        cached_train_views_ = 0;
        return 0;
    }
    if (dataset_ != cached_train_views_dataset_) {
        cached_train_views_dataset_ = dataset_;
        cached_train_views_ = count_training_views(absolute(dataset_));
    }
    return cached_train_views_;
}

int Workspace::resolved_training_steps() {
    if (train_by_epochs_) {
        const int views = training_view_count();
        if (views > 0)
            steps_ = std::max(1, int(std::lround(double(std::max(0.01f, epochs_)) * double(views))));
    }
    return steps_;
}

void Workspace::apply_training_defaults() {
    // Single source of truth: blitz::TrainingOptions in src/training/session.hpp.
    const blitz::TrainingOptions d{};
    steps_ = d.steps;
    train_by_epochs_ = false;
    epochs_ = 30.f;
    cap_ = d.cap;
    resolution_index_ = d.uses_spectral_resolution() ? spectral_ramp_resolution_index : 0;
    custom_resolution_ = 1;
    ramp_start_divisor_ = d.ramp_start_divisor;
    densify_from_ = d.densify_from;
    densify_fraction_ = d.densify_fraction;
    quadratic_growth_ = d.quadratic_growth.value_or(true);
    densify_growth_ = d.densify_growth;
    spawning_fraction_ = d.spawning_fraction;
    ramp_fraction_ = d.ramp_fraction;
    ssim_weight_ = d.ssim_weight;
    save_checkpoint_ = d.write_checkpoint;
    near_camera_pruning_ = d.near_camera_pruning;
    depth_geometry_pruning_ = d.uses_depth_geometry();
    temporal_nyquist_ = d.temporal_nyquist;
    temporal_nyquist_mode_ = d.temporal_nyquist_mode == blitz::TrainingOptions::TemporalNyquistMode::min_gap ? 1 :
                             d.temporal_nyquist_mode == blitz::TrainingOptions::TemporalNyquistMode::median_interval ? 2 :
                             d.temporal_nyquist_mode == blitz::TrainingOptions::TemporalNyquistMode::one_frame ? 3 : 0;
    temporal_nyquist_scale_ = d.temporal_nyquist_scale;
    velocity_constraints_ = d.velocity_constraints;
    offload_adam_ = d.offload_adam;
    offload_gaussians_ = d.offload_gaussians;
    adam_cache_mib_ = d.adam_cache_mib;
    temporal_window_ = d.temporal_window;
    temporal_capture_groups_ = d.temporal_capture_groups;
    spatial_antialiasing_ = d.spatial_antialiasing;
    projection_mode_ = 0;
    extent_scaled_rates_ = d.extent_scaled_rates;
    sh_degree_ = d.sh_degree;
    spatial_nyquist_ = d.spatial_nyquist;
    spatial_nyquist_scale_ = d.spatial_nyquist_scale;
    color_correction_ = d.color_correction;
    color_auto_select_ = false;
    motion_spawning_ = d.motion_spawning;
    neighbor_motion_score_ = d.neighbor_motion_score;
    spawning_rounds_ = d.spawning_rounds;
    spawning_budget_mode_ = d.spawning_budget_mode == blitz::TrainingOptions::SpawningBudgetMode::per_timestamp ? 1 : 0;
    spawning_timestamp_fraction_ = d.spawning_timestamp_fraction;
    spawning_settings_ = {};
    adaptive_init_ = d.uses_adaptive_init();
    normal_thickness_ = d.normal_thickness;
    quantize_sh_ = d.quantize_sh;
    compress_scene_ = d.compress_scene;
    bf16_sh_ = d.bf16_sh.value_or(true);
    ppisp_ = d.ppisp;
    screen_densification_ = d.screen_densification;
    population_recycling_ = d.population_recycling;
    gpu_split_selection_ = d.gpu_split_selection;
    observation_clock_ = d.observation_clock;
    export_pruning_ = 0;
    validated_prune_interval_ = d.validated_prune_interval;
    opacity_prune_period_ = d.opacity_prune_period;
    post_growth_pruning_ = d.pruning_mode() == blitz::TrainingOptions::PostGrowthPruning::online ? 2 :
                           d.pruning_mode() == blitz::TrainingOptions::PostGrowthPruning::sweep ? 1 : 0;
    gaussian_dropout_ = d.gaussian_dropout;
    sh_dropout_ = d.sh_dropout;
    dropout_steps_ = d.dropout_steps;
    anisotropy_weight_ = d.anisotropy_weight;
    effective_rank_weight_ = d.effective_rank_weight;
    shape_warmup_ = d.shape_warmup;
    depth_distortion_ = d.depth_distortion;
    rgb_distortion_ = d.rgb_distortion;
    normal_distortion_ = d.normal_distortion;
    training_renderer_index_ = int(d.renderer);
    ray_core_size_ = d.ray_core_size;
    ray_core_ramp_ = d.uses_ray_core_ramp();
    core_distortion_ = d.core_distortion;
    core_color_variance_ = d.core_color_variance;
    core_reg_interval_ = d.core_reg_interval;
    ellipsoid_opacity_regularizer_ = d.ellipsoid_opacity_regularizer;
    ellipsoid_scale_regularizer_ = d.ellipsoid_scale_regularizer;
    distortion_warmup_ = d.distortion_warmup;
    depth_supervision_ = d.depth_supervision;
    visibility_supervision_ = d.visibility_supervision;
    normal_supervision_ = d.normal_supervision;
    normal_mode_ = 0;
    checkpoint_minutes_ = 10.;
}

void Workspace::reset_project() {
    if (timed_stage_ == Stage::home) stage_timings_.clear();
    else {
        const auto active = stage_timings_.at(timed_stage_);
        stage_timings_.clear();
        stage_timings_.emplace(timed_stage_,active);
    }
    stop_live_preview();
    resume_stage_ = Stage::home;
    depth_first_file_.clear();
    colmap_executable_.clear();
    apply_init_defaults();
    apply_training_defaults();
    initial_model_.clear();
    training_checkpoint_.clear();
    clip_start_ = 0;
    clip_end_ = 1;
    fps_ = video_fps_ = 30;
    holdout_ = 0;
    project_.clear();
    mask_editor_.reset();
    mask_folder_.clear();
    input_videos_.clear();
    input_photos_.clear();
    scene_render_displayed_ = false;
    prepared_view_count_ = -1;
    photo_camera_model_ = blitz::reconstruction_defaults::camera_model_index;
    photo_matching_ = 0;
    selected_photo_ = -1;
    photo_preview_.reset();
    photo_preview_error_.clear();
    manual_offsets_.clear();
    clip_sync_mark_set_ = false;
    clip_camera_ = 0;
    clip_all_cameras_ = false;
    clip_sheet_page_ = 0;
    request_clip_probe();
    reconstructing_video_ = false;
    reconstruction_cancelled_ = false;
    reconstruction_needs_retry_ = false;
    photo_images_.clear();
    colmap_source_.clear();
    photo_workspace_.clear();
    frame_folder_source_.clear();
    frame_selected_folders_.clear();
    import_source_kind_ = 0;
    frame_videos_output_.clear();
    frame_import_control_.clear();
    frame_import_fps_ = 30.;
    frame_importing_ = false;
    frame_cancel_requested_ = false;
    sync_complete_ = false;
    syncing_ = false;
    sync_start_ = sync_end_ = 0;
    remove_if_present(sync_file_);
    sync_file_.clear();
    calibration_times_.clear();
    input_from_frames_ = false;
    frame_selection_pending_ = false;
    source_prepared_ = false;
    reconstruction_confirmed_ = false;
    reconstruction_features_ = default_reconstruction_features;
    video_camera_model_ = blitz::reconstruction_defaults::camera_model_index;
    studio_sift_ = false;
    pose_feature_method_ = default_pose_feature_method;
    pose_cache_ = {};
    reconstruction_matching_ = 0;
    reconstruction_dense_ = false;
    reconstruction_dense_resolution_ = 1000;
    init_preview_.reset();
    static_init_source_.clear();
    inspected_archive_.clear();
    dense_metadata_dataset_.clear();
    dense_metadata_ = {};
    dense_dataset_.clear();
    dense_source_.clear();
    dense_after_preparation_ = false;
    dense_ = {};
    frame_scan_pending_ = false;
    frame_scan_process_.stop();
    frame_folder_summary_.clear();
    shared_frame_first_ = 0;
    shared_frame_count_ = 0;
    frame_use_shared_range_ = false;
    frame_scan_error_.clear();
    prepared_dataset_.clear();
    dataset_.clear();
    output_.clear();
    capture_source_.clear();
    capture_output_.clear();
    preview_.reset();
    comparison_ = {};
    camera_source_.clear();
    path_keys_.clear();
    path_frames_ = 120;
    renderer_index_ = 0;
    edit_ = {};
    active_edit_shot_ = 0;
    active_edit_key_ = 0;
    edit_motion_kind_ = 0;
    edit_motion_amount_ = 0.6f;
    edit_profile_family_ = 0;
    edit_profile_filter_.clear();
    live_optics_preview_ = false;
    live_fast_resolution_ = false;
    previewing_edit_shot_ = false;
    remove_if_present(edit_job_file_);
    edit_job_file_.clear();
    counted_source_.clear();
    camera_count_ = comparison_view_ = view_ = 0;
    showing_comparison_ = photo_project_ = false;
    orbit_yaw_ = orbit_pitch_ = orbit_roll_ = 0.f;
    orbit_distance_ = 1.;
    first_person_ = false;
    free_view_ = false;
    free_fov_ = 32.3f;
    camera_orbit_depths_.clear();
    camera_local_down_.clear();
    rig_world_down_ = {0.f, 1.f, 0.f};
    pan_x_ = pan_y_ = dolly_ = 0;
    scene_navigation_ = {};
    trim_ = override_fps_ = hold_out_ = false;
    sync_mode_ = 0;
    capture_resolution_index_ = 0;
    capture_png_ = false;
    capture_clock_ = true;
    status_.clear();
}

void Workspace::draw_home() {
    const auto* viewport = ImGui::GetMainViewport();
    if (!ImGui::IsPopupOpen("Project chooser"))
        ImGui::OpenPopup("Project chooser");
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Always, ImVec2(.5f,.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(580.f, viewport->WorkSize.x - 32.f), 0.f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(20.f,20.f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.f);
    const bool opened = ImGui::BeginPopupModal("Project chooser", nullptr,
        ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar(2);
    if (!opened) return;
    fs::path selected;
    const float width = ImGui::GetContentRegionAvail().x;
    const float action_width = (width - ImGui::GetStyle().ItemSpacing.x) * .5f;
    if (theme::primary_button("New Project...", {action_width,40.f})) new_project();
    ImGui::SameLine();
    if (theme::button("Open Project...", {action_width,40.f})) open_project();
    ImGui::Spacing();
    if (!recent_projects_.empty()) {
        theme::heading("Recent projects", 17.f);
        constexpr float row = 46.f;
        const float spacing = ImGui::GetStyle().ItemSpacing.y;
        const float list_height = std::min(3.5f, float(recent_projects_.size()))*(row+spacing)-spacing;
        if (ImGui::BeginChild("Recent projects list", {0.f,list_height}, ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoBackground)) {
            for (const auto& path : recent_projects_) {
                const auto full = path.u8string();
                ImGui::PushID(full.c_str());
                const auto start = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x;
                if (theme::button("##project", {w,row})) selected = path;
                ImGui::SetItemTooltip("%s", full.c_str());
                auto* draw = ImGui::GetWindowDrawList();
                const float y = start.y + row*.5f;
                const auto ink = ImGui::GetColorU32(dim);
                draw->AddRect({start.x+13.f,y-5.f},{start.x+30.f,y+7.f},ink,2.f);
                draw->AddLine({start.x+14.f,y-7.f},{start.x+21.f,y-7.f},ink,2.f);
                draw->PushClipRect({start.x+42.f,start.y},{start.x+w-32.f,start.y+row},true);
                draw->AddText({start.x+42.f,y-ImGui::GetTextLineHeight()*.5f},
                              ImGui::GetColorU32(ImGuiCol_Text), path.stem().u8string().c_str());
                draw->PopClipRect();
                draw->AddLine({start.x+w-20.f,y-4.f},{start.x+w-16.f,y},ink);
                draw->AddLine({start.x+w-16.f,y},{start.x+w-20.f,y+4.f},ink);
                ImGui::PopID();
            }
        }
        ImGui::EndChild();
    }
    if (theme::button("Set up tools")) ImGui::OpenPopup("Set up tools");
    draw_dependency_setup();
    if (!project_.empty() && resume_stage_ != Stage::home) {
        ImGui::SameLine();
        if (theme::button("Return to project")) stage_ = resume_stage_;
    }
    if (!selected.empty()) {
        if (!read_regular_file(selected)) {
            recent_projects_.erase(std::remove(recent_projects_.begin(),recent_projects_.end(),selected),recent_projects_.end());
            status_ = "This project is no longer available at its saved location.";
        } else if (mask_editor_ && (mask_editor_->busy() || mask_editor_->dirty())) {
            status_ = "Finish the mask edit before opening another project.";
        } else {
            open_project_file(selected);
        }
    }
    if (!status_.empty()) ImGui::TextWrapped("%s", status_.c_str());
    if (stage_ != Stage::home) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

bool Workspace::resolved_loma_cache(fs::path& weights, fs::path& engines) const {
    std::error_code error;
    auto check = [&](const fs::path& w, const fs::path& e) -> bool {
        if (!w.empty() && !e.empty() && fs::is_regular_file(w, error) && fs::is_directory(e, error)) {
            weights = w;
            engines = e;
            return true;
        }
        return false;
    };
    if (check(pose_cache_.weights, pose_cache_.engines))
        return true;
    const auto env_defaults = blitz::load_environment_defaults();
    std::vector<fs::path> model_roots;
    for (const auto& ufm : {env_defaults.ufm_weights, env_defaults.ufm_weights_560}) {
        if (!ufm.empty()) {
            model_roots.push_back(ufm.parent_path());
            model_roots.push_back(ufm.parent_path().parent_path());
        }
    }
    if (const auto appdata = blitz::blitz_appdata_directory(); !appdata.empty()) {
        model_roots.push_back(appdata / L"models");
        model_roots.push_back(appdata);
    }
    if (!cli_.empty()) {
        model_roots.push_back(cli_.parent_path() / L"models");
        model_roots.push_back(cli_.parent_path().parent_path() / L"models");
    }
    for (const auto& root : model_roots) {
        if (root.empty()) continue;
        const fs::path w = root / L"LoMa" / L"loma_B128.pth";
        for (const auto& e : {root / L"trt-loma-v1", env_defaults.trt_cache / L"trt-loma-v1", env_defaults.trt_cache}) {
            if (check(w, e))
                return true;
        }
    }
    return false;
}

bool Workspace::validate_pose_cache() {
    return true;
}

bool Workspace::draw_pose_cache_settings() {
    if (theme::button("Choose COLMAP executable...")) {
        const auto path = dialog(window_,false,L"COLMAP executable",L"*.exe",L"exe");
        if (!path.empty()) colmap_executable_ = path;
    }
    if (pose_feature_method_ != 2)
        return false;
    bool changed = false;
    if (theme::button("Choose reconstruction Python...")) {
        const auto path = dialog(window_,false,L"Reconstruction Python",L"python.exe",L"exe");
        if (!path.empty()) {
            auto defaults = blitz::load_environment_defaults();
            defaults.python = path;
            blitz::save_environment_defaults(defaults);
            dense_.python.clear();
            changed = true;
        }
    }
    return changed;
}

void Workspace::draw_initialization() {
    ImGui::Spacing();
    static const char* camera_models[] = {"Simple radial", "Pinhole", "OpenCV"};
    ImGui::TextColored(dim, "Camera calibration: %s",
                       camera_models[std::clamp(video_camera_model_, 0, 2)]);
    ImGui::SetItemTooltip("Frustum overlays use rectified pinhole intrinsics. Radial/OpenCV coefficients are applied during image preparation.");
    ImGui::BeginDisabled(!source_prepared_ || dataset_.empty() || process_.running());
    const auto current = absolute(dataset_);
    const auto parent = current.parent_path();
    const auto fresh_init = fresh_init_archive(parent);
    const bool has_fresh_init = !fresh_init.empty();
    const bool stale_init = !has_fresh_init && !existing_init_archive(parent).empty();
    const bool completed_tracks = (current.filename() == L"init.bin" || current.filename() == L"init.blitzdata") && has_fresh_init;
    const auto dense = saved_dense_archive(parent);
    const bool has_dense = !dense.empty();
    if (dense != inspected_archive_) {
        inspected_archive_ = dense;
        archive_has_frames_ = has_dense && has_saved_dense_frames(dense);
    }
    const bool timed = has_dense ? archive_has_frames_ : dense_method_for_dataset() >= 4;
    if (!has_dense) {
        ImGui::TextWrapped(completed_tracks ? "Using the saved initialization." :
            "Dense reconstruction has not produced an output. Run it before starting Init.");
        if (theme::action_button("Open reconstruction settings", false)) stage_ = Stage::reconstruction;
    }
    ImGui::BeginDisabled(!has_dense);
    if (timed) {
        bool changed = false;
        const bool allow_voxel = init_position_only_ || dense_.motion == 2;
        if ((!init_occupancy_retirement_ || !allow_voxel) && init_matching_.matching_mode == 2)
            init_matching_.matching_mode = 0;
        const bool screen_mode = init_occupancy_retirement_ && init_matching_.matching_mode == 1;

        if (init_occupancy_retirement_) {
            ImGui::SetNextItemWidth(160.f);
            changed |= ImGui::Combo(
                "Matching mode",
                &init_matching_.matching_mode,
                allow_voxel ? "Radius (voxel)\0Screen-space\0Same voxel\0" : "Radius (voxel)\0Screen-space\0");
        }
        if (screen_mode) {
            ImGui::TextWrapped("Screen-space Z-buffered merging with disparity depth tolerance.");
            ImGui::Spacing();
            changed |= theme::numeric_float(
                "Pixel motion threshold (px)", init_matching_.pixel_motion_threshold, 0.1f, 10.0f, "%.2f px", 0, "%.2f");
            ImGui::SetNextItemWidth(110.f);
            changed |= ImGui::InputInt("Min moving frames", &init_matching_.min_moving_frames);
            init_matching_.min_moving_frames = std::clamp(init_matching_.min_moving_frames, 1, 20);
        } else {
            ImGui::TextWrapped("Base voxel is auto-calibrated to scene span / 256.");
            ImGui::Spacing();
            changed |= theme::numeric_float("Voxel multiplier", init_voxel_multiplier_, 0.25f, 4.0f, "%.2fx", 0, "%.2f");
            changed |= theme::numeric_float("Dynamic voxel scale", init_dynamic_voxel_scale_, 0.25f, 4.0f, "%.2fx", 0, "%.2f");
            changed |= theme::numeric_float("Static voxel scale", init_static_voxel_scale_, 0.25f, 8.0f, "%.2fx", 0, "%.2f");
        }
        ImGui::SetNextItemWidth(140.f);
        changed |= ImGui::InputInt("Max trajectories (0 = unlimited)", &init_max_trajectories_, 50000, 250000);
        init_max_trajectories_ = std::max(0, init_max_trajectories_);
        if (dense_.motion != 2)
            changed |= ImGui::Checkbox("Position-only initialization", &init_position_only_);
        if (!init_position_only_ && dense_.motion == 0) {
            if (ImGui::Checkbox("Apply KNN-after velocity correction", &dense_.knn_after))
                autosave_project();
            ImGui::SetItemTooltip("Applies the separate init.knn.bin velocity correction at training time without modifying init.bin.");
        }
        changed |= ImGui::Checkbox("Occupancy retirement (static vs dynamic)", &init_occupancy_retirement_);
        if (init_occupancy_retirement_ && ImGui::CollapsingHeader("Matching and visibility")) {
            changed |= ImGui::Checkbox("Merge full-clip static tracks", &init_matching_.static_merge);
            for (auto& field : init_matching_.fields) {
                const std::string_view key(field.key);
                if (!init_matching_.static_merge && key.substr(0,7) == "static_") continue;
                if (screen_mode && (key == "matching_radius" || key == "empty_voxels")) continue;
                if (init_matching_.matching_mode == 2 && key == "matching_radius") continue;
                ImGui::SetNextItemWidth(90.f);
                if (ImGui::InputFloat(field.label, &field.value, 0, 0, "%.3f")) {
                    field.value = std::clamp(field.value, field.low, field.high);
                    changed = true;
                }
            }
            ImGui::SetNextItemWidth(110.f);
            changed |= ImGui::InputInt("Cameras confirming empty space", &init_matching_.empty_votes);
            init_matching_.empty_votes = std::clamp(init_matching_.empty_votes,1,32);
        }
        if (changed) {
            if (completed_tracks && has_dense) dataset_ = utf8(dense.wstring());
            reconstruction_confirmed_ = false;
            autosave_project();
        }
        ImGui::Spacing();
        if (stale_init)
            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.f),
                               "Dense reconstruction is newer than init.bin — run Init before training.");
        if (theme::action_button(completed_tracks && !changed ? "Rebuild Init" : "Run Init", true))
            start_init_rebuild();
        if (!init_position_only_ && dense_.motion == 0 && (completed_tracks || has_fresh_init)) {
            const bool has_knn_file = read_regular_file(parent / L"init.knn.bin");
            const bool has_fresh_knn = !fresh_knn_sidecar(fresh_init).empty();
            if (theme::action_button(has_knn_file ? "Rebuild KNN-after Correction" : "Build KNN-after Correction", false))
                start_knn_correction();
            ImGui::TextDisabled(has_fresh_knn
                ? "KNN-after sidecar ready (init.knn.bin) — toggle checkbox above without overwriting init.bin."
                : has_knn_file
                    ? "init.knn.bin is older than init.bin — click Rebuild KNN-after Correction to apply it."
                    : "No init.knn.bin sidecar yet (init.bin remains raw).");
        }
        if (theme::action_button("Reset Init Settings", false)) {
            apply_init_defaults();
            if (completed_tracks && has_dense) dataset_ = utf8(dense.wstring());
            reconstruction_confirmed_ = false;
            autosave_project();
        }
    } else {
        ImGui::TextWrapped("Initialize Gaussians from the reconstructed seeds and preview the first camera.");
        bool changed = ImGui::InputInt("Gaussian cap", &cap_, 0);
        cap_ = std::max(1, cap_);
        draw_cap_vram_warning(device_, cap_, offload_adam_, offload_gaussians_, temporal_window_, adam_cache_mib_);
        changed |= ImGui::Checkbox("Adaptive seed scale & opacity", &adaptive_init_);
        changed |= theme::numeric_float("Depth-normal thickness", normal_thickness_, 0.f, 1.f, "%.2f");
        if (changed) {
            init_preview_.reset();
            reconstruction_confirmed_ = false;
            autosave_project();
        }
        if (theme::action_button("Run Init", true)) {
            const auto output = parent / L"init-preview.ppm";
            if (start_job(Stage::init, "Initialization", cli_, {L"preview-initial", dense.wstring(), output.wstring(),
                    L"--cap", std::to_wstring(cap_), L"--adaptive-init", adaptive_init_ ? L"1" : L"0",
                    L"--normal-thickness", std::to_wstring(normal_thickness_),
                    L"--temporal-nyquist", temporal_nyquist_ ? L"1" : L"0",
                    L"--temporal-nyquist-mode", temporal_nyquist_mode_ == 1 ? L"min-gap" :
                                                temporal_nyquist_mode_ == 2 ? L"median-interval" :
                                                temporal_nyquist_mode_ == 3 ? L"1-frame" : L"max-gap",
                    L"--temporal-nyquist-scale", std::to_wstring(temporal_nyquist_scale_),
                    L"--spatial-nyquist", spatial_nyquist_ ? L"1" : L"0",
                    L"--spatial-nyquist-scale", std::to_wstring(spatial_nyquist_scale_),
                    L"--velocity-constraints", velocity_constraints_ ? L"1" : L"0",
                    L"--spatial-antialiasing", spatial_antialiasing_ ? L"1" : L"0",
                    L"--projection", projection_mode_ == 1 ? L"legacy" : L"clamped"})) {
                static_init_source_ = dense;
                reconstruction_confirmed_ = false;
                init_preview_.reset();
                status_ = "Initializing Gaussians...";
            } else status_ = "Unable to start initialization. See the log.";
        }
    }
    ImGui::EndDisabled();
    const bool static_ready = !timed && has_dense && current == dense && reconstruction_confirmed_ &&
                              read_regular_file(parent / L"init-preview.ppm");
    if (static_ready && !init_preview_.image) init_preview_.load(device_, parent / L"init-preview.ppm");
    ImGui::BeginDisabled(process_.running() || !((completed_tracks && current == absolute(dataset_)) || static_ready));
    if (theme::action_button("Continue to training", true))
        continue_to_training();
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void Workspace::draw_reconstruction() {
    ImGui::Spacing();
    if (source_prepared_ && prepared_view_count_ >= 0 && !dataset_.empty()) {
        ImGui::TextColored(dim, photo_project_ ? "Registered photo views: %d" : "Prepared views: %d", prepared_view_count_);
        if (photo_project_ && !input_photos_.empty() && size_t(prepared_view_count_) < input_photos_.size())
            ImGui::TextWrapped("Some photos were not registered. Check overlap and reconstruction settings before training.");
    }
    const bool needs_poses = !photo_project_ && sync_complete_ && (!source_prepared_ || dataset_.empty());
    const bool already_initialized = source_prepared_ && dense_manifest().initialized;
    if (ImGui::BeginTabBar("ReconTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        if (!photo_project_ && sync_complete_ && ImGui::BeginTabItem("Camera Poses")) {
            ImGui::Spacing();
            ImGui::TextWrapped("Estimate camera poses and lenses for the synchronized videos.");
            const char* feature_methods[] = {"SIFT", "LoMa-B128 (COLMAP)", "LoMa-B128 (PyTorch / TRT)"};
            bool settings_changed = ImGui::Combo("Camera features", &pose_feature_method_, feature_methods, IM_ARRAYSIZE(feature_methods));
            if (settings_changed) {
                colmap_executable_.clear();
                fs::path w, e;
                reconstruction_features_ = pose_feature_method_
                    ? (pose_feature_method_ == 2 && resolved_loma_cache(w, e) ? 2048 : default_reconstruction_features) : 8192;
            }
            if (pose_feature_method_ == 0)
                settings_changed |= ImGui::Checkbox("Use alternative SIFT backend", &studio_sift_);
            settings_changed |= draw_pose_cache_settings();
            const char* camera_models[] = {"Simple radial", "Pinhole", "OpenCV"};
            settings_changed |= ImGui::Combo("Camera model", &video_camera_model_, camera_models, IM_ARRAYSIZE(camera_models));
            ImGui::TextWrapped("Simple radial is recommended for unknown lenses. OpenCV adds distortion parameters and needs stronger calibration.");
            ImGui::TextWrapped(pose_feature_method_ == 2
                ? "Original-video focal metadata is used automatically when usable; estimates remain refinable. Missing metadata uses an estimated focal length."
                : "Use LoMa-B128 (PyTorch / TensorRT) to read focal metadata from the original videos.");
            ImGui::SetNextItemWidth(105.f);
            if (ImGui::InputInt("Feature count", &reconstruction_features_, 256, 1024)) {
                reconstruction_features_ = std::clamp(reconstruction_features_, 1024, 32768);
                settings_changed = true;
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::SliderInt("##reconstruction features", &reconstruction_features_, 1024, 32768,
                                 "%d features", ImGuiSliderFlags_Logarithmic))
                settings_changed = true;
            const char* matching[] = {"All camera pairs", "Nearby cameras in listed order"};
            ImGui::TextUnformatted("Pose pair matching");
            ImGui::SetNextItemWidth(-1.f);
            settings_changed |= ImGui::Combo(
                "##pose pair matching", &reconstruction_matching_, matching, IM_ARRAYSIZE(matching));
            ImGui::SetItemTooltip(
                "Controls sparse feature matching used to estimate camera poses. "
                "It does not configure UFM/RoMa dense initialization.");
            if (settings_changed) invalidate_reconstruction();
            ImGui::Spacing();
            if (ImGui::CollapsingHeader("SfM / Calibration geometry")) {
                ImGui::TextWrapped("Legacy COLMAP MVS can seed the pose-calibration moment. UFM and RoMa control their own matcher resolution in the Dense tab.");
                bool mvs_changed = ImGui::Checkbox("Build COLMAP seed geometry", &reconstruction_dense_);
                if (reconstruction_dense_) {
                    ImGui::SetNextItemWidth(105.f);
                    if (ImGui::InputInt("MVS resolution", &reconstruction_dense_resolution_, 128, 512))
                        mvs_changed = true;
                    reconstruction_dense_resolution_ =
                        std::clamp(reconstruction_dense_resolution_, 256, 2000);
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(-1.f);
                    if (ImGui::SliderInt("##dense resolution slider", &reconstruction_dense_resolution_,
                                         256, 2000, "%d px", ImGuiSliderFlags_Logarithmic))
                        mvs_changed = true;
                }
                if (mvs_changed) {
                    invalidate_reconstruction();
                    autosave_project();
                }
            }
            ImGui::Spacing();
            if (theme::action_button(source_prepared_ ? "Rebuild camera poses" : "Run camera poses", false))
                start_video_reconstruction();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Dense")) {
            ImGui::Spacing();
            ImGui::BeginDisabled(!needs_poses && (!source_prepared_ || dataset_.empty()));
            const char* dense_methods[] = {"UFM-Refine 560 (Fast)", "UFM-Refine 980 (High-Res)", "RoMa v2"};
            const int cur_m = dense_method_for_dataset();
            int ui_matcher = (cur_m == 1 || cur_m == 4) ? 1 : ((cur_m == 2 || cur_m == 6) ? 2 : 0);
            bool dense_changed = ImGui::Combo("Matcher", &ui_matcher, dense_methods, IM_ARRAYSIZE(dense_methods));
            if (dense_changed) {
                if (photo_project_ || !dense_manifest().timed)
                    dense_.method = ui_matcher; // 0: UFM-560, 1: UFM-980, 2: RoMa
                else
                    dense_.method = (ui_matcher == 0) ? 5 : (ui_matcher == 1 ? 4 : 6);
            }
            if (ui_matcher == 2) {
                const char* roma_presets[] = {
                    "Turbo (320 px)",
                    "Fast (512 px)",
                    "Base (640 px)",
                    "Precise (800 + 1280 refinement)"
                };
                ImGui::SetNextItemWidth(-1.f);
                if (ImGui::Combo("RoMa preset", &dense_.roma_setting, roma_presets,
                                 IM_ARRAYSIZE(roma_presets)))
                    dense_changed = true;
                ImGui::TextColored(dim, dense_.roma_setting == 3
                    ? "Precise adds the 1280 px refinement pass and the highest-resolution correspondences."
                    : "Lower presets reduce matcher VRAM and runtime while preserving bidirectional Blitz matching.");
            } else {
                ImGui::TextColored(dim, ui_matcher == 0
                    ? "UFM-Refine evaluates at 560 x 420."
                    : "UFM-Refine evaluates at 980 x 644.");
                if (ImGui::Checkbox("Refine UFM with RoMa v2", &dense_.roma_refine))
                    dense_changed = true;
                ImGui::SetItemTooltip("Runs RoMa v2's multi-stage ConvNet refiners (p4->p2->p1) on top of UFM's correspondences.");
            }
            if (!photo_project_ && cur_m >= 4) {
                const char* motion_modes[] = {"6DoF Velocity", "Static Geometry"};
                int ui_motion = (dense_.motion == 2) ? 1 : 0;
                if (ImGui::Combo("Motion", &ui_motion, motion_modes, IM_ARRAYSIZE(motion_modes))) {
                    dense_.motion = (ui_motion == 1) ? 2 : 0;
                    dense_changed = true;
                }
                if (dense_.motion == 0) {
                    if (ImGui::Checkbox("2-frame 6DoF window (t + t+1)", &dense_.temporal_window_2))
                        dense_changed = true;
                    ImGui::SetItemTooltip("Solves t and t+1 jointly (8 views for 4-camera rigs) with rolling feature/pair reuse for cleaner static & moving geometry.");
                }
                const char* dense_pair_modes[] = {
                    "Automatic",
                    "All camera pairs",
                    "Nearest camera",
                    "2 nearest cameras",
                    "3 nearest cameras",
                    "4 nearest cameras",
                    "5 nearest cameras",
                    "6 nearest cameras",
                    "7 nearest cameras"
                };
                int ui_dense_pairs = dense_.spatial_neighbors + 1;
                ImGui::TextUnformatted("Dense camera pairs");
                ImGui::SetNextItemWidth(-1.f);
                if (ImGui::Combo("##dense camera pairs", &ui_dense_pairs,
                                 dense_pair_modes, IM_ARRAYSIZE(dense_pair_modes))) {
                    dense_.spatial_neighbors = ui_dense_pairs - 1;
                    dense_changed = true;
                }
                ImGui::SetItemTooltip(
                    "Controls UFM/RoMa dense correspondence matching. "
                    "Automatic uses the matcher default; All camera pairs sets spatial neighbors to zero.");
                dense_changed |= ImGui::Checkbox("Calibrate camera colors", &dense_.calibrate_colors);
            }
            ImGui::SetNextItemWidth(110.f);
            dense_changed |= ImGui::InputInt("Frame step", &dense_.frame_step);
            dense_.frame_step = std::max(1, dense_.frame_step);
            // Keep fast/verified defaults active under the hood.
            dense_.exposure_selection = 1;
            if (!photo_project_ && cur_m >= 4 && ImGui::CollapsingHeader("Cloud filters", ImGuiTreeNodeFlags_DefaultOpen)) {
                const auto raw = absolute(dataset_).parent_path() / L"dense.bin";
                if (filter_archive_ != raw || filter_archive_present_ != read_regular_file(raw)) {
                    filter_archive_ = raw;
                    filter_archive_present_ = read_regular_file(raw);
                    std::ifstream stream(raw, std::ios::binary);
                    filter_replay_ = stream && read_dense_manifest(stream).filter_replay;
                }
                const bool legacy = filter_archive_present_ && !filter_replay_;
                ImGui::BeginDisabled(legacy);
                const char* checks[] = {"Off", "Depth and color", "Recover ray gaps"};
                ImGui::TextUnformatted("Verification");
                ImGui::SetNextItemWidth(-1.f);
                dense_changed |= ImGui::Combo("##verification", &dense_.verify_depth_color, checks, IM_ARRAYSIZE(checks));
                dense_changed |= ImGui::Checkbox("Cross-view depth consistency", &dense_.cross_view_filter);
                ImGui::EndDisabled();
                dense_changed |= theme::numeric_float("Depth edge threshold (0 disables)", dense_.depth_edge_percent, 0.f, 25.f, "%.1f%%", 0, "%.1f");
                if (legacy) ImGui::TextWrapped("This archive supports depth-edge edits. Editing verification needs the original match observations, saved by new reconstructions.");
                ImGui::BeginDisabled(!filter_archive_present_ || process_.running());
                if (theme::action_button("Apply filters to cloud", false)) {
                    const auto python = reconstruction_python(dense_.python, cli_.parent_path());
                    const auto filtered = raw.parent_path() / L"dense-filtered.bin";
                    if (python.empty()) status_ = "Choose a reconstruction Python environment.";
                    else if (start_job(Stage::reconstruction, "Filtering cloud", cli_, {
                        L"reconstruct-dense", raw.wstring(), filtered.wstring(), L"--python", python.wstring(),
                        L"--filter-cloud", raw.wstring(), L"--verify-depth-color", std::to_wstring(dense_.verify_depth_color),
                        L"--cross-view-filter", dense_.cross_view_filter ? L"1" : L"0",
                        L"--depth-edge-relative", std::to_wstring(dense_.depth_edge_percent / 100.f)})) {
                        dense_dataset_ = filtered;
                        dense_source_ = prepared_dataset_.empty() ? absolute(dataset_) : prepared_dataset_;
                        status_ = "Filtering saved reconstruction...";
                    }
                }
                ImGui::EndDisabled();
            }
            dense_.use_trt = blitz::reconstruction_defaults::use_trt;
            if (!photo_project_)
                dense_.save_depth = blitz::reconstruction_defaults::save_depth_timed;
            if (ImGui::CollapsingHeader("Paths & Environment", ImGuiTreeNodeFlags_None)) {
                auto env_defaults = blitz::load_environment_defaults();
                if (cur_m == 3 && theme::button("Choose first depth frame...")) {
                    const auto file = dialog(window_,false,L"Numbered depth frame",L"*.npz",L"npz");
                    if (!file.empty()) depth_first_file_ = file;
                }
                if (ui_matcher != 2) {
                    const bool is_980 = cur_m == 1 || cur_m == 4;
                    if (theme::button("UFM checkpoint...")) {
                        const auto path = dialog(window_, false, L"UFM checkpoint folder", L"*", L"", true);
                        if (!path.empty()) {
                            (is_980 ? env_defaults.ufm_weights : env_defaults.ufm_weights_560) = path;
                            blitz::save_environment_defaults(env_defaults);
                            dense_.ufm_weights.clear();
                            dense_changed = true;
                        }
                    }
                    if (!dense_.ufm_weights.empty()) {
                        ImGui::SameLine();
                        if (theme::small_button("Use default##ufm")) {
                            dense_.ufm_weights.clear();
                            dense_changed = true;
                        }
                    }
                    const auto& active_ufm = !dense_.ufm_weights.empty()
                        ? dense_.ufm_weights
                        : (is_980 ? env_defaults.ufm_weights : env_defaults.ufm_weights_560);
                    if (!active_ufm.empty())
                        ImGui::TextColored(dim, "%s (%s)", active_ufm.filename().u8string().c_str(),
                                           !dense_.ufm_weights.empty() ? "project" : "default");
                    if (theme::button("TensorRT cache...")) {
                        const auto path = dialog(window_, false, L"UFM TensorRT cache folder", L"*", L"", true);
                        if (!path.empty()) {
                            env_defaults.trt_cache = path;
                            blitz::save_environment_defaults(env_defaults);
                            dense_.trt_cache.clear();
                            dense_changed = true;
                        }
                    }
                    if (!dense_.trt_cache.empty()) {
                        ImGui::SameLine();
                        if (theme::small_button("Use default##trt")) {
                            dense_.trt_cache.clear();
                            dense_changed = true;
                        }
                    }
                    const auto& active_trt = !dense_.trt_cache.empty() ? dense_.trt_cache : env_defaults.trt_cache;
                    if (!active_trt.empty())
                        ImGui::TextColored(dim, "%s (%s)", active_trt.filename().u8string().c_str(),
                                           !dense_.trt_cache.empty() ? "project" : "default");
                }
                if (theme::button("Python environment...")) {
                    const auto python = dialog(window_, false, L"Python with dense matcher installed", L"python.exe", L"exe");
                    if (!python.empty()) {
                        env_defaults.python = python;
                        blitz::save_environment_defaults(env_defaults);
                        dense_.python.clear();
                        dense_changed = true;
                    }
                }
                if (!dense_.python.empty()) {
                    ImGui::SameLine();
                    if (theme::small_button("Use default##py")) {
                        dense_.python.clear();
                        dense_changed = true;
                    }
                }
                std::string py_source;
                const auto active_py = reconstruction_python(dense_.python, cli_.parent_path(), &py_source);
                if (!active_py.empty())
                    ImGui::TextColored(dim, "%s: %s", py_source.c_str(), active_py.u8string().c_str());
                else
                    ImGui::TextColored(dim, "Python: %s", py_source.c_str());
            }
            if (dense_changed)
                autosave_project();
            ImGui::Spacing();
            if (needs_poses)
                ImGui::TextWrapped("Reconstruction will estimate camera poses, prepare the synchronized frames, then run the dense matcher.");
            if (theme::action_button(needs_poses ? "Run reconstruction" :
                                     already_initialized ? "Rebuild dense reconstruction" : "Run dense reconstruction", true)) {
                if (needs_poses) start_video_reconstruction(true);
                else start_dense_reconstruction();
            }
            if (theme::action_button("Reset Reconstruction Settings", false)) {
                apply_reconstruction_defaults();
                autosave_project();
            }
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::Spacing();
    ImGui::BeginDisabled(!source_prepared_ || dataset_.empty());
    ImGui::BeginDisabled(!already_initialized && saved_dense_archive(absolute(dataset_).parent_path()).empty());
    if (theme::action_button("Continue to Init", true)) {
        stage_ = Stage::init;
        autosave_project();
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

void Workspace::open_mask_editor() {
    if (mask_editor_ && mask_editor_->open())
        return;
    try {
        const auto source = absolute(dataset_);
        auto folder = mask_folder_;
        if (folder.empty()) {
            const auto& anchor = project_.empty() ? source : project_;
            folder = anchor.parent_path()/(anchor.stem().wstring()+L".masks");
        }
        mask_editor_ = std::make_unique<MaskEditor>(source,folder,device_,cli_,[this] {
            const auto model = dialog(window_,false,L"Local SAM model directory",L"*",L"",true);
            if (model.empty())
                return MaskEditor::SamSettings{};
            const auto python = dialog(window_,false,L"Python with PyTorch and Transformers",
                                       L"python.exe",L"exe");
            return MaskEditor::SamSettings{model,python};
        });
        mask_folder_ = std::move(folder);
        autosave_project();
    } catch (const std::exception& error) {
        status_ = error.what();
    }
}

void Workspace::start_background_removal() {
    if (process_.running())
        return;
    const auto interpreter = reconstruction_python(dense_.python, cli_.parent_path());
    if (interpreter.empty()) {
        status_ = "Python was not found. Choose a reconstruction Python environment or set BLITZ_PYTHON.";
        return;
    }

    fs::path source;
    if (!dataset_.empty() && read_regular_file(absolute(dataset_))) {
        source = absolute(dataset_);
    } else if (!prepared_dataset_.empty() && read_regular_file(prepared_dataset_)) {
        source = prepared_dataset_;
    } else if (!project_.empty()) {
        const auto rec_images = project_.parent_path() / L"dataset.reconstruction" / L"images";
        std::error_code ec;
        if (fs::is_directory(rec_images, ec))
            source = rec_images;
    }
    if (source.empty() && !frame_folder_source_.empty()) {
        std::error_code ec;
        if (fs::is_directory(frame_folder_source_, ec))
            source = frame_folder_source_;
    }
    if (source.empty()) {
        status_ = "Run Camera Poses or import camera frame folders first so frames are available to mask.";
        return;
    }

    auto folder = mask_folder_;
    if (folder.empty()) {
        const auto& anchor = project_.empty() ? source : project_;
        folder = anchor.parent_path() / (anchor.stem().wstring() + L".masks");
    }

    const wchar_t* model_names[] = {L"sam_auto", L"sam", L"deeplabv3", L"mediapipe"};
    std::vector<std::wstring> args{
        L"remove-background",
        source.wstring(),
        folder.wstring(),
        L"--model", model_names[std::clamp(mask_model_, 0, 3)],
        L"--threshold", std::to_wstring(mask_threshold_),
        L"--dilate", std::to_wstring(mask_dilate_),
        L"--fill-holes", mask_fill_holes_ ? L"1" : L"0",
        L"--keep-largest", mask_keep_largest_ ? L"1" : L"0",
        L"--invert", mask_invert_ ? L"1" : L"0",
        L"--stride", std::to_wstring(std::max(1, mask_stride_)),
        L"--overwrite", L"1",
        L"--python", interpreter.wstring()
    };
    if (!mask_sam_model_.empty()) {
        std::error_code ec;
        if (fs::is_directory(mask_sam_model_, ec))
            args.insert(args.end(), {L"--sam-model", mask_sam_model_.wstring()});
    }

    if (start_job(Stage::masking, "Background removal", cli_, args)) {
        mask_folder_ = folder;
        mask_running_ = true;
        status_ = "Removing background and generating foreground masks...";
        autosave_project();
    } else {
        status_ = "Unable to start background removal. See the log.";
    }
}

void Workspace::finish_background_removal() {
    mask_running_ = false;
    std::size_t mask_count = 0;
    std::error_code ec;
    if (!mask_folder_.empty() && fs::is_directory(mask_folder_, ec)) {
        for (const auto& entry : fs::directory_iterator(mask_folder_, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == L".png")
                ++mask_count;
        }
    }
    if (process_.exit_code() == 0) {
        status_ = "Background removal complete (" + std::to_string(mask_count) + " mask files saved).";
        autosave_project();
    } else {
        status_ = "Background removal failed or was cancelled. See the log.";
    }
}

void Workspace::draw_masking() {
    ImGui::Spacing();
    ImGui::TextUnformatted("Background Removal & Masking");
    ImGui::TextColored(dim, "Remove background before Dense Reconstruction, Init, and Training. Camera Poses stay unmasked.");
    {
        std::error_code src_ec;
        if ((!dataset_.empty() && read_regular_file(absolute(dataset_))) ||
            (!prepared_dataset_.empty() && read_regular_file(prepared_dataset_))) {
            ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.55f, 1.f), "Source: Undistorted dataset frames (1:1 aligned with Dense / Init / Train)");
        } else if (!frame_folder_source_.empty() && fs::is_directory(frame_folder_source_, src_ec)) {
            ImGui::TextColored(dim, "Source: Raw frames (masks will automatically undistort alongside images during Reconstruction)");
        } else {
            ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.f), "Source: Run Camera Poses / Prepare Videos first to extract undistorted frames for masking");
        }
    }
    ImGui::Spacing();

    const char* models[] = {
        "SAM + Auto Subject (Best quality)",
        "SAM (Local / Prompted weights)",
        "DeepLabV3-ResNet101 (Fast CUDA Person)",
        "MediaPipe Subject (Fast CPU)"
    };
    ImGui::BeginDisabled(process_.running());
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::Combo("##MaskModel", &mask_model_, models, IM_ARRAYSIZE(models)))
        autosave_project();

    if (mask_model_ == 0 || mask_model_ == 1) {
        ImGui::Spacing();
        ImGui::TextColored(dim, "SAM model folder (optional — uses HuggingFace cache if blank):");
        const std::string sam_txt = mask_sam_model_.empty() ? "(auto: facebook/sam-vit-base)" : mask_sam_model_.u8string();
        ImGui::TextWrapped("%s", sam_txt.c_str());
        if (theme::button("Choose SAM folder...")) {
            const auto chosen = dialog(window_, false, L"Local Transformers SAM model directory", L"*", L"", true);
            if (!chosen.empty()) {
                mask_sam_model_ = chosen;
                autosave_project();
            }
        }
        if (!mask_sam_model_.empty()) {
            ImGui::SameLine();
            if (theme::button("Clear##sam_model")) {
                mask_sam_model_.clear();
                autosave_project();
            }
        }
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextUnformatted("Mask Refinement");
    if (ImGui::SliderFloat("Threshold", &mask_threshold_, 0.10f, 0.90f, "%.2f"))
        autosave_project();
    if (ImGui::SliderInt("Edge expand (px)", &mask_dilate_, -15, 25))
        autosave_project();
    if (ImGui::SliderInt("Frame stride", &mask_stride_, 1, 8))
        autosave_project();
    if (ImGui::Checkbox("Fill interior holes", &mask_fill_holes_))
        autosave_project();
    if (ImGui::Checkbox("Keep largest subject only", &mask_keep_largest_))
        autosave_project();
    if (ImGui::Checkbox("Invert mask (remove subject instead)", &mask_invert_))
        autosave_project();

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextUnformatted("Apply Masks To Pipeline");
    if (ImGui::Checkbox("Dense Reconstruction (skip background compute & depth)", &mask_apply_dense_))
        autosave_project();
    if (ImGui::Checkbox("Init (exclude background trajectories)", &mask_apply_init_))
        autosave_project();
    if (ImGui::Checkbox("Training (--mask-edits)", &mask_apply_train_))
        autosave_project();
    ImGui::TextColored(dim, "Camera Poses: unmasked (preserves full background features for pose estimation)");

    ImGui::Spacing();
    std::size_t mask_count = 0;
    std::error_code ec;
    if (!mask_folder_.empty() && fs::is_directory(mask_folder_, ec)) {
        for (const auto& entry : fs::directory_iterator(mask_folder_, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == L".png")
                ++mask_count;
        }
    }
    if (mask_count > 0)
        ImGui::TextColored(dim, "Active masks: %zu files in %s", mask_count, mask_folder_.filename().u8string().c_str());
    else
        ImGui::TextColored(dim, "No masks generated yet.");

    ImGui::Spacing();
    if (theme::action_button("Remove Background (Generate Masks)", true))
        start_background_removal();

    if (!dataset_.empty() && read_regular_file(absolute(dataset_))) {
        if (theme::action_button("Open Manual / SAM Point Editor...", false))
            open_mask_editor();
    }
    if (!mask_folder_.empty() && theme::action_button("Clear Mask Folder", false)) {
        mask_folder_.clear();
        status_ = "Mask folder cleared.";
        autosave_project();
    }
    if (theme::action_button("Continue to Reconstruction", false)) {
        stage_ = Stage::reconstruction;
        autosave_project();
    }
    ImGui::EndDisabled();

    if (mask_running_ && process_.running()) {
        ImGui::Spacing();
        if (theme::action_button("Cancel Background Removal")) {
            process_.stop();
            status_ = "Cancelling background removal...";
        }
    }
}

void Workspace::draw_training() {
    ImGui::Spacing();
    ImGui::BeginDisabled(process_.running());
    if (ImGui::BeginTabBar("TrainingTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        if (ImGui::BeginTabItem("Run")) {
            ImGui::Spacing();
            ImGui::TextColored(dim, "%s", fs::path(wide(dataset_)).filename().u8string().c_str());
            ImGui::TextUnformatted("Output folder");
            ImGui::SetNextItemWidth(-76.f);
            ImGui::InputText("##output", &output_);
            ImGui::SameLine();
            if (theme::button("Browse##training output")) {
                const auto parent = dialog(window_, false, L"Parent folder for training output", L"*", L"", true);
                if (!parent.empty()) {
                    auto name = absolute(output_).filename();
                    if (name.empty()) name = L"training-run";
                    output_ = utf8((parent / name).wstring());
                }
            }
            ImGui::Spacing();
            ImGui::BeginDisabled(!training_checkpoint_.empty());
            const int train_views = training_view_count();
            property_label("Iterations");
            {
                const float unit_width = 84.f;
                const float spacing = ImGui::GetStyle().ItemSpacing.x;
                const float input_width = std::max(80.f, ImGui::GetContentRegionAvail().x - unit_width - spacing);
                ImGui::SetNextItemWidth(input_width);
                if (train_by_epochs_) {
                    if (ImGui::InputFloat("##Epochs", &epochs_, 1.f, 5.f, "%.2f")) {
                        epochs_ = std::max(0.01f, epochs_);
                        if (train_views > 0)
                            steps_ = std::max(1, int(std::lround(double(epochs_) * double(train_views))));
                    }
                    if (train_views > 0)
                        steps_ = std::max(1, int(std::lround(double(epochs_) * double(train_views))));
                } else {
                    if (ImGui::InputInt("##Iterations", &steps_, 0))
                        steps_ = std::max(1, steps_);
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(unit_width);
                int unit_mode = train_by_epochs_ ? 1 : 0;
                const char* units[] = {"Steps", "Epochs"};
                if (ImGui::Combo("##Iteration unit", &unit_mode, units, IM_ARRAYSIZE(units))) {
                    const bool next_by_epochs = unit_mode == 1;
                    if (next_by_epochs != train_by_epochs_) {
                        train_by_epochs_ = next_by_epochs;
                        if (train_by_epochs_ && train_views > 0)
                            epochs_ = std::max(0.01f, float(double(steps_) / double(train_views)));
                        else if (!train_by_epochs_ && train_views > 0)
                            steps_ = std::max(1, int(std::lround(double(epochs_) * double(train_views))));
                    }
                }
                if (train_views > 0) {
                    if (train_by_epochs_)
                        ImGui::TextDisabled("= %d steps (%d training views)", steps_, train_views);
                    else
                        ImGui::TextDisabled("= %.2f epochs (%d training views)", double(steps_) / double(train_views), train_views);
                } else if (train_by_epochs_) {
                    ImGui::TextDisabled("Select a dataset to resolve steps");
                }
            }
            property_label("Primitive cap");
            ImGui::InputInt("##Primitive cap", &cap_, 0);
            cap_ = std::max(1, cap_);
            draw_cap_vram_warning(device_, cap_, offload_adam_, offload_gaussians_, temporal_window_, adam_cache_mib_);
            const char* resolutions[] = {"Sampled resolution ramp", "Full resolution", "Half resolution",
                                         "Quarter resolution", "Eighth resolution", "Custom divisor", "Spectral resolution ramp"};
            property_label("Resolution");
            ImGui::Combo("##training resolution", &resolution_index_, resolutions, IM_ARRAYSIZE(resolutions));
            if (resolution_index_ == 5) {
                property_label("Divisor");
                ImGui::InputInt("##Resolution divisor", &custom_resolution_);
            } else if (resolution_index_ == 0 || resolution_index_ == spectral_ramp_resolution_index) {
                static constexpr int ramp_divisors[] = {0, 4, 6, 8, 12, 16, 24, 32};
                const char* ramp_starts[] = {"Auto (spectral energy)", "1/4 (divisor 4)", "1/6 (divisor 6)",
                                             "1/8 (divisor 8)", "1/12 (divisor 12)", "1/16 (divisor 16)",
                                             "1/24 (divisor 24)", "1/32 (divisor 32)"};
                int start_idx = 0;
                for (int i = 0; i < IM_ARRAYSIZE(ramp_divisors); ++i)
                    if (ramp_divisors[i] == ramp_start_divisor_) { start_idx = i; break; }
                property_label("Ramp start");
                if (ImGui::Combo("##ramp start divisor", &start_idx, ramp_starts, IM_ARRAYSIZE(ramp_starts)))
                    ramp_start_divisor_ = ramp_divisors[start_idx];
                ImGui::SetItemTooltip("Lowest resolution divisor where the spatial ramp begins. For 4K/5K/6K footage, 1/8 to 1/16 starts much faster and builds coarse geometry cleanly before ramping up.");
            }
            ImGui::SetNextItemWidth(140.f);
            ImGui::Checkbox("Adaptive seed scale & opacity", &adaptive_init_);
            ImGui::EndDisabled();
            ImGui::Spacing();
            ImGui::Checkbox("Save checkpoints", &save_checkpoint_);
            if (save_checkpoint_) {
                ImGui::SetNextItemWidth(120.f);
                ImGui::InputDouble("Interval (min)", &checkpoint_minutes_, 1., 10., "%.1f");
            }
            ImGui::Spacing();
            ImGui::TextUnformatted("Resume from checkpoint");
            if (theme::action_button("Load Checkpoint...", false)) choose_training_checkpoint();
            if (!training_checkpoint_.empty()) {
                ImGui::TextWrapped("%s", training_checkpoint_.c_str());
                if (theme::small_button("Clear checkpoint")) training_checkpoint_.clear();
            }
            if (!initial_model_.empty()) {
                ImGui::TextUnformatted("Saved starting scene");
                ImGui::TextWrapped("%s", initial_model_.c_str());
                if (theme::small_button("Clear scene")) initial_model_.clear();
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Rendering")) {
            ImGui::Spacing();
            const int prev_renderer = training_renderer_index_;
            if (draw_renderer_controls(training_renderer_index_) && prev_renderer != training_renderer_index_) {
                blitz::TrainingOptions mode_defaults;
                mode_defaults.renderer = blitz::RayRenderMode(training_renderer_index_);
                ray_core_size_ = mode_defaults.ray_core_size;
                ray_core_ramp_ = mode_defaults.uses_ray_core_ramp();
            }
            if (training_renderer_index_ >= 2) {
                const int default_k = blitz::default_ray_core_size(blitz::RayRenderMode(training_renderer_index_));
                const int effective_k = ray_core_size_ ? ray_core_size_ : default_k;
                int core_opt = ray_core_size_ == 4 ? 1 : (ray_core_size_ == 8 ? 2 : (ray_core_size_ == 16 ? 3 : 0));
                const char* auto_label = default_k == 4 ? "Auto (4)" : "Auto (16)";
                const char* core_options[] = {auto_label, "4", "8", "16"};
                if (ImGui::Combo("Core size (K)", &core_opt, core_options, 4))
                    ray_core_size_ = core_opt == 0 ? 0 : (core_opt == 1 ? 4 : (core_opt == 2 ? 8 : 16));
                ImGui::SetItemTooltip("Exact per-ray core slots (4, 8, or 16). Defaults to 4 for Epanechnikov and 16 for Hybrid/Weighted ray compositing.");
                if (effective_k > 1) {
                    ImGui::Checkbox("Ramp core size to 75%", &ray_core_ramp_);
                    ImGui::SetItemTooltip("Gradually ramps core size up to the target K by 75% of training (e.g. 1->2->3->4 for K=4, 2->4->8->16 for K=16), aligned with the resolution ramp.");
                }
            }
            ImGui::BeginDisabled(!training_checkpoint_.empty());
            ImGui::Checkbox("Spatial anti-aliasing", &spatial_antialiasing_);
            if (ImGui::CollapsingHeader("Advanced rasterization")) {
                const char* inherited = initial_model_.empty() ? "Clamped (default)" : "Match initial scene";
                const char* projection_options[] = {inherited, "Unclamped", "Clamped footprint"};
                ImGui::Combo("Footprint projection", &projection_mode_, projection_options, 3);
                ImGui::SetItemTooltip("The clamped convention limits splat footprints near the image boundary and uses a higher near-depth cutoff.");
            }
            // Project value 0 inherits the degree (SH1 for new scenes); -1 selects DC only.
            const bool inherit = !initial_model_.empty();
            int degree = sh_degree_ < 0 ? 0 : sh_degree_ ? sh_degree_ : inherit ? 4 : 1;
            const char* degrees[] = {"SH0", "SH1", "SH2", "SH3", "Match initial scene"};
            if (ImGui::Combo("SH degree", &degree, degrees, inherit ? 5 : 4))
                sh_degree_ = degree == 0 ? -1 : degree == 4 ? 0 : degree;
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Densification")) {
            ImGui::Spacing();
            // Always use GPU population recycling.
            population_recycling_ = true;
            gpu_split_selection_ = true;
            screen_densification_ = false;
            int growth_mode = quadratic_growth_ ? 1 : 0;
            if (ImGui::Combo("Population schedule", &growth_mode, "Fixed percentage\0Quadratic\0"))
                quadratic_growth_ = growth_mode == 1;
            ImGui::SetNextItemWidth(120.f);
            ImGui::InputInt("Densify start (step)", &densify_from_, 50, 200);
            densify_from_ = std::max(1, densify_from_);
            float densify_pct = densify_fraction_ * 100.f;
            if (theme::numeric_float("Densify until (%)", densify_pct, 10.f, 100.f, "%.0f%%", 0, "%.0f"))
                densify_fraction_ = std::clamp(densify_pct * 0.01f, 0.1f, 1.f);
            if (quadratic_growth_) {
                ImGui::TextWrapped("Grow at the start, every 500 iterations thereafter, and at the cutoff.");
            } else {
                float growth_pct = densify_growth_ * 100.f;
                if (theme::numeric_float("Growth per event (%)", growth_pct, 0.f, 10.f, "%.2f%%", 0, "%.2f"))
                    densify_growth_ = std::clamp(growth_pct * 0.01f, 0.f, 1.f);
                ImGui::SetItemTooltip("Ordinary Gaussian growth allowance per densification event (default 0.30%%).");
            }
            float ramp_pct = ramp_fraction_ * 100.f;
            if (theme::numeric_float("Resolution ramp until (%)", ramp_pct, 10.f, 100.f, "%.0f%%", 0, "%.0f"))
                ramp_fraction_ = std::clamp(ramp_pct * 0.01f, 0.1f, 1.f);
            ImGui::Spacing();
            ImGui::Checkbox("Motion-error spawning", &motion_spawning_);
            if (motion_spawning_) {
                float inj_pct = spawning_fraction_ * 100.f;
                if (theme::numeric_float("Spawning at (%)", inj_pct, 10.f, 100.f, "%.0f%%", 0, "%.0f"))
                    spawning_fraction_ = std::clamp(inj_pct * 0.01f, 0.1f, 1.f);
                ImGui::SetNextItemWidth(120.f);
                ImGui::DragInt("Spawning rounds", &spawning_rounds_, 1, 1, 64, "%d", ImGuiSliderFlags_AlwaysClamp);
                ImGui::Checkbox("Score motion across neighboring frames", &neighbor_motion_score_);
                ImGui::SetItemTooltip("Normalizes spawning RGB error against adjacent frames so fast-moving regions are scored fairly.");
                float reserve_pct = cap_ > 0 ? float(double(spawning_settings_.reserve) * 100.0 / double(cap_)) : 0.f;
                if (theme::numeric_float("Spawning reserve (%)", reserve_pct, 0.f, 80.f, "%.0f%%", 0, "%.0f")) {
                    spawning_settings_.reserve = reserve_pct <= 0.f
                        ? 0
                        : std::max(1, int(std::llround(double(reserve_pct) * 0.01 * double(cap_))));
                }
                ImGui::SetItemTooltip("Percentage of primitive capacity reserved for motion-error spawning (0%% = automatic 20%%).");
                ImGui::Combo("Spawning budget", &spawning_budget_mode_, "Divided reserve\0Per-timestamp %\0");
                ImGui::SetItemTooltip("Divided reserve allocates the round's reserved budget across timestamps by error; Per-timestamp % caps each timestamp to a percentage of view pixels.");
                if (spawning_budget_mode_ == 1) {
                    float ts_pct = spawning_timestamp_fraction_ * 100.f;
                    if (theme::numeric_float("Seeds per timestamp (%)", ts_pct, 0.1f, 50.f, "%.2f%%", 0, "%.2f"))
                        spawning_timestamp_fraction_ = std::clamp(ts_pct * 0.01f, 0.001f, 1.f);
                    ImGui::SetItemTooltip("Maximum spawned seeds per timestamp as a percentage of image pixels (default 3.00%%).");
                }
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Optimization")) {
            ImGui::Spacing();
            ImGui::Checkbox("Scale learning rates by scene extent", &extent_scaled_rates_);
            ImGui::SetItemTooltip("Scales position, velocity, and time learning rates to the camera rig extent.");
            ImGui::Checkbox("Constrain velocity by size and lifetime", &velocity_constraints_);
            ImGui::SetItemTooltip("Damps unphysical velocities relative to each Gaussian's spatial size and temporal lifetime.");
            ImGui::Checkbox("Temporal Nyquist floor", &temporal_nyquist_);
            ImGui::SetItemTooltip("Prevents Gaussians from collapsing thinner than the capture temporal floor (eliminates temporal flicker).");
            if (temporal_nyquist_) {
                ImGui::Indent(16.f);
                ImGui::Combo("Temporal gap basis", &temporal_nyquist_mode_,
                             "Max gap (combined)\0Min gap (combined)\0Frame interval (median)\0" "1 frame\0");
                ImGui::SetItemTooltip("Max/Min gap uses the combined timeline across all views; Frame interval uses median per-camera spacing; 1 frame uses dataset frame_interval.");
                theme::numeric_float("Temporal Nyquist scale", temporal_nyquist_scale_, .1f, 4.f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
                ImGui::SetItemTooltip("Multiplier on the temporal floor. 1.00x = 2x gap full 1/255 cutoff width (0.50x = 1x gap, 2.00x = 4x gap).");
                ImGui::Unindent(16.f);
            }
            ImGui::Checkbox("Spatial Nyquist floor", &spatial_nyquist_);
            ImGui::SetItemTooltip("Prevents Gaussians from shrinking below the pixel footprint floor across training cameras (eliminates aliasing needles).");
            if (spatial_nyquist_) {
                ImGui::Indent(16.f);
                theme::numeric_float("Spatial Nyquist scale (px)", spatial_nyquist_scale_, .1f, 4.f, "%.2f px", ImGuiSliderFlags_AlwaysClamp);
                ImGui::SetItemTooltip("Minimum Gaussian semi-axis in pixels at the 1/255 iso-contour (default 1.00 px).");
                ImGui::Unindent(16.f);
            }
            ImGui::BeginDisabled(training_renderer_index_ != 0);
            theme::numeric_float("Gaussian dropout", gaussian_dropout_, 0.f, .95f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            theme::numeric_float("Directional SH dropout", sh_dropout_, 0.f, .95f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (gaussian_dropout_ || sh_dropout_) {
                ImGui::InputInt("Dropout ramp (0 = full run)", &dropout_steps_, 100, 1000);
                dropout_steps_ = std::max(0, dropout_steps_);
            }
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Losses")) {
            ImGui::Spacing();
            theme::numeric_float("SSIM weight", ssim_weight_, 0.f, 1.f, "%.2f");
            if (training_renderer_index_ == ellipsoid_renderer_index && ImGui::CollapsingHeader("Ellipsoid overlap regularization")) {
                ImGui::DragFloat("Core depth distortion", &core_distortion_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::DragFloat("Core color variance", &core_color_variance_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::InputInt("Core reg interval", &core_reg_interval_, 1, 16);
                core_reg_interval_ = std::clamp(core_reg_interval_, 1, 1024);
                ImGui::DragFloat("Ellipsoid opacity reg", &ellipsoid_opacity_regularizer_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::DragFloat("Ellipsoid scale reg", &ellipsoid_scale_regularizer_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
            }
            int photometric_mode = ppisp_ ? 2 : color_correction_ ? 1 : 0;
            if (ImGui::Combo("Camera photometric", &photometric_mode,
                             "Off\0Fixed camera color correction\0PPISP (camera + exposure)\0")) {
                ppisp_ = photometric_mode == 2;
                color_correction_ = photometric_mode == 1;
                color_auto_select_ = false;
            }
            if (photometric_mode == 1)
                ImGui::Checkbox("Compare color correction on held-out views", &color_auto_select_);
            theme::numeric_float("Depth-normal thickness", normal_thickness_, 0.f, 1.f, "%.2f");
            if (ImGui::CollapsingHeader("Shape regularization")) {
                ImGui::DragFloat("Anisotropy weight", &anisotropy_weight_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::DragFloat("Effective-rank weight", &effective_rank_weight_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::InputInt("Shape warmup", &shape_warmup_);
                shape_warmup_ = std::max(0, shape_warmup_);
            }
            if (ImGui::CollapsingHeader("Surface consistency")) {
                if (training_renderer_index_ == 0) {
                    ImGui::DragFloat("Measured depth weight", &depth_supervision_, .001f, 0.f, 1.f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::DragFloat("Visibility weight", &visibility_supervision_, .001f, 0.f, 1.f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::DragFloat("Measured normal weight", &normal_supervision_, .001f, 0.f, 1.f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
                    if (normal_supervision_ > 0.f)
                        ImGui::Combo("Normal prediction", &normal_mode_, "Rendered depth\0Gaussian orientation\0");
                }
                ImGui::DragFloat("Depth distortion", &depth_distortion_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::DragFloat("RGB distortion", &rgb_distortion_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                if (training_renderer_index_ == 0)
                    ImGui::DragFloat("Normal consistency", &normal_distortion_, .0001f, 0.f, 1.f, "%.5f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::InputInt("Distortion warmup", &distortion_warmup_);
                distortion_warmup_ = std::max(0, distortion_warmup_);
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Pruning")) {
            ImGui::Spacing();
            ImGui::Checkbox("Near-camera pruning", &near_camera_pruning_);
            ImGui::Checkbox("Depth-supported geometry pruning", &depth_geometry_pruning_);
            ImGui::Checkbox("Observation clock & stale recycling", &observation_clock_);
            if (training_renderer_index_ == 0) {
                ImGui::Combo("Post-growth pruning", &post_growth_pruning_, "Off\0Full sensitivity sweeps\0Online sensitivity\0");
            } else {
                int ray_prune = post_growth_pruning_ == 2 ? 1 : 0;
                if (ImGui::Combo("Post-growth pruning", &ray_prune, "Off\0Online sensitivity\0"))
                    post_growth_pruning_ = ray_prune ? 2 : 0;
            }
            ImGui::BeginDisabled(training_renderer_index_ != 0);
            ImGui::InputInt("Validated prune interval", &validated_prune_interval_, 100, 1000);
            validated_prune_interval_ = std::max(0, validated_prune_interval_);
            ImGui::EndDisabled();
            ImGui::InputInt("Periodic opacity pruning (0 = off)", &opacity_prune_period_, 100, 1000);
            opacity_prune_period_ = std::max(0, opacity_prune_period_);
            if (training_renderer_index_ == 0) {
                ImGui::Combo("Export pruning", &export_pruning_, "Invisible\0Aggressive\0Source-validated\0Sensitivity sweep\0");
            } else {
                int geometric_export = export_pruning_ == 1 ? 1 : 0;
                if (ImGui::Combo("Export pruning", &geometric_export, "Invisible\0Aggressive\0"))
                    export_pruning_ = geometric_export;
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Memory")) {
            ImGui::Spacing();
            if (training_checkpoint_.empty()) ImGui::Checkbox("Train SH in BF16", &bf16_sh_);
            else ImGui::TextDisabled("SH precision from checkpoint");
            ImGui::Checkbox("Save 8-bit SH", &quantize_sh_);
            ImGui::Checkbox("Lossless scene compression", &compress_scene_);
            ImGui::Spacing();
            ImGui::Checkbox("Offload Adam to host RAM", &offload_adam_);
            if (offload_adam_) {
                ImGui::InputInt("GPU Adam cache (MiB)", &adam_cache_mib_);
                adam_cache_mib_ = std::clamp(adam_cache_mib_, 0, 65536);
            }
            ImGui::Checkbox("Offload Gaussians to host RAM", &offload_gaussians_);
            ImGui::InputInt("Frames per time window (0 = auto)", &temporal_window_);
            ImGui::SetItemTooltip("Active time window size for temporal offloading and auto-offload (0 = auto 24-48 frames).");
            temporal_window_ = std::clamp(temporal_window_, 0, 1'000'000);
            ImGui::BeginDisabled(!temporal_window_ && !offload_gaussians_ && !(offload_adam_ && adam_cache_mib_));
            ImGui::Checkbox("Keep synced cameras together", &temporal_capture_groups_);
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::Spacing();
    ImGui::BeginDisabled(!training_checkpoint_.empty());
    if (theme::action_button("Reset Training Settings", false)) {
        apply_training_defaults();
        autosave_project();
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
}

std::filesystem::path Workspace::render_scene_path() const {
    const auto dir = absolute(output_);
    const auto ply = dir / "scene.ply";
    if (read_regular_file(ply)) return ply;
    const auto legacy = dir / "scene.blitz";
    return read_regular_file(legacy) ? legacy : ply;
}

void Workspace::draw_export() {
    ensure_edit_synced();
    ImGui::BeginDisabled(process_.running());
    if (ImGui::BeginTabBar("RenderInspectorTabs",
                           ImGuiTabBarFlags_FittingPolicyResizeDown |
                           ImGuiTabBarFlags_NoCloseWithMiddleMouseButton)) {
        if (ImGui::BeginTabItem("Scene")) {
            draw_edit_scene();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Camera")) {
            draw_edit_camera_and_shots();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Lens")) {
            draw_edit_optics();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Effects")) {
            draw_edit_finishing_and_fx();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Output")) {
            draw_edit_framing_and_export();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::EndDisabled();
}

void Workspace::draw_project_bar() {
    const char* labels[] = {photo_project_ ? "Photos" : "Sync", "Reconstruction", "Init", "Train", "Render / Edit"};
    const Stage stages[] = {Stage::source, Stage::reconstruction, Stage::init, Stage::training, Stage::render};
    const float width = ImGui::GetContentRegionAvail().x;
    const bool compact = width < 920.f;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.f, 8.f));
    ImGui::BeginChild("Project bar", ImVec2(0.f, compact ? 88.f : 48.f),
                      ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    ImGui::PopStyleVar();
    const float start = ImGui::GetCursorPosX();
    const float span = ImGui::GetContentRegionAvail().x;
    const float top = ImGui::GetCursorPosY();
    constexpr float gap = 3.f;
    float tab_width = 0.f;
    for (const auto label : labels)
        tab_width = std::max(tab_width, ImGui::CalcTextSize(label).x + 24.f);
    const float tabs_width = tab_width * IM_ARRAYSIZE(labels) + gap * (IM_ARRAYSIZE(labels)-1);
    const float tabs_left = start + (span - tabs_width) * .5f;
    ImGui::BeginDisabled(process_.running());
    if (theme::button("Home", ImVec2(54.f, 32.f))) {
        resume_stage_ = stage_;
        stage_ = Stage::home;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const float title_left = ImGui::GetCursorPosX();
    const float save_left = start + span - 98.f;
    const float title_right = compact ? save_left : tabs_left;
    const std::string title = project_.empty() ? "Untitled project" : project_.stem().u8string();
    const auto pos = ImGui::GetCursorScreenPos();
    const float available = std::max(1.f, title_right - title_left - 10.f);
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(pos, ImVec2(pos.x + available, pos.y + 32.f), true);
    draw->AddText(ImVec2(pos.x, pos.y + (32.f - ImGui::GetTextLineHeight()) * .5f),
                  ImGui::GetColorU32(ImGuiCol_Text), title.c_str());
    draw->PopClipRect();
    ImGui::Dummy(ImVec2(available, 32.f));
    if (ImGui::IsItemHovered() && ImGui::CalcTextSize(title.c_str()).x > available)
        ImGui::SetTooltip("%s", title.c_str());
    ImGui::SetCursorPos(ImVec2(save_left, top));
    if (theme::primary_button("Save project", ImVec2(98.f, 32.f))) save_project();
    ImGui::SetCursorPos(ImVec2(tabs_left, top + (compact ? 40.f : 0.f)));
    ImGui::BeginDisabled(process_.running());
    for (int i = 0; i < IM_ARRAYSIZE(stages); ++i) {
        if (i) ImGui::SameLine(0.f, gap);
        const bool available = stage_available(int(stages[i]));
        ImGui::BeginDisabled(!available);
        const bool active = stage_ == stages[i];
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_TabSelected));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_TabHovered));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_TabSelected));
        if (theme::button(labels[i], ImVec2(tab_width, 32.f)))
            stage_ = stages[i];
        if ((!available || process_.running()) &&
            ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayNormal)) {
            const char* hints[] = {"", "Prepare or synchronize the capture first",
                "Prepare the camera poses and dataset first", "Continue from Init first",
                "Train and save a scene first"};
            ImGui::SetTooltip("%s", process_.running() ? "Wait for the current operation to finish" : hints[i]);
        }
        ImGui::PopStyleColor(active ? 3 : 2);
        ImGui::EndDisabled();
    }
    ImGui::EndDisabled();
    ImGui::EndChild();
}

bool Workspace::start_job(Stage stage, const char* label, const fs::path& executable,
                          const std::vector<std::wstring>& args, bool continuing) {
    if (!process_.start(executable,args)) return false;
    const auto now = GetTickCount64();
    auto& timing = stage_timings_[stage];
    if (!continuing || timing.label != label) timing.start = now;
    timing.label = label;
    timing.phase_start = now;
    timing.end = 0;
    timed_stage_ = stage;
    return true;
}

void Workspace::draw_job_time() {
    const auto found = stage_timings_.find(stage_);
    if (found == stage_timings_.end()) return;
    const auto& timing = found->second;
    const auto now = timing.end ? timing.end : GetTickCount64();
    auto text = timing.label + " elapsed  " + clock_text((now-timing.start)/1000.);
    if (!timing.end) {
        const auto progress = job_progress(process_.log(),training_);
        const auto interval = (now-timing.phase_start)/1000.;
        const double rate = training_ ? progress.rate : interval > 0 ? progress.done/interval : 0.;
        if (!paused_ && !stopping_ && rate > 0 && progress.done < progress.total) {
            const double remaining = (progress.total-progress.done)/rate;
            if (std::isfinite(remaining) && remaining < 1e12)
                text += std::string("   ") + progress.phase + "  " + clock_text(std::ceil(remaining));
        }
    }
    ImGui::TextWrapped("%s",text.c_str());
}

void Workspace::draw_workflow() {
    draw_job_time();
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.f, 6.f));
    ImGui::BeginChild("Workflow settings", ImVec2(0.f, stage_ == Stage::training ? -86.f : 0.f),
                      ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoBackground);
    ImGui::PopStyleVar();
    if (process_.running() && (!dense_dataset_.empty() || !static_init_source_.empty() ||
        preparing_ || video_stage_ != VideoStage::idle || export_stage_ != ExportStage::idle)) {
        if (theme::action_button("Cancel current operation")) {
            process_.stop();
            status_ = "Cancelling current operation";
        }
    }
    switch (stage_ == Stage::home ? (resume_stage_ == Stage::home ? Stage::source : resume_stage_) : stage_) {
    case Stage::source:
        if (photo_project_) {
            draw_photos();
            ImGui::BeginDisabled(process_.running());
            if (theme::action_button("Import COLMAP folder"))
                import_source(dialog(window_, false, L"Undistorted COLMAP folder", L"*", L"", true));
            ImGui::EndDisabled();
        } else {
            draw_capture();
        }
        break;
    case Stage::masking:
        // Legacy saved projects pointing to Stage::masking fall back into Sync (Mask sidebar tab).
        stage_ = Stage::source;
        draw_capture();
        break;
    case Stage::reconstruction:
        if (photo_stage_ != PhotoStage::idle && process_.running()) {
            ImGui::BeginDisabled(reconstruction_cancelled_);
            if (theme::action_button("Cancel reconstruction")) {
                reconstruction_cancelled_ = true;
                process_.stop();
                status_ = "Cancelling reconstruction";
            }
            ImGui::EndDisabled();
        } else if (reconstruction_needs_retry_) {
            if (photo_project_ && !colmap_source_.empty()) {
                if (theme::action_button("Retry COLMAP import")) {
                    const auto source = colmap_source_;
                    import_source(source);
                }
            } else if (photo_project_ && !photo_images_.empty()) {
                if (theme::action_button("Retry photo reconstruction")) {
                    const auto images = photo_images_;
                    reconstruct_photos({}, images);
                }
            } else if (!input_videos_.empty() && theme::action_button("Return to video settings")) {
                stage_ = Stage::source;
            }
        }
        ImGui::BeginDisabled(process_.running());
        draw_reconstruction();
        ImGui::EndDisabled();
        break;
    case Stage::init:
        draw_initialization();
        break;
    case Stage::training:
        draw_training();
        break;
    case Stage::render: draw_export(); break;
    case Stage::home: break;
    }
    ImGui::EndChild();
    if (stage_ == Stage::training) {
        if (training_) {
            const int iteration = job_progress(process_.log(),true).done;
            const auto label = iteration > 0 ? std::to_string(iteration) + " / " + std::to_string(steps_) : "Preparing training...";
            ImGui::ProgressBar(float(iteration) / std::max(1, steps_), ImVec2(-1.f, 0.f), label.c_str());
            const float width = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f;
            ImGui::BeginDisabled(stopping_);
            if (theme::button(paused_ ? "Resume" : "Pause", ImVec2(width, 38.f)))
                control(paused_ ? "run" : "pause");
            ImGui::SameLine();
            if (theme::button("Stop and save", ImVec2(width, 38.f)))
                control("stop");
            ImGui::EndDisabled();
        } else {
            ImGui::TextColored(dim, "%s", status_.empty() ? "Ready to train" : status_.c_str());
            ImGui::BeginDisabled(process_.running());
            if (theme::action_button(training_checkpoint_.empty() ? "Start training" : "Resume training", true))
                start_training();
            ImGui::EndDisabled();
        }
    }
}

void Workspace::invalidate_cloud() {
    ++cloud_generation_;
    attempted_cloud_.clear();
    gpu_viewer_.reset();
}

void Workspace::draw_preview() {
    const float footer_height = log_expanded_
        ? std::max(152.f, ImGui::GetContentRegionAvail().y * .22f)
        : 48.f;
    const float timeline_height = stage_ == Stage::render ? (edit_timeline_minimized_ ? 40.f : 234.f) : 0.f;
    ImGui::BeginChild("Canvas", ImVec2(0.f, -footer_height - timeline_height - 8.f), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

    // Unified live viewport module across Reconstruction, Training, and Render.
    const bool show_gaussians = stage_ == Stage::training || stage_ == Stage::render;
    fs::path cloud;
    if (!show_gaussians && !dataset_.empty()) {
        const auto source = absolute(dataset_);
        const auto parent_dir = source.parent_path();
        cloud = saved_dense_archive(parent_dir);
        if (cloud.empty() || (stage_ == Stage::init &&
            (source.filename() == L"init.bin" || source.filename() == L"init.blitzdata") &&
            archive_not_older_than(source, cloud)))
            cloud = source;
        if (stage_ == Stage::reconstruction && (!gpu_viewer_ || gpu_viewer_->source() != cloud) && !read_regular_file(cloud))
            cloud = source;
        if (cloud_load_.valid() && cloud_load_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            auto loaded = cloud_load_.get();
            if (loading_cloud_ == cloud && cloud_generation_ == loading_generation_) {
                if (loaded->ready()) {
                    gpu_viewer_ = std::move(loaded);
                    point_cloud_time_ = gpu_viewer_->first_time();
                    point_cloud_camera_ = -1;
                    point_cloud_playing_ = false;
                } else status_ = loaded->error();
            } else attempted_cloud_.clear();
        }
        if (!cloud_load_.valid() && (!gpu_viewer_ || gpu_viewer_->source() != cloud) &&
            attempted_cloud_ != cloud && read_regular_file(cloud)) {
            attempted_cloud_ = loading_cloud_ = cloud;
            loading_generation_ = cloud_generation_;
            Microsoft::WRL::ComPtr<ID3D11Device> device = device_;
            cloud_load_ = std::async(std::launch::async,[device,cloud] {
                auto viewer = std::make_unique<GpuPointViewer>(device.Get());
                viewer->load(cloud,1000000);
                return viewer;
            });
        }
    }
    const bool has_cloud = !(stage_ == Stage::init && init_preview_.image) && !cloud.empty() && gpu_viewer_ && gpu_viewer_->ready() && gpu_viewer_->source() == cloud;
    const bool has_scene = show_gaussians && (live_preview_ || (!output_.empty() && read_regular_file(render_scene_path())) ||
                                              (stage_ == Stage::render && has_active_edit_scene()));
    const bool has_gaussians = show_gaussians && (preview_.image || has_scene || training_);
    if (show_gaussians && has_scene && !live_preview_ && !process_.running())
        start_live_preview();

    ImVec2 scene_image_min{}, scene_image_max{};
    if (show_gaussians) {
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const bool camera_crop = previewing_edit_shot_ || !preview_path_.empty();
        if (preview_.image) {
            draw_image(preview_, "", !camera_crop);
        } else {
            draw_image(preview_, training_
                ? "Waiting for the first training frame…"
                : "No trained Gaussian scene yet.");
        }

        scene_image_min = ImGui::GetItemRectMin();
        scene_image_max = ImGui::GetItemRectMax();
        if (preview_.image) {
            const float scale = camera_crop
                ? std::min(avail.x / preview_.width, avail.y / preview_.height)
                : std::max(avail.x / preview_.width, avail.y / preview_.height);
            scene_image_min = {origin.x+(avail.x-preview_.width*scale)*.5f, origin.y+(avail.y-preview_.height*scale)*.5f};
            scene_image_max = {scene_image_min.x+preview_.width*scale,scene_image_min.y+preview_.height*scale};
            if (camera_crop) {
                const ImVec2 canvas_max{origin.x + avail.x, origin.y + avail.y};
                auto* dl = ImGui::GetWindowDrawList();
                const ImU32 passepartout = IM_COL32(8, 10, 14, 185);
                if (scene_image_min.y > origin.y)
                    dl->AddRectFilled(origin, ImVec2(canvas_max.x, scene_image_min.y), passepartout);
                if (scene_image_max.y < canvas_max.y)
                    dl->AddRectFilled(ImVec2(origin.x, scene_image_max.y), canvas_max, passepartout);
                if (scene_image_min.x > origin.x)
                    dl->AddRectFilled(ImVec2(origin.x, scene_image_min.y), ImVec2(scene_image_min.x, scene_image_max.y), passepartout);
                if (scene_image_max.x < canvas_max.x)
                    dl->AddRectFilled(ImVec2(scene_image_max.x, scene_image_min.y), ImVec2(canvas_max.x, scene_image_max.y), passepartout);
                dl->AddRect(scene_image_min, scene_image_max, IM_COL32(255, 210, 120, 220), 0.f, 0, 1.5f);
            }
        }

    } else if (stage_ == Stage::init && init_preview_.image) {
        draw_image(init_preview_, "");
    } else if (has_cloud) {
        gpu_viewer_->free_fov = free_fov_;
        gpu_viewer_->camera_speed = camera_speed_;
        gpu_viewer_->playback_fps = float(std::max(1.,video_fps_));
        gpu_viewer_->first_person = first_person_;
        gpu_viewer_->draw_canvas(point_cloud_time_, point_cloud_playing_, playback_.rate, playback_.loop,
            point_cloud_size_, point_cloud_camera_, show_frustums_, point_cloud_motion_filter_,
            point_cloud_tint_motion_);
        set_navigation_mode(gpu_viewer_->first_person);
    } else {
        ImGui::TextDisabled("%s", cloud_load_.valid() ? "Loading point cloud..." : stage_ == Stage::init ? "Run Init to preview initialized tracks." :
                            "Run reconstruction to preview the point cloud.");
    }
    if (has_cloud || show_gaussians) {
        const bool cloud_player = has_cloud && !show_gaussians;
        const int subdivisions = cloud_player
            ? std::max(1, -preview_sample_fps_)
            : std::max(0, -preview_sample_fps_);
        const float playback_start = cloud_player ? gpu_viewer_->first_time() : 0.f;
        const float playback_end = cloud_player ? gpu_viewer_->last_time() : 1.f;
        const SubframeTimeline grid{
            cloud_player ? int(gpu_viewer_->frame_count()) : live_frame_count_,
            subdivisions, live_camera_times_
        };
        const double intervals = cloud_player ? 0. : preview_sample_fps_ * playback_.duration;
        const int frames = cloud_player
            ? std::max(1, (int(gpu_viewer_->frame_count()) - 1) * subdivisions + 1)
            : subdivisions ? grid.last()+1 : intervals > 0. ? int(std::ceil(intervals)) + 1 :
              live_frame_count_;
        const bool timed = !subdivisions && !cloud_player && intervals == 0. && frames > 0 && int(live_camera_times_.size()) == frames;
        const auto frame_time = [&](int i) {
            if (cloud_player) {
                const int base = i / subdivisions;
                const int remainder = i % subdivisions;
                const float a = gpu_viewer_->time_for_frame(std::size_t(base));
                if (remainder == 0 || base + 1 >= int(gpu_viewer_->frame_count()))
                    return a;
                const float b = gpu_viewer_->time_for_frame(std::size_t(base + 1));
                return a + (b - a) * (float(remainder) / float(subdivisions));
            }
            if (subdivisions) return grid.at(i);
            if (intervals > 0.) return float(std::min(1., i / intervals));
            return timed ? live_camera_times_[i] : float(i)/std::max(1,frames-1);
        };
        float& time = cloud_player ? point_cloud_time_ : playback_.time;
        bool& playing = cloud_player ? point_cloud_playing_ : playback_.playing;
        int frame = cloud_player ? 0 : int(std::round(time*std::max(0,frames-1)));
        if (cloud_player) {
            int nearest = 0;
            float distance = std::numeric_limits<float>::infinity();
            for (int i = 0; i < frames; ++i) {
                const float next_distance = std::abs(frame_time(i) - time);
                if (next_distance >= distance)
                    break;
                distance = next_distance;
                nearest = i;
            }
            frame = nearest;
        }
        if (intervals > 0.) frame = time >= 1.f ? frames-1 : int(std::round(time * intervals));
        if (subdivisions && !cloud_player) frame = grid.nearest(time);
        if (timed) {
            auto next = std::lower_bound(live_camera_times_.begin(),live_camera_times_.end(),time);
            frame = std::min(frames-1,int(next-live_camera_times_.begin()));
            if (frame > 0 && time-frame_time(frame-1) < frame_time(frame)-time) --frame;
        }
        const bool was_playing = playing;
        const float previous_rate = playback_.rate;
        const int previous_fps = preview_sample_fps_;
        const int seek = scene_player_.draw(frame,frames,cloud_player || training_ || live_preview_,playing,playback_.rate,playback_.loop,true,&preview_sample_fps_);
        if (previous_fps != preview_sample_fps_) live_dirty_ = true;
        if (playback_.rate != previous_rate) live_audio_.set_rate(playback_.rate);
        if (!cloud_player && playing != was_playing) {
            set_scene_playing(playing);
        }
        if (seek >= 0) {
            time = frame_time(seek);
            live_dirty_ = true;
        } else if (cloud_player) {
            time = std::clamp(time, playback_start, playback_end);
        }
    }
    // Shared source and navigation controls stay in place when the canvas changes.
    if (has_gaussians || has_cloud) {
        const bool cloud_visible = !show_gaussians && has_cloud;
        const ImVec2 origin = ImGui::GetWindowPos();
        ImGui::SetCursorScreenPos(ImVec2(origin.x + 14.f, origin.y + 14.f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.f, 8.f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.f, 5.f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.f, 6.f));
        const auto& style = ImGui::GetStyle();
        const auto checkbox_width = [&](const char* label) {
            return ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label).x;
        };
        const float reset_width = ImGui::CalcTextSize("Reset").x + 2.f * style.FramePadding.x;
        const bool free = cloud_visible ? point_cloud_camera_ < 0 : free_view_;
        const bool compact_toolbar = ImGui::GetWindowWidth() < 560.f;
        const float single_row = 118.f + 100.f + 92.f + checkbox_width("Frustums") + reset_width
            + (free || stage_ == Stage::render ? 95.f : 0.f) +
              (has_cloud ? 104.f + checkbox_width("Tint") + 112.f : 0.f)
            + (4 + int(free) + 3 * int(has_cloud)) * style.ItemSpacing.x + 2.f * style.WindowPadding.x + 2.f;
        const float width = std::clamp(ImGui::GetWindowWidth() - 28.f, 1.f, single_row);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::viewer_glass);
        if (ImGui::BeginChild("SceneToolbar", ImVec2(width, 0.f),
                              ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            const auto continue_row = [&](float next_width) {
                if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + next_width <= right)
                    ImGui::SameLine();
            };
            int navigation = first_person_ ? 1 : 0;
            ImGui::SetNextItemWidth(compact_toolbar ? 92.f : 118.f);
            if (ImGui::Combo("##Navigation", &navigation, "Orbit\0First person\0")) {
                set_navigation_mode(navigation == 1);
            }
            continue_row(compact_toolbar ? 82.f : 100.f);
            const int cameras = training_ ? int(training_camera_views_.size()) :
                cloud_visible ? int(gpu_viewer_->camera_count()) : live_camera_count_;
            int& camera = cloud_visible ? point_cloud_camera_ : view_;
            ImGui::SetNextItemWidth(compact_toolbar ? 82.f : 100.f);
            const std::string label = free ? "Free" : "Cam " + std::to_string(std::max(0, camera));
            ImGui::BeginDisabled(cameras == 0);
            if (ImGui::BeginCombo("##SceneCamera", label.c_str())) {
                if (ImGui::Selectable("Free", free)) {
                    if (cloud_visible) camera = -1;
                    else {
                        free_view_ = true;
                        live_dirty_ = true;
                    }
                }
                for (int i=0; i<cameras; ++i) {
                    const std::string name = "Cam " + std::to_string(i);
                    if (ImGui::Selectable(name.c_str(), !free && camera == i)) {
                        if (cloud_visible) {
                            camera = i;
                            gpu_viewer_->snap_to_camera(i);
                        } else {
                            snap_scene_camera(i);
                            if (training_) request_training_view(i);
                        }
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            if (stage_ == Stage::render && !cloud_visible) {
                const bool cam_active = previewing_edit_shot_ || !preview_path_.empty();
                const float btn_w = compact_toolbar ? 78.f : 110.f;
                continue_row(btn_w);
                const char* btn_label = cam_active ? (compact_toolbar ? "Cam (0)" : "Camera View") : (compact_toolbar ? "Cam (0)" : "Camera View");
                const bool clicked = cam_active
                    ? theme::primary_button(btn_label, ImVec2(btn_w, 0.f))
                    : ImGui::Button(btn_label, ImVec2(btn_w, 0.f));
                if (clicked) toggle_edit_shot_preview();
                ImGui::SetItemTooltip("Toggle shot camera path view (0 / Numpad 0)");
            }
            const bool show_fov = free || previewing_edit_shot_;
            if (show_fov) {
                float toolbar_fov = free_fov_;
                if (stage_ == Stage::render && previewing_edit_shot_ && !edit_.shots.empty()) {
                    const auto& shot = edit_.shots[std::clamp(
                        active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
                    try {
                        const auto* scene = edit_.find_scene(shot.scene_id);
                        if (scene) {
                            const auto base = project_.empty()
                                ? fs::current_path() : project_.parent_path();
                            const auto evaluated = blitz::effects::evaluate_shot_frame(
                                edit_, shot,
                                blitz::effects::resolve_capture_times(*scene, base),
                                double(playback_.time) * shot.duration,
                                edit_.output.width, edit_.output.height);
                            toolbar_fov = float(evaluated.vertical_fov_deg);
                        }
                    } catch (...) {
                        toolbar_fov = free_fov_;
                    }
                }
                continue_row(compact_toolbar ? 82.f : 95.f);
                ImGui::SetNextItemWidth(compact_toolbar ? 82.f : 95.f);
                if (ImGui::DragFloat("##FreeFov",&toolbar_fov,.25f,5.f,170.f,"FOV %.1f deg",ImGuiSliderFlags_AlwaysClamp)) {
                    if (!previewing_edit_shot_)
                        free_fov_ = toolbar_fov;
                    if (stage_ == Stage::render && previewing_edit_shot_ && !edit_.shots.empty()) {
                        auto& shot = edit_.shots[std::clamp(
                            active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
                        if (!shot.keyframes.empty()) {
                            const double at = double(playback_.time) * shot.duration;
                            const double focal = blitz::effects::vertical_fov_to_focal_length(
                                toolbar_fov, shot.sensor_width_mm,
                                edit_.output.width, edit_.output.height);
                            auto existing = std::find_if(
                                shot.keyframes.begin(), shot.keyframes.end(),
                                [&](const auto& key) { return std::abs(key.at - at) < 1e-4; });
                            if (existing != shot.keyframes.end()) {
                                existing->focal_mm = focal;
                                active_edit_key_ = int(std::distance(
                                    shot.keyframes.begin(), existing));
                            } else {
                                const auto* scene = edit_.find_scene(shot.scene_id);
                                if (scene) {
                                    try {
                                        const auto base = project_.empty()
                                            ? fs::current_path() : project_.parent_path();
                                        const auto evaluated = blitz::effects::evaluate_shot_frame(
                                            edit_, shot,
                                            blitz::effects::resolve_capture_times(*scene, base),
                                            at, edit_.output.width, edit_.output.height);
                                        auto key = blitz::effects::keyframe_from_camera(
                                            evaluated.camera, at, evaluated.focus_m,
                                            shot.sensor_width_mm);
                                        key.focal_mm = focal;
                                        key.target = evaluated.target;
                                        key.has_focus = true;
                                        key.focus_m = evaluated.focus_m;
                                        shot.imported_poses.clear();
                                        shot.keyframes.push_back(std::move(key));
                                        std::sort(
                                            shot.keyframes.begin(), shot.keyframes.end(),
                                            [](const auto& a, const auto& b) {
                                                return a.at < b.at;
                                            });
                                        const auto inserted = std::lower_bound(
                                            shot.keyframes.begin(), shot.keyframes.end(), at,
                                            [](const auto& key, double time) {
                                                return key.at < time;
                                            });
                                        active_edit_key_ = int(std::distance(
                                            shot.keyframes.begin(), inserted));
                                    } catch (const std::exception& e) {
                                        status_ = std::string("Unable to key FOV: ") + e.what();
                                    }
                                }
                            }
                            if (previewing_edit_shot_)
                                stop_live_preview();
                            autosave_project();
                        }
                    }
                    live_dirty_ = true;
                }
                ImGui::SetItemTooltip("Vertical field of view");
            }
            if (!compact_toolbar) {
                continue_row(92.f);
                ImGui::SetNextItemWidth(92.f);
                ImGui::DragFloat("##CamSpeed", &camera_speed_, 0.02f, 0.05f, 20.f, "Speed %.2fx",
                                 ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_Logarithmic);
                ImGui::SetItemTooltip("Camera pan, dolly, and keyboard movement speed");
            }
            if (!compact_toolbar) {
                continue_row(checkbox_width("Frustums"));
                if (ImGui::Checkbox("Frustums", &show_frustums_) && !cloud_visible) live_dirty_ = true;
            }
            ImGui::BeginDisabled(training_);
            if (has_cloud) {
                ImGui::BeginDisabled(!cloud_visible);
                continue_row(104.f);
                ImGui::SetNextItemWidth(104.f);
                if (gpu_viewer_->dense_frames()) {
                    int raw_filter = (point_cloud_motion_filter_ == 3) ? 2 : (point_cloud_motion_filter_ == 1 ? 1 : 0);
                    if (ImGui::Combo("##MotionFilter", &raw_filter, "All\0Static\0Velocity\0"))
                        point_cloud_motion_filter_ = (raw_filter == 2) ? 3 : raw_filter;
                    ImGui::SetItemTooltip("Filter dense reconstruction points by fitted velocity");
                } else {
                    ImGui::Combo("##MotionFilter", &point_cloud_motion_filter_, "All\0Clip-long\0Short-lived\0Velocity\0");
                    ImGui::SetItemTooltip("Clip-long: full-clip static\nShort-lived: retired by occupancy/color\nVelocity: non-zero speed");
                }
                continue_row(checkbox_width("Tint"));
                ImGui::Checkbox("Tint", &point_cloud_tint_motion_);
                ImGui::SetItemTooltip(gpu_viewer_->dense_frames()
                    ? "Orange: velocity > 0\nBlue: zero velocity"
                    : "Orange: velocity > 0\nMagenta: short-lived (0 velocity)\nBlue: clip-long static");
                continue_row(112.f);
                ImGui::SetNextItemWidth(112.f);
                ImGui::DragFloat("##PtSize", &point_cloud_size_, .05f, 1.f, 6.f, "Size %.1f px", ImGuiSliderFlags_AlwaysClamp);
                ImGui::EndDisabled();
            }
            ImGui::EndDisabled();
            continue_row(reset_width);
            if (theme::button("Reset")) {
                if (cloud_visible) { point_cloud_camera_=-1; gpu_viewer_->reset_camera(); }
                else {
                    orbit_yaw_=orbit_pitch_=orbit_roll_=0.f;
                    pan_x_=pan_y_=dolly_=0.;
                    live_dirty_=true;
                }
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(3);
    }
    if (show_gaussians && (stage_ == Stage::render || stage_ == Stage::training) && scene_render_displayed_ &&
        preview_.image) {
        const auto image_min = scene_image_min, image_max = scene_image_max;
        auto source = saved_cameras_file(absolute(output_));
        if (stage_ == Stage::render) {
            const auto active_cameras = active_edit_cameras_arg();
            if (!preview_path_.empty())
                source = preview_path_;
            else if (active_cameras != L"-" && !active_cameras.empty())
                source = fs::path(active_cameras);
        }
        if (!read_regular_file(source)) source = absolute(dataset_);
        std::error_code error;
        const auto modified = fs::last_write_time(source, error);
        if (error) {
            render_cameras_.clear();
            render_rig_cameras_.clear();
            render_rig_group_ = 0;
        }
        if (!error && (source != render_camera_source_ || modified != render_camera_mtime_)) {
            render_camera_source_ = source;
            render_camera_mtime_ = modified;
            render_cameras_.clear();
            render_rig_cameras_.clear();
            render_camera_times_.clear();
            render_rig_group_ = 0;
            try {
                std::vector<blitz::Camera> raw_cams;
                if (blitz::is_camera_file(source)) {
                    render_cameras_ = blitz::load_cameras(source);
                    raw_cams.reserve(render_cameras_.size());
                    for (const auto& s : render_cameras_) raw_cams.push_back(s.camera);
                } else {
                    const auto data = blitz::load_dataset(source, false);
                    render_cameras_.reserve(data.views.size());
                    raw_cams.reserve(data.views.size());
                    for (const auto& view : data.views) {
                        render_cameras_.push_back({view.camera, view.time});
                        raw_cams.push_back(view.camera);
                    }
                }
                render_rig_cameras_ = unique_rig_cameras(raw_cams);
                render_rig_group_ = int(render_rig_cameras_.size());
                render_down_ = blitz::rig_down_axis(render_rig_cameras_);
            } catch (...) {
                render_cameras_.clear();
                render_rig_cameras_.clear();
                render_camera_times_.clear();
                render_rig_group_ = 0;
            }
        }
        if (show_frustums_ && !render_rig_cameras_.empty() && std::isfinite(orbit_distance_) && orbit_distance_ > 0) {
            try {
                blitz::Camera current{};
                bool have_current = false;
                if (stage_ == Stage::render && previewing_edit_shot_ && !free_view_ && !edit_.shots.empty()) {
                    const auto& shot = edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
                    if (!shot.keyframes.empty() || !shot.imported_poses.empty()) {
                        const auto* scene = edit_.find_scene(shot.scene_id);
                        if (scene) {
                            const auto base = project_.empty() ? fs::current_path() : project_.parent_path();
                            const auto evaluated = blitz::effects::evaluate_shot_frame(
                                edit_, shot, blitz::effects::resolve_capture_times(*scene, base),
                                double(playback_.time) * shot.duration,
                                edit_.output.width, edit_.output.height);
                            current = evaluated.camera;
                            have_current = true;
                        }
                    }
                }
                if (!have_current) {
                    const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
                    current = blitz::move_camera(blitz::roll_camera(
                        blitz::orbit_camera(render_rig_cameras_[std::size_t(slot)], orbit_yaw_, orbit_pitch_,
                                            rotation_distance(), render_down_),
                        orbit_roll_), pan_x_, pan_y_, dolly_);
                    blitz::set_vertical_fov(current, preview_fov());
                }
                const float fsize = compute_frustum_length(
                    render_rig_cameras_, float(orbit_distance_) * render_frustum_size_);
                draw_camera_frustums(ImGui::GetWindowDrawList(), image_min, image_max,
                                     render_rig_cameras_, current, free_view_ ? -1 : view_, fsize);
            } catch (...) { /* A malformed pose should not prevent drawing the image. */ }
        }
    }
    if (stage_ == Stage::render && !previewing_edit_shot_ && preview_.image &&
        !render_rig_cameras_.empty() && std::isfinite(orbit_distance_) && orbit_distance_ > 0 &&
        scene_image_max.x > scene_image_min.x && scene_image_max.y > scene_image_min.y) {
        try {
            ensure_edit_synced();
            const auto& shot = edit_.shots[std::size_t(active_edit_shot_)];
            const auto* scene = edit_.find_scene(shot.scene_id);
            const auto base = project_.empty() ? fs::current_path() : project_.parent_path();
            if (scene && !shot.keyframes.empty()) {
                const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
                blitz::Camera viewer_cam = blitz::move_camera(blitz::roll_camera(
                    blitz::orbit_camera(render_rig_cameras_[std::size_t(slot)], orbit_yaw_, orbit_pitch_,
                                        rotation_distance(), render_down_),
                    orbit_roll_), pan_x_, pan_y_, dolly_);
                blitz::set_vertical_fov(viewer_cam, preview_fov());
                const auto captures = blitz::effects::resolve_capture_times(*scene, base);
                const double local_t = double(playback_.time) * shot.duration;
                const auto current = blitz::effects::evaluate_shot_frame(
                    edit_, shot, captures, local_t, edit_.output.width, edit_.output.height);
                const auto& m = viewer_cam.world_to_camera;
                const float sx = (scene_image_max.x - scene_image_min.x) / std::max(1, viewer_cam.width);
                const float sy = (scene_image_max.y - scene_image_min.y) / std::max(1, viewer_cam.height);
                auto project = [&](const std::array<double, 3>& world) -> std::optional<ImVec2> {
                    const double x = double(m[0]) * world[0] + double(m[1]) * world[1] +
                                     double(m[2]) * world[2] + m[3];
                    const double y = double(m[4]) * world[0] + double(m[5]) * world[1] +
                                     double(m[6]) * world[2] + m[7];
                    const double z = double(m[8]) * world[0] + double(m[9]) * world[1] +
                                     double(m[10]) * world[2] + m[11];
                    if (!std::isfinite(z) || z <= 1e-5)
                        return std::nullopt;
                    const double px = double(viewer_cam.fx) * x / z + viewer_cam.cx;
                    const double py = double(viewer_cam.fy) * y / z + viewer_cam.cy;
                    return ImVec2(scene_image_min.x + float(px) * sx,
                                  scene_image_min.y + float(py) * sy);
                };
                auto* draw = ImGui::GetWindowDrawList();
                draw->PushClipRect(scene_image_min, scene_image_max, true);
                std::optional<ImVec2> previous;
                constexpr int sample_count = 64;
                for (int i = 0; i < sample_count; ++i) {
                    const auto state = blitz::effects::evaluate_shot_frame(
                        edit_, shot, captures, shot.duration * i / (sample_count - 1),
                        edit_.output.width, edit_.output.height);
                    const std::array<double, 3> camera_position{
                        state.c2w[3], state.c2w[7], state.c2w[11]
                    };
                    if (const auto point = project(camera_position)) {
                        if (previous)
                            draw->AddLine(*previous, *point, IM_COL32(111, 188, 255, 225), 2.0f);
                        previous = point;
                    } else {
                        previous.reset();
                    }
                }
                for (int i = 0; i < int(shot.keyframes.size()); ++i) {
                    const auto marker = blitz::effects::evaluate_shot_frame(
                        edit_, shot, captures, shot.keyframes[std::size_t(i)].at,
                        edit_.output.width, edit_.output.height);
                    const std::array<double, 3> position{marker.c2w[3], marker.c2w[7], marker.c2w[11]};
                    if (const auto point = project(position))
                        draw->AddCircleFilled(*point, i == active_edit_key_ ? 5.0f : 3.5f,
                            i == active_edit_key_ ? IM_COL32(255, 220, 108, 255)
                                                  : IM_COL32(194, 139, 255, 240));
                    if (show_frustums_) {
                        const auto lines = project_camera_frustum(
                            marker.camera, viewer_cam, float(std::max(0.05, marker.focus_m) * 0.18));
                        for (const auto& line : lines)
                            draw->AddLine(
                                ImVec2(scene_image_min.x + line.x0 * sx, scene_image_min.y + line.y0 * sy),
                                ImVec2(scene_image_min.x + line.x1 * sx, scene_image_min.y + line.y1 * sy),
                                IM_COL32(145, 185, 245, 130), 1.0f);
                    }
                }
                const std::array<double, 3> current_position{
                    current.c2w[3], current.c2w[7], current.c2w[11]
                };
                if (const auto point = project(current_position))
                    draw->AddCircleFilled(*point, 6.0f, IM_COL32(255, 236, 150, 255));
                draw->PopClipRect();
            }
        } catch (const std::exception& e) {
            status_ = std::string("Camera path overlay: ") + e.what();
        }
    }
    bool consumed_af_pick = false;
    if (stage_ == Stage::render && preview_.image && !edit_.shots.empty() &&
        scene_image_max.x > scene_image_min.x && scene_image_max.y > scene_image_min.y) {
        auto& shot = edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)];
        blitz::effects::OpticsState* opt = &shot.optics;
        if (!shot.keyframes.empty()) {
            const int ki = std::clamp(active_edit_key_, 0, int(shot.keyframes.size()) - 1);
            if (shot.keyframes[std::size_t(ki)].own_optics)
                opt = &shot.keyframes[std::size_t(ki)].optics;
        }
        if (opt->auto_focus && opt->autofocus_mode == 1) {
            const float img_w = scene_image_max.x - scene_image_min.x;
            const float img_h = scene_image_max.y - scene_image_min.y;
            const auto& mouse = ImGui::GetIO().MousePos;
            const bool over_image =
                mouse.x >= scene_image_min.x && mouse.x <= scene_image_max.x &&
                mouse.y >= scene_image_min.y && mouse.y <= scene_image_max.y &&
                ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
            if (picking_autofocus_target_) {
                if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                    picking_autofocus_target_ = false;
                } else if (over_image) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                        opt->autofocus_target[0] = std::clamp((mouse.x - scene_image_min.x) / img_w, 0.0f, 1.0f);
                        opt->autofocus_target[1] = std::clamp((mouse.y - scene_image_min.y) / img_h, 0.0f, 1.0f);
                        sync_live_optics_session();
                        live_dirty_ = true;
                        consumed_af_pick = true;
                    }
                    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                        picking_autofocus_target_ = false;
                        autosave_project();
                        consumed_af_pick = true;
                    }
                }
            }
            const float tx = scene_image_min.x + std::clamp(opt->autofocus_target[0], 0.0f, 1.0f) * img_w;
            const float ty = scene_image_min.y + std::clamp(opt->autofocus_target[1], 0.0f, 1.0f) * img_h;
            auto* draw = ImGui::GetWindowDrawList();
            draw->PushClipRect(scene_image_min, scene_image_max, true);
            const ImU32 shadow = IM_COL32(0, 0, 0, 210);
            const ImU32 reticle = picking_autofocus_target_
                ? IM_COL32(255, 220, 90, 255)
                : IM_COL32(95, 225, 255, 240);
            constexpr float arm = 12.0f;
            constexpr float gap = 4.0f;
            draw->AddLine(ImVec2(tx - arm, ty), ImVec2(tx - gap, ty), shadow, 3.5f);
            draw->AddLine(ImVec2(tx + gap, ty), ImVec2(tx + arm, ty), shadow, 3.5f);
            draw->AddLine(ImVec2(tx, ty - arm), ImVec2(tx, ty - gap), shadow, 3.5f);
            draw->AddLine(ImVec2(tx, ty + gap), ImVec2(tx, ty + arm), shadow, 3.5f);
            draw->AddCircle(ImVec2(tx, ty), 5.0f, shadow, 20, 3.0f);
            draw->AddLine(ImVec2(tx - arm, ty), ImVec2(tx - gap, ty), reticle, 1.6f);
            draw->AddLine(ImVec2(tx + gap, ty), ImVec2(tx + arm, ty), reticle, 1.6f);
            draw->AddLine(ImVec2(tx, ty - arm), ImVec2(tx, ty - gap), reticle, 1.6f);
            draw->AddLine(ImVec2(tx, ty + gap), ImVec2(tx, ty + arm), reticle, 1.6f);
            draw->AddCircle(ImVec2(tx, ty), 5.0f, reticle, 20, 1.5f);
            draw->PopClipRect();
        } else {
            picking_autofocus_target_ = false;
        }
    }

    if (stage_ == Stage::render && preview_.image && !edit_.shots.empty() &&
        scene_image_max.x > scene_image_min.x && scene_image_max.y > scene_image_min.y) {
        auto& shot = edit_.shots[std::size_t(std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1))];
        if (shot.text3d.enabled) {
            try {
                const auto* scene = edit_.find_scene(shot.scene_id);
                const auto base = project_.empty() ? fs::current_path() : project_.parent_path();
                if (scene) {
                    const auto captures = blitz::effects::resolve_capture_times(*scene, base);
                    const double local_t = double(playback_.time) * shot.duration;
                    const auto eval_st = blitz::effects::evaluate_shot_frame(
                        edit_, shot, captures, local_t, edit_.output.width, edit_.output.height);
                    blitz::Camera vcam = eval_st.camera;
                    if (!previewing_edit_shot_ && !render_rig_cameras_.empty() &&
                        std::isfinite(orbit_distance_) && orbit_distance_ > 0) {
                        const int slot = std::clamp(view_, 0, int(render_rig_cameras_.size()) - 1);
                        vcam = blitz::move_camera(blitz::roll_camera(
                            blitz::orbit_camera(render_rig_cameras_[std::size_t(slot)], orbit_yaw_, orbit_pitch_,
                                                rotation_distance(), render_down_),
                            orbit_roll_), pan_x_, pan_y_, dolly_);
                        blitz::set_vertical_fov(vcam, preview_fov());
                    }
                    std::array<double, 3> tpos = shot.text3d.position;
                    if (!shot.text3d.has_position && eval_st.text3d) {
                        tpos = {double(eval_st.text3d->center[0]), double(eval_st.text3d->center[1]), double(eval_st.text3d->center[2])};
                    }
                    const auto& m = vcam.world_to_camera;
                    const float sx = (scene_image_max.x - scene_image_min.x) / std::max(1, vcam.width);
                    const float sy = (scene_image_max.y - scene_image_min.y) / std::max(1, vcam.height);
                    auto proj3d = [&](const std::array<double, 3>& w) -> std::optional<ImVec2> {
                        const double x = double(m[0])*w[0] + double(m[1])*w[1] + double(m[2])*w[2] + m[3];
                        const double y = double(m[4])*w[0] + double(m[5])*w[1] + double(m[6])*w[2] + m[7];
                        const double z = double(m[8])*w[0] + double(m[9])*w[1] + double(m[10])*w[2] + m[11];
                        if (!std::isfinite(z) || z <= 1e-4) return std::nullopt;
                        return ImVec2(scene_image_min.x + float(double(vcam.fx)*x/z + vcam.cx)*sx,
                                      scene_image_min.y + float(double(vcam.fy)*y/z + vcam.cy)*sy);
                    };
                    if (const auto origin_2d = proj3d(tpos)) {
                        const double cz = double(m[8])*tpos[0] + double(m[9])*tpos[1] + double(m[10])*tpos[2] + m[11];
                        const double axis_len = std::max(0.25, cz * 0.10);
                        const std::array<std::array<double, 3>, 3> axes{{
                            {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}
                        }};
                        const ImU32 cols[3]{IM_COL32(255, 85, 85, 245), IM_COL32(90, 235, 110, 245), IM_COL32(90, 165, 255, 245)};
                        const char* labels[3]{"X", "Y", "Z"};
                        static int active_gizmo_axis = -1;
                        const ImVec2 mouse = ImGui::GetIO().MousePos;
                        const ImVec2 delta = ImGui::GetIO().MouseDelta;

                        std::optional<ImVec2> tips[3];
                        for (int a = 0; a < 3; ++a) {
                            tips[a] = proj3d({tpos[0] + axes[a][0]*axis_len, tpos[1] + axes[a][1]*axis_len, tpos[2] + axes[a][2]*axis_len});
                        }

                        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                            if (active_gizmo_axis >= 0) {
                                active_gizmo_axis = -1;
                                autosave_project();
                            }
                        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !consumed_af_pick) {
                            auto dist2 = [](ImVec2 a, ImVec2 b) { return (a.x-b.x)*(a.x-b.x) + (a.y-b.y)*(a.y-b.y); };
                            if (dist2(mouse, *origin_2d) <= 16.f * 16.f) {
                                active_gizmo_axis = 3;
                                consumed_af_pick = true;
                            } else {
                                for (int a = 0; a < 3; ++a) {
                                    if (tips[a] && dist2(mouse, *tips[a]) <= 16.f * 16.f) {
                                        active_gizmo_axis = a;
                                        consumed_af_pick = true;
                                        break;
                                    }
                                }
                            }
                        }

                        if (active_gizmo_axis >= 0 && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                            consumed_af_pick = true;
                            if (std::fabs(delta.x) > 0.01f || std::fabs(delta.y) > 0.01f) {
                                if (!shot.text3d.has_position) {
                                    shot.text3d.position = tpos;
                                    shot.text3d.has_position = true;
                                }
                                if (active_gizmo_axis == 3) {
                                    const double world_per_px_x = cz / std::max(1.0, double(vcam.fx) * sx);
                                    const double world_per_px_y = cz / std::max(1.0, double(vcam.fy) * sy);
                                    for (int j = 0; j < 3; ++j) {
                                        shot.text3d.position[j] += double(m[j]) * double(delta.x) * world_per_px_x
                                                                 + double(m[4 + j]) * double(delta.y) * world_per_px_y;
                                    }
                                } else if (tips[active_gizmo_axis]) {
                                    const int a = active_gizmo_axis;
                                    const float ax = tips[a]->x - origin_2d->x;
                                    const float ay = tips[a]->y - origin_2d->y;
                                    const float alen2 = ax*ax + ay*ay;
                                    if (alen2 > 4.0f) {
                                        const double step = (double(delta.x)*ax + double(delta.y)*ay) / double(alen2) * axis_len;
                                        shot.text3d.position[a] += step;
                                    }
                                }
                                sync_live_optics_session();
                                live_dirty_ = true;
                            }
                        }

                        auto* gdraw = ImGui::GetWindowDrawList();
                        gdraw->PushClipRect(scene_image_min, scene_image_max, true);
                        for (int a = 0; a < 3; ++a) {
                            if (!tips[a]) continue;
                            const bool hl = (active_gizmo_axis == a);
                            gdraw->AddLine(*origin_2d, *tips[a], IM_COL32(0, 0, 0, 180), hl ? 5.0f : 3.5f);
                            gdraw->AddLine(*origin_2d, *tips[a], cols[a], hl ? 3.2f : 2.2f);
                            gdraw->AddCircleFilled(*tips[a], hl ? 7.5f : 5.5f, cols[a], 16);
                            gdraw->AddText(ImVec2(tips[a]->x + 7.f, tips[a]->y - 7.f), cols[a], labels[a]);
                        }
                        gdraw->AddCircleFilled(*origin_2d, active_gizmo_axis == 3 ? 8.5f : 6.5f, IM_COL32(255, 255, 255, 240), 20);
                        gdraw->AddCircle(*origin_2d, active_gizmo_axis == 3 ? 8.5f : 6.5f, IM_COL32(0, 0, 0, 220), 20, 1.5f);
                        gdraw->PopClipRect();
                    }
                }
            } catch (...) {}
        }
    }
    if (show_gaussians && preview_.image && (training_ || !process_.running()) && !consumed_af_pick && !picking_autofocus_target_) {
        const ImVec2 image_size(scene_image_max.x - scene_image_min.x, scene_image_max.y - scene_image_min.y);
        const auto& mouse = ImGui::GetIO().MousePos;
        const bool viewport_hovered =
            mouse.x >= scene_image_min.x && mouse.x <= scene_image_max.x &&
            mouse.y >= scene_image_min.y && mouse.y <= scene_image_max.y &&
            ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
        const auto motion = scene_navigation_.read(
            viewport_hovered, camera_speed_, first_person_, scene_image_min, image_size,
            static_cast<float>(orbit_distance_));
        if (previewing_edit_shot_ && (motion.recenter || motion.moved()))
            exit_edit_shot_preview_in_place();
        if (motion.recenter) {
            const double depth = std::max(0.05, orbit_distance_);
            const double fov_deg = preview_fov() > 0. ? preview_fov() : 55.;
            const double fy = 0.5 * double(std::max(1.f, image_size.y)) /
                              std::tan(fov_deg * 3.14159265358979323846 / 360.);
            const auto offset = blitz::screen_to_camera_plane(
                double(motion.recenter_u) * image_size.x,
                double(motion.recenter_v) * image_size.y,
                depth, fy, fy, image_size.x * 0.5, image_size.y * 0.5);
            free_view_ = true;
            pan_x_ += offset[0];
            pan_y_ += offset[1];
            live_dirty_ = true;
        }
        if (motion.moved()) {
            constexpr float degrees = 57.2957795f;
            free_view_ = true;
            apply_scene_orbit(motion.yaw * degrees, motion.pitch * degrees);
            pan_x_ += motion.right;
            pan_y_ += motion.down;
            apply_scene_dolly(motion.forward);
            live_dirty_ = true;
        }
        if (motion.snap) {
            const int cameras = training_ ? int(training_camera_views_.size()) : live_camera_count_;
            if (cameras > 0) snap_scene_camera(std::clamp(view_ + motion.camera_step, 0, cameras-1));
        }
        if (motion.frustums) { show_frustums_ = !show_frustums_; live_dirty_ = true; }
        if (motion.play && (live_preview_ || training_)) {
            set_scene_playing(!playback_.playing);
        }
        if (!training_ && !live_preview_ && (motion.moved() || motion.snap || motion.recenter)) start_scene_preview();
    }
    ImGui::EndChild();
    if (stage_ == Stage::render) {
        const auto& io = ImGui::GetIO();
        if (!io.WantTextInput && !io.KeyCtrl && !io.KeyAlt) {
            if (ImGui::IsKeyPressed(ImGuiKey_Keypad0, false) || ImGui::IsKeyPressed(ImGuiKey_0, false))
                toggle_edit_shot_preview();
            if (ImGui::IsKeyPressed(ImGuiKey_I, false))
                capture_viewport_keyframe(false);
            if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) ||
                ImGui::IsKeyPressed(ImGuiKey_X, false))
                delete_selected_edit_keyframe();
        }
    }
    if (stage_ == Stage::render)
        draw_edit_timeline();
    draw_log("Log");
}

void Workspace::draw_log(const char* id) {
    const bool expanded = log_expanded_;
    ImGui::Dummy(ImVec2(0.f, 6.f));
    ImGui::Indent(12.f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.f, 5.f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.f);
    if (theme::button(expanded ? "Hide log" : "Show log"))
        log_expanded_ = !log_expanded_;
    ImGui::SameLine(0.f, 12.f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(dim, "%s", status_.empty() ? "Ready" : status_.c_str());
    const ImVec2 copy_size(28.f, ImGui::GetFrameHeight());
    const ImVec2 copy_position(
        ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - 18.f - copy_size.x,
        ImGui::GetItemRectMin().y);
    ImGui::SetCursorScreenPos(copy_position);
    ImGui::PushID("CopyLogButton");
    const bool copy_log = theme::button("##copy", copy_size);
    const ImVec2 button_min = ImGui::GetItemRectMin();
    const ImVec2 button_max = ImGui::GetItemRectMax();
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Copy log to clipboard");
    auto* draw = ImGui::GetWindowDrawList();
    const ImU32 icon_color = ImGui::GetColorU32(
        ImGui::IsItemHovered() ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    const float x = button_min.x + (button_max.x - button_min.x) * .5f;
    const float y = button_min.y + (button_max.y - button_min.y) * .5f;
    draw->AddRect(ImVec2(x - 7.f, y - 4.f), ImVec2(x + 3.f, y + 7.f),
                  icon_color, 1.f, 0, 1.2f);
    draw->AddRectFilled(ImVec2(x - 2.f, y - 8.f), ImVec2(x + 8.f, y - 5.f),
                        icon_color);
    draw->AddRect(ImVec2(x - 3.f, y - 8.f), ImVec2(x + 8.f, y + 3.f),
                  icon_color, 1.f, 0, 1.2f);
    ImGui::PopID();
    if (copy_log)
        ImGui::SetClipboardText(process_.log().c_str());
    ImGui::PopStyleVar(2);
    if (!expanded) {
        ImGui::Unindent(12.f);
        return;
    }
    ImGui::BeginChild(id, ImVec2(-12.f, -6.f), ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_HorizontalScrollbar);
    const bool follow = ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 4.f;
    ImGui::TextUnformatted(process_.log().data(), process_.log().data() + process_.log().size());
    if (follow)
        ImGui::SetScrollHereY(1.f);
    ImGui::EndChild();
    ImGui::Unindent(12.f);
}

void Workspace::start_comparison() {
    if (camera_count_ < 1 || !read_regular_file(counted_source_)) {
        status_ = "Choose a calibrated camera source.";
        return;
    }
    if (std::none_of(comparison_.begin(), comparison_.end(), [](const auto& slot) { return !slot.model.empty(); })) {
        status_ = "Open at least one scene.";
        return;
    }
    comparison_slot_ = -1;
    render_next_comparison();
}

void Workspace::render_next_comparison() {
    std::error_code error;
    const auto scratch = fs::temp_directory_path(error);
    if (error) {
        status_ = "Unable to access the temporary folder for comparison images.";
        comparison_slot_ = -1;
        return;
    }
    while (++comparison_slot_ < int(comparison_.size())) {
        auto& slot = comparison_[comparison_slot_];
        if (slot.model.empty())
            continue;
        slot.error.clear();
        const auto name = L"blitz-compare-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                          std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(comparison_slot_) + L".ppm";
        preview_file_ = scratch / name;
        if (start_job(Stage::render, "Comparison render", cli_, {L"render", counted_source_.wstring(), slot.model.wstring(),
                                  preview_file_.wstring(), L"--view", std::to_wstring(comparison_view_),
                                  L"--renderer", render_modes[renderer_index_]})) {
            status_ = "Rendering comparison view " + std::to_string(comparison_view_);
            return;
        }
        slot.error = "Unable to start the renderer.";
    }
    comparison_slot_ = -1;
    status_ = std::any_of(comparison_.begin(), comparison_.end(), [](const auto& slot) { return !slot.error.empty(); })
              ? "Comparison finished with errors." : "Comparison view " + std::to_string(comparison_view_) + " ready.";
}

void Workspace::draw_comparison() {
    ImGui::BeginDisabled(process_.running());
    ImGui::TextUnformatted("Shared camera source");
    ImGui::SameLine();
    if (theme::small_button("Choose source")) {
        const auto selected = dialog(window_, false, L"Cameras or dataset", L"*.json;*.bin;*.blitzcam;*.blitzdata", L"json");
        if (!selected.empty())
            camera_source_ = selected;
    }
    auto source = camera_source_;
    if (source.empty() && !output_.empty())
        source = saved_cameras_file(absolute(output_));
    if (camera_source_.empty() && !read_regular_file(source))
        source = absolute(dataset_);
    if (counted_source_ != source && !process_.running()) {
        counted_source_ = source;
        camera_count_ = count_views(source);
        comparison_view_ = std::clamp(comparison_view_, 0, std::max(0, camera_count_-1));
    }
    if (camera_count_ > 0) {
        ImGui::SameLine();
        ImGui::TextColored(dim, "%s", utf8(source.filename().wstring()).c_str());
    }
    bool scrub = false;
    ImGui::BeginDisabled(camera_count_ < 1);
    const int max_cam = std::max(0, camera_count_ - 1);
    ImGui::SetNextItemWidth(std::max(88.f, ImGui::GetContentRegionAvail().x - 245.f));
    ImGui::SliderInt("##ComparisonViewSlider", &comparison_view_, 0, max_cam);
    scrub |= ImGui::IsItemDeactivatedAfterEdit();
    ImGui::SameLine();
    ImGui::SetNextItemWidth(72.f);
    if (ImGui::InputInt("View##ComparisonView", &comparison_view_, 0, 0))
        comparison_view_ = std::clamp(comparison_view_, 0, max_cam);
    scrub |= ImGui::IsItemDeactivatedAfterEdit();
    ImGui::SameLine();
    if (theme::button("Render linked view") ||
        (scrub && std::any_of(comparison_.begin(), comparison_.end(), [](const auto& s) { return !s.model.empty(); })))
        start_comparison();
    ImGui::EndDisabled();
    ImGui::EndDisabled();

    const ImVec2 available = ImGui::GetContentRegionAvail();
    const ImVec2 pane{(available.x - ImGui::GetStyle().ItemSpacing.x)*.5f,
                      std::max(86.f, (available.y - 110.f)*.5f)};
    for (int i = 0; i < int(comparison_.size()); ++i) {
        auto& slot = comparison_[i];
        if (i % 2)
            ImGui::SameLine();
        ImGui::PushID(i);
        ImGui::BeginChild("Model", pane, ImGuiChildFlags_Borders);
        ImGui::TextColored(accent, "Scene %d", i+1);
        ImGui::SameLine();
        ImGui::BeginDisabled(process_.running());
        if (theme::small_button("Open scene")) {
            const auto path = dialog(window_, false, L"Trained scenes", L"*.ply;*.blitz", L"ply");
            if (!path.empty()) {
                slot.model = path;
                slot.image.reset();
                slot.error.clear();
                slot.view = -1;
            }
        }
        if (!slot.model.empty()) {
            ImGui::SameLine();
            if (theme::small_button("Clear"))
                slot = {};
        }
        ImGui::EndDisabled();
        if (!slot.model.empty()) {
            const auto title = utf8(slot.model.parent_path().filename().wstring()) + "/" + utf8(slot.model.filename().wstring());
            ImGui::TextUnformatted(title.c_str());
            if (slot.view >= 0) {
                ImGui::SameLine();
                ImGui::TextColored(dim, "View %d", slot.view);
            }
        }
        draw_image(slot.image, slot.error.empty() ? (slot.model.empty() ? "Choose a scene" : "Render a linked view")
                                                 : slot.error.c_str());
        ImGui::EndChild();
        ImGui::PopID();
    }
    draw_log("Compare log");
}

void Workspace::request_close() {
    if (process_.running() || (mask_editor_ && (mask_editor_->busy() || mask_editor_->dirty())))
        close_requested_ = true;
    else
        closing_ = true;
}

void Workspace::poll() {
    if (stage_ != Stage::render && live_optics_preview_) {
        live_optics_preview_ = false;
        sync_live_optics_session();
    }
    if (live_preview_ && stage_ != Stage::render && (stage_ != Stage::training || !preview_path_.empty()))
        stop_live_preview();
    if (live_preview_) {
        render_session_.poll();
        if (auto frame = render_session_.take_frame()) {
            if (!preview_.load_rgba(device_,frame->width,frame->height,frame->rgba)) {
                status_ = "Unable to display the live scene frame.";
                stop_live_preview();
            } else {
                status_ = "Live scene preview ready.";
                scene_render_displayed_ = true;
            }
        }
        if (live_preview_ && !render_session_.running()) {
            status_ = "Live scene preview ended: " + render_session_.error();
            stop_live_preview();
        }
        if (live_preview_) poll_live_audio();
        if (live_preview_ && live_dirty_ && render_session_.ready() &&
            !render_session_.busy() && !process_.running()) {
            const double render_time = edit_timeline_scrubbing_ ? playback_.time :
                preview_sample_fps_ ? sampled_preview_time() : live_frame_aligned_ && live_frame_count_ > 1 ?
                std::round(double(playback_.time)*(live_frame_count_-1))/(live_frame_count_-1) : playback_.time;
            if (stage_ == Stage::render || live_optics_preview_ || (!edit_.shots.empty() &&
                (edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)].wave.enabled ||
                 edit_.shots[std::clamp(active_edit_shot_, 0, int(edit_.shots.size()) - 1)].text3d.enabled))) {
                sync_live_optics_session();
            }
            const int selected_view = (!live_rig_view_indices_.empty() && preview_path_.empty())
                ? live_rig_view_indices_[std::clamp(view_, 0, int(live_rig_view_indices_.size()) - 1)]
                : (live_total_views_ > 0
                    ? camera_view_at_time(view_, float(render_time), live_camera_count_, live_total_views_, live_camera_times_)
                    : 0);
            const bool direct_cam = previewing_edit_shot_;
            if (render_session_.request(++live_request_id_, selected_view, render_time,
                                        direct_cam ? 0.f : orbit_yaw_,
                                        direct_cam ? 0.f : orbit_pitch_,
                                        direct_cam ? 0. : rotation_distance(),
                                        direct_cam ? 0. : pan_x_,
                                        direct_cam ? 0. : pan_y_,
                                        direct_cam ? 0. : dolly_,
                                        renderer_index_,
                                        direct_cam ? 0.f : orbit_roll_,
                                        direct_cam ? 0. : preview_fov()))
                live_dirty_ = false;
        }
    }
    const double previous_sample = sampled_preview_time();
    const float previous_time = playback_.time;
    if ((training_ || live_preview_) && playback_.advance(GetTickCount64()/1000.)) {
        if (sampled_preview_time() != previous_sample) live_dirty_ = true;
        if (!playback_.playing) live_audio_.pause();
        else if (playback_.time < previous_time && live_audio_.ready() && !live_audio_muted_)
            live_audio_.play(playback_.time * playback_.duration);
    }
    poll_clip_preview();
    poll_frame_folder_scan();
    if (training_ && process_.running()) {
        const auto tick = GetTickCount64();
        if (live_dirty_ && tick - training_view_sent_ >= 33) {
            if (request_training_view(view_)) live_dirty_ = false;
            training_view_sent_ = tick;
        }
        const auto live = active_training_output_ / "live-preview.ppm";
        std::error_code error;
        const auto modified = fs::last_write_time(live, error);
        if (!error && (!live_preview_loaded_ || modified != live_preview_time_) && preview_.load(device_, live)) {
            live_preview_time_ = modified;
            live_preview_loaded_ = true;
            scene_render_displayed_ = false;
        }
    }
    if (process_.poll()) {
        remove_if_present(edit_job_file_);
        edit_job_file_.clear();
        if (timed_stage_ != Stage::home) stage_timings_.at(timed_stage_).end = GetTickCount64();
        timed_stage_ = Stage::home;
        if (partition_job_ != PartitionJob::idle) {
            finish_partition_job();
            return;
        }
        if (syncing_) {
            finish_sync();
            return;
        }
        if (mask_running_) {
            finish_background_removal();
            return;
        }
        if (frame_importing_) {
            frame_importing_ = false;
            const bool cancelled = frame_cancel_requested_ &&
                                   process_.log().find("Frame import cancelled") != std::string::npos;
            frame_cancel_requested_ = false;
            remove_if_present(frame_import_control_);
            frame_import_control_.clear();
            std::error_code error;
            const auto videos = process_.exit_code() == 0 ?
                media_in_folder(frame_videos_output_, video_extensions, error) : std::vector<fs::path>{};
            if (process_.exit_code() == 0 && !error && videos.size() >= 2) {
                import_sources(videos);
                input_from_frames_ = true;
                import_source_kind_ = 1;
                sync_mode_ = 0;
                if (save_project())
                    status_ = std::to_string(videos.size()) + " camera frame folders imported.";
                else
                    status_ = "Frames imported, but the project could not be saved.";
            } else if (cancelled) {
                status_ = process_.log().find("unable to remove incomplete files") != std::string::npos ?
                    "Frame import cancelled, but cleanup was incomplete. See the log." :
                    "Frame import cancelled; incomplete videos were removed.";
            } else {
                status_ = "Frame folder import failed. See the log.";
            }
            closing_ = close_after_job_;
            return;
        }
        if (photo_stage_ != PhotoStage::idle) {
            if (process_.exit_code() != 0 || reconstruction_cancelled_) {
                dense_after_preparation_ = false;
                const auto failed_stage = photo_stage_;
                photo_stage_ = PhotoStage::idle;
                reconstruction_needs_retry_ = true;
                if (reconstruction_cancelled_)
                    status_ = "Reconstruction cancelled.";
                else if (pose_feature_method_ == 2 && failed_stage == PhotoStage::matching &&
                         process_.log().find("No module named") != std::string::npos)
                    status_ = "The reconstruction Python is missing LoMa or a dependency. Check the log and Camera poses settings.";
                else if (failed_stage == PhotoStage::mapping &&
                         (process_.log().find("No good initial image pair") != std::string::npos ||
                          process_.log().find("Failed to create any sparse model") != std::string::npos))
                    status_ = "Camera estimation failed. Use photos with more overlap or check matching settings. See the log.";
                else if (failed_stage == PhotoStage::capture &&
                         process_.log().find("Reconstruction must register every video") != std::string::npos)
                    status_ = "Some cameras were not registered. Use overlapping camera views and retry. See the log.";
                else
                    status_ = reconstructing_video_ ? "Video reconstruction failed. See the log." :
                                                      "Photo reconstruction failed. See the log.";
                if (reconstructing_video_)
                    stage_ = Stage::reconstruction;
            } else if (photo_stage_ == PhotoStage::aligning) {
                std::ifstream alignment(photo_workspace_ / "alignment.txt");
                std::string tag;
                int version{};
                double start{}, end{};
                calibration_times_.clear();
                if (alignment >> tag >> version >> start >> end && tag == "BLITZ_ALIGNMENT" && version == 1) {
                    sync_start_ = start;
                    sync_end_ = end;
                    double time{};
                    while (alignment >> time)
                        calibration_times_.push_back(time);
                }
                if (calibration_times_.size() != input_videos_.size()) {
                    photo_stage_ = PhotoStage::idle;
                    reconstruction_needs_retry_ = true;
                    status_ = "Unable to read the video alignment.";
                } else {
                    photo_stage_ = PhotoStage::extracting;
                    advance_photo_reconstruction(true);
                }
            } else if (photo_stage_ == PhotoStage::extracting) {
                if (++video_index_ == input_videos_.size()*calibration_frames_.size())
                    photo_stage_ = PhotoStage::features;
                advance_photo_reconstruction(true);
            } else if (photo_stage_ == PhotoStage::mapping &&
                       (!reconstructing_video_ || reconstruction_python(dense_.python,cli_.parent_path()).empty())) {
                photo_stage_ = PhotoStage::undistorting;
                advance_photo_reconstruction(true);
            } else if (photo_stage_ == PhotoStage::undistorting && (!reconstructing_video_ || !reconstruction_dense_)) {
                const bool skip_import = reconstructing_video_ && !reconstruction_dense_ &&
                                         !fs::is_directory(photo_workspace_ / "undistorted" / "images");
                photo_stage_ = skip_import ? PhotoStage::capture : PhotoStage::importing;
                advance_photo_reconstruction(true);
            } else if (photo_stage_ == PhotoStage::importing && reconstructing_video_) {
                photo_stage_ = PhotoStage::capture;
                advance_photo_reconstruction(true);
            } else if (photo_stage_ == PhotoStage::capture) {
                photo_stage_ = PhotoStage::idle;
                capture_source_ = utf8((photo_workspace_ / "capture.json").wstring());
                reconstructing_video_ = false;
                start_preparation();
            } else if (photo_stage_ == PhotoStage::importing) {
                photo_stage_ = PhotoStage::idle;
                if (read_regular_file(prepared_dataset_)) {
                    dataset_ = utf8(prepared_dataset_.wstring());
                    source_prepared_ = true;
                    reconstruction_confirmed_ = false;
                    if (output_.empty())
                        output_ = utf8((prepared_dataset_.parent_path() / (prepared_dataset_.stem().wstring() + L"-run")).wstring());
                    prepared_view_count_ = count_views(prepared_dataset_);
                    stage_ = Stage::reconstruction;
                    status_ = "Photo reconstruction complete. Review the result before training.";
                    autosave_project();
                } else {
                    reconstruction_needs_retry_ = true;
                    status_ = "Photo import did not produce a dataset. See the log.";
                }
            } else {
                photo_stage_ = static_cast<PhotoStage>(int(photo_stage_) + 1);
                advance_photo_reconstruction(true);
            }
            if (close_after_job_ && !process_.running())
                closing_ = true;
            return;
        }
        if (rendering_preview_) {
            rendering_preview_ = false;
            const bool loaded = process_.exit_code() == 0 && preview_.load(device_, scene_preview_file_);
            scene_render_displayed_ = loaded;
            if (loaded)
                status_ = "Scene preview ready.";
            else
                status_ = "Scene preview failed. See the log.";
            remove_if_present(scene_preview_file_);
            scene_preview_file_.clear();
            closing_ = close_after_job_;
            return;
        }
        if (comparison_slot_ >= 0) {
            auto& slot = comparison_[comparison_slot_];
            if (process_.exit_code() == 0 && slot.image.load(device_, preview_file_))
                slot.view = comparison_view_;
            else
                slot.error = "Render failed. See the log.";
            remove_if_present(preview_file_);
            if (close_after_job_) {
                comparison_slot_ = -1;
                closing_ = true;
            } else {
                render_next_comparison();
            }
            return;
        }
        if (export_stage_ != ExportStage::idle) {
            export_stage_ = ExportStage::idle;
            if (process_.exit_code() == 0 && read_regular_file(export_file_)) {
                status_ = "Gaussian PLY exported.";
            } else {
                status_ = "Export failed. See the log.";
            }
            closing_ = close_after_job_;
            return;
        }
        if (video_stage_ != VideoStage::idle) {
            if (video_stage_ == VideoStage::edit_preview || video_stage_ == VideoStage::edit_final) {
                status_ = (process_.exit_code() == 0 && read_regular_file(video_output_))
                    ? (video_stage_ == VideoStage::edit_preview ? "Quick preview MP4 exported." : "Final edited MP4 exported.")
                    : "Video export failed. See the log.";
                video_stage_ = VideoStage::idle;
                closing_ = close_after_job_;
                return;
            }
            if (video_stage_ == VideoStage::rendering && process_.exit_code() == 0) {
                std::vector<std::wstring> encode_args{L"encode", video_frames_.wstring(), video_output_.wstring(),
                                          L"--fps", std::to_wstring(video_fps_)};
                if (!video_audio_export_source_.empty())
                    encode_args.insert(encode_args.end(), {L"--audio-source",video_audio_export_source_.wstring(),
                                                           L"--audio-start",std::to_wstring(video_audio_export_start_)});
                if (start_job(Stage::render, "Video export", cli_, encode_args, true)) {
                    video_stage_ = VideoStage::encoding;
                    status_ = "Encoding MP4";
                    return;
                }
                status_ = "Unable to start MP4 encoding. See the log.";
            } else {
                status_ = video_stage_ == VideoStage::encoding &&
                          process_.exit_code() == 0 && read_regular_file(video_output_)
                              ? "Video exported." : "Video export failed. See the log.";
            }
            clean_video_frames();
            video_stage_ = VideoStage::idle;
            closing_ = close_after_job_;
            return;
        }
        if (!static_init_source_.empty()) {
            reconstruction_confirmed_ = process_.exit_code() == 0 &&
                init_preview_.load(device_, static_init_source_.parent_path() / L"init-preview.ppm");
            if (reconstruction_confirmed_) {
                dataset_ = utf8(static_init_source_.wstring());
                training_checkpoint_.clear();
                initial_model_.clear();
                autosave_project();
            }
            status_ = reconstruction_confirmed_ ? "Initialization complete. Review the preview before training." :
                                                  "Initialization failed. See the log.";
            static_init_source_.clear();
            closing_ = close_after_job_;
            return;
        }
        if (!dense_dataset_.empty()) {
            if (process_.exit_code() == 0 && read_regular_file(dense_dataset_)) {
                dataset_ = utf8(dense_dataset_.wstring());
                prepared_dataset_ = dense_source_;
                if (output_.empty()) output_ = utf8((dense_dataset_.parent_path() / (dense_dataset_.stem().wstring() + L"-run")).wstring());
                training_checkpoint_.clear();
                initial_model_.clear();
                reconstruction_confirmed_ = false;
                stage_ = Stage::init;
                inspected_archive_.clear();
                dense_metadata_dataset_.clear();
                init_preview_.reset();
                filter_archive_.clear();
                if (dense_dataset_.filename() == L"dense-filtered.bin") {
                    stage_ = Stage::reconstruction;
                    status_ = "Cloud filters applied.";
                } else status_ = rebuilding_init_ ? "Initialization complete." : "Dense reconstruction complete.";
                invalidate_cloud();
                autosave_project();
            } else {
                source_prepared_ = !dataset_.empty() &&
                    read_regular_file(absolute(dataset_)) &&
                    count_views(absolute(dataset_)) > 0;
                if (source_prepared_ && !sync_complete_)
                    sync_complete_ = true;
                stage_ = rebuilding_init_ ? Stage::init : Stage::reconstruction;
                log_expanded_ = true;
                status_ = process_.exit_code() == ERROR_CANCELLED ? "Operation cancelled." :
                    rebuilding_init_ ? "Initialization failed. See the log." :
                    process_.log().find("No module named") != std::string::npos ?
                    "Dense matcher dependency missing. Select a Python environment with the matcher installed under Paths & Environment." :
                    "Dense reconstruction failed. See the log.";
                reconstruction_needs_retry_ = process_.exit_code() != ERROR_CANCELLED;
                invalidate_cloud();
                autosave_project();
            }
            dense_dataset_.clear();
            dense_source_.clear();
            rebuilding_init_ = false;
            closing_ = close_after_job_;
            return;
        }
        if (preparing_) {
            const bool launch_dense = std::exchange(dense_after_preparation_,false);
            preparing_ = false;
            if (process_.exit_code() == 0 && read_regular_file(prepared_dataset_)) {
                reconstruction_needs_retry_ = false;
                dataset_ = utf8(prepared_dataset_.wstring());
                source_prepared_ = true;
                reconstruction_confirmed_ = false;
                prepared_view_count_ = count_views(prepared_dataset_);
                if (output_.empty())
                    output_ = utf8((prepared_dataset_.parent_path() /
                                    (prepared_dataset_.stem().wstring() + L"-run")).wstring());
                stage_ = Stage::reconstruction;
                status_ = "Synchronized dataset ready.";
                autosave_project();
                if (launch_dense && !close_after_job_) start_dense_reconstruction();
            } else {
                reconstruction_needs_retry_ = true;
                stage_ = Stage::reconstruction;
                status_ = photo_project_ ? "COLMAP import failed. See the log." :
                                           "Unable to prepare the capture. See the log.";
            }
            closing_ = close_after_job_;
            return;
        }
        auto ownership = control_file_;
        const bool has_training_control = !ownership.empty();
        if (has_training_control) ownership += L".output";
        const bool owns_run = has_training_control && read_regular_file(ownership);
        remove_if_present(ownership);
        remove_if_present(control_file_);
        control_file_.clear();
        remove_if_present(training_view_file_);
        training_view_file_.clear();
        if (training_ && discard_training_) {
            if (owns_run) clean_training_output(active_training_output_);
            active_training_output_.clear();
            paused_ = stopping_ = training_ = discard_training_ = false;
            status_ = "Training discarded.";
            autosave_project();
            closing_ = close_after_job_;
            return;
        }
        if (training_ && process_.exit_code() == 0) {
            if (!publish_training_output(active_training_output_, absolute(output_), status_)) {
                status_ += " Recovery folder: " + active_training_output_.u8string();
                active_training_output_.clear();
                training_ = paused_ = stopping_ = false;
                closing_ = close_after_job_;
                return;
            }
            preview_file_ = absolute(output_) / "preview.ppm";
        }
        if (process_.exit_code() == 0) {
            status_ = training_ ? (stopping_ ? "Training stopped. Scene saved." : "Training complete.")
                                : "Image exported.";
            if (training_) {
                if (stopping_ && save_checkpoint_) {
                    const auto checkpoint = absolute(output_) / "training.ckpt";
                    const auto& log = process_.log();
                    const auto saved = log.rfind("Checkpoint saved at iteration ");
                    const auto failed = log.rfind("Training checkpoint unavailable:");
                    if (read_regular_file(checkpoint) && (failed == std::string::npos ||
                        (saved != std::string::npos && saved > failed)))
                        status_ += " Checkpoint saved.";
                    else if (read_regular_file(checkpoint))
                        status_ += " Latest checkpoint failed; an earlier checkpoint remains.";
                    else
                        status_ += " Checkpoint unavailable. See the log.";
                }
            }
            if (!training_ || !live_preview_loaded_) {
                if (!(training_ ? preview_.load(device_, preview_file_) : preview_.load_photo(device_, preview_file_)))
                    status_ += " Preview image is unavailable.";
                else
                    scene_render_displayed_ = !training_;
            }
            if (training_)
                autosave_project();
        } else {
            status_ = "Blitz exited with code " + std::to_string(process_.exit_code()) + ". See the log.";
        }
        if (training_) {
            if (owns_run || process_.exit_code() == 0) clean_training_output(active_training_output_);
            active_training_output_.clear();
        }
        if (training_) playback_.playing = false;
        paused_ = stopping_ = training_ = false;
        closing_ = close_after_job_;
    }
}

void Workspace::draw() {
    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    constexpr auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                           ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::Begin("Blitz workspace", nullptr, flags);
    if (close_requested_) {
        close_requested_ = false;
        ImGui::OpenPopup("Close Studio");
    }
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, ImVec2(.5f,.5f));
    if (ImGui::BeginPopupModal("Close Studio", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted(!process_.running() ? "The mask editor has unfinished work." : frame_importing_ ? "Frame import is active." :
                               training_ ? "A training run is active." :
                               partition_job_ != PartitionJob::idle ? "A partition job is active." :
                               photo_stage_ != PhotoStage::idle ? "Camera reconstruction is active." :
                               syncing_ ? "Synchronization is active." :
                               rebuilding_init_ || !static_init_source_.empty() ? "Initialization is active." :
                               !dense_dataset_.empty() ? "Dense reconstruction is active." :
                               preparing_ ? "Capture preparation is active." : "Rendering is active.");
        if (process_.running() && theme::button(frame_importing_ ? "Cancel import and close" :
                          training_ ? "Stop, save, and close" : "Close after completion")) {
            if (frame_importing_)
                cancel_frame_folder_import();
            else if (training_ && !stopping_)
                control("stop");
            close_after_job_ = frame_importing_ ? frame_cancel_requested_ : (!training_ || stopping_);
            if (!process_.running())
                closing_ = true;
            ImGui::CloseCurrentPopup();
        }
        if (process_.running()) ImGui::SameLine();
        if (theme::button("Exit without saving")) {
            mask_editor_.reset();
            discard_training_ = training_;
            close_after_job_ = true;
            if (frame_importing_) cancel_frame_folder_import();
            else if (process_.running()) process_.stop();
            else closing_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (theme::button("Keep workspace open"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (stage_ != Stage::source || photo_project_)
        clip_playing_ = false;
    {
        const bool choosing = stage_ == Stage::home;
        const Stage background_stage = choosing ? (resume_stage_ == Stage::home ? Stage::source : resume_stage_) : stage_;
        if (choosing) ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.f);
        ImGui::BeginDisabled(choosing || (mask_editor_ && mask_editor_->busy()));
        draw_project_bar();
        const float body_width = ImGui::GetContentRegionAvail().x;
        float inspector = std::clamp(body_width * .29f, 320.f, 560.f);
        if (stage_ == Stage::render) {
            inspector = std::clamp(render_inspector_width_, 300.f, std::max(300.f, body_width - 420.f));
        }
        const float canvas = body_width - inspector - ImGui::GetStyle().ItemSpacing.x;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0,0));
        ImGui::BeginChild("Preview", ImVec2(canvas, 0.f));
        ImGui::PopStyleVar();
        ImGui::PushStyleVar(ImGuiStyleVar_ImageRounding, ImGui::GetStyle().ChildRounding);
        if ((background_stage == Stage::source || (background_stage == Stage::masking && !source_prepared_)) && !photo_project_)
            draw_clip_preview();
        else if (background_stage == Stage::source && photo_project_)
            draw_photo_preview();
        else
            draw_preview();
        ImGui::PopStyleVar();
        ImGui::EndChild();
        ImGui::SameLine();
        if (stage_ == Stage::render) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_Separator));
            theme::button("##RenderInspectorResize", ImVec2(5.f, -1.f));
            ImGui::PopStyleColor();
            if (ImGui::IsItemActive()) {
                render_inspector_width_ = std::clamp(render_inspector_width_ - ImGui::GetIO().MouseDelta.x,
                                                     300.f, std::max(300.f, body_width - 420.f));
                edit_.inspector_width = render_inspector_width_;
            }
            if (ImGui::IsItemDeactivatedAfterEdit())
                autosave_project();
            if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::SameLine(0.f, 0.f);
        }
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.f, 10.f));
        ImGui::BeginChild("Settings", ImVec2(0.f, 0.f), ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::PopStyleVar();
        draw_workflow();
        ImGui::EndChild();
        ImGui::EndDisabled();
        if (choosing) ImGui::PopStyleVar();
        if (stage_ == Stage::home && !ImGui::IsPopupOpen("Close Studio")) draw_home();
    }
    ImGui::End();
    if (mask_editor_) {
        mask_editor_->draw(device_,process_.running() || partition_job_ != PartitionJob::idle);
        if (!mask_editor_->open())
            mask_editor_.reset();
    }
}

}
