#include "capture/bootstrap.hpp"
#include "capture/media.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winhttp.h>
#endif

namespace blitz::bootstrap {
namespace {
namespace fs = std::filesystem;

#ifdef _WIN32

struct WinHttpHandle {
    HINTERNET h{nullptr};
    explicit WinHttpHandle(HINTERNET handle = nullptr) : h(handle) {}
    ~WinHttpHandle() { if (h) WinHttpCloseHandle(h); }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    operator HINTERNET() const { return h; }
    explicit operator bool() const { return h != nullptr; }
};

std::wstring quote_arg(const std::wstring& s) {
    std::wstring out(1, L'"');
    std::size_t slashes = 0;
    for (wchar_t ch : s) {
        if (ch == L'\\') { ++slashes; continue; }
        out.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        out += ch;
    }
    out.append(2 * slashes, L'\\');
    out += L'"';
    return out;
}

std::wstring wide_from_utf8(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(n > 0 ? std::size_t(n) : 0, L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::string run_capture(const fs::path& exe, const std::vector<std::wstring>& args,
                        bool throw_on_fail = true, DWORD* exit_code_out = nullptr) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE r = nullptr, w = nullptr;
    if (!CreatePipe(&r, &w, &sa, 0))
        throw std::runtime_error("Cannot create process pipe");
    SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);

    std::wstring cmd = quote_arg(exe.wstring());
    for (const auto& a : args) {
        cmd += L' ';
        cmd += quote_arg(a);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = w;
    si.hStdError = w;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(r);
        CloseHandle(w);
        if (throw_on_fail)
            throw std::runtime_error("Failed to launch " + exe.filename().string());
        if (exit_code_out) *exit_code_out = 1;
        return {};
    }
    CloseHandle(w);
    CloseHandle(pi.hThread);

    std::string out;
    std::array<char, 8192> buf{};
    DWORD got = 0;
    while (ReadFile(r, buf.data(), DWORD(buf.size()), &got, nullptr) && got > 0)
        out.append(buf.data(), got);
    CloseHandle(r);

    DWORD code = 1;
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    if (exit_code_out) *exit_code_out = code;
    if (throw_on_fail && code != 0) {
        const std::string tail = out.size() > 1500 ? out.substr(out.size() - 1500) : out;
        throw std::runtime_error(exe.filename().string() + " exited with code " +
                                 std::to_string(code) + (tail.empty() ? "" : "\n" + tail));
    }
    return out;
}

bool http_get(const std::string& url_utf8, const fs::path* out_file, std::string* out_body,
              const std::function<void(std::uint64_t done, std::uint64_t total)>& progress = {}) {
    const std::wstring url = wide_from_utf8(url_utf8);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256]{}, path[2048]{};
    uc.lpszHostName = host;
    uc.dwHostNameLength = DWORD(std::size(host));
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = DWORD(std::size(path));
    if (!WinHttpCrackUrl(url.c_str(), DWORD(url.size()), 0, &uc))
        return false;

    WinHttpHandle session(WinHttpOpen(L"Blitz-Bootstrap/1.0",
                                      WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                      WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) return false;
    WinHttpSetTimeouts(session, 15000, 15000, 30000, 300000);

    WinHttpHandle connect(WinHttpConnect(session, host, uc.nPort, 0));
    if (!connect) return false;

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    WinHttpHandle req(WinHttpOpenRequest(connect, L"GET", path, nullptr,
                                         WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
    if (!req) return false;

    DWORD redirect = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY, &redirect, sizeof(redirect));

    if (!WinHttpSendRequest(req, L"User-Agent: Blitz-Bootstrap\r\n", DWORD(-1L),
                            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(req, nullptr))
        return false;

    DWORD status = 0, status_sz = sizeof(status);
    WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_sz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 300)
        return false;

    std::uint64_t total = 0;
    wchar_t len_buf[64]{};
    DWORD len_sz = sizeof(len_buf);
    if (WinHttpQueryHeaders(req, WINHTTP_QUERY_CONTENT_LENGTH,
                            WINHTTP_HEADER_NAME_BY_INDEX, len_buf, &len_sz, WINHTTP_NO_HEADER_INDEX)) {
        try { total = std::stoull(len_buf); } catch (...) {}
    }

    std::ofstream file;
    if (out_file) {
        std::error_code ec;
        if (out_file->has_parent_path())
            fs::create_directories(out_file->parent_path(), ec);
        file.open(*out_file, std::ios::binary | std::ios::trunc);
        if (!file) return false;
    }

    std::uint64_t done = 0;
    std::array<char, 65536> buf{};
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(req, &avail)) return false;
        if (avail == 0) break;
        const DWORD to_read = DWORD(std::min<DWORD>(avail, DWORD(buf.size())));
        DWORD read = 0;
        if (!WinHttpReadData(req, buf.data(), to_read, &read) || read == 0) break;
        if (out_file) file.write(buf.data(), std::streamsize(read));
        if (out_body) out_body->append(buf.data(), read);
        done += read;
        if (progress) progress(done, total);
    }
    if (out_file) {
        file.close();
        return bool(file);
    }
    return true;
}

fs::path find_companion_file(const fs::path& engine_dir, const fs::path& rel_name,
                             const fs::path& repo_subpath) {
    std::error_code ec;
    const std::array<fs::path, 5> candidates = {
        engine_dir / rel_name,
        engine_dir.parent_path() / rel_name,
        engine_dir.parent_path().parent_path() / repo_subpath,
        engine_dir.parent_path().parent_path().parent_path() / repo_subpath,
        fs::current_path() / repo_subpath,
    };
    for (const auto& c : candidates) {
        if (!c.empty() && fs::is_regular_file(c, ec))
            return c;
    }
    return {};
}

std::string find_pypi_win_wheel_url(const std::string& json_text) {
    const std::string key = "\"url\"";
    std::size_t pos = 0;
    std::string best;
    while ((pos = json_text.find(key, pos)) != std::string::npos) {
        pos = json_text.find('"', pos + key.size());
        if (pos == std::string::npos) break;
        const std::size_t end = json_text.find('"', pos + 1);
        if (end == std::string::npos) break;
        const std::string url = json_text.substr(pos + 1, end - pos - 1);
        pos = end + 1;
        if (url.find("win_amd64.whl") != std::string::npos)
            best = url;
    }
    return best;
}

std::string find_colmap_cuda_asset_url(const std::string& json_text) {
    const std::string key = "\"browser_download_url\"";
    std::size_t pos = 0;
    while ((pos = json_text.find(key, pos)) != std::string::npos) {
        pos = json_text.find('"', pos + key.size() + 1);
        if (pos == std::string::npos) break;
        const std::size_t end = json_text.find('"', pos + 1);
        if (end == std::string::npos) break;
        const std::string url = json_text.substr(pos + 1, end - pos - 1);
        std::string lower = url;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (lower.find("windows") != std::string::npos &&
            lower.find("cuda") != std::string::npos &&
            lower.size() > 4 && lower.substr(lower.size() - 4) == ".zip") {
            return url;
        }
        pos = end + 1;
    }
    return {};
}

#endif // _WIN32

} // namespace

ToolStatus inspect_environment(const fs::path& engine_dir) {
    ToolStatus st;
    st.mf_native = true;
    try { (void)find_ffmpeg(); st.ffmpeg_found = true; } catch (...) { st.ffmpeg_found = false; }
    try {
        st.colmap_path = colmap_program({});
        st.colmap_ready = !st.colmap_path.empty();
    } catch (...) {
        st.colmap_ready = false;
    }

    st.python_path = resolve_reconstruction_python({}, engine_dir, &st.python_source);
    st.python_ready = !st.python_path.empty();
#ifdef _WIN32
    if (st.python_ready) {
        DWORD code = 1;
        const std::string out = run_capture(
            st.python_path,
            {L"-c", L"import torch; print(int(torch.cuda.is_available()), torch.__version__)"},
            false, &code);
        if (code == 0 && !out.empty()) {
            std::istringstream iss(out);
            int cuda_flag = 0;
            iss >> cuda_flag >> st.torch_version;
            st.torch_cuda_ready = (cuda_flag == 1);
        }
    }
#endif

    std::error_code ec;
    const auto appdata = blitz_appdata_directory();
    const auto env_defaults = load_environment_defaults();
    st.cudnn_ready = !appdata.empty() && fs::is_regular_file(appdata / L"sdk" / L"cuda-runtime" / L"cudnn64_9.dll", ec);
    st.roma_weights = !appdata.empty() && (
        (fs::is_regular_file(appdata / L"models" / L"romav2-onnx" / L"romav2_dinov3.onnx", ec) &&
         fs::is_regular_file(appdata / L"models" / L"romav2-onnx" / L"romav2_matcher.onnx", ec)) ||
        fs::is_regular_file(appdata / L"models" / L"romav2.pt", ec));
    st.loma_weights = !appdata.empty() && (
        (fs::is_regular_file(appdata / L"models" / L"LoMa" / L"loma_detector.onnx", ec) &&
         fs::is_regular_file(appdata / L"models" / L"LoMa" / L"loma_descriptor_dedode_b.onnx", ec) &&
         fs::is_regular_file(appdata / L"models" / L"LoMa" / L"loma_matcher_B128.onnx", ec)) ||
        fs::is_regular_file(appdata / L"models" / L"LoMa" / L"loma_B128.pth", ec));
    st.ufm_weights = (!env_defaults.ufm_weights.empty() && fs::is_regular_file(env_defaults.ufm_weights / L"model.safetensors", ec)) ||
                     (!env_defaults.ufm_weights_560.empty() && fs::is_regular_file(env_defaults.ufm_weights_560 / L"model.safetensors", ec)) ||
                     (!appdata.empty() && fs::is_regular_file(appdata / L"models" / L"UFM-Refine" / L"model.safetensors", ec));
    st.sam_weights = !appdata.empty() && (
        (fs::is_regular_file(appdata / L"models" / L"sam-vit-base-onnx" / L"vision_encoder.onnx", ec) &&
         fs::is_regular_file(appdata / L"models" / L"sam-vit-base-onnx" / L"prompt_encoder_mask_decoder.onnx", ec)) ||
        fs::is_regular_file(appdata / L"models" / L"sam-vit-base" / L"model.safetensors", ec));
    return st;
}

void run_bootstrap(const fs::path& engine_dir,
                   const BootstrapOptions& opts,
                   const std::function<void(int percent, const std::string& message)>& log) {
#ifndef _WIN32
    (void)engine_dir; (void)opts;
    if (log) log(100, "Native bootstrap is Windows-only.");
#else
    auto emit = [&](int pct, const std::string& msg) {
        if (log) log(pct, msg);
    };

    const auto appdata = blitz_appdata_directory();
    if (appdata.empty())
        throw std::runtime_error("Cannot locate %LOCALAPPDATA%\\Blitz directory");
    const auto tools_dir = appdata / L"tools";
    std::error_code ec;
    fs::create_directories(tools_dir, ec);

    // 0. Auto-fetch NVIDIA CUDA 12 cuDNN 9 runtime DLLs for native ONNX Runtime GPU Conv layers (zero Python)
    if (opts.install_cuda_runtime) {
        const auto cuda_rt_dir = appdata / L"sdk" / L"cuda-runtime";
        if (!fs::is_regular_file(cuda_rt_dir / L"cudnn64_9.dll", ec)) {
            emit(2, "Fetching NVIDIA cuDNN 9 CUDA 12 runtime DLLs...");
            std::string pypi_json;
            if (http_get("https://pypi.org/pypi/nvidia-cudnn-cu12/json", nullptr, &pypi_json)) {
                const std::string whl_url = find_pypi_win_wheel_url(pypi_json);
                if (!whl_url.empty()) {
                    const auto whl_path = tools_dir / L"nvidia_cudnn_cu12.whl";
                    const auto unpack_dir = tools_dir / L"_cudnn_unpack";
                    fs::remove_all(unpack_dir, ec);
                    fs::create_directories(unpack_dir, ec);
                    fs::create_directories(cuda_rt_dir, ec);
                    if (http_get(whl_url, &whl_path, nullptr)) {
                        run_capture(L"tar.exe", {L"-xf", whl_path.wstring(), L"-C", unpack_dir.wstring()}, false);
                        const auto bin_dir = unpack_dir / L"nvidia" / L"cudnn" / L"bin";
                        if (fs::is_directory(bin_dir, ec)) {
                            for (const auto& entry : fs::directory_iterator(bin_dir, ec)) {
                                if (entry.is_regular_file() && entry.path().extension() == L".dll")
                                    fs::copy_file(entry.path(), cuda_rt_dir / entry.path().filename(),
                                                  fs::copy_options::overwrite_existing, ec);
                            }
                        }
                        fs::remove(whl_path, ec);
                        fs::remove_all(unpack_dir, ec);
                        emit(4, "CUDA 12 cuDNN 9 runtime installed.");
                    }
                }
            }
        }
    }

    // 1. Download static uv.exe if needed (only ~15 MB, no Python/winget/admin required)
    fs::path uv_exe = tools_dir / L"uv.exe";
    if (opts.install_python && !fs::is_regular_file(uv_exe, ec)) {
        emit(5, "Downloading uv Python manager...");
        const auto uv_zip = tools_dir / L"uv.zip";
        const std::string uv_url = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip";
        if (!http_get(uv_url, &uv_zip, nullptr))
            throw std::runtime_error("Failed to download uv from GitHub Releases");
        run_capture(L"tar.exe", {L"-xf", uv_zip.wstring(), L"-C", tools_dir.wstring()});
        fs::remove(uv_zip, ec);
        if (!fs::is_regular_file(uv_exe, ec))
            throw std::runtime_error("uv.exe not found after extraction");
    }

    // 2. Create isolated Python 3.11 runtime at %LOCALAPPDATA%\Blitz\python
    fs::path py_exe = resolve_reconstruction_python({}, engine_dir);
    if (opts.install_python) {
        const auto managed_dir = appdata / L"python";
        const auto managed_flat = managed_dir / L"python.exe";
        const auto managed_venv = managed_dir / L"Scripts" / L"python.exe";
        if (fs::is_regular_file(managed_flat, ec)) {
            py_exe = managed_flat;
            emit(18, "Using existing Blitz Python runtime.");
        } else if (fs::is_regular_file(managed_venv, ec)) {
            py_exe = managed_venv;
            emit(18, "Using existing Blitz Python venv.");
        } else {
            emit(15, "Installing isolated Python 3.11...");
            run_capture(uv_exe, {L"python", L"install", L"3.11"});
            emit(22, "Creating Python 3.11 environment...");
            run_capture(uv_exe, {L"venv", managed_dir.wstring(), L"--python", L"3.11"});
            py_exe = managed_venv;
        }

        // 3. Install CUDA PyTorch + reconstruction requirements + optional TensorRT
        DWORD code = 1;
        const std::string probe = run_capture(
            py_exe, {L"-c", L"import torch; print(int(torch.cuda.is_available()))"}, false, &code);
        if (code != 0 || probe.find('1') == std::string::npos) {
            emit(30, "Installing CUDA PyTorch (this may take a few minutes)...");
            run_capture(uv_exe, {L"pip", L"install", L"--python", py_exe.wstring(),
                                 L"torch", L"torchvision", L"--index-url", wide_from_utf8(opts.torch_index)});
        } else {
            emit(45, "CUDA PyTorch already installed.");
        }

        const auto req_file = find_companion_file(
            engine_dir, L"requirements-reconstruction.txt", L"requirements-reconstruction.txt");
        if (!req_file.empty()) {
            emit(55, "Installing reconstruction packages...");
            run_capture(uv_exe, {L"pip", L"install", L"--python", py_exe.wstring(),
                                 L"-r", req_file.wstring()});
        }

        if (opts.install_trt) {
            emit(68, "Installing TensorRT 10.x runtime...");
            run_capture(uv_exe, {L"pip", L"install", L"--python", py_exe.wstring(),
                                 L"tensorrt>=10.0,<11.0"}, false);
        }
    }

    // 4. Download COLMAP Windows CUDA release if missing
    if (opts.install_colmap) {
        bool have_colmap = false;
        try { (void)colmap_program({}); have_colmap = true; } catch (...) {}
        if (!have_colmap) {
            emit(75, "Fetching latest COLMAP Windows CUDA release...");
            std::string rel_json;
            if (http_get("https://api.github.com/repos/colmap/colmap/releases/latest", nullptr, &rel_json)) {
                const std::string asset_url = find_colmap_cuda_asset_url(rel_json);
                if (!asset_url.empty()) {
                    const auto colmap_dir = tools_dir / L"colmap";
                    fs::create_directories(colmap_dir, ec);
                    const auto colmap_zip = tools_dir / L"colmap.zip";
                    emit(78, "Downloading COLMAP...");
                    if (http_get(asset_url, &colmap_zip, nullptr)) {
                        run_capture(L"tar.exe", {L"-xf", colmap_zip.wstring(), L"-C", colmap_dir.wstring()});
                        fs::remove(colmap_zip, ec);
                        emit(85, "COLMAP installed.");
                    }
                }
            }
        } else {
            emit(80, "COLMAP already installed.");
        }
    }

    // 5. Download native ONNX models (SAM ViT-B + LoMa-B128) directly via WinHTTP (zero Python)
    if (opts.download_models) {
        const auto sam_dir = appdata / L"models" / L"sam-vit-base-onnx";
        const auto loma_dir = appdata / L"models" / L"LoMa";
        fs::create_directories(sam_dir, ec);
        fs::create_directories(loma_dir, ec);
        auto ensure_file = [&](const fs::path& dst, const std::string& url, int pct, const std::string& label) {
            if (fs::is_regular_file(dst, ec)) return;
            emit(pct, "Downloading " + label + "...");
            http_get(url, &dst, nullptr);
        };
        ensure_file(sam_dir / L"vision_encoder.onnx",
                    "https://huggingface.co/Xenova/sam-vit-base/resolve/main/onnx/vision_encoder.onnx",
                    86, "SAM ViT-B ONNX encoder");
        ensure_file(sam_dir / L"prompt_encoder_mask_decoder.onnx",
                    "https://huggingface.co/Xenova/sam-vit-base/resolve/main/onnx/prompt_encoder_mask_decoder.onnx",
                    88, "SAM ViT-B ONNX decoder");
        ensure_file(loma_dir / L"loma_detector.onnx",
                    "https://github.com/davnords/storage/releases/download/loma/loma_detector.onnx",
                    90, "LoMa ONNX detector");
        ensure_file(loma_dir / L"loma_descriptor_dedode_b.onnx",
                    "https://github.com/davnords/storage/releases/download/loma/loma_descriptor_dedode_b.onnx",
                    91, "LoMa ONNX descriptor");
        ensure_file(loma_dir / L"loma_matcher_B128.onnx",
                    "https://github.com/davnords/storage/releases/download/loma/loma_matcher_B128.onnx",
                    92, "LoMa ONNX matcher");
        ensure_file(appdata / L"models" / L"romav2.pt",
                    "https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt",
                    94, "RoMa v2 weights (romav2.pt)");

        // Also prefetch optional Python-side weights when Python is configured
        if (!py_exe.empty()) {
            const auto dl_script = find_companion_file(
                engine_dir, L"download_models.py", fs::path(L"tools") / L"download_models.py");
            if (!dl_script.empty()) {
                emit(95, "Prefetching additional reconstruction models...");
                run_capture(py_exe, {dl_script.wstring(), L"--all"}, false);
            }
        }
    }

    emit(100, "Reconstruction setup complete.");
#endif
}

} // namespace blitz::bootstrap
