#include "capture/media.hpp"
#include "capture/mf_media.hpp"
#include "capture/frame_import_control.hpp"

#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace blitz {
namespace {
namespace fs = std::filesystem;

class Handle {
public:
    explicit Handle(HANDLE handle = nullptr) : handle_(handle) {}
    ~Handle() { close(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    HANDLE get() const { return handle_; }
    void close() {
        if (handle_ && handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
        handle_ = nullptr;
    }
private:
    HANDLE handle_;
};

std::wstring quote(const std::wstring& input) {
    std::wstring out(1, L'"');
    std::size_t slashes = 0;
    for (const wchar_t ch : input) {
        if (ch == L'\\') { ++slashes; continue; }
        out.append(ch == L'"' ? 2*slashes + 1 : slashes, L'\\');
        slashes = 0;
        out += ch;
    }
    out.append(2*slashes, L'\\');
    out += L'"';
    return out;
}

std::vector<std::uint8_t> decode(IWICImagingFactory* factory, const fs::path& path,
                                 UINT& width, UINT& height) {
    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
    Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
    UINT w{}, h{};
    if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                   WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&w, &h)) ||
        w < 1 || h < 1 || w > 16384 || h > 16384 ||
        (width && (width != w || height != h)) ||
        FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
                                     WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
        throw std::runtime_error("Unable to decode a camera frame or its dimensions differ");
    width = w;
    height = h;
    std::vector<std::uint8_t> rgb(std::size_t(w) * h * 3);
    if (FAILED(converter->CopyPixels(nullptr, w * 3, UINT(rgb.size()), rgb.data())))
        throw std::runtime_error("Unable to decode a camera frame");
    return rgb;
}
}

void encode_frame_sequence(const std::vector<fs::path>& frames, const fs::path& output, double fps,
                           FrameImportControl* control) {
    if (control) control->check();
    if (frames.empty() || !std::isfinite(fps) || fps <= 0 || fps > 240)
        throw std::invalid_argument("Frame sequences require a rate between 0 and 240 fps");
    if (fs::exists(output))
        throw std::runtime_error("Frame sequence output already exists");
    const auto initialized = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(initialized) && initialized != RPC_E_CHANGED_MODE)
        throw std::runtime_error("Cannot initialize frame decoder");
    struct Apartment { bool release; ~Apartment() { if (release) CoUninitialize(); } } apartment{SUCCEEDED(initialized)};
    Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))))
        throw std::runtime_error("Cannot initialize frame decoder");
    UINT width{}, height{};
    auto rgb = decode(factory.Get(), frames.front(), width, height);
    std::wstring ffmpeg;
    try { ffmpeg = find_ffmpeg().wstring(); } catch (...) {}
    if (ffmpeg.empty()) {
        const int ew = int((width + 1) & ~1u);
        const int eh = int((height + 1) & ~1u);
        mf::Mp4Writer writer;
        if (!writer.open(output, ew, eh, fps))
            throw std::runtime_error("Native Media Foundation could not open frame sequence MP4 output");
        std::vector<std::uint8_t> padded;
        auto push_rgb = [&](const std::vector<std::uint8_t>& src) {
            if (ew == int(width) && eh == int(height)) {
                if (!writer.write_frame(src.data(), src.size()))
                    throw std::runtime_error("Native Media Foundation frame write failed");
            } else {
                padded.assign(std::size_t(ew) * std::size_t(eh) * 3, 0);
                for (UINT y = 0; y < height; ++y)
                    std::memcpy(padded.data() + std::size_t(y) * ew * 3,
                                src.data() + std::size_t(y) * width * 3, std::size_t(width) * 3);
                if (!writer.write_frame(padded.data(), padded.size()))
                    throw std::runtime_error("Native Media Foundation frame write failed");
            }
        };
        push_rgb(rgb);
        for (std::size_t i = 1; i < frames.size(); ++i) {
            if (control) control->check();
            auto next = decode(factory.Get(), frames[i], width, height);
            push_rgb(next);
        }
        if (!writer.finish())
            throw std::runtime_error("Native Media Foundation could not finalize frame sequence MP4");
        return;
    }
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    HANDLE read_raw{}, write_raw{};
    if (!CreatePipe(&read_raw, &write_raw, &inherit, 0))
        throw std::runtime_error("Cannot create frame encoder pipe");
    Handle reader(read_raw), writer(write_raw);
    if (!SetHandleInformation(writer.get(), HANDLE_FLAG_INHERIT, 0))
        throw std::runtime_error("Cannot configure frame encoder pipe");
    Handle null_output(CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (null_output.get() == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Cannot configure frame encoder output");
    std::wostringstream rate;
    rate.imbue(std::locale::classic());
    rate << std::setprecision(17) << fps;
    std::vector<std::wstring> args{L"-v", L"error", L"-xerror", L"-nostdin", L"-n", L"-f", L"rawvideo",
        L"-pixel_format", L"rgb24", L"-video_size", std::to_wstring(width) + L"x" + std::to_wstring(height),
        L"-framerate", rate.str(), L"-i", L"pipe:0", L"-an", L"-frames:v", std::to_wstring(frames.size()),
        L"-c:v", L"ffv1", L"-pix_fmt", L"bgr0", output.wstring()};
    std::wstring command = quote(ffmpeg);
    for (const auto& arg : args) command += L" " + quote(arg);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = reader.get();
    startup.hStdOutput = startup.hStdError = null_output.get();
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(ffmpeg.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &startup, &child))
        throw std::runtime_error("Cannot start FFmpeg for frame import");
    Handle process(child.hProcess), thread(child.hThread);
    reader.close();
    try {
        for (std::size_t i = 0; i < frames.size(); ++i) {
            if (control) control->check();
            if (i) rgb = decode(factory.Get(), frames[i], width, height);
            for (std::size_t offset = 0; offset < rgb.size();) {
                const DWORD amount = DWORD(std::min<std::size_t>(rgb.size() - offset, 1u << 20));
                DWORD written{};
                if (!WriteFile(writer.get(), rgb.data() + offset, amount, &written, nullptr) || !written)
                    throw std::runtime_error("FFmpeg stopped while encoding camera frames");
                offset += written;
            }
        }
        writer.close();
        while (WaitForSingleObject(process.get(), 100) == WAIT_TIMEOUT)
            if (control) control->check();
        DWORD code{};
        if (!GetExitCodeProcess(process.get(), &code) || code != 0)
            throw std::runtime_error("FFmpeg could not encode camera frames as lossless video");
    } catch (...) {
        writer.close();
        TerminateProcess(process.get(), 1);
        WaitForSingleObject(process.get(), INFINITE);
        std::error_code ignored;
        fs::remove(output, ignored);
        throw;
    }
}

}
