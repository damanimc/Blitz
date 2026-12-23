#include "capture/media.hpp"
#include "capture/mf_media.hpp"
#include "core/json.hpp"
#include "capture/lens_validity.hpp"
#include "capture/timeline.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <cwctype>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace blitz {
namespace {

namespace fs = std::filesystem;

// Bounded worker pool for per-frame rectification and encoding. Decoders block once
// `capacity` frames are queued or in flight, which bounds the frame memory held.
class FramePool {
public:
    FramePool(std::size_t threads, std::size_t capacity) : capacity_(std::max<std::size_t>(1,capacity)) {
        for (std::size_t i = 0; i < std::max<std::size_t>(1,threads); ++i)
            workers_.emplace_back([this] { work(); });
    }
    ~FramePool() {
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_)
            worker.join();
    }
    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;
    void submit(std::function<void()> task) {
        std::unique_lock lock(mutex_);
        space_.wait(lock,[&] { return pending_ < capacity_ || error_; });
        if (error_)
            std::rethrow_exception(error_);
        ++pending_;
        tasks_.push_back(std::move(task));
        ready_.notify_one();
    }
    // Wait for every submitted frame and rethrow the first worker failure.
    void drain() {
        std::unique_lock lock(mutex_);
        space_.wait(lock,[&] { return pending_ == 0; });
        if (error_)
            std::rethrow_exception(error_);
    }
private:
    void work() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock,[&] { return closing_ || !tasks_.empty(); });
                if (tasks_.empty())
                    return;
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
            std::exception_ptr failure;
            if (!failed_) {
                try { task(); }
                catch (...) { failure = std::current_exception(); }
            }
            task = nullptr;
            {
                std::lock_guard lock(mutex_);
                if (failure && !error_) {
                    error_ = failure;
                    failed_ = true;
                }
                --pending_;
            }
            space_.notify_all();
        }
    }
    std::size_t capacity_;
    std::size_t pending_ = 0;
    bool closing_ = false;
    std::atomic_bool failed_{false};
    std::exception_ptr error_;
    std::deque<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable ready_, space_;
    std::vector<std::thread> workers_;
};

std::size_t physical_memory_bytes() {
    MEMORYSTATUSEX status{sizeof(status)};
    return GlobalMemoryStatusEx(&status) ? std::size_t(status.ullTotalPhys) : std::size_t(8) << 30;
}

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE value) : value_(value) {}
    ~Handle() { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    HANDLE get() const { return value_; }
    void reset() {
        if (value_ && value_ != INVALID_HANDLE_VALUE)
            CloseHandle(value_);
        value_ = nullptr;
    }
private:
    HANDLE value_{};
};

// A child may inherit only its own standard handles. Otherwise concurrent decoders
// can keep each other's write ends open after exiting.
class ChildHandles {
public:
    ChildHandles(HANDLE* handles, std::size_t bytes) {
        SIZE_T size{};
        InitializeProcThreadAttributeList(nullptr,1,0,&size);
        storage_.resize(size);
        if (!InitializeProcThreadAttributeList(get(),1,0,&size))
            throw std::runtime_error("Cannot initialize child process handles");
        if (!UpdateProcThreadAttribute(get(),0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,handles,bytes,nullptr,nullptr)) {
            DeleteProcThreadAttributeList(get());
            throw std::runtime_error("Cannot restrict child process handles");
        }
    }
    ~ChildHandles() { DeleteProcThreadAttributeList(get()); }
    ChildHandles(const ChildHandles&) = delete;
    ChildHandles& operator=(const ChildHandles&) = delete;
    LPPROC_THREAD_ATTRIBUTE_LIST get() {
        return reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage_.data());
    }
private:
    std::vector<unsigned char> storage_;
};

// CreateProcess passes a single UTF-16 string. Escape it according to argv rules.
std::wstring quote(const std::wstring& argument) {
    std::wstring result(1, L'"');
    std::size_t slashes = 0;
    for (wchar_t ch : argument) {
        if (ch == L'\\') {
            ++slashes;
            continue;
        }
        result.append(ch == L'"' ? 2*slashes+1 : slashes, L'\\');
        slashes = 0;
        result += ch;
    }
    result.append(2*slashes, L'\\');
    result += L'"';
    return result;
}

fs::path executable(const fs::path& configured, const wchar_t* name) {
    if (!configured.empty()) {
        const auto path = fs::absolute(configured);
        if (!fs::is_regular_file(path))
            throw std::runtime_error("Media executable does not exist");
        return path;
    }
    std::wstring buffer(32768, L'\0');
    const auto size = GetEnvironmentVariableW(L"PATH", buffer.data(), DWORD(buffer.size()));
    if (!size || size >= buffer.size())
        throw std::runtime_error("Cannot read PATH for media executable");
    buffer.resize(size);
    std::wistringstream paths(buffer);
    std::wstring directory;
    while (std::getline(paths, directory, L';')) {
        if (directory.size() >= 2 && directory.front() == L'"' && directory.back() == L'"')
            directory = directory.substr(1, directory.size()-2);
        const fs::path root = directory;
        if (root.is_absolute() && fs::is_regular_file(root/name))
            return root/name;
    }
    throw std::runtime_error("FFmpeg and ffprobe must be on PATH or configured explicitly");
}

bool has_executable(const fs::path& configured, const wchar_t* name) {
    try {
        (void)executable(configured, name);
        return true;
    } catch (...) {
        return false;
    }
}

bool read_ppm_rgb(const fs::path& path, int& width, int& height, std::vector<unsigned char>& rgb) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    if (!(in >> magic) || magic != "P6") return false;
    auto skip_ws_comments = [&] {
        while (in) {
            const int c = in.peek();
            if (std::isspace(c)) { in.get(); continue; }
            if (c == '#') {
                std::string dummy;
                std::getline(in, dummy);
                continue;
            }
            break;
        }
    };
    int max_val = 0;
    skip_ws_comments();
    if (!(in >> width)) return false;
    skip_ws_comments();
    if (!(in >> height)) return false;
    skip_ws_comments();
    if (!(in >> max_val) || max_val != 255 || width <= 0 || height <= 0) return false;
    in.get();
    rgb.resize(std::size_t(width) * std::size_t(height) * 3);
    in.read(reinterpret_cast<char*>(rgb.data()), std::streamsize(rgb.size()));
    return bool(in);
}

bool write_wic_image(const fs::path& path, int width, int height, const std::vector<unsigned char>& rgb) {
    auto ext = path.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), std::towlower);
    if (ext == L".ppm") {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out << "P6\n" << width << " " << height << "\n255\n";
        out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
        return bool(out);
    }
    const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool co_ok = SUCCEEDED(co);
    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapEncoder* encoder = nullptr;
    IWICBitmapFrameEncode* frame = nullptr;
    IPropertyBag2* props = nullptr;
    auto cleanup = [&] {
        if (props) props->Release();
        if (frame) frame->Release();
        if (encoder) encoder->Release();
        if (stream) stream->Release();
        if (factory) factory->Release();
        if (co_ok) CoUninitialize();
    };
    const GUID container = (ext == L".png") ? GUID_ContainerFormatPng : GUID_ContainerFormatJpeg;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateStream(&stream)) ||
        FAILED(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) ||
        FAILED(factory->CreateEncoder(container, nullptr, &encoder)) ||
        FAILED(encoder->Initialize(stream, WICBitmapEncoderNoCache)) ||
        FAILED(encoder->CreateNewFrame(&frame, &props)) ||
        FAILED(frame->Initialize(props)) ||
        FAILED(frame->SetSize(UINT(width), UINT(height)))) {
        cleanup();
        return false;
    }
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    if (FAILED(frame->SetPixelFormat(&fmt))) { cleanup(); return false; }
    std::vector<unsigned char> bgr(rgb.size());
    for (std::size_t i = 0; i < rgb.size(); i += 3) {
        bgr[i + 0] = rgb[i + 2];
        bgr[i + 1] = rgb[i + 1];
        bgr[i + 2] = rgb[i + 0];
    }
    const UINT stride = UINT(width) * 3;
    const bool ok = SUCCEEDED(frame->WritePixels(UINT(height), stride, UINT(bgr.size()), bgr.data())) &&
                    SUCCEEDED(frame->Commit()) &&
                    SUCCEEDED(encoder->Commit());
    cleanup();
    return ok;
}

std::string run(const fs::path& program, const std::vector<std::wstring>& args,
                std::size_t limit = 4'000'000, bool diagnostics = false, std::ostream* progress = nullptr,
                const std::function<void(const char*,std::size_t)>& consume = {}) {
    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    HANDLE input, output;
    if (!CreatePipe(&input, &output, &inherit, 0))
        throw std::runtime_error("Cannot create a media process pipe");
    Handle reader(input), writer(output);
    if (!SetHandleInformation(reader.get(), HANDLE_FLAG_INHERIT, 0))
        throw std::runtime_error("Cannot configure the media process pipe");
    Handle null_in(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    Handle null_err(CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (null_in.get() == INVALID_HANDLE_VALUE || null_err.get() == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Cannot open null handles for media process");
    HANDLE handles[] = {null_in.get(),writer.get(),null_err.get()};
    ChildHandles child_handles(handles,(diagnostics ? 2 : 3)*sizeof(HANDLE));
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = null_in.get();
    startup.StartupInfo.hStdOutput = writer.get();
    startup.StartupInfo.hStdError = diagnostics ? writer.get() : null_err.get();
    startup.lpAttributeList = child_handles.get();
    PROCESS_INFORMATION process{};
    auto command = quote(program.native());
    for (const auto& arg : args) {
        command += L' ';
        command += quote(arg);
    }
    if (!CreateProcessW(program.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr,
                        &startup.StartupInfo, &process))
        throw std::runtime_error("Cannot launch media executable: " + program.string());
    Handle child(process.hProcess), thread(process.hThread);
    writer.reset();
    std::string result;
    std::array<char, 65536> block;
    DWORD count = 0;
    while (ReadFile(reader.get(), block.data(), DWORD(block.size()), &count, nullptr) && count) {
        if (consume) {
            try {
                consume(block.data(),count);
            } catch (...) {
                TerminateProcess(child.get(),1);
                WaitForSingleObject(child.get(),INFINITE);
                throw;
            }
            continue;
        }
        if (!progress && result.size()+count > limit) {
            TerminateProcess(child.get(), 1);
            WaitForSingleObject(child.get(), INFINITE);
            throw std::runtime_error("Media executable exceeded its output limit");
        }
        if (progress) {
            progress->write(block.data(), count).flush();
            result.append(block.data(), count);
            if (result.size() > 3000)
                result.erase(0, result.size()-3000);
        } else {
            result.append(block.data(), count);
        }
    }
    DWORD status = 1;
    WaitForSingleObject(child.get(), INFINITE);
    if (!GetExitCodeProcess(child.get(), &status) || status != 0)
        throw std::runtime_error(program.filename().string() + " failed with code " +
                                 std::to_string(status) + (diagnostics && !progress
                                     ? "\n"+result.substr(result.size()-std::min<std::size_t>(result.size(),3000))
                                     : std::string{}));
    return result;
}

struct Video {
    fs::path path;
    std::array<double, 16> calibration{};
    std::optional<Lens> original;
    int rectified_width{}, rectified_height{};
    double duration{};
    int numerator{}, denominator{};
    int width{}, height{};
    double rotation{};
    std::string timecode;
    std::string codec;
    std::uint64_t frame_count{};
};

void probe(Video& video, const fs::path& ffprobe) {
    if (ffprobe.empty()) {
        mf::ProbeResult info;
        if (!mf::probe_video(video.path, info) || info.duration <= 0.0 || info.fps <= 0.0)
            throw std::runtime_error("Cannot determine video duration and frame rate natively (install FFmpeg for exotic codecs): " + video.path.string());
        video.width = info.width;
        video.height = info.height;
        video.duration = info.duration;
        video.numerator = int(std::llround(info.fps * 1000.0));
        video.denominator = 1000;
        return;
    }
    std::istringstream response(run(ffprobe, {L"-v", L"error", L"-select_streams", L"v:0",
        L"-show_entries", L"format=duration:format_tags=timecode:stream=r_frame_rate,width,height,codec_name,nb_frames:stream_tags=timecode,rotate:stream_side_data=rotation",
        L"-of", L"default=noprint_wrappers=1", video.path.native()}));
    std::string line;
    while (std::getline(response, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.rfind("duration=", 0) == 0 && line != "duration=N/A")
            video.duration = std::stod(line.substr(9));
        else if (line.rfind("width=", 0) == 0)
            video.width = std::stoi(line.substr(6));
        else if (line.rfind("height=", 0) == 0)
            video.height = std::stoi(line.substr(7));
        else if (line.rfind("codec_name=", 0) == 0)
            video.codec = line.substr(11);
        else if (line.rfind("nb_frames=", 0) == 0 && line != "nb_frames=N/A")
            video.frame_count = std::stoull(line.substr(10));
        else if (line.rfind("rotation=", 0) == 0)
            video.rotation = std::stod(line.substr(9));
        else if (line.rfind("TAG:rotate=", 0) == 0)
            video.rotation = std::stod(line.substr(11));
        else if (line.rfind("TAG:timecode=", 0) == 0) {
            video.timecode = line.substr(13);
            // FFprobe writes a single frame digit for nominal rates below ten.
            if (video.timecode.size() == 10)
                video.timecode.insert(9, 1, '0');
        }
        else if (line.rfind("r_frame_rate=", 0) == 0) {
            const auto rate = line.substr(13);
            const auto slash = rate.find('/');
            if (slash != std::string::npos) {
                video.numerator = std::stoi(rate.substr(0, slash));
                video.denominator = std::stoi(rate.substr(slash+1));
            }
        }
    }
    if (!std::isfinite(video.duration) || video.duration <= 0 ||
        video.numerator <= 0 || video.denominator <= 0)
        throw std::runtime_error("Cannot determine video duration and frame rate: " + video.path.string());
    auto extension = video.path.extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(), std::towlower);
    if (extension == L".avi" && video.codec == "ffv1" && video.frame_count > 0) {
        const double exact = double(video.frame_count) * video.denominator / video.numerator;
        if (std::isfinite(exact) && std::abs(exact - video.duration) < .002)
            video.duration = exact;
    }
}

std::vector<float> pcm(const fs::path& video, const fs::path& ffmpeg,
                       int rate = 8000, int seconds = 120) {
    if (ffmpeg.empty()) {
        std::vector<float> result;
        if (!mf::extract_mono_pcm(video, rate, double(seconds), result))
            throw std::runtime_error("Cannot decode an audio stream natively from " + video.string());
        return result;
    }
    std::string data;
    try {
        data = run(ffmpeg, {L"-v", L"error", L"-nostdin", L"-i", video.native(), L"-map",
            L"0:a:0", L"-vn", L"-ac", L"1", L"-ar", std::to_wstring(rate), L"-t",
            std::to_wstring(seconds), L"-f", L"f32le", L"pipe:1"},
            std::size_t(rate)*seconds*sizeof(float)+4096);
    } catch (const std::exception& e) {
        throw std::runtime_error("Cannot decode an audio stream from " + video.string() +
                                 ": " + e.what());
    }
    if (data.empty() || data.size()%sizeof(float))
        throw std::runtime_error("The audio stream in " + video.string() + " is empty or invalid");
    std::vector<float> result(data.size()/sizeof(float));
    std::memcpy(result.data(), data.data(), data.size());
    return result;
}

std::vector<float> visual_motion(const fs::path& video, const fs::path& ffmpeg) {
    if (ffmpeg.empty()) {
        std::vector<float> motion;
        if (!mf::extract_visual_motion(video, 90.0, motion) || motion.size() < 150)
            throw std::runtime_error("Cannot decode enough visual motion natively for " + video.string());
        return motion;
    }
    constexpr int width = 48, height = 27, rate = 50;
    const auto data = run(ffmpeg, {L"-v", L"error", L"-nostdin", L"-i", video.native(),
        L"-t", L"90", L"-vf", L"fps=50,scale=48:27,format=gray", L"-an", L"-f",
        L"rawvideo", L"pipe:1"}, 8'000'000);
    constexpr std::size_t pixels = width*height;
    if (data.size()%pixels || data.size() < pixels*rate*3)
        throw std::runtime_error("Cannot decode enough visual motion for " + video.string());
    const auto count = data.size()/pixels;
    std::vector<float> motion(count);
    for (std::size_t frame = 1; frame < count; ++frame) {
        double difference = 0.;
        const auto first = frame*pixels;
        for (std::size_t pixel = 0; pixel < pixels; ++pixel)
            difference += std::abs(int(static_cast<unsigned char>(data[first+pixel]))-
                                   int(static_cast<unsigned char>(data[first-pixels+pixel])));
        motion[frame] = float(difference/pixels);
    }
    return motion;
}

std::vector<double> align(const std::vector<Video>& videos, const MediaOptions& options, const fs::path& ffmpeg) {
    const auto mode = options.sync;
    std::vector<double> offsets(videos.size());
    if (mode == SyncMode::manual) {
        if (options.offsets.size() != videos.size() || options.offsets.empty() ||
            !std::all_of(options.offsets.begin(), options.offsets.end(),
                         [](double offset) { return std::isfinite(offset); }) ||
            std::abs(options.offsets.front()) > 1e-9)
            throw std::invalid_argument("Manual offsets need one finite value per video and a zero reference");
        offsets = options.offsets;
    } else if (mode == SyncMode::timecode) {
        const auto clock = [](const Video& v) {
            return timecode_seconds(v.timecode, v.numerator, v.denominator);
        };
        const auto reference = clock(videos.front());
        for (std::size_t i = 1; i < videos.size(); ++i) {
            const auto difference = clock(videos[i])-reference;
            offsets[i] = difference-86400*std::round(difference/86400);
        }
    } else if (mode == SyncMode::audio || mode == SyncMode::automatic || mode == SyncMode::visual) {
        std::vector<float> reference_audio, reference_motion, full_reference_audio;
        if (mode == SyncMode::audio)
            reference_audio = pcm(videos.front().path,ffmpeg);
        else if (mode == SyncMode::automatic) {
            try { reference_audio = pcm(videos.front().path,ffmpeg); }
            catch (const std::exception&) { /* Silent reference: use motion. */ }
        }
        if (mode == SyncMode::visual)
            reference_motion = visual_motion(videos.front().path,ffmpeg);
        for (std::size_t i = 1; i < videos.size(); ++i) {
            std::optional<double> audio;
            if (!reference_audio.empty()) {
                if (mode == SyncMode::audio)
                    audio = audio_offset(reference_audio,pcm(videos[i].path,ffmpeg),8000,30.);
                else try {
                    audio = audio_offset(reference_audio,pcm(videos[i].path,ffmpeg),8000,30.);
                } catch (const std::exception&) { /* Missing or unusable audio. */ }
            }
            if (!audio && !reference_audio.empty()) try {
                if (full_reference_audio.empty())
                    full_reference_audio = pcm(videos.front().path,ffmpeg,2000,900);
                audio = wide_audio_offset(full_reference_audio,pcm(videos[i].path,ffmpeg,2000,900),2000);
            } catch (const std::exception&) {
                if (mode == SyncMode::audio) throw;
            }
            std::optional<std::pair<double,double>> visual;
            if (mode != SyncMode::audio) try {
                if (reference_motion.empty())
                    reference_motion = visual_motion(videos.front().path,ffmpeg);
                visual = motion_offset(reference_motion,visual_motion(videos[i].path,ffmpeg),50,30.);
            } catch (const std::exception&) {
                if (mode == SyncMode::visual) throw;
            }
            if (mode == SyncMode::visual && !visual)
                throw std::runtime_error("No reliable visual motion overlap for " + videos[i].path.string());
            if (mode == SyncMode::audio && !audio)
                throw std::runtime_error("No reliable audio overlap for " + videos[i].path.string());
            if (mode == SyncMode::automatic && !audio && !visual)
                throw std::runtime_error("No reliable audio or visual motion overlap for " + videos[i].path.string());
            offsets[i] = visual && (!audio || visual->second >= .3 && std::abs(visual->first-*audio) > .3)
                       ? visual->first : *audio;
        }
    }
    return offsets;
}

std::wstring number(double value) {
    std::wostringstream output;
    output.imbue(std::locale::classic());
    output << std::fixed << std::setprecision(9) << value;
    return output.str();
}

const char* frame_extension(FrameFormat format) {
    switch (format) {
    case FrameFormat::jpeg: return ".jpg";
    case FrameFormat::png: return ".png";
    case FrameFormat::ppm: return ".ppm";
    }
    throw std::invalid_argument("Unknown capture frame format");
}

std::string frame_name(std::size_t camera, int frame, FrameFormat format) {
    std::ostringstream name;
    name << "camera" << camera << '_' << std::setw(6) << std::setfill('0') << frame << frame_extension(format);
    return name.str();
}

} // namespace

void align_media(const std::vector<fs::path>& inputs, const fs::path& output,
                 const MediaOptions& options) {
    if (inputs.size() < 2 || fs::exists(output))
        throw std::runtime_error("Choose at least two videos and a new alignment file");
    const fs::path ffmpeg = has_executable(options.ffmpeg, L"ffmpeg.exe")
        ? executable(options.ffmpeg, L"ffmpeg.exe") : fs::path{};
    const fs::path ffprobe = has_executable(options.ffprobe, L"ffprobe.exe")
        ? executable(options.ffprobe, L"ffprobe.exe") : fs::path{};
    std::vector<Video> videos;
    for (const auto& input : inputs) {
        Video video;
        video.path = fs::absolute(input);
        probe(video, ffprobe);
        videos.push_back(std::move(video));
    }
    const auto offsets = align(videos, options, ffmpeg);
    std::vector<double> durations;
    for (const auto& video : videos)
        durations.push_back(video.duration);
    const auto common = aligned_span(offsets, durations);
    const auto span = aligned_span(offsets, durations,
                                   ClipSpan{options.start.value_or(common.start),
                                            options.end.value_or(common.end)});
    const double reference = (span.start + span.end) * .5;
    const auto pending = fs::path(output.wstring() + L".pending");
    if (fs::exists(pending))
        throw std::runtime_error("Alignment temporary file already exists");
    try {
        std::ofstream file(pending);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.imbue(std::locale::classic());
        file << std::setprecision(17) << "BLITZ_ALIGNMENT 1\n" << span.start << ' '
             << span.end << '\n';
        for (const auto offset : offsets)
            file << std::max(0., reference - offset) << '\n';
        file.close();
        fs::rename(pending, output);
    } catch (...) {
        std::error_code ignored;
        fs::remove(pending, ignored);
        throw;
    }
}

namespace {
std::vector<double> read_exposures(const fs::path& path, int count, double alignment) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::vector<double> times;
    times.reserve(count);
    int frame;
    std::int64_t pts, numerator, denominator;
    char separator;
    while (input >> frame >> pts >> numerator >> separator >> denominator) {
        if (separator != '/' || numerator <= 0 || denominator <= 0 || frame != int(times.size()) ||
            pts == std::numeric_limits<std::int64_t>::min())
            throw std::runtime_error("Invalid decoded source timestamps");
        const double time = alignment+double(pts)*double(numerator)/double(denominator);
        if (!std::isfinite(time) || (!times.empty() && time < times.back()))
            throw std::runtime_error("Decoded source timestamps are out of order");
        times.push_back(time);
    }
    if (int(times.size()) != count)
        throw std::runtime_error("FFmpeg did not report a source timestamp for every prepared frame");
    return times;
}
}

void prepare_media(const fs::path& calibration, const fs::path& output, const MediaOptions& options) {
    std::ifstream source(calibration, std::ios::binary);
    if (!source)
        throw std::runtime_error("Expected a capture calibration manifest");
    bool has_lenses = false;
    std::vector<Video> videos;
    std::vector<std::string> seeds;
    if (json::starts_with_json(source)) {
        const auto root = json::parse_stream(source);
        const int ver = root.is_object() ? root.at("version").as_int_or(0) : 0;
        if (!root.is_object() ||
            (root.find("format") && root.at("format").as_string_or() != "capture") ||
            (ver != 1 && ver != 2))
            throw std::runtime_error("Expected a capture calibration manifest");
        has_lenses = (ver == 2);
        const auto& v_arr = root.at("videos").as_array();
        for (const auto& v_obj : v_arr) {
            if (!v_obj.is_object())
                throw std::runtime_error("Invalid capture record");
            Video video;
            const auto path = v_obj.at("path").as_string();
            if (path.empty())
                throw std::runtime_error("Invalid capture record");
            const auto& cal = v_obj.at("calibration").as_array();
            if (cal.size() != video.calibration.size())
                throw std::runtime_error("Invalid capture camera calibration");
            for (std::size_t k = 0; k < video.calibration.size(); ++k) {
                video.calibration[k] = cal[k].as_number();
                if (!std::isfinite(video.calibration[k]))
                    throw std::runtime_error("Invalid capture camera calibration");
            }
            if (video.calibration[0] <= 0 || video.calibration[1] <= 0)
                throw std::runtime_error("Capture cameras require positive focal lengths");
            if (const auto* sl = v_obj.find("source_lens"); sl && !sl->is_null()) {
                has_lenses = true;
                auto& lens = video.original.emplace();
                video.rectified_width = v_obj.at("rectified_width").as_int();
                video.rectified_height = v_obj.at("rectified_height").as_int();
                lens.width = sl->at("width").as_int();
                lens.height = sl->at("height").as_int();
                lens.fx = sl->at("fx").as_number();
                lens.fy = sl->at("fy").as_number();
                lens.cx = sl->at("cx").as_number();
                lens.cy = sl->at("cy").as_number();
                const auto& fe = sl->at("fisheye");
                lens.fisheye = fe.is_bool() ? fe.as_bool() : (fe.as_int() != 0);
                const auto& dist = sl->at("distortion").as_array();
                if (dist.size() != lens.distortion.size())
                    throw std::runtime_error("Invalid source lens calibration");
                for (std::size_t d = 0; d < lens.distortion.size(); ++d)
                    lens.distortion[d] = dist[d].as_number();
                if (!valid_lens(lens) || video.rectified_width < 1 || video.rectified_width > 16384 ||
                    video.rectified_height < 1 || video.rectified_height > 16384)
                    throw std::runtime_error("Invalid source or rectified lens dimensions");
            } else if (ver == 2) {
                throw std::runtime_error("Invalid source lens calibration");
            }
            video.path = fs::absolute(calibration.parent_path() / fs::u8path(path));
            videos.push_back(std::move(video));
        }
        if (has_lenses && std::any_of(videos.begin(), videos.end(), [](const Video& v) { return !v.original.has_value(); }))
            throw std::runtime_error("Invalid source lens calibration");
        if (const auto* recs = root.find("records"); recs && recs->is_array()) {
            for (const auto& r : recs->as_array()) {
                const auto& s = r.as_string();
                std::istringstream row(s);
                std::string kind;
                if (!(row >> kind) || kind.front() == '#')
                    continue;
                if (kind != "seed" && kind != "match")
                    throw std::runtime_error("Invalid capture record");
                seeds.push_back(s);
            }
        }
    } else {
        std::string line;
        if (!std::getline(source, line))
            throw std::runtime_error("Expected a BLITZ_CAPTURE calibration manifest");
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line != "BLITZ_CAPTURE 1" && line != "BLITZ_CAPTURE 2")
            throw std::runtime_error("Expected a BLITZ_CAPTURE calibration manifest");
        has_lenses = line == "BLITZ_CAPTURE 2";
        while (std::getline(source, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            std::istringstream row(line);
            std::string kind;
            if (!(row >> kind) || kind.front() == '#')
                continue;
            if (kind == "seed" || kind == "match") {
                seeds.push_back(line);
                continue;
            }
            Video video;
            std::string path;
            if (kind != "video" || !(row >> std::quoted(path)) || path.empty())
                throw std::runtime_error("Invalid capture record");
            for (double& parameter : video.calibration)
                if (!(row >> parameter) || !std::isfinite(parameter))
                    throw std::runtime_error("Invalid capture camera calibration");
            if (video.calibration[0] <= 0 || video.calibration[1] <= 0)
                throw std::runtime_error("Capture cameras require positive focal lengths");
            if (has_lenses) {
                auto& lens = video.original.emplace();
                if (!(row >> video.rectified_width >> video.rectified_height >> lens.width >> lens.height
                          >> lens.fx >> lens.fy >> lens.cx >> lens.cy >> lens.fisheye))
                    throw std::runtime_error("Invalid source lens calibration");
                for (auto& coefficient : lens.distortion)
                    row >> coefficient;
                if (!row || !valid_lens(lens) || video.rectified_width < 1 || video.rectified_width > 16384 ||
                    video.rectified_height < 1 || video.rectified_height > 16384)
                    throw std::runtime_error("Invalid source or rectified lens dimensions");
            }
            video.path = fs::absolute(calibration.parent_path()/fs::u8path(path));
            videos.push_back(std::move(video));
        }
    }
    if (videos.empty() || seeds.empty() || options.resolution_divisor < 1 ||
        options.resolution_divisor > 16384 || options.holdout < -1 ||
        (options.holdout >= 0 && std::size_t(options.holdout) >= videos.size()) ||
        (videos.size() == 1 && options.holdout == 0))
        throw std::runtime_error("Capture requires training cameras and supplied seed records");
    if (fs::exists(output))
        throw std::runtime_error("Dataset manifest already exists");

    const fs::path ffmpeg = has_executable(options.ffmpeg, L"ffmpeg.exe")
        ? executable(options.ffmpeg, L"ffmpeg.exe") : fs::path{};
    const fs::path ffprobe = has_executable(options.ffprobe, L"ffprobe.exe")
        ? executable(options.ffprobe, L"ffprobe.exe") : fs::path{};
    for (auto& video : videos)
        probe(video, ffprobe);
    std::vector<std::array<double, 2>> image_scales(videos.size(), {1., 1.});
    std::vector<std::array<int, 2>> image_sizes(videos.size());
    if (has_lenses || options.resolution_divisor > 1 || options.frame_format == FrameFormat::jpeg) {
        for (std::size_t i = 0; i < videos.size(); ++i) {
            auto& video = videos[i];
            if (video.width < 1 || video.height < 1 || !std::isfinite(video.rotation))
                throw std::runtime_error("Cannot determine video dimensions");
            const double quarter_turns = std::round(video.rotation / 90.);
            if (std::abs(quarter_turns) > 4000 ||
                std::abs(video.rotation - quarter_turns * 90.) > .01)
                throw std::runtime_error("Video rotation must be a multiple of 90 degrees when resizing");
            int width = video.width, height = video.height;
            if (std::abs(static_cast<long long>(quarter_turns) % 2) == 1)
                std::swap(width, height);
            if (video.original) {
                if (width != video.original->width || height != video.original->height)
                    throw std::runtime_error("Source calibration dimensions do not match decoded video: "+video.path.string());
                width = video.rectified_width;
                height = video.rectified_height;
            }
            const int target_width = std::max(1, width / options.resolution_divisor);
            const int target_height = std::max(1, height / options.resolution_divisor);
            image_sizes[i] = {target_width, target_height};
            image_scales[i] = {double(target_width) / width, double(target_height) / height};
        }
    }
    const auto offsets = align(videos, options, ffmpeg);
    std::vector<double> durations;
    for (const auto& video : videos)
        durations.push_back(video.duration);
    const auto common = aligned_span(offsets, durations);
    const auto span = aligned_span(offsets, durations,
                                   ClipSpan{options.start.value_or(common.start),
                                            options.end.value_or(common.end)});
    const double fps = options.fps == 0 ? double(videos[0].numerator)/videos[0].denominator : options.fps;
    const double frame_count = std::floor((span.end-span.start)*fps + 1e-8);
    if (!std::isfinite(fps) || fps <= 0 || fps > 240 ||
        frame_count < 1 || frame_count > 50'000)
        throw std::runtime_error("Invalid output frame rate or trimmed frame count");
    const int frames = int(frame_count);
    const auto out = fs::absolute(output);
    const auto folder = out.parent_path()/(out.stem().native()+L".frames");
    const auto audio_path = folder/L"source_audio.m4a";
    fs::create_directories(out.parent_path());
    if (!fs::create_directory(folder))
        throw std::runtime_error("Capture frames directory already exists");
    const auto pending = folder / "manifest.pending";
    try {
        std::size_t largest_grid = 1;
        for (const auto& size : image_sizes)
            largest_grid = std::max(largest_grid,std::size_t(size[0])*size[1]);
        // A rectifier retains a sample map (about 9 bytes per output pixel) and a decode buffer;
        // each queued frame holds a source and a rectified buffer. Keep both within a quarter of RAM.
        const auto budget = physical_memory_bytes()/4;
        const auto per_decoder = 15*largest_grid;
        const auto per_frame = 6*largest_grid;
        const auto memory_slots = std::max<std::size_t>(1,budget/(per_decoder+2*per_frame));
        const auto cores = std::max(1u,std::thread::hardware_concurrency());
        const auto workers = std::min<std::size_t>({6,videos.size(),std::max(1u,cores/3),memory_slots});
        const auto decoder_threads = std::to_wstring(std::clamp<std::size_t>(cores/workers-1,1,4));
        const auto frame_slots = std::clamp<std::size_t>(
            (budget-std::min(budget,workers*per_decoder))/per_frame,1,std::size_t(2)*cores);
        FramePool encoders(std::min<std::size_t>(cores,frame_slots),frame_slots);
        std::vector<fs::path> masks(videos.size());
        const auto clock_file = [&](std::size_t camera) {
            return folder/("exposures-"+std::to_string(camera)+".txt");
        };
        std::vector<std::vector<double>> exposure(videos.size());
        auto decode_camera = [&](std::size_t camera) {
            const auto prefix = L"camera"+std::to_wstring(camera)+L"_%06d"+
                                fs::path(frame_extension(options.frame_format)).native();
            const auto& video = videos[camera];
            const auto [width,height] = image_sizes[camera];
            const auto [sx,sy] = image_scales[camera];
            const auto& k = video.calibration;
            const Lens base{k[0],k[1],k[2],k[3],video.rectified_width,video.rectified_height};
            const bool warp = video.original && !same_pinhole_grid(*video.original,base);
            auto filter = L"fps=" + number(fps);
            if (!warp && options.resolution_divisor > 1)
                filter += L",scale=" + std::to_wstring(width) + L":" +
                          std::to_wstring(height) + L":flags=area";
            auto lens = video.original.value_or(Lens{});
            if (warp && options.resolution_divisor > 1 && lens.width >= 2 && lens.height >= 2) {
                // Area-filter the decoded source before resampling through the lens.
                const int w = std::max(2,lens.width/options.resolution_divisor);
                const int h = std::max(2,lens.height/options.resolution_divisor);
                const double fx = double(w)/lens.width, fy = double(h)/lens.height;
                lens.fx *= fx;
                lens.cx *= fx;
                lens.fy *= fy;
                lens.cy *= fy;
                lens.width = w;
                lens.height = h;
                filter += L",scale="+std::to_wstring(w)+L":"+std::to_wstring(h)+L":flags=area";
            }
            const double seek = std::max(0.,span.start-offsets[camera]);
            if (ffmpeg.empty()) {
                int frame = 0;
                const auto format = options.frame_format;
                const double end_sec = seek + double(frames) / fps;
                std::shared_ptr<const LensRemap> remap;
                auto& mask = masks[camera];
                if (warp) {
                    const Lens target{k[0]*sx,k[1]*sy,k[2]*sx,k[3]*sy,width,height};
                    remap = std::make_shared<const LensRemap>(lens,target);
                    if (!remap->validity().empty()) {
                        mask = folder/("lens-validity-"+std::to_string(camera)+".png");
                        write_validity_png(mask,width,height,remap->validity());
                    }
                }
                const bool decoded = mf::decode_video_frames(
                    video.path, seek, end_sec, fps,
                    [&](int, double pts, int fw, int fh, const unsigned char* rgb) {
                        if (frame >= frames) return false;
                        if (options.capture_clock)
                            exposure[camera].push_back(pts + offsets[camera]);
                        std::vector<unsigned char> pixels;
                        if (fw != width || fh != height) {
                            pixels.resize(std::size_t(width) * std::size_t(height) * 3);
                            for (int y = 0; y < height; ++y) {
                                const int sy_i = std::min(fh - 1, (y * fh) / height);
                                const unsigned char* srow = rgb + std::size_t(sy_i) * fw * 3;
                                unsigned char* drow = pixels.data() + std::size_t(y) * width * 3;
                                for (int x = 0; x < width; ++x) {
                                    const int sx_i = std::min(fw - 1, (x * fw) / width);
                                    drow[x*3+0] = srow[sx_i*3+0];
                                    drow[x*3+1] = srow[sx_i*3+1];
                                    drow[x*3+2] = srow[sx_i*3+2];
                                }
                            }
                        } else {
                            pixels.assign(rgb, rgb + std::size_t(fw) * std::size_t(fh) * 3);
                        }
                        auto path = folder/frame_name(camera, frame++, format);
                        encoders.submit([pixels = std::move(pixels), remap, path = std::move(path),
                                         width = width, height = height, format]() {
                            if (remap) {
                                std::vector<unsigned char> rect;
                                remap->apply(pixels.data(), rect);
                                write_rectified_frame(path, width, height, rect, format);
                            } else {
                                write_rectified_frame(path, width, height, pixels, format);
                            }
                        });
                        return frame < frames;
                    });
                if (!decoded || frame != frames)
                    throw std::runtime_error("Native Media Foundation decode ended before the requested interval for " + video.path.string());
                return;
            }
            std::vector<std::wstring> decode{L"-v", L"error", L"-nostdin", L"-n"};
            if (options.capture_clock)
                decode.insert(decode.end(),{L"-copyts",L"-start_at_zero"});
            decode.insert(decode.end(),{L"-ss",number(seek)});
            if (workers > 1)
                decode.insert(decode.end(),{L"-filter_threads",L"1",L"-threads",decoder_threads});
            decode.insert(decode.end(),{L"-i", video.path.native(), L"-map", L"0:v:0", L"-an",
                L"-vf", filter, L"-frames:v", std::to_wstring(frames),
                L"-pix_fmt", (warp || options.frame_format == FrameFormat::jpeg) &&
                             options.frame_format != FrameFormat::ppm ? L"bgr24" : L"rgb24"});
            if (workers > 1)
                decode.insert(decode.end(),{L"-threads",L"1"});
            if (options.capture_clock)
                decode.insert(decode.end(),{L"-fps_mode",L"passthrough",L"-stats_enc_pre",clock_file(camera).native(),
                                            L"-stats_enc_pre_fmt",L"{n} {ptsi} {tbi}"});
            auto& mask = masks[camera];
            std::shared_ptr<const LensRemap> remap;
            if (warp) {
                if (lens.width < 2 || lens.height < 2)
                    throw std::runtime_error("Video rectification requires at least two source pixels per axis");
                const Lens target{k[0]*sx,k[1]*sy,k[2]*sx,k[3]*sy,width,height};
                remap = std::make_shared<const LensRemap>(lens,target);
                if (!remap->validity().empty()) {
                    mask = folder/("lens-validity-"+std::to_string(camera)+".png");
                    write_validity_png(mask,width,height,remap->validity());
                }
            }
            if (remap || options.frame_format == FrameFormat::jpeg) {
                const auto input_width = remap ? lens.width : width;
                const auto input_height = remap ? lens.height : height;
                decode.insert(decode.end(),{L"-c:v",L"rawvideo",L"-f",L"rawvideo",L"pipe:1"});
                const auto frame_bytes = std::size_t(input_width)*input_height*3;
                std::vector<unsigned char> input(frame_bytes);
                std::size_t filled = 0;
                int frame = 0;
                const auto format = options.frame_format;
                run(ffmpeg,decode,0,false,nullptr,[&](const char* data, std::size_t count) {
                    while (count) {
                        const auto copied = std::min(count,input.size()-filled);
                        std::memcpy(input.data()+filled,data,copied);
                        filled += copied;
                        data += copied;
                        count -= copied;
                        if (filled == input.size()) {
                            if (frame == frames)
                                throw std::runtime_error("Decoder returned too many video frames");
                            // Rectify and encode on the shared pool while this decoder continues.
                            auto path = folder/frame_name(camera,frame++,format);
                            encoders.submit([pixels = std::move(input),remap,path = std::move(path),
                                             width = width,height = height,format]() {
                                if (remap) {
                                    std::vector<unsigned char> rgb;
                                    remap->apply(pixels.data(),rgb);
                                    write_rectified_frame(path,width,height,rgb,format);
                                } else {
                                    write_rectified_frame(path,width,height,pixels,format);
                                }
                            });
                            input = std::vector<unsigned char>(frame_bytes);
                            filled = 0;
                        }
                    }
                });
                if (frame != frames || filled)
                    throw std::runtime_error("Decoder ended before the requested interval");
            } else {
                decode.insert(decode.end(),{L"-start_number",L"0",L"-c:v",
                    options.frame_format == FrameFormat::png ? L"png" : L"ppm", (folder/prefix).native()});
                run(ffmpeg,decode);
            }
            if (options.capture_clock) {
                const auto path = clock_file(camera);
                exposure[camera] = read_exposures(path,frames,offsets[camera]);
                fs::remove(path);
            }
        };
        if (workers == 1) {
            for (std::size_t camera = 0; camera < videos.size(); ++camera)
                decode_camera(camera);
        } else {
            std::atomic_size_t next{0};
            std::atomic_bool failed{false};
            std::vector<std::future<void>> pending_decodes;
            for (std::size_t i = 0; i < workers; ++i) {
                pending_decodes.push_back(std::async(std::launch::async,[&] {
                    try {
                        while (!failed) {
                            const auto camera = next.fetch_add(1);
                            if (camera >= videos.size())
                                return;
                            decode_camera(camera);
                        }
                    } catch (...) {
                        failed = true;
                        throw;
                    }
                }));
            }
            // Futures own the workers, and all are joined before cleanup can begin.
            for (auto& decode : pending_decodes)
                decode.get();
        }
        encoders.drain();

        double origin = 0., extent = std::max(1,frames-1)/fps;
        if (options.capture_clock) {
            origin = exposure.front().front();
            double last = exposure.front().back();
            for (const auto& times : exposure) {
                origin = std::min(origin,times.front());
                last = std::max(last,times.back());
            }
            extent = std::max(extent,last-origin);
        }
        const auto stamp = [&](std::size_t camera,int frame) {
            return options.capture_clock ? (exposure[camera][frame]-origin)/extent
                                         : double(frame)/std::max(1,frames-1);
        };
        json::Value doc;
        doc["format"] = "dataset";
        doc["version"] = 1;
        if (options.capture_clock)
            doc["capture_fps"] = fps;
        if (frames > 1)
            doc["frame_interval"] = (options.capture_clock ? 1./(fps*extent) : 1./(frames-1));
        json::Array view_list;
        view_list.reserve(videos.size() * std::size_t(frames));
        for (std::size_t camera = 0; camera < videos.size(); ++camera) {
            const auto& mask = masks[camera];
            const auto mask_rel = mask.empty() ? std::string{} : mask.lexically_relative(out.parent_path()).generic_u8string();
            for (int i = 0; i < frames; ++i) {
                const auto image = folder/frame_name(camera, i, options.frame_format);
                if (!fs::is_regular_file(image))
                    throw std::runtime_error("Decoder ended before the requested interval");
                const auto relative = image.lexically_relative(out.parent_path()).generic_u8string();
                json::Value v_obj;
                v_obj["image"] = relative;
                v_obj["time"] = stamp(camera, i);
                v_obj["held_out"] = (int(camera) == options.holdout);
                json::Array intr;
                intr.reserve(4);
                json::Array pose;
                pose.reserve(12);
                for (std::size_t parameter = 0; parameter < videos[camera].calibration.size(); ++parameter) {
                    double value = videos[camera].calibration[parameter];
                    if (parameter == 0 || parameter == 2)
                        value *= image_scales[camera][0];
                    else if (parameter == 1 || parameter == 3)
                        value *= image_scales[camera][1];
                    if (parameter < 4) intr.emplace_back(value);
                    else pose.emplace_back(value);
                }
                v_obj["intrinsics"] = std::move(intr);
                v_obj["world_to_camera"] = std::move(pose);
                if (!mask_rel.empty())
                    v_obj["mask"] = mask_rel;
                view_list.push_back(std::move(v_obj));
            }
        }
        doc["views"] = std::move(view_list);
        json::Array rec_list;
        rec_list.reserve(seeds.size());
        for (const auto& seed : seeds) {
            std::istringstream row(seed);
            std::string kind;
            row >> kind;
            if (kind != "match" || (options.resolution_divisor == 1 && !options.capture_clock)) {
                rec_list.emplace_back(seed);
                continue;
            }
            std::size_t a{}, b{};
            double ax{}, ay{}, bx{}, by{}, duration{};
            if (!(row >> a >> b >> ax >> ay >> bx >> by >> duration) ||
                a / frames >= videos.size() || b / frames >= videos.size())
                throw std::runtime_error("Invalid capture match");
            std::string extra;
            if (row >> extra && extra.front() != '#')
                throw std::runtime_error("Unexpected capture match value");
            const auto& first = image_scales[a / frames];
            const auto& second = image_scales[b / frames];
            std::ostringstream formatted;
            formatted.imbue(std::locale::classic());
            formatted << std::setprecision(12)
                      << "match " << a << ' ' << b << ' ' << ax * first[0] << ' ' << ay * first[1]
                      << ' ' << bx * second[0] << ' ' << by * second[1] << ' ' << duration;
            if (options.capture_clock) {
                if (a%frames != b%frames)
                    throw std::runtime_error("Capture match refers to different nominal exposures");
                const auto skew = std::abs(stamp(a/frames,int(a%frames))-stamp(b/frames,int(b%frames)));
                formatted << ' ' << std::min(1.,skew+1e-6);
            }
            rec_list.emplace_back(formatted.str());
        }
        doc["records"] = std::move(rec_list);
        const auto audio_stream = run(ffprobe,{L"-v",L"error",L"-select_streams",L"a:0",
            L"-show_entries",L"stream=index",L"-of",L"csv=p=0",videos.front().path.native()});
        if (!audio_stream.empty()) {
            const double seek = std::max(0.,span.start-offsets.front());
            run(ffmpeg,{L"-v",L"error",L"-nostdin",L"-n",L"-ss",number(seek),
                        L"-i",videos.front().path.native(),L"-map",L"0:a:0",L"-vn",
                        L"-af",L"apad",L"-t",number(frames/fps),L"-c:a",L"aac",
                        L"-b:a",L"192k",audio_path.native()},4'000'000,true);
            doc["source_audio"] = audio_path.lexically_relative(out.parent_path()).generic_u8string();
        }
        std::ofstream manifest(pending, std::ios::binary | std::ios::trunc);
        manifest.imbue(std::locale::classic());
        json::dump(manifest, doc, 2);
        manifest.put('\n');
        manifest.close();
        if (!manifest)
            throw std::runtime_error("Cannot write prepared capture manifest");
        fs::rename(pending, out);
    } catch (...) {
        // This invocation created the directory. Remove only its known output files.
        std::error_code ignored;
        fs::remove(pending, ignored);
        fs::remove(audio_path, ignored);
        for (std::size_t camera = 0; camera < videos.size(); ++camera) {
            fs::remove(folder/("lens-validity-"+std::to_string(camera)+".png"),ignored);
            if (options.capture_clock)
                fs::remove(folder/("exposures-"+std::to_string(camera)+".txt"),ignored);
            for (int i = 0; i < frames; ++i)
                fs::remove(folder/frame_name(camera, i, options.frame_format), ignored);
        }
        fs::remove(folder, ignored);
        throw;
    }
}

void decode_photo(const fs::path& input, const fs::path& output) {
    if (!fs::is_regular_file(input))
        throw std::runtime_error("Missing COLMAP photo: "+input.string());
    if (has_executable({}, L"ffmpeg.exe")) {
        run(executable({}, L"ffmpeg.exe"), {L"-v", L"error", L"-nostdin", L"-n",
            L"-noautorotate", L"-i", input.native(), L"-frames:v", L"1", L"-c:v", L"ppm", output.native()});
        return;
    }
    const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool co_ok = SUCCEEDED(co);
    IWICImagingFactory* factory = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    auto cleanup = [&] {
        if (conv) conv->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (factory) factory->Release();
        if (co_ok) CoUninitialize();
    };
    UINT w = 0, h = 0;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateDecoderFromFilename(input.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) ||
        FAILED(frame->GetSize(&w, &h)) || w < 1 || h < 1 ||
        FAILED(factory->CreateFormatConverter(&conv)) ||
        FAILED(conv->Initialize(frame, GUID_WICPixelFormat24bppRGB,
                                WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom))) {
        cleanup();
        throw std::runtime_error("Unable to decode photo natively: " + input.string());
    }
    std::vector<unsigned char> rgb(std::size_t(w) * std::size_t(h) * 3);
    const bool ok = SUCCEEDED(conv->CopyPixels(nullptr, w * 3, UINT(rgb.size()), rgb.data()));
    cleanup();
    if (!ok || !write_wic_image(output, int(w), int(h), rgb))
        throw std::runtime_error("Unable to write decoded photo: " + output.string());
}

fs::path find_ffmpeg() {
    return executable({}, L"ffmpeg.exe");
}

void extract_stills(const std::vector<StillRequest>& requests, const fs::path& configured) {
    if (requests.empty())
        return;
    const bool use_mf = !has_executable(configured, L"ffmpeg.exe");
    const fs::path ffmpeg = use_mf ? fs::path{} : executable(configured, L"ffmpeg.exe");
    for (const auto& request : requests)
        if (!fs::is_regular_file(request.video))
            throw std::runtime_error("Missing video: " + request.video.string());
    if (use_mf) {
        for (const auto& request : requests) {
            fs::create_directories(request.output.parent_path());
            double seek = 0.0;
            try { seek = std::stod(request.seek); } catch (...) {}
            int w = 0, h = 0;
            std::vector<unsigned char> rgb;
            if (!mf::extract_still_rgb(request.video, seek, w, h, rgb) ||
                !write_wic_image(request.output, w, h, rgb))
                throw std::runtime_error("Media Foundation could not extract still to " + request.output.string());
        }
        return;
    }
    // Each accurate seek decodes from the preceding keyframe; bound both process count
    // and per-process FFmpeg threads so decoders do not oversubscribe the CPU.
    const auto cores = std::max(1u, std::thread::hardware_concurrency());
    const auto concurrency = std::min<std::size_t>(requests.size(), std::max<std::size_t>(2, cores/4));
    const auto threads = std::to_wstring(std::clamp<std::size_t>(cores / std::max<std::size_t>(1, concurrency) / 2, 1, 2));
    std::atomic_size_t next{0};
    std::atomic_bool failed{false};
    std::vector<std::future<void>> pending;
    for (std::size_t i = 0; i < concurrency; ++i) {
        pending.push_back(std::async(std::launch::async, [&] {
            try {
                while (!failed) {
                    const auto index = next.fetch_add(1);
                    if (index >= requests.size())
                        return;
                    const auto& request = requests[index];
                    fs::create_directories(request.output.parent_path());
                    std::vector<std::wstring> cmd{L"-v", L"error", L"-nostdin", L"-threads", threads,
                                                  L"-ss", request.seek, L"-i", request.video.native(),
                                                  L"-frames:v", L"1"};
                    auto ext = request.output.extension().wstring();
                    std::transform(ext.begin(), ext.end(), ext.begin(), std::towlower);
                    if (ext == L".png")
                        cmd.insert(cmd.end(), {L"-compression_level", L"1"});
                    cmd.push_back(request.output.native());
                    run(ffmpeg, cmd, 4'000'000, true);
                    if (!fs::is_regular_file(request.output))
                        throw std::runtime_error("FFmpeg did not write " + request.output.string());
                }
            } catch (...) {
                failed = true;
                throw;
            }
        }));
    }
    for (auto& job : pending)
        job.get();
}

fs::path colmap_program(const fs::path& configured) {
    if (!configured.empty())
        return executable(configured,L"colmap.exe");
    wchar_t path[32768]{};
    const DWORD found = SearchPathW(nullptr,L"colmap.exe",nullptr,DWORD(std::size(path)),path,nullptr);
    if (found && found < std::size(path))
        return fs::path(path);
    const DWORD batch = SearchPathW(nullptr,L"COLMAP.bat",nullptr,DWORD(std::size(path)),path,nullptr);
    if (batch && batch < std::size(path)) {
        const auto program = fs::path(path).parent_path()/L"bin"/L"colmap.exe";
        if (fs::is_regular_file(program))
            return program;
    }
    if (const auto appdata = blitz_appdata_directory(); !appdata.empty()) {
        std::error_code ec;
        const auto colmap_root = appdata / L"tools" / L"colmap";
        if (fs::is_directory(colmap_root, ec)) {
            for (const auto& entry : fs::recursive_directory_iterator(colmap_root, ec)) {
                if (!ec && entry.is_regular_file(ec)) {
                    auto name = entry.path().filename().wstring();
                    std::transform(name.begin(), name.end(), name.begin(), std::towlower);
                    if (name == L"colmap.exe")
                        return entry.path();
                }
            }
        }
    }
    throw std::runtime_error("Cannot find COLMAP. Supply the path to colmap.exe or run blitz-cli setup");
}

std::filesystem::path blitz_appdata_directory() {
    if (const auto* override_dir = _wgetenv(L"BLITZ_APPDATA"); override_dir && *override_dir)
        return fs::path(override_dir);
    if (const auto* local_app = _wgetenv(L"LOCALAPPDATA"); local_app && *local_app)
        return fs::path(local_app) / L"Blitz";
    return {};
}

EnvironmentDefaults load_environment_defaults() {
    EnvironmentDefaults out;
    const auto dir = blitz_appdata_directory();
    if (dir.empty())
        return out;
    std::error_code ec;
    const auto cfg_path = dir / L"environment.json";
    if (!fs::is_regular_file(cfg_path, ec))
        return out;
    try {
        std::ifstream in(cfg_path, std::ios::binary);
        const auto doc = json::parse_stream(in);
        if (!doc.is_object())
            return out;
        auto read_p = [&](const char* key) -> fs::path {
            if (const auto* v = doc.find(key); v && v->is_string() && !v->as_string().empty())
                return fs::u8path(v->as_string());
            return {};
        };
        out.python = read_p("python");
        out.ufm_weights = read_p("ufm_weights");
        out.ufm_weights_560 = read_p("ufm_weights_560");
        out.trt_cache = read_p("trt_cache");
    } catch (...) {
    }
    return out;
}

void save_environment_defaults(const EnvironmentDefaults& defaults) {
    const auto dir = blitz_appdata_directory();
    if (dir.empty())
        return;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec)
        return;
    json::Value doc((json::Object{}));
    if (!defaults.python.empty())
        doc["python"] = defaults.python.generic_u8string();
    if (!defaults.ufm_weights.empty())
        doc["ufm_weights"] = defaults.ufm_weights.generic_u8string();
    if (!defaults.ufm_weights_560.empty())
        doc["ufm_weights_560"] = defaults.ufm_weights_560.generic_u8string();
    if (!defaults.trt_cache.empty())
        doc["trt_cache"] = defaults.trt_cache.generic_u8string();
    const auto target = dir / L"environment.json";
    const auto pending = dir / L"environment.json.pending";
    try {
        std::ofstream out(pending, std::ios::binary | std::ios::trunc);
        json::dump(out, doc, 2);
        out.put('\n');
        out.close();
        if (out)
            MoveFileExW(pending.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING);
    } catch (...) {
        fs::remove(pending, ec);
    }
}

std::filesystem::path resolve_reconstruction_python(const fs::path& selected,
                                                    const fs::path& engine,
                                                    std::string* source_label) {
    std::error_code ec;
    auto set_source = [&](const char* label) {
        if (source_label)
            *source_label = label;
    };
    if (!selected.empty()) {
        if (fs::is_regular_file(selected, ec)) {
            set_source("Project override");
            return selected;
        }
        set_source("Missing project override");
        return {};
    }
    if (const auto* configured = _wgetenv(L"BLITZ_PYTHON"); configured && *configured) {
        const fs::path p(configured);
        if (fs::is_regular_file(p, ec)) {
            set_source("BLITZ_PYTHON");
            return p;
        }
        set_source("Missing BLITZ_PYTHON");
        return {};
    }
    if (!engine.empty()) {
        const auto bundled = engine / L"python" / L"python.exe";
        if (fs::is_regular_file(bundled, ec)) {
            set_source("Bundled runtime");
            return bundled;
        }
    }
    if (const auto appdata = blitz_appdata_directory(); !appdata.empty()) {
        const auto managed_flat = appdata / L"python" / L"python.exe";
        if (fs::is_regular_file(managed_flat, ec)) {
            set_source("Managed runtime");
            return managed_flat;
        }
        const auto managed_venv = appdata / L"python" / L"Scripts" / L"python.exe";
        if (fs::is_regular_file(managed_venv, ec)) {
            set_source("Managed runtime");
            return managed_venv;
        }
    }
    const auto defaults = load_environment_defaults();
    if (!defaults.python.empty() && fs::is_regular_file(defaults.python, ec)) {
        set_source("Saved default");
        return defaults.python;
    }
    if (const auto* venv = _wgetenv(L"VIRTUAL_ENV"); venv && *venv) {
        const auto interpreter = fs::path(venv) / L"Scripts" / L"python.exe";
        if (fs::is_regular_file(interpreter, ec)) {
            set_source("Active virtualenv");
            return interpreter;
        }
    }
    if (const auto* conda = _wgetenv(L"CONDA_PREFIX"); conda && *conda) {
        const auto interpreter = fs::path(conda) / L"python.exe";
        if (fs::is_regular_file(interpreter, ec)) {
            set_source("Active conda env");
            return interpreter;
        }
    }
    wchar_t found[32768]{};
    const auto size = SearchPathW(nullptr, L"python.exe", nullptr, DWORD(std::size(found)), found, nullptr);
    if (size && size < std::size(found)) {
        set_source("System PATH");
        return fs::path(found);
    }
    set_source("Not found");
    return {};
}

void run_python_worker(const fs::path& interpreter, const fs::path& worker,
                      const std::vector<std::wstring>& arguments) {
    if (!fs::is_regular_file(worker))
        throw std::runtime_error("Cannot find the installed reconstruction worker");
    const auto python = resolve_reconstruction_python(interpreter, fs::absolute(worker).parent_path());
    if (python.empty() || !fs::is_regular_file(python))
        throw std::runtime_error("Supply a Python executable with the reconstruction dependencies installed using --python");
    std::vector<std::wstring> command{L"-B", worker.wstring()};
    command.insert(command.end(), arguments.begin(), arguments.end());
    run(fs::absolute(python), command, 0, true, &std::cout);
}

std::string run_colmap(const fs::path& program, const std::vector<std::wstring>& arguments) {
    return run(program,arguments,64'000'000,true);
}

void convert_colmap_model(const fs::path& model, const fs::path& output, const fs::path& converter) {
    const auto program = executable(converter, L"colmap.exe");
    run(program, {L"model_converter", L"--input_path", model.native(),
                  L"--output_path", output.native(), L"--output_type", L"TXT"});
}

void encode_video(const fs::path& frames_directory, const fs::path& output,
                  double fps, const fs::path& ffmpeg, const VideoEffects& effects) {
    if (!std::isfinite(fps) || fps <= 0 || fps > 240)
        throw std::invalid_argument("Expected a frame rate in (0, 240]");
    if (fs::exists(output))
        throw std::runtime_error("Video output already exists");
    const auto source = fs::absolute(frames_directory);
    if (!fs::is_regular_file(source/L"frame_000000.ppm"))
        throw std::runtime_error("Expected a frame sequence starting at frame_000000.ppm");
    const auto valid = [](double value, double minimum, double maximum) {
        return std::isfinite(value) && value >= minimum && value <= maximum;
    };
    if (!valid(effects.audio_start, 0, 86400))
        throw std::invalid_argument("Invalid audio start time");
    if (!effects.audio_source.empty() && !fs::is_regular_file(effects.audio_source))
        throw std::invalid_argument("Audio source does not exist");

    const std::wstring filter = L"pad=ceil(iw/2)*2:ceil(ih/2)*2";

    const auto target = fs::absolute(output);
    fs::create_directories(target.parent_path());
    if (effects.audio_source.empty() && !has_executable(ffmpeg, L"ffmpeg.exe")) {
        int w = 0, h = 0;
        std::vector<unsigned char> first;
        if (!read_ppm_rgb(source/L"frame_000000.ppm", w, h, first))
            throw std::runtime_error("Cannot read frame_000000.ppm for native MP4 encoding");
        const int ew = (w + 1) & ~1;
        const int eh = (h + 1) & ~1;
        const bool ok = mf::encode_mp4_from_rgb_frames(
            target, ew, eh, fps,
            [&](int index, std::vector<unsigned char>& out_rgb) {
                wchar_t name[32]{};
                std::swprintf(name, 32, L"frame_%06d.ppm", index);
                const auto fpath = source / name;
                if (!fs::is_regular_file(fpath)) return false;
                int fw = 0, fh = 0;
                std::vector<unsigned char> raw;
                if (!read_ppm_rgb(fpath, fw, fh, raw) || fw != w || fh != h) return false;
                if (ew == w && eh == h) {
                    out_rgb = std::move(raw);
                } else {
                    out_rgb.assign(std::size_t(ew) * std::size_t(eh) * 3, 0);
                    for (int y = 0; y < h; ++y)
                        std::memcpy(out_rgb.data() + std::size_t(y) * ew * 3,
                                    raw.data() + std::size_t(y) * w * 3, std::size_t(w) * 3);
                }
                return true;
            });
        if (!ok)
            throw std::runtime_error("Native Media Foundation H.264 encode failed (install FFmpeg as fallback)");
        return;
    }
    const auto encoder = executable(ffmpeg, L"ffmpeg.exe");
    const auto available = run(encoder, {L"-hide_banner", L"-encoders"});
    const wchar_t* codec = nullptr;
    if (available.find(" libx264 ") != std::string::npos)
        codec = L"libx264";
    else if (available.find(" h264_mf ") != std::string::npos)
        codec = L"h264_mf";
    if (!codec)
        throw std::runtime_error("FFmpeg must provide libx264 or Media Foundation H.264");
    std::vector<std::wstring> args{
        L"-v", L"error", L"-nostdin", L"-n", L"-framerate", number(fps), L"-start_number", L"0",
        L"-i", (source/L"frame_%06d.ppm").native()};
    if (!effects.audio_source.empty()) {
        args.insert(args.end(), {L"-ss",number(effects.audio_start),L"-i",
                                 fs::absolute(effects.audio_source).native()});
    }
    args.insert(args.end(), {L"-vf",filter,L"-map",L"0:v:0"});
    if (!effects.audio_source.empty())
        args.insert(args.end(), {L"-map",L"1:a:0",L"-af",L"apad",L"-ac",L"2",L"-ar",L"48000",
                                 L"-c:a",L"aac",L"-b:a",L"192k",L"-shortest"});
    args.insert(args.end(), {L"-c:v",codec});
    if (std::wstring_view(codec) == L"libx264")
        args.insert(args.end(), {L"-preset",L"slow",L"-crf",L"15"});
    else
        args.insert(args.end(), {L"-rate_control",L"quality",L"-quality",L"95",L"-scenario",L"archive"});
    args.insert(args.end(), {L"-pix_fmt",L"yuv420p",target.native()});
    try { run(encoder, args, 4'000'000, true); }
    catch (...) { std::error_code ignored; fs::remove(target,ignored); throw; }
}

} // namespace blitz
