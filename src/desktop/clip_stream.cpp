#include "clip_stream.hpp"
#include "process.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>

namespace blitz::desktop {
namespace {

void close_handle(HANDLE& handle) {
    if (handle && handle != INVALID_HANDLE_VALUE)
        CloseHandle(handle);
    handle = nullptr;
}

class PipeReader {
public:
    explicit PipeReader(HANDLE pipe) : pipe_(pipe) {}

    bool read_byte(unsigned char& out) {
        if (pos_ >= len_ && !refill())
            return false;
        out = buf_[pos_++];
        return true;
    }

    bool peek_byte(unsigned char& out) {
        if (pos_ >= len_ && !refill())
            return false;
        out = buf_[pos_];
        return true;
    }

    bool read_exact(unsigned char* dst, std::size_t count) {
        while (count > 0) {
            if (pos_ >= len_ && !refill())
                return false;
            const std::size_t avail = len_ - pos_;
            const std::size_t take = std::min(count, avail);
            std::memcpy(dst, buf_.data() + pos_, take);
            pos_ += take;
            dst += take;
            count -= take;
        }
        return true;
    }

private:
    bool refill() {
        DWORD read = 0;
        if (!pipe_ || !ReadFile(pipe_, buf_.data(), DWORD(buf_.size()), &read, nullptr) || read == 0)
            return false;
        pos_ = 0;
        len_ = read;
        return true;
    }

    HANDLE pipe_;
    std::array<unsigned char, 65536> buf_{};
    std::size_t pos_{0};
    std::size_t len_{0};
};

bool skip_ws_and_comments(PipeReader& reader, unsigned char& ch) {
    for (;;) {
        if (!reader.read_byte(ch))
            return false;
        if (ch == '#') {
            while (ch != '\n') {
                if (!reader.read_byte(ch))
                    return false;
            }
            continue;
        }
        if (!std::isspace(ch))
            return true;
    }
}

bool read_uint(PipeReader& reader, int& value) {
    unsigned char ch = 0;
    if (!skip_ws_and_comments(reader, ch) || !std::isdigit(ch))
        return false;
    long long acc = 0;
    for (;;) {
        acc = acc * 10 + (ch - '0');
        if (acc > 1000000)
            return false;
        unsigned char next = 0;
        if (!reader.peek_byte(next) || !std::isdigit(next))
            break;
        reader.read_byte(ch);
    }
    value = int(acc);
    return true;
}

bool read_ppm_frame(PipeReader& reader, int& w, int& h, std::vector<unsigned char>& rgb) {
    unsigned char ch = 0;
    if (!skip_ws_and_comments(reader, ch) || ch != 'P')
        return false;
    if (!reader.read_byte(ch) || ch != '6')
        return false;
    int max_val = 0;
    if (!read_uint(reader, w) || !read_uint(reader, h) || !read_uint(reader, max_val))
        return false;
    if (max_val != 255 || w < 1 || h < 1 || w > 4096 || h > 4096)
        return false;
    if (!reader.read_byte(ch))
        return false;
    if (ch == '\r') {
        unsigned char next = 0;
        if (reader.peek_byte(next) && next == '\n')
            reader.read_byte(next);
    } else if (ch != '\n' && ch != ' ' && ch != '\t') {
        return false;
    }
    rgb.resize(std::size_t(w) * h * 3);
    return reader.read_exact(rgb.data(), rgb.size());
}

} // namespace

ClipStream::~ClipStream() {
    stop();
}

bool ClipStream::start(const std::filesystem::path& ffmpeg, const std::vector<std::wstring>& args,
                       double start_time, double fps, const std::filesystem::path& source,
                       bool all_cameras, int page) {
    stop();

    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE write_pipe{};
    HANDLE input{};
    HANDLE err{};
    auto cleanup = [&]() {
        close_handle(input);
        close_handle(err);
        close_handle(write_pipe);
        close_handle(stdout_);
        close_handle(process_);
        close_handle(job_);
    };

    if (!CreatePipe(&stdout_, &write_pipe, &inheritable, 1 << 20) ||
        !SetHandleInformation(stdout_, HANDLE_FLAG_INHERIT, 0)) {
        cleanup();
        return false;
    }

    input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (input == INVALID_HANDLE_VALUE || err == INVALID_HANDLE_VALUE) {
        cleanup();
        return false;
    }

    job_ = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job_ || !SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        cleanup();
        return false;
    }

    std::wstring command = quote_argument(ffmpeg.wstring());
    for (const auto& argument : args)
        command += L" " + quote_argument(argument);

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input;
    startup.hStdOutput = write_pipe;
    startup.hStdError = err;

    PROCESS_INFORMATION child{};
    if (!CreateProcessW(ffmpeg.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, ffmpeg.parent_path().c_str(),
                        &startup, &child)) {
        cleanup();
        return false;
    }
    process_ = child.hProcess;
    if (!AssignProcessToJobObject(job_, process_) || ResumeThread(child.hThread) == DWORD(-1)) {
        TerminateProcess(process_, 1);
        close_handle(child.hThread);
        cleanup();
        return false;
    }
    close_handle(child.hThread);
    close_handle(input);
    close_handle(err);
    close_handle(write_pipe);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        eof_ = false;
        failed_ = false;
        target_frame_ = 0;
        frames_read_ = 0;
        has_frame_ = false;
        latest_w_ = 0;
        latest_h_ = 0;
        latest_rgba_.clear();
    }

    start_time_ = start_time;
    fps_ = fps;
    source_ = source;
    all_cameras_ = all_cameras;
    page_ = page;
    active_ = true;
    reader_ = std::thread(&ClipStream::run, this);
    return true;
}

void ClipStream::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
    }
    cv_.notify_all();
    if (process_)
        TerminateProcess(process_, 0);
    close_handle(job_);
    close_handle(process_);
    if (reader_.joinable())
        reader_.join();
    close_handle(stdout_);
    active_ = false;
}

void ClipStream::advance_to(long long target_frame) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (target_frame > target_frame_) {
            target_frame_ = target_frame;
            notify = true;
        }
    }
    if (notify)
        cv_.notify_one();
}

bool ClipStream::take_frame(int& width, int& height, std::vector<unsigned char>& rgba) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_frame_)
        return false;
    width = latest_w_;
    height = latest_h_;
    rgba.swap(latest_rgba_);
    has_frame_ = false;
    return true;
}

bool ClipStream::eof() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return eof_;
}

bool ClipStream::failed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return failed_;
}

void ClipStream::run() {
    PipeReader reader(stdout_);
    std::vector<unsigned char> rgb;
    std::vector<unsigned char> rgba;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_requested_ || frames_read_ <= target_frame_ + 1; });
            if (stop_requested_)
                break;
        }

        int w = 0, h = 0;
        if (!read_ppm_frame(reader, w, h, rgb)) {
            std::lock_guard<std::mutex> lock(mutex_);
            eof_ = true;
            if (frames_read_ == 0 && !stop_requested_)
                failed_ = true;
            break;
        }

        bool convert = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++frames_read_;
            convert = (frames_read_ - 1) >= target_frame_ || frames_read_ == 1;
        }

        if (convert) {
            const std::size_t pixels = std::size_t(w) * h;
            rgba.resize(pixels * 4);
            for (std::size_t i = 0; i < pixels; ++i) {
                rgba[4 * i] = rgb[3 * i];
                rgba[4 * i + 1] = rgb[3 * i + 1];
                rgba[4 * i + 2] = rgb[3 * i + 2];
                rgba[4 * i + 3] = 255;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            latest_w_ = w;
            latest_h_ = h;
            latest_rgba_.swap(rgba);
            has_frame_ = true;
        }
    }
}

} // namespace blitz::desktop
