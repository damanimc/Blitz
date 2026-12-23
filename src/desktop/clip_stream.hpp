#pragma once

#include <windows.h>

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace blitz::desktop {

class ClipStream {
public:
    ClipStream() = default;
    ~ClipStream();
    ClipStream(const ClipStream&) = delete;
    ClipStream& operator=(const ClipStream&) = delete;

    bool start(const std::filesystem::path& ffmpeg, const std::vector<std::wstring>& args,
               double start_time, double fps, const std::filesystem::path& source,
               bool all_cameras, int page);
    void stop();
    void advance_to(long long target_frame);
    bool take_frame(int& width, int& height, std::vector<unsigned char>& rgba);

    bool active() const { return active_; }
    bool eof() const;
    bool failed() const;
    double start_time() const { return start_time_; }
    double fps() const { return fps_; }
    bool matches(const std::filesystem::path& source, bool all_cameras, int page) const {
        return active_ && source_ == source && all_cameras_ == all_cameras && (!all_cameras || page_ == page);
    }

private:
    void run();

    HANDLE process_{};
    HANDLE stdout_{};
    HANDLE job_{};
    std::thread reader_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;

    bool active_{false};
    bool stop_requested_{false};
    bool eof_{false};
    bool failed_{false};
    long long target_frame_{0};
    long long frames_read_{0};

    double start_time_{0};
    double fps_{30};
    std::filesystem::path source_;
    bool all_cameras_{false};
    int page_{0};

    bool has_frame_{false};
    int latest_w_{0};
    int latest_h_{0};
    std::vector<unsigned char> latest_rgba_;
};

} // namespace blitz::desktop
