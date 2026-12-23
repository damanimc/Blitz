#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <vector>

namespace blitz::mf {

struct ProbeResult {
    int width{};
    int height{};
    double fps{};
    double duration{};
    bool has_audio{};
};

// Probe video dimensions, nominal FPS, duration (seconds), and audio presence.
bool probe_video(const std::filesystem::path& path, ProbeResult& out);

// Decode audio track as mono float PCM resampled to sample_rate (up to max_seconds).
bool extract_mono_pcm(const std::filesystem::path& path, int sample_rate,
                      double max_seconds, std::vector<float>& out);

// Compute frame-to-frame mean absolute luma motion signal (downsampled to 160x90).
bool extract_visual_motion(const std::filesystem::path& path, double max_seconds,
                           std::vector<float>& out);

// Decode the first video frame at or after seek_seconds into top-down RGB24.
bool extract_still_rgb(const std::filesystem::path& path, double seek_seconds,
                       int& width, int& height, std::vector<unsigned char>& rgb);

// Decode frames within [start_sec, end_sec] sampled at target_fps into top-down RGB24.
bool decode_video_frames(
    const std::filesystem::path& path, double start_sec, double end_sec, double target_fps,
    const std::function<bool(int index, double pts_sec, int width, int height, const unsigned char* rgb)>& on_frame);

// Encode top-down RGB24 frames sequentially into an H.264 MP4 file.
bool encode_mp4_from_rgb_frames(
    const std::filesystem::path& output, int width, int height, double fps,
    const std::function<bool(int index, std::vector<unsigned char>& rgb)>& next_frame);

// Streaming RGB24 -> H.264 MP4 encoder backed by Windows Media Foundation.
class Mp4Writer {
public:
    Mp4Writer() = default;
    ~Mp4Writer();
    Mp4Writer(const Mp4Writer&) = delete;
    Mp4Writer& operator=(const Mp4Writer&) = delete;

    bool open(const std::filesystem::path& output, int width, int height, double fps);
    bool write_frame(const unsigned char* rgb, std::size_t bytes);
    bool finish();

private:
    struct Impl;
    Impl* impl_{nullptr};
};

} // namespace blitz::mf
