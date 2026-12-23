#include "capture/mf_media.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
} // namespace

int main() {
#ifdef _WIN32
    const auto temp_dir = std::filesystem::temp_directory_path() / "blitz_mf_media_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);
    const auto mp4 = temp_dir / "synthetic.mp4";
    const auto mp4_stream = temp_dir / "stream.mp4";

    constexpr int width = 128;
    constexpr int height = 128;
    constexpr double fps = 30.0;

    // 1. Batch encode -> probe -> still decode
    const bool encoded = blitz::mf::encode_mp4_from_rgb_frames(
        mp4, width, height, fps,
        [](int index, std::vector<unsigned char>& rgb) {
            if (index >= 15) return false;
            constexpr int w = 128, h = 128;
            rgb.resize(std::size_t(w) * std::size_t(h) * 3);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const std::size_t o = (std::size_t(y) * w + x) * 3;
                    rgb[o + 0] = static_cast<unsigned char>((x * 2) & 255);
                    rgb[o + 1] = static_cast<unsigned char>((y * 2) & 255);
                    rgb[o + 2] = static_cast<unsigned char>((index * 17) & 255);
                }
            }
            return true;
        });
    check(encoded, "MF encode_mp4_from_rgb_frames failed");
    check(std::filesystem::is_regular_file(mp4), "Encoded MP4 not written");

    blitz::mf::ProbeResult info;
    check(blitz::mf::probe_video(mp4, info), "MF probe_video failed");
    check(info.width == width && info.height == height, "Probed dimensions mismatch");
    check(std::abs(info.fps - fps) < 0.5, "Probed FPS mismatch");
    check(info.duration > 0.3, "Probed duration too short");

    int sw = 0, sh = 0;
    std::vector<unsigned char> still;
    check(blitz::mf::extract_still_rgb(mp4, 0.0, sw, sh, still), "MF extract_still_rgb failed");
    check(sw == width && sh == height && still.size() == std::size_t(width) * height * 3,
          "Still dimensions mismatch");
    const unsigned char left_r = still[(64 * width + 8) * 3 + 0];
    const unsigned char right_r = still[(64 * width + 112) * 3 + 0];
    check(right_r > left_r + 100, "Decoded RGB gradient mismatch");

    // 2. Streaming Mp4Writer
    {
        blitz::mf::Mp4Writer writer;
        check(writer.open(mp4_stream, width, height, fps), "Mp4Writer open failed");
        std::vector<unsigned char> buf(std::size_t(width) * std::size_t(height) * 3);
        for (int i = 0; i < 12; ++i) {
            std::fill(buf.begin(), buf.end(), static_cast<unsigned char>((i * 20) & 255));
            check(writer.write_frame(buf.data(), buf.size()), "Mp4Writer write_frame failed");
        }
        check(writer.finish(), "Mp4Writer finish failed");
    }
    blitz::mf::ProbeResult info2;
    check(blitz::mf::probe_video(mp4_stream, info2), "MF probe on streamed MP4 failed");
    check(info2.width == width && info2.height == height, "Streamed MP4 dimensions mismatch");

    // 3. decode_video_frames
    int decoded_count = 0;
    const bool dec_ok = blitz::mf::decode_video_frames(
        mp4_stream, 0.0, 0.5, fps,
        [&](int, double, int dw, int dh, const unsigned char* rgb) {
            check(dw == width && dh == height && rgb != nullptr, "decode_video_frames frame invalid");
            ++decoded_count;
            return true;
        });
    check(dec_ok && decoded_count >= 5, "decode_video_frames returned too few frames");

    // 4. extract_visual_motion
    std::vector<float> motion;
    check(blitz::mf::extract_visual_motion(mp4_stream, 1.0, motion), "extract_visual_motion failed");
    check(!motion.empty(), "extract_visual_motion returned empty vector");

    std::filesystem::remove_all(temp_dir, ec);
    std::cout << "PASS: native Media Foundation (batch encode, probe, still decode, Mp4Writer, decode_video_frames="
              << decoded_count << ", visual_motion=" << motion.size() << ")\n";
#else
    std::cout << "SKIP: Media Foundation test is Windows-only\n";
#endif
    return 0;
}
