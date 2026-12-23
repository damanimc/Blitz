#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace blitz {

class FrameImportControl;

enum class FrameFormat { jpeg, png, ppm };

enum class SyncMode { aligned, timecode, audio, manual, automatic, visual };

struct MediaOptions {
    SyncMode sync{SyncMode::aligned};
    std::vector<double> offsets;
    std::optional<double> start;
    std::optional<double> end;
    double fps{};
    int resolution_divisor{1};
    FrameFormat frame_format{FrameFormat::jpeg};
    bool capture_clock{false};
    int holdout{-1};
    std::filesystem::path ffmpeg;
    std::filesystem::path ffprobe;
};

void align_media(const std::vector<std::filesystem::path>& inputs,
                 const std::filesystem::path& output, const MediaOptions& options);

void prepare_media(const std::filesystem::path& calibration,
                   const std::filesystem::path& output, const MediaOptions& options);

void decode_photo(const std::filesystem::path& input, const std::filesystem::path& output);

// One still per request, decoded with an accurate input seek exactly as a single
// "ffmpeg -ss SEEK -i VIDEO -frames:v 1 OUTPUT" call. Requests run concurrently.
struct StillRequest {
    std::filesystem::path video;
    std::wstring seek;
    std::filesystem::path output;
};
void extract_stills(const std::vector<StillRequest>& requests, const std::filesystem::path& ffmpeg = {});
std::filesystem::path find_ffmpeg();
void encode_frame_sequence(const std::vector<std::filesystem::path>& frames,
                           const std::filesystem::path& output, double fps,
                           FrameImportControl* control = nullptr);
struct EnvironmentDefaults {
    std::filesystem::path python;
    std::filesystem::path ufm_weights;
    std::filesystem::path ufm_weights_560;
    std::filesystem::path trt_cache;
};

std::filesystem::path blitz_appdata_directory();
EnvironmentDefaults load_environment_defaults();
void save_environment_defaults(const EnvironmentDefaults& defaults);
std::filesystem::path resolve_reconstruction_python(const std::filesystem::path& selected,
                                                    const std::filesystem::path& engine = {},
                                                    std::string* source_label = nullptr);
void run_python_worker(const std::filesystem::path& interpreter, const std::filesystem::path& worker,
                      const std::vector<std::wstring>& arguments);
std::filesystem::path colmap_program(const std::filesystem::path& configured = {});
std::string run_colmap(const std::filesystem::path& executable,
                       const std::vector<std::wstring>& arguments);
void convert_colmap_model(const std::filesystem::path& model, const std::filesystem::path& output,
                          const std::filesystem::path& converter);
struct VideoEffects {
    std::filesystem::path audio_source;
    double audio_start{};
};

void encode_video(const std::filesystem::path& frames_directory,
                  const std::filesystem::path& output, double fps,
                  const std::filesystem::path& ffmpeg = {},
                  const VideoEffects& effects = {});

} // namespace blitz
