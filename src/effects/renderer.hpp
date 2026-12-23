#pragma once

#include "effects/edit_spec.hpp"

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <vector>

namespace blitz::effects {

struct EditRenderOptions {
    bool preview = false;
    bool use_preview_samples = false;
    int width_override = 0;
    std::optional<int> first_frame;
    std::optional<int> frame_limit;
    std::filesystem::path output_override;
    std::filesystem::path prepared_camera_audio;
};

struct EditRenderReceipt {
    std::filesystem::path video_path;
    std::filesystem::path camera_path_json;
    std::filesystem::path receipt_json;
    int rendered_frames = 0;
    int width = 0;
    int height = 0;
    double fps = 0.0;
    double elapsed_seconds = 0.0;
    bool preview = false;
};

struct SingleFrameOutput {
    int width = 0;
    int height = 0;
    double lens_coverage = 1.0;
    std::vector<std::uint8_t> rgb;
};

SingleFrameOutput render_edit_single_frame(const EditProject& project,
                                           const std::filesystem::path& base_dir,
                                           const std::filesystem::path& engine_dir,
                                           int frame_index,
                                           bool preview,
                                           bool use_preview_samples = false,
                                           int width_override = 0);

void write_single_frame_image(const std::filesystem::path& output_path,
                              const SingleFrameOutput& frame);

EditRenderReceipt render_edit_video(const EditProject& project,
                                    const std::filesystem::path& base_dir,
                                    const std::filesystem::path& engine_dir,
                                    const EditRenderOptions& options = {},
                                    std::ostream* progress_log = nullptr);

// Persistent binary interactive session for Blitz Desktop live preview:
// Supports both standard camera exploration ('R ...') AND live edit/optics preview ('E ...').
void render_edit_interactive(const SceneSource& scene,
                             const EditRuntime& runtime,
                             const std::vector<CameraSample>& rig_cameras,
                             const std::filesystem::path& base_dir,
                             const std::filesystem::path& engine_dir,
                             std::istream& commands,
                             std::ostream& frames);

} // namespace blitz::effects
