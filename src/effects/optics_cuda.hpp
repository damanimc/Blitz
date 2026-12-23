#pragma once

#include "effects/timeline.hpp"
#include "cuda/raster.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace blitz::effects {

// Renders `tile_camera` at `source_time` (with optional `wave`) into device buffer `d_tile_out`.
// Returns 3 if `d_tile_out` holds interleaved RGB, or 4 if `d_tile_out` holds interleaved RGBA.
using RadianceCallback = std::function<int(const Camera& tile_camera,
                                           double source_time,
                                           const EvaluatedWave* wave,
                                           float* d_tile_out)>;

// Single-sort multi-aperture thin-lens fast path callback. Returns true if handled.
using ThinLensCallback = std::function<bool(const Camera& base_camera,
                                            double source_time,
                                            const EvaluatedWave* wave,
                                            float focus,
                                            float aperture_radius,
                                            const ThinLensSample* samples,
                                            int sample_count,
                                            float* d_rgb_out)>;

// Evaluates camera state at `shutter_offset_seconds` relative to frame center for motion blur.
using ShutterCameraCallback = std::function<FrameState(double shutter_offset_seconds)>;

struct LensRenderResult {
    double lens_coverage = 1.0;
    int effective_samples = 1;
};

class GpuOpticsEngine {
public:
    GpuOpticsEngine();
    ~GpuOpticsEngine();
    GpuOpticsEngine(const GpuOpticsEngine&) = delete;
    GpuOpticsEngine& operator=(const GpuOpticsEngine&) = delete;

    // Renders a complete optical + motion-blurred + finished frame into device interleaved RGB
    // `d_out_rgb` (width * height * 3 floats in [0, 1]).
    // When `bypass_aperture_and_blur` is true (fast camera-review preview), renders a single
    // pinhole view without aperture sampling or shutter blur (still applying finishing only if
    // `apply_finishing_in_preview` is true).
    LensRenderResult render_frame(const RadianceCallback& radiance,
                                  const FrameState& center,
                                  int width,
                                  int height,
                                  double metres_per_unit,
                                  double sensor_width_mm,
                                  const ShutterCameraCallback& camera_at,
                                  double shutter_seconds,
                                  int shutter_samples,
                                  bool dynamic_shutter,
                                  int frame_index,
                                  bool bypass_aperture_and_blur,
                                  bool use_preview_samples,
                                  float* d_out_rgb,
                                  float* d_out_alpha = nullptr,
                                  const ThinLensCallback& thin_lens = nullptr);

    void apply_finishing(const float* d_in_rgb,
                         float* d_out_rgb,
                         int width,
                         int height,
                         const OpticsState& optics,
                         int frame_index);

private:
    struct Scratch;
    std::unique_ptr<Scratch> scratch_;
};

// Converts device interleaved float32 RGB [0, 1] to device/host uint8 RGB24.
void convert_rgb_f32_to_u8_cuda(const float* d_rgb,
                                std::uint8_t* d_bytes,
                                int width,
                                int height,
                                cudaStream_t stream = nullptr);

} // namespace blitz::effects
