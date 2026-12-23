#pragma once

#include "effects/edit_spec.hpp"
#include "effects/timeline.hpp"
#include "cuda/raster.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace blitz::effects {

class SceneAdapter {
public:
    virtual ~SceneAdapter() = default;

    // Renders `camera` at `source_time` (with optional `wave`) into device buffer `d_tile_out`.
    // Returns 3 (interleaved RGB) or 4 (interleaved RGBA).
    virtual int render_tile(const Camera& camera,
                            double source_time,
                            const EvaluatedWave* wave,
                            float* d_tile_out) = 0;

    // Single-sort multi-aperture thin-lens fast path. Returns true if handled.
    virtual bool render_thin_lens(const Camera& /*camera*/,
                                  double /*source_time*/,
                                  const EvaluatedWave* /*wave*/,
                                  float /*focus*/,
                                  float /*aperture_radius*/,
                                  const ThinLensSample* /*samples*/,
                                  int /*sample_count*/,
                                  float* /*d_rgb_out*/) {
        return false;
    }

    virtual bool render_depth(const Camera& /*camera*/,
                              double /*source_time*/,
                              const EvaluatedWave* /*wave*/,
                              float* /*d_depth_out*/) {
        return false;
    }

    virtual std::optional<double> measure_autofocus(const Camera& /*camera*/,
                                                    double /*source_time*/,
                                                    const EvaluatedWave* /*wave*/,
                                                    const OpticsState& /*optics*/) {
        return std::nullopt;
    }

    virtual std::size_t primitive_count() const = 0;
    virtual int iteration() const { return 0; }
    virtual std::string backend_label() const = 0;
    virtual void set_blitz_renderer(int /*renderer_index*/) {}
};

std::unique_ptr<SceneAdapter> create_scene_adapter(const SceneSource& scene,
                                                   const EditRuntime& runtime,
                                                   const std::filesystem::path& base_dir,
                                                   const std::filesystem::path& engine_dir);

} // namespace blitz::effects
