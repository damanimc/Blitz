#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>

namespace blitz {

enum class RayRenderMode { splat, global, hybrid, ellipsoid };

inline int default_ray_core_size(RayRenderMode mode) {
    return mode == RayRenderMode::ellipsoid ? 4 : 16;
}

inline int step_ray_core_size(int step, int total_steps, int target_k, bool ramp, float ramp_fraction) {
    if (!ramp || target_k <= 1 || total_steps <= 1)
        return target_k;
    const int ramp_end = std::max(1, int(std::lround(double(total_steps) * std::clamp(ramp_fraction, 0.05f, 1.f))));
    if (step > ramp_end)
        return target_k;
    const double progress = double(step - 1) / double(ramp_end); // [0, 1)
    if (target_k == 4) {
        if (progress < 1.0 / 3.0) return 1;
        if (progress < 2.0 / 3.0) return 2;
        return 3;
    }
    if (target_k == 8) {
        if (progress < 1.0 / 3.0) return 1;
        if (progress < 2.0 / 3.0) return 2;
        return 4;
    }
    if (target_k == 16) {
        if (progress < 1.0 / 3.0) return 2;
        if (progress < 2.0 / 3.0) return 4;
        return 8;
    }
    return target_k;
}

struct TrainingOptions {
    int steps = 30000;
    int cap = 1000000;
    int report = 20;
    int resolution_divisor = 0;
    int resolution_stages = 0;
    int ramp_start_divisor = 0; // 0 = auto (spectral energy), >= 2 = force ramp to start at 1/N resolution
    std::optional<bool> spectral_resolution_ramp;
    bool spectral_resolution_old_order = false;
    bool uses_spectral_resolution() const {
        return spectral_resolution_ramp.value_or(resolution_divisor == 0 && resolution_stages == 0);
    }
    int densify_from = 200;
    int densify_until = 0;
    float densify_fraction = .75f;
    float spawning_fraction = .75f;
    float ramp_fraction = .75f;
    std::optional<bool> quadratic_growth;
    float densify_growth = 0.003f;
    float prune_opacity = 1.f / 255.f;
    bool near_camera_pruning = false;
    std::optional<bool> depth_geometry_pruning;
    bool uses_depth_geometry() const { return depth_geometry_pruning.value_or(false); }
    int validated_prune_interval = 0;
    int opacity_prune_period = 100;
    enum class PostGrowthPruning { disabled, sweep, online };
    std::optional<PostGrowthPruning> post_growth_pruning;
    PostGrowthPruning pruning_mode() const { return post_growth_pruning.value_or(PostGrowthPruning::online); }
    bool aggressive_export_pruning = false;
    bool validated_export_pruning = false;
    float sensitivity_export_pruning = 0.f;
    float gaussian_dropout = 0.f, sh_dropout = 0.f;
    int dropout_steps = 0;
    bool screen_densification = false;
    bool population_recycling = true;
    bool gpu_split_selection = true;
    bool observation_clock = false;
    bool temporal_nyquist = true;
    enum class TemporalNyquistMode { max_gap, min_gap, median_interval, one_frame };
    TemporalNyquistMode temporal_nyquist_mode = TemporalNyquistMode::max_gap;
    float temporal_nyquist_scale = 1.f;
    bool velocity_constraints = true;
    bool offload_adam = false;
    bool offload_gaussians = false;
    int gaussian_cache_mib = 0; // 0 = auto (dynamically sized from free VRAM)
    int adam_cache_mib = 0;
    int temporal_window = 0;
    bool temporal_capture_groups = false;
    bool spatial_antialiasing = false;
    RayRenderMode renderer = RayRenderMode::splat;
    int ray_core_size = 0; // 0 = auto (4 for ellipsoid, 16 for ray-sorted); valid: 1, 2, 3, 4, 8, 16
    std::optional<bool> ray_core_ramp;
    int resolved_ray_core_size() const {
        return ray_core_size ? ray_core_size : default_ray_core_size(renderer);
    }
    bool uses_ray_core_ramp() const {
        return ray_core_ramp.value_or(true);
    }
    std::optional<bool> clamped_projection;
    std::optional<bool> ramped_sh;
    int sh_start = -1;
    bool progressive_sh = false;
    bool dc_only = false;
    int sh_degree = 0;
    bool quantize_sh = true;
    bool compress_scene = true;
    std::optional<bool> bf16_sh;
    bool spatial_nyquist = true;
    float spatial_nyquist_scale = 1.f;
    bool color_correction = false;
    bool motion_spawning = true;
    bool neighbor_motion_score = true;
    std::filesystem::path timed_seed_catalogue;
    std::size_t spawning_reserve{};
    enum class SpawningBudgetMode { divided, per_timestamp };
    SpawningBudgetMode spawning_budget_mode = SpawningBudgetMode::divided;
    float spawning_timestamp_fraction = 0.03f;
    bool sensitivity_pruning{};
    int spawning_rounds = 1;
    std::optional<bool> adaptive_init;
    bool uses_adaptive_init() const { return adaptive_init.value_or(true); }
    bool extent_scaled_rates = true;
    bool legacy_extent_schedule{}; // Restored from pre-adaptive-rate checkpoints.
    float normal_thickness = 0.f;
    bool ppisp = true;
    std::filesystem::path initial_model;
    std::filesystem::path learning_rates;
    std::filesystem::path resume_checkpoint;
    bool write_checkpoint = false;
    double checkpoint_interval = 0;
    float ssim_weight = .2f;
    float anisotropy_weight = 0.005f, effective_rank_weight = 0.002f;
    int shape_warmup = 6000;
    float depth_distortion = 0.01f, rgb_distortion = 0.01f, normal_distortion = 0.f;
    float core_distortion = 0.f, core_color_variance = 0.f;
    int core_reg_interval = 16;
    float ellipsoid_opacity_regularizer = 0.f, ellipsoid_scale_regularizer = 0.f;
    int distortion_warmup = 6000;
    float depth_supervision = 0.f, visibility_supervision = 0.f, normal_supervision = 0.f;
    bool gaussian_normal_supervision = false;
    std::filesystem::path control;
    double preparation_seconds = 0;
    double preview_interval = 0;
};

}
