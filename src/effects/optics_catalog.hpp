#pragma once

// Native Blitz lens camera and preset catalog.

#include "core/json.hpp"

#include <array>
#include <string>
#include <string_view>

namespace blitz::effects {

inline constexpr int optical_parameter_count = 58;
inline constexpr int finishing_control_count = 32;
inline constexpr int optical_profile_count = 69;

enum class FieldKind {
    floating = 0,
    integer = 1,
    boolean = 2,
    choice = 3
};

struct FieldSpec {
    const char* name;
    const char* label;
    const char* category;
    FieldKind kind;
    float initial;
    float low;
    float high;
    const char* choices[4];
    int choice_count;
};

struct OpticalProfile {
    const char* id;
    const char* name;
    const char* family;
    const char* tagline;
    std::array<float, optical_parameter_count> values;
};

extern const std::array<FieldSpec, optical_parameter_count> optical_fields;
extern const std::array<FieldSpec, finishing_control_count> finishing_fields;
extern const std::array<OpticalProfile, optical_profile_count> optical_profiles;

inline constexpr const char* prism_mode_names[15] = {
    "Off",
    "1: Split (2x)",
    "2: Triad (3x)",
    "3: Halo (6x)",
    "4: Ghost",
    "5: Zoom",
    "6: Edge",
    "7: Arc",
    "8: Ribbon",
    "9: Kaleido",
    "10: Crescent",
    "11: Echo",
    "12: Fan (2x)",
    "13: Shard",
    "14: Cascade (3x)"
};

inline constexpr const char* creative_mode_names[5] = {
    "Off",
    "1: Dream Spot",
    "2: Focus Slice (Tilt-Shift)",
    "3: Soft Halo",
    "4: Zone-Plate Dream"
};

struct OpticsState {
    bool enabled = false;
    bool auto_focus = true;
    int autofocus_mode = 0;
    std::array<float, 2> autofocus_target{0.5f, 0.5f};
    float autofocus_smoothing = 0.25f;
    float autofocus_min_m = 0.1f;
    float autofocus_max_m = 1000.0f;
    int samples = 32;
    int preview_samples = 8;
    int profile_index = 0;
    std::array<float, optical_parameter_count> values{};
    std::array<bool, optical_parameter_count> overridden{};

    bool finishing_enabled = false;
    float exposure = 0.0f;
    std::array<float, finishing_control_count> finishing{};
    std::array<bool, finishing_control_count> finishing_overridden{};

    OpticsState();

    void apply_profile(int index, bool clear_overrides = true);
    void set_parameter(int index, float value, bool mark_override = true);
    void set_finishing(int index, float value, bool mark_override = true);
    float parameter(std::string_view name) const;
    float finish_value(std::string_view name) const;

    bool operator==(const OpticsState& other) const;
    bool operator!=(const OpticsState& other) const { return !(*this == other); }
};

int find_optical_profile(std::string_view id);
int find_optical_parameter(std::string_view name);
int find_finishing_control(std::string_view name);

OpticsState interpolate_optics(const OpticsState& a, const OpticsState& b, double t);
void validate_optics(const OpticsState& state);

json::Value optics_lens_to_json(const OpticsState& state);
json::Value optics_post_to_json(const OpticsState& state);
OpticsState optics_from_json(const json::Value* lens_json, const json::Value* post_json = nullptr);
json::Value optics_catalog_to_json();

} // namespace blitz::effects
