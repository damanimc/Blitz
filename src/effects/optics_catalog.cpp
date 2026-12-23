#include "effects/optics_catalog.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace blitz::effects {

const std::array<FieldSpec, optical_parameter_count> optical_fields = {{
    {"focal_mm", "Focal length (mm)", "Lens & Exposure", FieldKind::floating, 50.0f, 8.0f, 300.0f, {}, 0},
    {"f_number", "Aperture (f-stop)", "Lens & Exposure", FieldKind::floating, 1.8f, 0.1f, 32.0f, {}, 0},
    {"scene_unit_scale", "Metres per scene unit", "Lens & Exposure", FieldKind::floating, 1.0f, 1e-09f, 1e+09f, {}, 0},
    {"focus_m", "Focus distance (m)", "Lens & Exposure", FieldKind::floating, 4.0f, 1e-06f, 10000.0f, {}, 0},
    {"character", "Character strength", "Lens & Exposure", FieldKind::floating, 1.0f, 0.0f, 1.0f, {}, 0},
    {"swirl", "Petzval swirl", "Petzval & Swirl", FieldKind::floating, 0.0f, 0.0f, 10.0f, {}, 0},
    {"swirl_twist", "Swirl twist (deg)", "Petzval & Swirl", FieldKind::floating, 0.0f, -60.0f, 60.0f, {}, 0},
    {"center_protection", "Center protection", "Petzval & Swirl", FieldKind::floating, 0.0f, 0.0f, 0.8f, {}, 0},
    {"swirl_start", "Swirl field start", "Petzval & Swirl", FieldKind::floating, 0.04f, 0.0f, 0.7f, {}, 0},
    {"vintage_response", "Vintage cat-eye response", "Petzval & Swirl", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"oval_drift", "Edge oval drift (deg)", "Anamorphic", FieldKind::floating, 0.0f, -90.0f, 90.0f, {}, 0},
    {"bokeh_rim", "Bokeh rim intensity", "Bokeh & Pupil", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"bokeh_spread", "Bokeh spread", "Bokeh & Pupil", FieldKind::floating, 1.0f, 1.0f, 3.0f, {}, 0},
    {"oval_edge", "Edge squeeze boost", "Anamorphic", FieldKind::floating, 0.0f, 0.0f, 4.0f, {}, 0},
    {"anamorphic_strength", "Anamorphic strength", "Anamorphic", FieldKind::floating, 1.0f, 0.0f, 3.0f, {}, 0},
    {"oval", "Anamorphic squeeze", "Anamorphic", FieldKind::floating, 1.0f, 1.0f, 3.0f, {}, 0},
    {"falloff", "Vignette falloff", "Lens Character", FieldKind::floating, 0.0f, 0.0f, 2.0f, {}, 0},
    {"distortion", "Radial distortion", "Lens Character", FieldKind::floating, 0.0f, -0.3f, 0.3f, {}, 0},
    {"softness", "Diffusion softness", "Lens Character", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"spherical", "Spherical aberration", "Lens Character", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"fisheye", "Fisheye projection", "Fisheye", FieldKind::integer, 0.0f, 0.0f, 1.0f, {}, 0},
    {"fisheye_fov", "Fisheye FOV (deg)", "Fisheye", FieldKind::floating, 180.0f, 90.0f, 180.0f, {}, 0},
    {"fisheye_zoom", "Fisheye zoom", "Fisheye", FieldKind::floating, 1.0f, 0.65f, 2.5f, {}, 0},
    {"filter_dust", "Fisheye glass dust", "Fisheye", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"filter_smudge", "Fisheye glass smudge", "Fisheye", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"circle_size", "Image circle size", "Fisheye", FieldKind::floating, 0.94f, 0.5f, 3.0f, {}, 0},
    {"edge_softness", "Circle edge softness", "Fisheye", FieldKind::floating, 0.07f, 0.005f, 0.3f, {}, 0},
    {"rim_falloff", "Circle rim falloff", "Fisheye", FieldKind::floating, 0.25f, 0.0f, 1.0f, {}, 0},
    {"fringe", "Chromatic aberration", "Lens Character", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"field_curvature", "Field curvature", "Lens Character", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"oval_rotation", "Oval rotation (deg)", "Anamorphic", FieldKind::floating, 0.0f, -180.0f, 180.0f, {}, 0},
    {"aperture_roundness", "Blade roundness", "Bokeh & Pupil", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"apodization", "Apodization", "Bokeh & Pupil", FieldKind::floating, 0.0f, 0.0f, 4.0f, {}, 0},
    {"blades", "Aperture blades", "Bokeh & Pupil", FieldKind::integer, 0.0f, 0.0f, 12.0f, {}, 0},
    {"aperture_rotation", "Aperture rotation (deg)", "Bokeh & Pupil", FieldKind::floating, 0.0f, -180.0f, 180.0f, {}, 0},
    {"obstruction", "Pupil obstruction", "Bokeh & Pupil", FieldKind::floating, 0.0f, 0.0f, 0.85f, {}, 0},
    {"preserve_focus", "Preserve focal plane", "Lens & Exposure", FieldKind::integer, 1.0f, 0.0f, 1.0f, {}, 0},
    {"prism_mode", "Prism mode", "Prism", FieldKind::integer, 0.0f, 0.0f, 14.0f, {}, 0},
    {"prism_width", "Prism width", "Prism", FieldKind::floating, 0.3f, 0.05f, 0.8f, {}, 0},
    {"prism_strength", "Prism strength", "Prism", FieldKind::floating, 0.0f, 0.0f, 0.85f, {}, 0},
    {"prism_separation", "Prism separation", "Prism", FieldKind::floating, 0.22f, 0.0f, 0.5f, {}, 0},
    {"prism_rotation", "Prism rotation (deg)", "Prism", FieldKind::floating, 0.0f, -180.0f, 180.0f, {}, 0},
    {"prism_clear", "Prism clear center", "Prism", FieldKind::floating, 0.28f, 0.0f, 0.8f, {}, 0},
    {"prism_x", "Prism center X", "Prism", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"prism_y", "Prism center Y", "Prism", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"prism_feather", "Prism feather", "Prism", FieldKind::floating, 0.22f, 0.01f, 0.8f, {}, 0},
    {"creative_mode", "Creative focus mask", "Focus & Masks", FieldKind::integer, 0.0f, 0.0f, 4.0f, {}, 0},
    {"creative_blur", "Creative mask blur", "Focus & Masks", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"creative_size", "Clear zone size", "Focus & Masks", FieldKind::floating, 0.22f, 0.02f, 1.0f, {}, 0},
    {"creative_x", "Clear zone X", "Focus & Masks", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"creative_y", "Clear zone Y", "Focus & Masks", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"creative_angle", "Mask angle (deg)", "Focus & Masks", FieldKind::floating, 0.0f, -180.0f, 180.0f, {}, 0},
    {"split_focus", "Split diopter focus", "Focus & Masks", FieldKind::integer, 0.0f, 0.0f, 1.0f, {}, 0},
    {"split_distance", "Split focus distance (m)", "Focus & Masks", FieldKind::floating, 8.0f, 1e-06f, 10000.0f, {}, 0},
    {"split_position", "Split line position", "Focus & Masks", FieldKind::floating, 0.0f, -1.0f, 1.0f, {}, 0},
    {"split_angle", "Split line angle (deg)", "Focus & Masks", FieldKind::floating, 0.0f, -180.0f, 180.0f, {}, 0},
    {"split_feather", "Split transition feather", "Focus & Masks", FieldKind::floating, 0.04f, 0.001f, 0.5f, {}, 0},
    {"neutral", "Neutral bypass", "Lens & Exposure", FieldKind::integer, 0.0f, 0.0f, 1.0f, {}, 0},
}};

const std::array<FieldSpec, finishing_control_count> finishing_fields = {{
    {"flares", "Flare amount", "Streaks & Flares", FieldKind::floating, 0.0f, 0.0f, 2.0f, {}, 0},
    {"flare_threshold", "Flare highlight threshold", "Streaks & Flares", FieldKind::floating, 3.0f, 0.0f, 100.0f, {}, 0},
    {"flare_style", "Flare color", "Streaks & Flares", FieldKind::choice, 0.0f, 0.0f, 2.0f, {"NEUTRAL", "WARM", "COOL"}, 3},
    {"flare_spread", "Ghost softness", "Streaks & Flares", FieldKind::floating, 0.35f, 0.0f, 1.0f, {}, 0},
    {"dust", "Dust", "Dirt & Imperfections", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"smudges", "Smudges", "Dirt & Imperfections", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"scratches", "Fine scratches", "Dirt & Imperfections", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"fingerprints", "Fingerprints", "Dirt & Imperfections", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"filter_scale", "Pattern scale", "Dirt & Imperfections", FieldKind::floating, 1.0f, 0.25f, 3.0f, {}, 0},
    {"filter_seed", "Pattern seed", "Dirt & Imperfections", FieldKind::integer, 0.0f, 0.0f, 9999.0f, {}, 0},
    {"filter_clear", "Clear center", "Dirt & Imperfections", FieldKind::floating, 0.2f, 0.0f, 0.9f, {}, 0},
    {"gaussian_denoise", "Gaussian preview denoising", "Grain & Denoise", FieldKind::boolean, 0.0f, 0.0f, 1.0f, {}, 0},
    {"strength", "Overall strength", "Output & Grade", FieldKind::floating, 1.0f, 0.0f, 2.0f, {}, 0},
    {"details", "Individual effects", "Output & Grade", FieldKind::boolean, 0.0f, 0.0f, 1.0f, {}, 0},
    {"preview_all", "Live in all rendered views", "Output & Grade", FieldKind::boolean, 1.0f, 0.0f, 1.0f, {}, 0},
    {"grain", "Film grain", "Grain & Denoise", FieldKind::floating, 0.0f, 0.0f, 1.0f, {}, 0},
    {"grain_size", "Grain size (px)", "Grain & Denoise", FieldKind::floating, 1.0f, 1.0f, 4.0f, {}, 0},
    {"grain_seed", "Grain seed", "Grain & Denoise", FieldKind::integer, 0.0f, 0.0f, 100000.0f, {}, 0},
    {"grain_animated", "Animate grain", "Grain & Denoise", FieldKind::boolean, 0.0f, 0.0f, 1.0f, {}, 0},
    {"chromatic", "Cinematic aberration", "Output & Grade", FieldKind::floating, 0.0f, 0.0f, 3.0f, {}, 0},
    {"input_mode", "Color input", "Output & Grade", FieldKind::choice, 0.0f, 0.0f, 1.0f, {"RAW", "GRADED"}, 2},
    {"bypass", "Compare without finishing", "Output & Grade", FieldKind::boolean, 0.0f, 0.0f, 1.0f, {}, 0},
    {"quality", "Effects quality", "Output & Grade", FieldKind::choice, 1.0f, 0.0f, 2.0f, {"Low", "Medium", "High"}, 3},
    {"enabled", "Enable finishing", "Output & Grade", FieldKind::boolean, 0.0f, 0.0f, 1.0f, {}, 0},
    {"bloom", "Bloom diffusion", "Bloom & Halation", FieldKind::floating, 0.3f, 0.0f, 2.0f, {}, 0},
    {"halation", "Halation", "Bloom & Halation", FieldKind::floating, 0.0f, 0.0f, 2.0f, {}, 0},
    {"streaks", "Anamorphic streaks", "Streaks & Flares", FieldKind::floating, 0.0f, 0.0f, 2.0f, {}, 0},
    {"streak_threshold", "Streak highlight threshold", "Streaks & Flares", FieldKind::floating, 3.0f, 0.0f, 100.0f, {}, 0},
    {"streak_style", "Streak color", "Streaks & Flares", FieldKind::choice, 0.0f, 0.0f, 1.0f, {"NATURAL", "BLUE"}, 2},
    {"threshold", "Highlight threshold", "Bloom & Halation", FieldKind::floating, 0.8f, 0.0f, 20.0f, {}, 0},
    {"radius", "Bloom spread", "Bloom & Halation", FieldKind::floating, 0.25f, 0.01f, 1.0f, {}, 0},
    {"halation_radius", "Halation size", "Bloom & Halation", FieldKind::floating, 0.5f, 0.01f, 1.0f, {}, 0},
}};

const std::array<OpticalProfile, optical_profile_count> optical_profiles = {{
    {"CLEAN", "Clean", "SPHERICAL", "Neutral round bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SWIRL", "Vintage Swirl", "SWIRL", "Vintage cat-eye edges", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 2.5f, 0.0f, 0.0f, 0.15f, 0.65f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.15f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SWIRL_MODERN", "Swirl", "SWIRL", "Strong swirling edges", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 3.5f, 0.0f, 0.0f, 0.08f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.32f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SWIRL_NATURAL", "Natural Swirl", "SWIRL", "Round center, gentle edges", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SWIRL_OVAL", "Oval Swirl", "SWIRL", "Tall ovals, tilted swirl", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 2.8f, -14.0f, 0.0f, 0.12f, 0.0f, 10.0f, 0.0f, 1.0f, 0.3f, 1.0f, 2.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_AIR", "Anamorphic Air", "ANAMORPHIC", "Gentle oval highlights", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.45f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMORPHIC", "Anamorphic Cinema", "ANAMORPHIC", "Deep oval highlights", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.3f, 0.16f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_VINTAGE", "Anamorphic Vintage", "ANAMORPHIC", "Ovals with edge character", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.55f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 3.0f, 0.12f, -0.035f, 0.24f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PINCUSHION", "Pincushion", "PINCUSHION", "Inward image curvature", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.1f, -0.12f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SPHERICAL", "Spherical Cine", "SPHERICAL", "Round cinema bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.55f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.18f, 0.0f, 0.0f, 0.55f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.65f, 1.3f, 11.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"DIFFUSION", "Soft Focus", "SPHERICAL", "Soft background highlights", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.12f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.06f, 0.0f, 0.0f, 1.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.3f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"WIDE_CHARACTER", "Wide Character", "SPECIAL", "Barrel image curvature", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.3f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.18f, 0.22f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"VELVET", "Velvet", "SPHERICAL", "Feathered round highlights", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.05f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.08f, 0.0f, 0.0f, -0.35f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_WIDE", "Anamorphic Wide", "ANAMORPHIC", "Ovals and wide curvature", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.8f, 0.1f, 0.16f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, -0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PINCUSHION_SOFT", "Pincushion Soft", "PINCUSHION", "Gentle inward curvature", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.08f, -0.08f, 0.0f, 0.18f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.22f, 0.0f, 0.0f, 1.4f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PINCUSHION_DEEP", "Pincushion Deep", "PINCUSHION", "Strong inward curvature", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.65f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.2f, -0.26f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, -0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PINCUSHION_OVAL", "Pincushion Oval", "PINCUSHION", "Curved frame, oval bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.8f, 0.12f, -0.18f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FISHEYE", "Fisheye Cinema", "FISHEYE", "Soft-edged circular view", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.06f, 0.0f, 0.0f, 0.0f, 1.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.09f, 0.3f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_SPLIT", "Prism Split", "PRISM", "Twin peripheral reflections", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.3f, 0.58f, 0.24f, 0.0f, 0.2f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_TRIAD", "Prism Triad", "PRISM", "Three-way image echoes", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.3f, 0.72f, 0.23f, 30.0f, 0.25f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_HALO", "Prism Halo", "PRISM", "Six surrounding reflections", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 3.0f, 0.3f, 0.78f, 0.28f, 15.0f, 0.35f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_65", "Anamorphic 65", "ANAMORPHIC", "Restrained large-format ovals", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.32f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.3f, 0.06f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.85f, 0.45f, 11.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PEARL_CINEMA", "Pearl Cinema", "SPECIAL", "Center-weighted pearl bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.95f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.04f, 0.0f, 0.0f, 0.7f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.9f, 2.8f, 11.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FACET_CINEMA", "Facet Cinema", "SPECIAL", "Sculpted seven-blade bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.25f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.08f, 0.0f, 7.0f, 12.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"DREAM_SPOT", "Dream Spot", "CREATIVE", "Sharp spot, dreamy surroundings", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.45f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 1.0f, 0.85f, 0.18f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FOCUS_SLICE", "Focus Slice", "CREATIVE", "A rotatable strip of sharpness", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 2.0f, 0.85f, 0.1f, 0.0f, 0.0f, 15.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SOFT_HALO", "Soft Halo", "CREATIVE", "Sharp detail with a soft veil", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.7f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 3.0f, 0.55f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_GHOST", "Prism Ghost", "PRISM", "A single offset reflection", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 4.0f, 0.3f, 0.55f, 0.27f, 25.0f, 0.2f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_ZOOM", "Prism Zoom", "PRISM", "A magnified image echo", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 5.0f, 0.3f, 0.62f, 0.26f, 8.0f, 0.25f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SOVIET_SWIRL", "Soviet Swirl", "SPECIAL", "Strong tangential vintage bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 1.5f, 0.0f, 0.0f, 0.04f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, -0.85f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.65f, 0.0f, 8.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SOVIET_PORTRAIT", "Soviet Portrait", "SPECIAL", "Round bokeh with a gentle veil", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.5f, 0.0f, 0.0f, 0.04f, 0.7f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.1f, 0.0f, 0.0f, 0.6f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f, 0.65f, 12.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 3.0f, 0.26f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ARCHIVE_WIDE", "Archive Wide", "SPECIAL", "Old-glass edges and faceted bokeh", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.4f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.3f, 0.09f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.045f, 0.0f, 0.0f, 0.12f, 0.0f, 8.0f, 22.5f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ZONE_DREAM", "Zone-plate Dream", "CREATIVE", "Luminous concentric halos", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 4.0f, 0.45f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"SPLIT_CINEMA", "Split-focus Cinema", "SPECIAL", "Two independently focused regions", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 1.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FISHEYE_CLOSE", "Close Fisheye", "FISHEYE", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 110.0f, 1.0f, 0.0f, 0.0f, 0.98f, 0.035f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FISHEYE_FRAME", "Frame Fisheye", "FISHEYE", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 180.0f, 0.74f, 0.45f, 0.35f, 2.8f, 0.025f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"FISHEYE_DREAM", "Dream Fisheye", "FISHEYE", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 135.0f, 1.0f, 0.0f, 0.0f, 1.05f, 0.18f, 0.12f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 3.0f, 0.22f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_EDGE", "Prism Edge", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 6.0f, 0.3f, 0.55f, 0.18f, 0.0f, 0.2f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_ARC", "Prism Arc", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 7.0f, 0.3f, 0.5f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_RIBBON", "Prism Ribbon", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 8.0f, 0.3f, 0.65f, 0.22f, 35.0f, 0.12f, 0.0f, 0.0f, 0.12f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_KALEIDO", "Prism Kaleido", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 9.0f, 0.3f, 0.65f, 0.06f, 0.0f, 0.25f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"NOIR_OVAL", "Noir Oval", "ANAMORPHIC", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.5f, 0.0f, 0.0f, 0.04f, 0.8f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.6f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.65f, 0.3f, 10.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ARCHIVE_CINEMA", "Archive Cinema", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.7f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 3.0f, 0.42f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_NOIR", "Prism Noir", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 6.0f, 0.3f, 0.4f, 0.11f, -25.0f, 0.35f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_CLOSE", "Anamorphic Close", "ANAMORPHIC", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.25f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 2.85f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.8f, 0.65f, 9.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PETZVAL_PORTRAIT", "Petzval Portrait", "PETZVAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 1.45f, 0.0f, 0.0f, 0.32f, 0.65f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.15f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_CRESCENT", "Prism Crescent", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 10.0f, 0.3f, 0.65f, 0.19f, 0.0f, 0.12f, 0.0f, 0.0f, 0.18f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_ECHO", "Prism Echo", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 11.0f, 0.3f, 0.35f, 0.14f, 12.0f, 0.08f, 0.0f, 0.0f, 0.12f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PETZVAL_VORTEX", "Petzval Vortex", "PETZVAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 3.0f, 18.0f, 0.0f, 0.02f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PETZVAL_DREAM", "Petzval Dream", "PETZVAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 3.5f, -12.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 3.0f, 0.65f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_EDGE", "Anamorphic Edge", "ANAMORPHIC", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 3.8f, 1.0f, 1.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_FAN", "Prism Fan", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 12.0f, 0.3f, 0.65f, 0.23f, 10.0f, 0.22f, 0.0f, 0.0f, 0.16f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_SHARD", "Prism Shard", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 13.0f, 0.42f, 0.8f, 0.28f, 35.0f, 0.12f, 0.0f, 0.0f, 0.09f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"TWILIGHT_PORTRAIT", "Twilight Portrait", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.15f, 0.0f, 0.0f, 0.0f, 0.8f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 2.4f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"CINEMA_DIAMOND", "Cinema Diamond", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.18f, 0.0f, 4.0f, 45.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"WATERCOLOR_PORTRAIT", "Watercolor Portrait", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 2.2f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 3.2f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRISM_CASCADE", "Prism Cascade", "PRISM", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 14.0f, 0.3f, 0.6f, 0.095f, 12.0f, 0.2f, 0.0f, 0.0f, 0.14f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ANAMO_DRIFT", "Anamorphic Drift", "ANAMORPHIC", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 65.0f, 0.0f, 1.0f, 0.5f, 1.0f, 2.7f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"VINTAGE_BUBBLE", "Vintage Bubble", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.9f, 1.5f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"VINTAGE_CATEYE", "Vintage Cat-Eye", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 1.5f, 0.0f, 0.0f, 0.02f, 1.0f, 0.0f, 0.0f, 1.65f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"VINTAGE_STORM", "Vintage Storm", "SPECIAL", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 6.5f, 28.0f, 0.0f, 0.18f, 1.0f, 0.0f, 0.0f, 2.2f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"AMBER_SCOPE", "Amber Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.75f, 0.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.3f, 1.0f, 0.55f, 1.0f, 2.45f, 0.0f, 0.07f, 0.0f, 0.22f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.12f, 0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"AMBER_PORTRAIT", "Amber Portrait", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.35f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.15f, 0.22f, 1.0f, 2.15f, 0.0f, 0.025f, 0.0f, -0.32f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.65f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"CLASSIC_SCOPE", "Classic Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.25f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.3f, 1.0f, 1.95f, 0.0f, 0.015f, 0.0f, -0.2f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.85f, 0.4f, 10.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PRECISION_SCOPE", "Precision Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 1.0f, 2.1f, 0.0f, 0.005f, 0.0f, 0.0f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.95f, 0.05f, 12.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"ORGANIC_SCOPE", "Organic Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.15f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.08f, 0.4f, 1.0f, 2.05f, 0.0f, 0.01f, 0.0f, -0.45f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.9f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"PATINA_SCOPE", "Patina Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.6f, 0.0f, 0.0f, 0.04f, 0.0f, 4.0f, 0.4f, 1.0f, 0.65f, 1.0f, 2.65f, 0.0f, 0.04f, 0.0f, 0.35f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.22f, 0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"GENTLE_SCOPE", "Gentle Scope", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.0f, 0.12f, 1.0f, 1.35f, 0.0f, 0.008f, 0.0f, -0.1f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.3f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
    {"GRAND_OVAL", "Grand Oval", "ANAMO_STUDIES", "", {50.0f, 1.8f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f, 0.0f, 0.0f, 1.22f, 0.15f, 1.0f, 2.3f, 0.0f, 0.004f, 0.0f, -0.3f, 0.0f, 180.0f, 1.0f, 0.0f, 0.0f, 0.94f, 0.07f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.22f, 0.0f, 0.28f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.04f, 0.0f}},
}};

int find_optical_profile(std::string_view id) {
    for (int i = 0; i < optical_profile_count; ++i)
        if (id == optical_profiles[i].id)
            return i;
    return -1;
}

int find_optical_parameter(std::string_view name) {
    for (int i = 0; i < optical_parameter_count; ++i)
        if (name == optical_fields[i].name)
            return i;
    return -1;
}

int find_finishing_control(std::string_view name) {
    for (int i = 0; i < finishing_control_count; ++i)
        if (name == finishing_fields[i].name)
            return i;
    return -1;
}

OpticsState::OpticsState() {
    for (int i = 0; i < optical_parameter_count; ++i)
        values[i] = optical_fields[i].initial;
    for (int i = 0; i < finishing_control_count; ++i)
        finishing[i] = finishing_fields[i].initial;
    // Neutral active amounts unless explicitly enabled/overridden, matching finishing.py.
    for (const char* neutral_name : {"bloom", "halation", "streaks", "chromatic", "grain",
                                     "flares", "dust", "smudges", "scratches", "fingerprints"}) {
        const int idx = find_finishing_control(neutral_name);
        if (idx >= 0)
            finishing[idx] = 0.0f;
    }
    apply_profile(0, true);
}

void OpticsState::apply_profile(int index, bool clear_overrides) {
    if (index < 0 || index >= optical_profile_count)
        throw std::invalid_argument("Optical profile index out of range");
    profile_index = index;
    const auto& preset = optical_profiles[index];
    for (int i = 0; i < optical_parameter_count; ++i) {
        if (clear_overrides || !overridden[i]) {
            values[i] = preset.values[i];
            if (clear_overrides)
                overridden[i] = false;
        }
    }
}

void OpticsState::set_parameter(int index, float value, bool mark_override) {
    if (index < 0 || index >= optical_parameter_count)
        throw std::invalid_argument("Optical parameter index out of range");
    if (!std::isfinite(value))
        throw std::invalid_argument(std::string("Nonfinite optical parameter: ") + optical_fields[index].name);
    const auto& spec = optical_fields[index];
    if (spec.kind == FieldKind::integer || spec.kind == FieldKind::boolean)
        value = std::round(value);
    values[index] = value;
    if (mark_override)
        overridden[index] = true;
}

void OpticsState::set_finishing(int index, float value, bool mark_override) {
    if (index < 0 || index >= finishing_control_count)
        throw std::invalid_argument("Finishing control index out of range");
    if (!std::isfinite(value))
        throw std::invalid_argument(std::string("Nonfinite finishing control: ") + finishing_fields[index].name);
    const auto& spec = finishing_fields[index];
    if (spec.kind != FieldKind::floating)
        value = std::round(value);
    finishing[index] = value;
    if (mark_override) {
        finishing_overridden[index] = true;
        if (std::string_view(spec.name) == "enabled")
            finishing_enabled = (value != 0.0f);
    }
}

float OpticsState::parameter(std::string_view name) const {
    const int idx = find_optical_parameter(name);
    if (idx < 0)
        throw std::invalid_argument("Unknown optical parameter: " + std::string(name));
    return values[idx];
}

float OpticsState::finish_value(std::string_view name) const {
    const int idx = find_finishing_control(name);
    if (idx < 0)
        throw std::invalid_argument("Unknown finishing control: " + std::string(name));
    return finishing[idx];
}

bool OpticsState::operator==(const OpticsState& other) const {
    return enabled == other.enabled &&
           auto_focus == other.auto_focus &&
           autofocus_mode == other.autofocus_mode &&
           autofocus_target == other.autofocus_target &&
           autofocus_smoothing == other.autofocus_smoothing &&
           autofocus_min_m == other.autofocus_min_m &&
           autofocus_max_m == other.autofocus_max_m &&
           samples == other.samples &&
           preview_samples == other.preview_samples &&
           profile_index == other.profile_index &&
           values == other.values &&
           finishing_enabled == other.finishing_enabled &&
           exposure == other.exposure &&
           finishing == other.finishing;
}

OpticsState interpolate_optics(const OpticsState& a, const OpticsState& b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    OpticsState result = (t >= 1.0) ? b : a;
    if (a.enabled != b.enabled)
        return result;
    for (int i = 0; i < optical_parameter_count; ++i) {
        if (optical_fields[i].kind == FieldKind::floating) {
            result.values[i] = static_cast<float>(a.values[i] + (b.values[i] - a.values[i]) * t);
            result.overridden[i] = a.overridden[i] || b.overridden[i];
        }
    }
    if (a.finishing_enabled == b.finishing_enabled) {
        result.exposure = static_cast<float>(a.exposure + (b.exposure - a.exposure) * t);
        for (int i = 0; i < finishing_control_count; ++i) {
            if (finishing_fields[i].kind == FieldKind::floating) {
                result.finishing[i] = static_cast<float>(a.finishing[i] + (b.finishing[i] - a.finishing[i]) * t);
                result.finishing_overridden[i] = a.finishing_overridden[i] || b.finishing_overridden[i];
            }
        }
    }
    result.autofocus_mode = (t >= 0.5) ? b.autofocus_mode : a.autofocus_mode;
    for (int i = 0; i < 2; ++i)
        result.autofocus_target[i] = static_cast<float>(
            a.autofocus_target[i] + (b.autofocus_target[i] - a.autofocus_target[i]) * t);
    result.autofocus_smoothing = static_cast<float>(
        a.autofocus_smoothing + (b.autofocus_smoothing - a.autofocus_smoothing) * t);
    result.autofocus_min_m = static_cast<float>(
        a.autofocus_min_m + (b.autofocus_min_m - a.autofocus_min_m) * t);
    result.autofocus_max_m = static_cast<float>(
        a.autofocus_max_m + (b.autofocus_max_m - a.autofocus_max_m) * t);
    return result;
}

void validate_optics(const OpticsState& state) {
    if (state.profile_index < 0 || state.profile_index >= optical_profile_count)
        throw std::invalid_argument("Unknown optical profile");
    if (state.samples < 1 || state.samples > 1024)
        throw std::invalid_argument("Aperture samples must be between 1 and 1024");
    if (state.preview_samples < 1 || state.preview_samples > 1024)
        throw std::invalid_argument("Preview aperture samples must be between 1 and 1024");
    if (state.autofocus_mode < 0 || state.autofocus_mode > 3 ||
        !std::isfinite(state.autofocus_smoothing) || state.autofocus_smoothing < 0.0f ||
        state.autofocus_smoothing > 1.0f ||
        !std::isfinite(state.autofocus_min_m) || !std::isfinite(state.autofocus_max_m) ||
        state.autofocus_min_m <= 0.0f || state.autofocus_max_m < state.autofocus_min_m)
        throw std::invalid_argument("Invalid autofocus mode, smoothing, or focus limits");
    for (float target : state.autofocus_target)
        if (!std::isfinite(target) || target < 0.0f || target > 1.0f)
            throw std::invalid_argument("Autofocus target must be normalized");
    if (!std::isfinite(state.exposure) || state.exposure < -16.0f || state.exposure > 16.0f)
        throw std::invalid_argument("Finishing exposure out of range");
    for (int i = 0; i < optical_parameter_count; ++i) {
        const float v = state.values[i];
        const auto& spec = optical_fields[i];
        if (!std::isfinite(v) || v < spec.low - 1e-6f || v > spec.high + 1e-6f)
            throw std::invalid_argument(std::string("Optical parameter out of range: ") + spec.name);
        if (spec.kind == FieldKind::integer && std::abs(v - std::round(v)) > 1e-5f)
            throw std::invalid_argument(std::string("Optical parameter must be an integer: ") + spec.name);
    }
    for (int i = 0; i < finishing_control_count; ++i) {
        const float v = state.finishing[i];
        const auto& spec = finishing_fields[i];
        if (!std::isfinite(v) || v < spec.low - 1e-6f || v > spec.high + 1e-6f)
            throw std::invalid_argument(std::string("Finishing control out of range: ") + spec.name);
    }
}

json::Value optics_lens_to_json(const OpticsState& state) {
    json::Value obj;
    obj["enabled"] = state.enabled;
    obj["auto_focus"] = state.auto_focus;
    obj["autofocus_mode"] = state.autofocus_mode;
    json::Array target;
    target.emplace_back(double(state.autofocus_target[0]));
    target.emplace_back(double(state.autofocus_target[1]));
    obj["autofocus_target"] = std::move(target);
    obj["autofocus_smoothing"] = state.autofocus_smoothing;
    obj["autofocus_min_m"] = state.autofocus_min_m;
    obj["autofocus_max_m"] = state.autofocus_max_m;
    obj["profile"] = optical_profiles[state.profile_index].id;
    obj["samples"] = state.samples;
    obj["preview_samples"] = state.preview_samples;
    json::Value params((json::Object{}));
    const auto& preset = optical_profiles[state.profile_index];
    for (int i = 0; i < optical_parameter_count; ++i) {
        if (state.overridden[i] || std::abs(state.values[i] - preset.values[i]) > 1e-6f) {
            if (optical_fields[i].kind == FieldKind::integer)
                params[optical_fields[i].name] = static_cast<int>(std::lround(state.values[i]));
            else
                params[optical_fields[i].name] = static_cast<double>(state.values[i]);
        }
    }
    if (!params.as_object().empty())
        obj["parameters"] = std::move(params);
    return obj;
}

json::Value optics_post_to_json(const OpticsState& state) {
    json::Value post((json::Object{}));
    post["enabled"] = state.finishing_enabled;
    if (std::abs(state.exposure) > 1e-6f)
        post["exposure"] = static_cast<double>(state.exposure);
    const OpticsState defaults{};
    for (int i = 0; i < finishing_control_count; ++i) {
        const auto& spec = finishing_fields[i];
        if (std::string_view(spec.name) == "enabled")
            continue;
        if (state.finishing_overridden[i] || std::abs(state.finishing[i] - defaults.finishing[i]) > 1e-6f) {
            const float v = state.finishing[i];
            if (spec.kind == FieldKind::boolean)
                post[spec.name] = (v != 0.0f);
            else if (spec.kind == FieldKind::integer)
                post[spec.name] = static_cast<int>(std::lround(v));
            else if (spec.kind == FieldKind::choice) {
                const int c = std::clamp(static_cast<int>(std::lround(v)), 0, spec.choice_count - 1);
                post[spec.name] = spec.choices[c];
            } else
                post[spec.name] = static_cast<double>(v);
        }
    }
    return post;
}

OpticsState optics_from_json(const json::Value* lens_json, const json::Value* post_json) {
    OpticsState state;
    if (lens_json && lens_json->is_object()) {
        // Legacy projects omit "enabled" when a lens block is supplied.
        const bool default_enabled = lens_json->contains("profile") || lens_json->contains("parameters") || lens_json->contains("samples");
        state.enabled = lens_json->find("enabled") ? lens_json->at("enabled").as_bool() : default_enabled;
        if (const auto* af = lens_json->find("auto_focus"))
            state.auto_focus = af->as_bool();
        if (const auto* mode = lens_json->find("autofocus_mode"))
            state.autofocus_mode = mode->as_int();
        if (const auto* target = lens_json->find("autofocus_target");
            target && target->is_array() && target->as_array().size() == 2) {
            state.autofocus_target = {
                static_cast<float>(target->as_array()[0].as_number()),
                static_cast<float>(target->as_array()[1].as_number())
            };
        }
        if (const auto* smoothing = lens_json->find("autofocus_smoothing"))
            state.autofocus_smoothing = static_cast<float>(smoothing->as_number());
        if (const auto* minimum = lens_json->find("autofocus_min_m"))
            state.autofocus_min_m = static_cast<float>(minimum->as_number());
        if (const auto* maximum = lens_json->find("autofocus_max_m"))
            state.autofocus_max_m = static_cast<float>(maximum->as_number());
        if (const auto* prof = lens_json->find("profile")) {
            if (prof->is_string()) {
                const int idx = find_optical_profile(prof->as_string());
                if (idx < 0)
                    throw std::invalid_argument("Unknown optical profile: " + prof->as_string());
                state.apply_profile(idx, true);
            } else if (prof->is_number()) {
                state.apply_profile(prof->as_int(), true);
            }
        }
        if (const auto* smp = lens_json->find("samples"))
            state.samples = smp->as_int();
        if (const auto* psmp = lens_json->find("preview_samples"))
            state.preview_samples = psmp->as_int();
        if (const auto* params = lens_json->find("parameters"); params && params->is_object()) {
            for (const auto& [k, v] : params->as_object()) {
                const int idx = find_optical_parameter(k);
                if (idx < 0)
                    throw std::invalid_argument("Unknown optical parameter: " + k);
                if (!v.is_number())
                    throw std::invalid_argument("Optical parameter must be numeric: " + k);
                const double num = v.as_number();
                if (!std::isfinite(num))
                    throw std::invalid_argument("Nonfinite optical parameter: " + k);
                if (optical_fields[idx].kind == FieldKind::integer && std::abs(num - std::round(num)) > 1e-6)
                    throw std::invalid_argument("Optical parameter must be an integer: " + k);
                state.values[idx] = static_cast<float>(num);
                state.overridden[idx] = true;
                if (k == "focus_m" && !lens_json->contains("auto_focus"))
                    state.auto_focus = false;
            }
        }
        if (const auto* fin = lens_json->find("finishing"); fin && fin->is_object() && !post_json)
            post_json = fin;
    }
    if (post_json && post_json->is_object()) {
        bool any_effect_field = false;
        for (const auto& [k, v] : post_json->as_object()) {
            if (k == "exposure") {
                state.exposure = static_cast<float>(v.as_number());
                any_effect_field = true;
                continue;
            }
            const int idx = find_finishing_control(k);
            if (idx < 0)
                throw std::invalid_argument("Unknown finishing control: " + k);
            const auto& spec = finishing_fields[idx];
            float parsed = 0.0f;
            if (spec.kind == FieldKind::boolean) {
                parsed = (v.is_bool() ? v.as_bool() : (v.as_number() != 0.0)) ? 1.0f : 0.0f;
            } else if (spec.kind == FieldKind::choice) {
                if (v.is_string()) {
                    int found = -1;
                    for (int c = 0; c < spec.choice_count; ++c)
                        if (v.as_string() == spec.choices[c])
                            found = c;
                    if (found < 0)
                        throw std::invalid_argument("Invalid finishing choice for " + k + ": " + v.as_string());
                    parsed = static_cast<float>(found);
                } else {
                    parsed = static_cast<float>(v.as_int());
                }
            } else {
                parsed = static_cast<float>(v.as_number());
            }
            state.set_finishing(idx, parsed, true);
            if (k != "enabled" && k != "bypass")
                any_effect_field = true;
        }
        if (const auto* en = post_json->find("enabled"))
            state.finishing_enabled = en->is_bool() ? en->as_bool() : (en->as_number() != 0.0);
        else if (any_effect_field)
            state.finishing_enabled = true;
        const int en_idx = find_finishing_control("enabled");
        if (en_idx >= 0)
            state.finishing[en_idx] = state.finishing_enabled ? 1.0f : 0.0f;
    }
    validate_optics(state);
    return state;
}

json::Value optics_catalog_to_json() {
    json::Value root;
    json::Array profiles_arr;
    profiles_arr.reserve(optical_profile_count);
    for (const auto& p : optical_profiles) {
        json::Value item;
        item["id"] = p.id;
        item["name"] = p.name;
        item["family"] = p.family;
        item["tagline"] = p.tagline;
        profiles_arr.push_back(std::move(item));
    }
    root["profiles"] = std::move(profiles_arr);

    json::Value params_obj((json::Object{}));
    for (const auto& f : optical_fields) {
        json::Value spec;
        spec["type"] = (f.kind == FieldKind::integer) ? "int" : "float";
        spec["label"] = f.label;
        spec["category"] = f.category;
        spec["default"] = static_cast<double>(f.initial);
        spec["min"] = static_cast<double>(f.low);
        spec["max"] = static_cast<double>(f.high);
        params_obj[f.name] = std::move(spec);
    }
    root["parameters"] = std::move(params_obj);

    json::Value fin_obj((json::Object{}));
    for (const auto& f : finishing_fields) {
        json::Value spec;
        spec["label"] = f.label;
        spec["category"] = f.category;
        if (f.kind == FieldKind::boolean) {
            spec["type"] = "bool";
            spec["default"] = (f.initial != 0.0f);
        } else if (f.kind == FieldKind::choice) {
            spec["type"] = "enum";
            const int c = std::clamp(static_cast<int>(std::lround(f.initial)), 0, f.choice_count - 1);
            spec["default"] = f.choices[c];
            json::Array choices_arr;
            for (int i = 0; i < f.choice_count; ++i)
                choices_arr.emplace_back(f.choices[i]);
            spec["choices"] = std::move(choices_arr);
        } else {
            spec["type"] = (f.kind == FieldKind::integer) ? "int" : "float";
            spec["default"] = static_cast<double>(f.initial);
            spec["min"] = static_cast<double>(f.low);
            spec["max"] = static_cast<double>(f.high);
        }
        fin_obj[f.name] = std::move(spec);
    }
    root["finishing"] = std::move(fin_obj);
    return root;
}

} // namespace blitz::effects
