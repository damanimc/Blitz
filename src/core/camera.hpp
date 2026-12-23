#pragma once
namespace blitz {
inline constexpr float gaussian_near_depth = .01f;
inline constexpr float clamped_near_depth = .2f;
struct Camera {
    float world_to_camera[12]{};
    float fx{}, fy{}, cx{}, cy{};
    int width{}, height{};
    bool clamped_projection{};
};
}
