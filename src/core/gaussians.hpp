#pragma once

namespace blitz {

// One row per primitive. The temporal mean and width use the same units as clip time.
enum Parameter {
    x, y, z, vx, vy, vz, time, log_width, log_scale_x, log_scale_y, log_scale_z,
    qw, qx, qy, qz, opacity_logit, sh_dc, parameter_count = sh_dc + 12
};

inline constexpr int max_sh_degree = 3;
constexpr int parameters_for_sh(int degree) { return sh_dc + 3*(degree+1)*(degree+1); }
inline constexpr int max_parameter_count = parameters_for_sh(max_sh_degree);

struct Gaussian {
    float values[max_parameter_count]{};
};
}
