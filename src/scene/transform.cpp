// Splat transform, Sim3 and first SH rotation band helpers.
#include "scene/transform.hpp"
#include "core/spherical_harmonics.hpp"

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace blitz {

SplatTransform::SplatTransform(std::array<double,3> axis, double degrees, double scale,
                               const std::array<double,3>& offset, const std::array<double,3>& center, int sh_degree)
    : sh_degree_(sh_degree), scale_(scale), rotates_(degrees != 0) {
    if (!std::isfinite(scale) || scale <= 0 || !std::isfinite(degrees))
        throw std::invalid_argument("Choose a positive scale and a finite rotation");
    log_scale_ = float(std::log(scale));
    const auto length = std::hypot(axis[0],axis[1],axis[2]);
    if (rotates_ && !(std::isfinite(length) && length > 0))
        throw std::invalid_argument("Choose a nonzero finite rotation axis");
    const double angle = std::remainder(degrees,360.)*0.008726646259971648;
    const double sine = std::sin(angle);
    for (auto& component : axis)
        component = rotates_ ? component/length : 0.;
    const double w = std::cos(angle), x = sine*axis[0], y = sine*axis[1], z = sine*axis[2];
    rotation_ = {w,x,y,z};
    const double r[3][3] = {
        {1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)},
        {2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)},
        {2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)}};
    constexpr int order[3]{1,2,0};
    constexpr int sign[3]{-1,1,-1};
    for (int i = 0; i < 3; ++i) {
        translation_[i] = offset[i];
        for (int j = 0; j < 3; ++j) {
            matrix_[i][j] = scale*r[i][j];
            sh_[i][j] = sign[i]*sign[j]*r[order[i]][order[j]];
            translation_[i] += ((i == j ? 1. : 0.)-matrix_[i][j])*center[j];
        }
    }
    if (!rotates_ || sh_degree_ < 2)
        return;

    // Gauss-Legendre in z and a uniform azimuth integrate both SH bands exactly.
    constexpr double heights[]{-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
    constexpr double weights[]{.3478548451374538,.6521451548625461,.6521451548625461,.3478548451374538};
    constexpr double azimuth_step = .7853981633974483;
    for (int ring = 0; ring < 4; ++ring) {
        const double z_axis = heights[ring], radius = std::sqrt(1-z_axis*z_axis);
        for (int azimuth = 0; azimuth < 8; ++azimuth) {
            const double phi = azimuth*azimuth_step;
            const double ray[]{radius*std::cos(phi),radius*std::sin(phi),z_axis};
            double original[3]{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    original[i] += r[j][i]*ray[j];
            const auto basis = [&](const double* direction) {
                std::array<double,16> values{};
                higher_sh(sh_degree_,float(direction[0]),float(direction[1]),float(direction[2]),
                          [&](int i, float value, float, float, float) { values[i] = value; });
                return values;
            };
            const auto target = basis(ray), source = basis(original);
            const double weight = weights[ring]*azimuth_step;
            const auto accumulate = [&](auto& band, int first) {
                for (size_t i = 0; i < std::size(band); ++i)
                    for (size_t j = 0; j < std::size(band); ++j)
                        band[i][j] += weight*target[first+i]*source[first+j];
            };
            accumulate(sh2_,4);
            if (sh_degree_ == 3)
                accumulate(sh3_,9);
        }
    }
}

void SplatTransform::apply(Gaussian& row) const {
    auto* v = row.values;
    const double center[3]{v[blitz::x],v[blitz::y],v[blitz::z]};
    const double velocity[3]{v[vx],v[vy],v[vz]};
    for (int i = 0; i < 3; ++i) {
        const auto* a = matrix_[i];
        v[blitz::x+i] = float(a[0]*center[0]+a[1]*center[1]+a[2]*center[2]+translation_[i]);
        if (rotates_ || scale_ != 1.)
            v[vx+i] = float(a[0]*velocity[0]+a[1]*velocity[1]+a[2]*velocity[2]);
        v[log_scale_x+i] += log_scale_;
    }
    if (!rotates_)
        return;
    const auto [aw,ax,ay,az] = rotation_;
    const double bw = v[qw], bx = v[qx], by = v[qy], bz = v[qz];
    v[qw] = float(aw*bw-ax*bx-ay*by-az*bz);
    v[qx] = float(aw*bx+ax*bw+ay*bz-az*by);
    v[qy] = float(aw*by-ax*bz+ay*bw+az*bx);
    v[qz] = float(aw*bz+ax*by-ay*bx+az*bw);

    for (int c = 0; c < 3; ++c) {
        const float coeffs[3]{v[sh_dc+3+c],v[sh_dc+6+c],v[sh_dc+9+c]};
        for (int i = 0; i < 3; ++i)
            v[sh_dc+3+3*i+c] = float(sh_[i][0]*coeffs[0]+sh_[i][1]*coeffs[1]+sh_[i][2]*coeffs[2]);
    }
    const auto rotate_band = [&](const auto& band, int first) {
        for (int c = 0; c < 3; ++c) {
            constexpr auto size = std::extent_v<std::remove_reference_t<decltype(band)>>;
            double coefficients[size]{};
            for (size_t i = 0; i < std::size(band); ++i)
                for (size_t j = 0; j < std::size(band); ++j)
                    coefficients[i] += band[i][j]*v[sh_dc+3*(first+j)+c];
            for (size_t i = 0; i < std::size(band); ++i)
                v[sh_dc+3*(first+i)+c] = float(coefficients[i]);
        }
    };
    if (sh_degree_ >= 2)
        rotate_band(sh2_,4);
    if (sh_degree_ == 3)
        rotate_band(sh3_,9);
}

}
