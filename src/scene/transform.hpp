#pragma once

#include "core/gaussians.hpp"
#include <array>

namespace blitz {

class SplatTransform {
public:
    SplatTransform(std::array<double,3> axis, double degrees, double scale,
                   const std::array<double,3>& offset, const std::array<double,3>& center, int sh_degree = 1);
    void apply(Gaussian& row) const;

private:
    std::array<double,4> rotation_{};
    double matrix_[3][3]{}, sh_[3][3]{}, translation_[3]{};
    double sh2_[5][5]{}, sh3_[7][7]{};
    int sh_degree_;
    double scale_;
    float log_scale_;
    bool rotates_;
};

}
