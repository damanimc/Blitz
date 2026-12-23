#pragma once
#include "render/cameras.hpp"

namespace blitz {
std::vector<CameraSample> sample_camera_path(const std::vector<CameraSample>& keys, int frames);
}
