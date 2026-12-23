#pragma once
#include "capture/dataset.hpp"
#include <vector>

namespace blitz {
std::vector<std::vector<double>> sample_spectra(const Dataset& dataset);
}
