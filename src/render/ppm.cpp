#include "render/ppm.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace blitz {
void write_pfm(std::ostream& out, int width, int height, const std::vector<float>& rgb) {
    if (width <= 0 || height <= 0 || rgb.size() != size_t(width)*height*3)
        throw std::invalid_argument("Invalid render dimensions");
    out << "PF\n" << width << ' ' << height << "\n-1.0\n";
    const auto stride = size_t(width)*3;
    for (int row = height-1; row >= 0; --row)
        out.write(reinterpret_cast<const char*>(rgb.data()+row*stride),stride*sizeof(float));
    if (!out)
        throw std::runtime_error("Cannot write float render");
}

void write_pfm(const std::filesystem::path& path, int width, int height,
               const std::vector<float>& rgb) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    write_pfm(out,width,height,rgb);
}

void write_ppm(const std::filesystem::path& path, int width, int height,
               const std::vector<float>& rgb) {
    if (width <= 0 || height <= 0 || rgb.size() != size_t(width)*height*3)
        throw std::invalid_argument("Invalid render dimensions");
    std::vector<unsigned char> bytes(rgb.size());
    std::transform(rgb.begin(), rgb.end(), bytes.begin(), [](float sample) {
        return std::isfinite(sample)
            ? static_cast<unsigned char>(std::lround(255*std::clamp(sample, 0.f, 1.f))) : 0;
    });
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
}
