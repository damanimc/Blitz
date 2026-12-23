#include <cmath>
#include <cstddef>
#include <cstdint>

// Apply a preprojected map at the source resolution. The caller keeps COLMAP's
// bitmap resize as a separate pass and preserves its half-pixel convention.
extern "C" __declspec(dllexport) void blitz_colmap_warp(const std::uint8_t* image,
    const double* projected, std::uint8_t* output, int width, int height) {
    const auto stride = std::size_t(width) * 3;
    const auto count = std::size_t(width) * height;
    for (std::size_t i = 0; i < count; ++i) {
        const double x = projected[2*i] - .5;
        const double y = projected[2*i+1] - .5;
        auto* pixel = output + 3*i;
        if (!(x >= 0 && x < width-1 && y >= 0 && y < height-1)) {
            pixel[0] = pixel[1] = pixel[2] = 0;
            continue;
        }
        const int left = int(x), row = int(y);
        const double a = x - left, b = y - row;
        const auto* lower = image + row*stride + 3*left;
        const auto* upper = lower + stride;
        for (int c = 0; c < 3; ++c) {
            const double low = (1-a)*lower[c] + a*lower[c+3];
            const double high = (1-a)*upper[c] + a*upper[c+3];
            const float sample = float((1-b)*low + b*high);
            pixel[c] = std::uint8_t(double(sample) + .5);
        }
    }
}

