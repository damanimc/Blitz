#include "training/spectrum.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>

namespace blitz {
namespace {
constexpr int side = 128;
using Signal = std::array<std::complex<double>, side>;

void fft(Signal& values) {
    for (int i = 1, j = 0; i < side; ++i) {
        int bit = side/2;
        for (; j & bit; bit /= 2)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(values[i], values[j]);
    }
    for (int length = 2; length <= side; length *= 2) {
        const auto root = std::polar(1., -2*std::acos(-1.)/length);
        for (int start = 0; start < side; start += length) {
            std::complex<double> phase(1.);
            for (int j = 0; j < length/2; ++j, phase *= root) {
                const auto a = values[start+j];
                const auto b = phase*values[start+j+length/2];
                values[start+j] = a+b;
                values[start+j+length/2] = a-b;
            }
        }
    }
}
}

std::vector<std::vector<double>> sample_spectra(const Dataset& dataset) {
    std::vector<const View*> train;
    for (const auto& view : dataset.views)
        if (!view.held_out)
            train.push_back(&view);
    std::vector<std::vector<double>> curves;
    const auto count = std::min<size_t>(24, train.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& view = *train[i*train.size()/count];
        const auto pixels = read_rgb(view);
        std::vector<double> bins(side);
        for (int channel = 0; channel < 3; ++channel) {
            std::array<Signal, side> grid{};
            for (int y = 0; y < side; ++y) {
                for (int x = 0; x < side; ++x) {
                    auto index = size_t(y*view.camera.height/side)*view.camera.width + x*view.camera.width/side;
                    grid[y][x] = pixels[3*index+channel];
                }
                fft(grid[y]);
            }
            for (int x = 0; x < side; ++x) {
                Signal column;
                for (int y = 0; y < side; ++y)
                    column[y] = grid[y][x];
                fft(column);
                for (int y = 0; y < side; ++y) {
                    const auto radius = std::max(std::min(x, side-x), std::min(y, side-y));
                    bins[std::min(side-1, 2*radius)] += std::abs(column[y]);
                }
            }
        }
        std::partial_sum(bins.begin(), bins.end(), bins.begin());
        curves.push_back(std::move(bins));
    }
    return curves;
}
}
