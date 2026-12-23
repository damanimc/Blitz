#pragma once

#include <array>
#include <filesystem>
#include <cstdint>
#include <vector>

namespace blitz {

enum class FrameFormat;

struct Lens {
    double fx{}, fy{}, cx{}, cy{};
    int width{}, height{};
    std::array<double,8> distortion{};
    bool fisheye{};
};

bool valid_lens(const Lens& lens);
bool same_pinhole_grid(const Lens& source, const Lens& target);

class LensRemap {
public:
    LensRemap(const Lens& source, const Lens& target);
    const std::vector<unsigned char>& validity() const { return validity_; }
    void apply(const unsigned char* source, std::vector<unsigned char>& target) const;
private:
    struct Sample {
        std::uint32_t offset;
        std::uint16_t x, y;
    };
    int stride_;
    std::vector<Sample> samples_;
    std::vector<unsigned char> validity_;
};

void write_rectified_frame(const std::filesystem::path& path, int width, int height,
                           const std::vector<unsigned char>& pixels, FrameFormat format);

// Empty means the whole rectified image has interpolation support.
std::vector<unsigned char> lens_validity(const Lens& source, const Lens& rectified);
void write_validity_png(const std::filesystem::path& path, int width, int height,
                        const std::vector<unsigned char>& pixels);

}
