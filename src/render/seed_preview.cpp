#include "render/seed_preview.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace blitz {

SeedPreview render_seed_preview(const std::vector<Seed>& seeds, const Camera& camera, float timestamp,
                                const std::vector<std::uint8_t>* background) {
    if (camera.width < 1 || camera.height < 1)
        throw std::invalid_argument("Invalid preview camera dimensions");
    const float scale = std::min(1.f, 1280.f / std::max(camera.width, camera.height));
    SeedPreview image;
    image.width = std::max(1, int(camera.width * scale));
    image.height = std::max(1, int(camera.height * scale));
    image.rgb.resize(std::size_t(image.width) * image.height * 3);
    if (background && background->size() != std::size_t(camera.width) * camera.height * 3)
        throw std::invalid_argument("Invalid preview background dimensions");
    for (int y = 0; y < image.height; ++y) for (int x = 0; x < image.width; ++x) {
        const auto dst = (std::size_t(y) * image.width + x) * 3;
        if (background) {
            const auto sx = std::size_t(x) * camera.width / image.width;
            const auto sy = std::size_t(y) * camera.height / image.height;
            const auto src = (sy * camera.width + sx) * 3;
            for (int channel = 0; channel < 3; ++channel)
                image.rgb[dst + channel] = (*background)[src + channel] / 255.f;
        } else {
            image.rgb[dst] = 18.f/255; image.rgb[dst + 1] = 22.f/255; image.rgb[dst + 2] = 28.f/255;
        }
    }
    std::vector<float> depth(std::size_t(image.width) * image.height,
                             std::numeric_limits<float>::infinity());
    const auto& r = camera.world_to_camera;
    for (const auto& seed : seeds) {
        const auto dt = timestamp-seed.time;
        const bool moving = seed.velocity != std::array<float,3>{};
        if ((moving || seed.reconstructed_trajectory) && std::abs(dt) > 3.329043f*std::max(.001f,seed.duration))
            continue;
        auto p = seed.point;
        for (int k = 0; k < 3; ++k)
            p[k] += seed.velocity[k]*dt;
        const float x = r[0]*p[0] + r[1]*p[1] + r[2]*p[2] + r[3];
        const float y = r[4]*p[0] + r[5]*p[1] + r[6]*p[2] + r[7];
        const float z = r[8]*p[0] + r[9]*p[1] + r[10]*p[2] + r[11];
        if (!std::isfinite(z) || z <= .001f)
            continue;
        const float px = (camera.fx*x/z + camera.cx) * image.width / camera.width;
        const float py = (camera.fy*y/z + camera.cy) * image.height / camera.height;
        const int radius = background ? 2 : 1;
        if (!std::isfinite(px) || !std::isfinite(py) || px < -radius || py < -radius ||
            px > image.width + radius || py > image.height + radius)
            continue;
        const int center_x = int(std::floor(px + .5f));
        const int center_y = int(std::floor(py + .5f));
        for (int dy = -radius; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx) {
            const int ix = center_x + dx, iy = center_y + dy;
            if (ix < 0 || iy < 0 || ix >= image.width || iy >= image.height)
                continue;
            const auto index = std::size_t(iy) * image.width + ix;
            if (z >= depth[index])
                continue;
            depth[index] = z;
            for (int channel = 0; channel < 3; ++channel) {
                if (background)
                    image.rgb[index * 3 + channel] = (std::abs(dx) == radius || std::abs(dy) == radius) ?
                                                     0.f : (channel == 0 ? 190.f/255 : channel == 1 ? 140.f/255 : 1.f);
                else
                    image.rgb[index * 3 + channel] = seed.color(channel);
            }
        }
    }
    return image;
}

}
