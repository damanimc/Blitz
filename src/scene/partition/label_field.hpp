#pragma once

// Oriented 3D spatial label lookup.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace blitz {

struct LabelField {
    static constexpr int kNone = 255;
    static constexpr float kBehindPenalty = 8.0f;

    struct SeedEntry {
        float x = 0.f;
        float y = 0.f;
        float z = 0.f;
        float nx = 0.f;
        float ny = 0.f;
        float nz = 0.f;
        std::uint8_t has_dir = 0;
        std::uint8_t label = kNone;
    };

    struct KdNode {
        int left = -1;
        int right = -1;
        int seed_index = -1;
        std::uint8_t axis = 0;
    };

    std::vector<SeedEntry> seeds;
    std::vector<KdNode> nodes;
    int root = -1;

    static LabelField build(const float* xyz, const int* labels,
                            const float* directions, std::size_t count);

    int label(float x, float y, float z) const;
    bool empty() const { return seeds.empty(); }
};

} // namespace blitz
