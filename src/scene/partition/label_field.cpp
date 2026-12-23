#include "label_field.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace blitz {
namespace {

inline float coord(const LabelField::SeedEntry& s, int axis) {
    return axis == 0 ? s.x : (axis == 1 ? s.y : s.z);
}

inline float query_coord(float x, float y, float z, int axis) {
    return axis == 0 ? x : (axis == 1 ? y : z);
}

int build_kdtree(std::vector<LabelField::SeedEntry>& seeds,
                 std::vector<int>& indices,
                 std::vector<LabelField::KdNode>& nodes,
                 int begin, int end, int depth) {
    if (begin >= end)
        return -1;
    const int mid = begin + (end - begin) / 2;
    const int axis = depth % 3;
    std::nth_element(indices.begin() + begin, indices.begin() + mid, indices.begin() + end,
                     [&](int a, int b) {
                         return coord(seeds[std::size_t(a)], axis) < coord(seeds[std::size_t(b)], axis);
                     });

    const int node_id = int(nodes.size());
    nodes.push_back(LabelField::KdNode{});
    nodes[std::size_t(node_id)].seed_index = indices[std::size_t(mid)];
    nodes[std::size_t(node_id)].axis = std::uint8_t(axis);

    const int left = build_kdtree(seeds, indices, nodes, begin, mid, depth + 1);
    const int right = build_kdtree(seeds, indices, nodes, mid + 1, end, depth + 1);
    nodes[std::size_t(node_id)].left = left;
    nodes[std::size_t(node_id)].right = right;
    return node_id;
}

inline float oriented_dist_sq(const LabelField::SeedEntry& s, float x, float y, float z) {
    const float dx = x - s.x;
    const float dy = y - s.y;
    const float dz = z - s.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (!s.has_dir || d2 <= 0.f)
        return d2;
    const float proj = dx * s.nx + dy * s.ny + dz * s.nz;
    if (proj < 0.f) {
        // Penalize points lying behind the seed's observed viewing direction.
        const float back = -proj;
        return d2 + (LabelField::kBehindPenalty - 1.f) * back * back;
    }
    return d2;
}

} // namespace

LabelField LabelField::build(const float* xyz, const int* labels,
                             const float* directions, std::size_t count) {
    LabelField field;
    if (!xyz || !labels || count == 0)
        return field;

    field.seeds.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        SeedEntry e;
        e.x = xyz[i * 3 + 0];
        e.y = xyz[i * 3 + 1];
        e.z = xyz[i * 3 + 2];
        e.label = labels[i];
        if (directions) {
            const float dx = directions[i * 3 + 0];
            const float dy = directions[i * 3 + 1];
            const float dz = directions[i * 3 + 2];
            const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (len > 1e-6f && std::isfinite(len)) {
                e.nx = dx / len;
                e.ny = dy / len;
                e.nz = dz / len;
                e.has_dir = 1;
            }
        }
        field.seeds.push_back(e);
    }

    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    field.nodes.reserve(count);
    field.root = build_kdtree(field.seeds, indices, field.nodes, 0, int(count), 0);
    return field;
}

int LabelField::label(float x, float y, float z) const {
    if (root < 0 || seeds.empty())
        return kNone;

    float best_cost = std::numeric_limits<float>::infinity();
    int best_label = kNone;

    struct StackItem {
        int node;
        float min_axis_d2;
    };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {root, 0.f};

    while (sp > 0) {
        const StackItem cur = stack[--sp];
        if (cur.min_axis_d2 >= best_cost)
            continue;

        const KdNode& node = nodes[std::size_t(cur.node)];
        const SeedEntry& s = seeds[std::size_t(node.seed_index)];
        const float cost = oriented_dist_sq(s, x, y, z);
        if (cost < best_cost) {
            best_cost = cost;
            best_label = int(s.label);
        }

        const float diff = query_coord(x, y, z, node.axis) - coord(s, node.axis);
        const float diff2 = diff * diff;
        const int near_child = diff <= 0.f ? node.left : node.right;
        const int far_child = diff <= 0.f ? node.right : node.left;

        if (far_child >= 0 && diff2 < best_cost && sp < 64)
            stack[sp++] = {far_child, diff2};
        if (near_child >= 0 && sp < 64)
            stack[sp++] = {near_child, 0.f};
    }

    return best_label;
}

} // namespace blitz
