#pragma once

// Weighted undirected graph partitioning.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace blitz {
namespace graph {

struct Graph {
    std::size_t n = 0;
    std::vector<std::size_t> row_ptr;
    std::vector<int> col;
    std::vector<double> weight;

    std::size_t size() const { return n; }
};

class EdgeAccumulator {
public:
    void add(int u, int v, double w) {
        if (u == v || !(w > 0.0) || !std::isfinite(w))
            return;
        if (u > v)
            std::swap(u, v);
        const std::uint64_t key = (std::uint64_t(std::uint32_t(u)) << 32) |
                                  std::uint64_t(std::uint32_t(v));
        edges_[key] += w;
    }

    Graph build(std::size_t n) const {
        Graph g;
        g.n = n;
        g.row_ptr.assign(n + 1, 0);
        if (n == 0)
            return g;

        for (const auto& [key, w] : edges_) {
            const int u = int(key >> 32);
            const int v = int(key & 0xFFFFFFFFu);
            if (u >= 0 && v >= 0 && std::size_t(u) < n && std::size_t(v) < n) {
                ++g.row_ptr[std::size_t(u) + 1];
                ++g.row_ptr[std::size_t(v) + 1];
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            g.row_ptr[i + 1] += g.row_ptr[i];

        const std::size_t m = g.row_ptr[n];
        g.col.resize(m);
        g.weight.resize(m);
        std::vector<std::size_t> cursor(g.row_ptr.begin(), g.row_ptr.end() - 1);

        for (const auto& [key, w] : edges_) {
            const int u = int(key >> 32);
            const int v = int(key & 0xFFFFFFFFu);
            if (u >= 0 && v >= 0 && std::size_t(u) < n && std::size_t(v) < n) {
                const std::size_t pu = cursor[std::size_t(u)]++;
                g.col[pu] = v;
                g.weight[pu] = w;
                const std::size_t pv = cursor[std::size_t(v)]++;
                g.col[pv] = u;
                g.weight[pv] = w;
            }
        }
        return g;
    }

    std::size_t size() const { return edges_.size(); }

private:
    std::unordered_map<std::uint64_t, double> edges_;
};

struct LabelCutOptions {
    int parts = 2;
    int min_part = 1;
    int min_final = 1;
    int refine_passes = 0;
    const double* cost = nullptr;
};

namespace detail {

inline double node_cost(const LabelCutOptions& opts, int node) {
    if (!opts.cost)
        return 1.0;
    const double c = opts.cost[node];
    return (c > 0.0 && std::isfinite(c)) ? c : 1.0;
}

struct SplitResult {
    std::vector<int> left;
    std::vector<int> right;
    bool ok = false;
};

inline std::vector<std::vector<int>> connected_components(const Graph& g, const std::vector<int>& nodes) {
    const int k = int(nodes.size());
    std::unordered_map<int, int> local;
    local.reserve(nodes.size() * 2 + 1);
    for (int i = 0; i < k; ++i)
        local[nodes[std::size_t(i)]] = i;

    std::vector<uint8_t> seen(std::size_t(k), 0);
    std::vector<std::vector<int>> comps;
    std::vector<int> stack;
    for (int s = 0; s < k; ++s) {
        if (seen[std::size_t(s)])
            continue;
        std::vector<int> comp;
        stack.push_back(s);
        seen[std::size_t(s)] = 1;
        while (!stack.empty()) {
            const int cur = stack.back();
            stack.pop_back();
            const int gn = nodes[std::size_t(cur)];
            comp.push_back(gn);
            for (std::size_t e = g.row_ptr[std::size_t(gn)]; e < g.row_ptr[std::size_t(gn) + 1]; ++e) {
                const auto it = local.find(g.col[e]);
                if (it != local.end() && !seen[std::size_t(it->second)]) {
                    seen[std::size_t(it->second)] = 1;
                    stack.push_back(it->second);
                }
            }
        }
        comps.push_back(std::move(comp));
    }
    return comps;
}

inline SplitResult bisect_group(const Graph& g, const std::vector<int>& nodes,
                                const LabelCutOptions& opts, int target_left, int target_right) {
    SplitResult out;
    const int k = int(nodes.size());
    const int min_left = std::max(opts.min_part, opts.min_final);
    const int min_right = std::max(opts.min_part, opts.min_final);
    if (k < min_left + min_right)
        return out;

    // 1. If the subgraph is disconnected, partition connected components first.
    auto comps = connected_components(g, nodes);
    if (comps.size() > 1) {
        std::sort(comps.begin(), comps.end(),
                  [](const auto& a, const auto& b) { return a.size() > b.size(); });
        double total_w = 0.0;
        for (int gn : nodes)
            total_w += node_cost(opts, gn);
        const double goal = total_w * (double(target_left) / double(target_left + target_right));
        double acc_w = 0.0;
        for (const auto& c : comps) {
            double cw = 0.0;
            for (int gn : c)
                cw += node_cost(opts, gn);
            const bool put_left = out.left.empty() ||
                                  (out.right.empty() ? false : (acc_w + 0.5 * cw <= goal));
            if (put_left && int(out.left.size() + c.size()) <= k - min_right) {
                out.left.insert(out.left.end(), c.begin(), c.end());
                acc_w += cw;
            } else {
                out.right.insert(out.right.end(), c.begin(), c.end());
            }
        }
        if (int(out.left.size()) >= min_left && int(out.right.size()) >= min_right) {
            out.ok = true;
            return out;
        }
        out.left.clear();
        out.right.clear();
    }

    // 2. Build local adjacency for the induced subgraph.
    std::unordered_map<int, int> local;
    local.reserve(nodes.size() * 2 + 1);
    for (int i = 0; i < k; ++i)
        local[nodes[std::size_t(i)]] = i;

    const std::size_t ku = static_cast<std::size_t>(k);
    std::vector<double> deg(ku, 0.0);
    std::vector<double> costs(ku, 1.0);
    std::vector<std::vector<std::pair<int, double>>> adj(ku);
    for (int i = 0; i < k; ++i) {
        const int gn = nodes[std::size_t(i)];
        costs[std::size_t(i)] = node_cost(opts, gn);
        double d = 0.0;
        for (std::size_t e = g.row_ptr[std::size_t(gn)]; e < g.row_ptr[std::size_t(gn) + 1]; ++e) {
            const auto it = local.find(g.col[e]);
            if (it != local.end() && it->second != i) {
                adj[std::size_t(i)].emplace_back(it->second, g.weight[e]);
                d += g.weight[e];
            }
        }
        deg[std::size_t(i)] = d;
    }

    // 3. Compute approximate Fiedler vector via shifted power iteration on
    //    M = I + D^{-1/2} A D^{-1/2}, orthogonalized against d^{1/2}.
    std::vector<double> sqrt_deg(ku, 0.0);
    double d_norm_sq = 0.0;
    for (int i = 0; i < k; ++i) {
        sqrt_deg[std::size_t(i)] = std::sqrt(std::max(deg[std::size_t(i)], 1e-12));
        d_norm_sq += sqrt_deg[std::size_t(i)] * sqrt_deg[std::size_t(i)];
    }

    std::vector<double> x(ku, 0.0);
    std::vector<double> y(ku, 0.0);
    // Deterministic pseudo-random initialization.
    std::uint64_t seed = 0x9e3779b97f4a7c15ULL ^ std::uint64_t(k);
    for (int i = 0; i < k; ++i) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        const double r = double((seed * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
        x[std::size_t(i)] = r - 0.5;
    }

    auto orthogonalize = [&](std::vector<double>& v) {
        double dot = 0.0;
        for (int i = 0; i < k; ++i)
            dot += v[std::size_t(i)] * sqrt_deg[std::size_t(i)];
        const double scale = d_norm_sq > 0.0 ? dot / d_norm_sq : 0.0;
        double nrm = 0.0;
        for (int i = 0; i < k; ++i) {
            v[std::size_t(i)] -= scale * sqrt_deg[std::size_t(i)];
            nrm += v[std::size_t(i)] * v[std::size_t(i)];
        }
        if (nrm > 1e-30) {
            const double inv = 1.0 / std::sqrt(nrm);
            for (double& val : v)
                val *= inv;
        }
    };

    orthogonalize(x);
    for (int iter = 0; iter < 80; ++iter) {
        for (int i = 0; i < k; ++i) {
            double s = x[std::size_t(i)];
            const double inv_di = 1.0 / sqrt_deg[std::size_t(i)];
            for (const auto& [j, w] : adj[std::size_t(i)])
                s += (w * inv_di / sqrt_deg[std::size_t(j)]) * x[std::size_t(j)];
            y[std::size_t(i)] = s;
        }
        orthogonalize(y);
        x.swap(y);
    }

    // 4. Sort nodes by Fiedler embedding x_i / sqrt(d_i) and sweep cut positions.
    std::vector<int> order(ku);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return (x[std::size_t(a)] / sqrt_deg[std::size_t(a)]) <
               (x[std::size_t(b)] / sqrt_deg[std::size_t(b)]);
    });

    double total_deg = 0.0;
    double total_cost = 0.0;
    for (int i = 0; i < k; ++i) {
        total_deg += deg[std::size_t(i)];
        total_cost += costs[std::size_t(i)];
    }
    const double desired_ratio = double(target_left) / double(target_left + target_right);

    std::vector<uint8_t> in_left(ku, 0);
    double cut_w = 0.0;
    double vol_l = 0.0;
    double cost_l = 0.0;
    double best_score = std::numeric_limits<double>::infinity();
    int best_split = min_left;

    for (int pos = 0; pos < k - min_right; ++pos) {
        const int u = order[std::size_t(pos)];
        in_left[std::size_t(u)] = 1;
        vol_l += deg[std::size_t(u)];
        cost_l += costs[std::size_t(u)];
        for (const auto& [v, w] : adj[std::size_t(u)]) {
            if (in_left[std::size_t(v)])
                cut_w -= w;
            else
                cut_w += w;
        }
        const int left_count = pos + 1;
        if (left_count < min_left)
            continue;
        const double vol_r = std::max(total_deg - vol_l, 1e-12);
        const double ncut = (vol_l > 1e-12 ? cut_w / vol_l : 0.0) + (cut_w / vol_r);
        const double ratio = total_cost > 0.0 ? cost_l / total_cost : double(left_count) / double(k);
        const double balance_penalty = std::abs(ratio - desired_ratio);
        const double score = ncut + 0.15 * balance_penalty;
        if (score < best_score) {
            best_score = score;
            best_split = left_count;
        }
    }

    out.left.reserve(std::size_t(best_split));
    out.right.reserve(std::size_t(k - best_split));
    for (int pos = 0; pos < k; ++pos) {
        const int gn = nodes[std::size_t(order[std::size_t(pos)])];
        if (pos < best_split)
            out.left.push_back(gn);
        else
            out.right.push_back(gn);
    }
    out.ok = !out.left.empty() && !out.right.empty();
    return out;
}

} // namespace detail

inline std::vector<int> cut_labels(const Graph& g, const LabelCutOptions& opts) {
    const int n = int(g.n);
    const std::size_t nu = static_cast<std::size_t>(n);
    std::vector<int> labels(nu, 0);
    if (n == 0 || opts.parts <= 1)
        return labels;

    struct Part {
        std::vector<int> nodes;
        int quota;
    };

    std::vector<int> all(nu);
    std::iota(all.begin(), all.end(), 0);
    std::vector<Part> queue;
    queue.push_back({std::move(all), opts.parts});

    std::vector<std::vector<int>> final_parts;
    final_parts.reserve(std::size_t(opts.parts));

    while (!queue.empty()) {
        Part p = std::move(queue.back());
        queue.pop_back();
        if (p.quota <= 1 || int(p.nodes.size()) <= std::max(1, opts.min_part)) {
            final_parts.push_back(std::move(p.nodes));
            continue;
        }
        const int q_left = p.quota / 2;
        const int q_right = p.quota - q_left;
        auto split = detail::bisect_group(g, p.nodes, opts, q_left, q_right);
        if (!split.ok) {
            final_parts.push_back(std::move(p.nodes));
            continue;
        }
        queue.push_back({std::move(split.right), q_right});
        queue.push_back({std::move(split.left), q_left});
    }

    for (int pid = 0; pid < int(final_parts.size()); ++pid) {
        for (int node : final_parts[std::size_t(pid)])
            labels[std::size_t(node)] = pid;
    }
    return labels;
}

} // namespace graph
} // namespace blitz
