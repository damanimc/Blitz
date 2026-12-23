#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace blitz {

// Host implementation of verified-surface-spatial-budget-v2.
struct StudioBudgetPoint {
    std::array<int,4> surface{};
    double x{}, y{}, pitch{}, score{};
    std::uint32_t pixel{};
    std::uint64_t identity{};
};

struct StudioBudgetSelection {
    std::size_t index{};
    float footprint{1.f};
};

inline std::vector<StudioBudgetSelection> studio_spatial_budget(const std::vector<StudioBudgetPoint>& points,
                                                                std::size_t cap) {
    std::vector<StudioBudgetSelection> selection;
    selection.reserve(std::min(points.size(),cap));
    if (points.size() <= cap) {
        for (std::size_t i = 0; i < points.size(); ++i)
            selection.push_back({i,1.f});
        return selection;
    }
    if (!cap)
        return selection;
    const auto by_score = [&](std::size_t a, std::size_t b) {
        if (points[a].score != points[b].score)
            return points[a].score > points[b].score;
        return std::tie(points[a].identity,a) < std::tie(points[b].identity,b);
    };
    std::vector<std::size_t> order(points.size());
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b) {
        return points[a].surface != points[b].surface ? points[a].surface < points[b].surface : by_score(a,b);
    });
    struct Surface { std::size_t begin,end,quota{}; };
    struct Extra { std::size_t row, surface; double priority; };
    std::vector<Surface> surfaces;
    std::vector<Extra> extras;
    for (std::size_t begin = 0; begin < order.size();) {
        auto end = begin+1;
        while (end < order.size() && points[order[end]].surface == points[order[begin]].surface)
            ++end;
        for (auto i = begin+1; i < end; ++i)
            extras.push_back({order[i],surfaces.size(),points[order[i]].score/std::sqrt(i-begin+1.)});
        surfaces.push_back({begin,end,0});
        begin = end;
    }
    std::vector<std::size_t> coverage(surfaces.size());
    std::iota(coverage.begin(),coverage.end(),0);
    std::sort(coverage.begin(),coverage.end(),[&](std::size_t a,std::size_t b) {
        return by_score(order[surfaces[a].begin],order[surfaces[b].begin]);
    });
    const auto covered = std::min(cap,coverage.size());
    for (std::size_t i = 0; i < covered; ++i)
        surfaces[coverage[i]].quota = 1;
    if (cap > covered) {
        const auto by_priority = [&](const Extra& a,const Extra& b) {
            return a.priority != b.priority ? a.priority > b.priority : by_score(a.row,b.row);
        };
        std::partial_sort(extras.begin(),extras.begin()+(cap-covered),extras.end(),by_priority);
        for (std::size_t i = 0; i < cap-covered; ++i)
            ++surfaces[extras[i].surface].quota;
    }
    for (const auto& surface : surfaces) {
        const auto count = surface.end-surface.begin;
        if (!surface.quota)
            continue;
        if (surface.quota == count) {
            for (auto i = surface.begin; i < surface.end; ++i)
                selection.push_back({order[i],1.f});
            continue;
        }
        const auto at = [&](std::size_t i) -> const StudioBudgetPoint& {return points[order[surface.begin+i]];};
        const auto distance = [](const StudioBudgetPoint& sample, double x, double y) {
            const auto dx = sample.x-x, dy = sample.y-y;
            return dx*dx+dy*dy;
        };
        std::vector<double> weights(count), nearest(count,std::numeric_limits<double>::infinity());
        std::vector<std::size_t> owner(count);
        std::vector<bool> used(count);
        std::vector<std::size_t> chosen;
        std::unordered_set<std::uint32_t> eligible,kept;
        double cx = 0., cy = 0., total = 0.;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& p = at(i);
            weights[i] = std::max(p.score*p.score,double(std::numeric_limits<float>::min()));
            cx += weights[i]*p.x;
            cy += weights[i]*p.y;
            total += weights[i];
            eligible.insert(p.pixel);
        }
        cx /= total;
        cy /= total;
        std::size_t next = 0;
        for (std::size_t i = 1; i < count && at(i).score == at(0).score; ++i)
            if (distance(at(i),cx,cy) < distance(at(next),cx,cy))
                next = i;
        for (std::size_t step = 0; step < surface.quota; ++step) {
            const auto& center = at(next);
            used[next] = true;
            chosen.push_back(next);
            kept.insert(center.pixel);
            double best = -1.;
            for (std::size_t i = 0; i < count; ++i) {
                const auto& p = at(i);
                const double d2 = distance(p,center.x,center.y);
                if (d2 < nearest[i]) {
                    nearest[i] = d2;
                    owner[i] = step;
                }
                const double priority = weights[i]*(nearest[i]+.01*p.pitch*p.pitch);
                if (!used[i] && priority > best) {
                    best = priority;
                    next = i;
                }
            }
        }
        std::vector<double> radii(chosen.size());
        for (std::size_t i = 0; i < count; ++i)
            radii[owner[i]] = std::max(radii[owner[i]],nearest[i]);
        const auto density = std::sqrt(double(eligible.size())/kept.size());
        for (std::size_t i = 0; i < chosen.size(); ++i) {
            const auto index = chosen[i];
            selection.push_back({order[surface.begin+index],float(std::max(density,std::sqrt(radii[i])/at(index).pitch))});
        }
    }
    std::stable_sort(selection.begin(),selection.end(),[&](const auto& a,const auto& b) {
        return points[a.index].identity < points[b.index].identity;
    });
    return selection;
}

inline std::vector<std::size_t> studio_round_quotas(std::vector<std::size_t> counts,
                                                   const std::vector<double>& weights,
                                                   std::size_t budget) {
    if (std::accumulate(counts.begin(),counts.end(),std::size_t{}) <= budget)
        return counts;
    std::vector<std::size_t> quotas(counts.size());
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < counts.size(); ++i)
        if (counts[i])
            active.push_back(i);
    while (budget && !active.empty()) {
        double total = 0.;
        for (const auto i : active)
            total += weights[i];
        const bool uniform = !(total > 0.);
        if (uniform)
            for (const auto i : active)
                total += counts[i]-quotas[i];
        std::size_t added = 0;
        std::vector<std::tuple<double,double,std::size_t>> remainder;
        for (const auto i : active) {
            const double weight = uniform ? counts[i]-quotas[i] : weights[i];
            const double raw = budget*(weight/total);
            const auto give = std::min(counts[i]-quotas[i],std::size_t(std::floor(raw)));
            quotas[i] += give;
            added += give;
            if (give == 0)
                remainder.emplace_back(-raw,-weight,i);
        }
        if (!added) {
            std::sort(remainder.begin(),remainder.end());
            for (std::size_t j = 0; j < std::min(budget,remainder.size()); ++j)
                ++quotas[std::get<2>(remainder[j])];
            break;
        }
        budget -= added;
        active.erase(std::remove_if(active.begin(),active.end(),[&](std::size_t i){return quotas[i]==counts[i];}),active.end());
    }
    return quotas;
}

} // namespace blitz
