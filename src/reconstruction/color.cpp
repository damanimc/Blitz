#include "reconstruction/color.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace blitz {
float linear_rgb(float value) {
    return value <= .04045f ? value/12.92f : std::pow((value+.055f)/1.055f,2.4f);
}

ColorLut color_lookup(const Color& gain) {
    ColorLut lut;
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 256; ++i) {
            const float linear = std::min(1.f,linear_rgb(i/255.f)*gain[c]);
            const float rgb = linear <= .0031308f ? 12.92f*linear : 1.055f*std::pow(linear,1/2.4f)-.055f;
            lut[c][i] = std::uint8_t(std::lround(255.f*rgb));
        }
    }
    return lut;
}

ColorFit fit_color_gains(unsigned cameras, const std::vector<ColorObservation>& samples) {
    ColorFit fit;
    fit.gains.assign(cameras,{1.f,1.f,1.f});
    if (cameras < 2 || samples.empty())
        return fit;

    std::vector<std::vector<unsigned>> graph(cameras);
    for (const auto& m : samples) {
        if (!m.validation) {
            graph[m.first].push_back(m.second);
            graph[m.second].push_back(m.first);
        }
    }
    std::vector<bool> connected(cameras);
    std::vector<unsigned> pending{0};
    connected[0] = true;
    for (size_t i = 0; i < pending.size(); ++i) {
        for (unsigned id : graph[pending[i]]) {
            if (!connected[id]) {
                connected[id] = true;
                pending.push_back(id);
            }
        }
    }

    std::vector<const ColorObservation*> training, validation;
    for (const auto& m : samples)
        if (connected[m.first] && connected[m.second])
            (m.validation ? validation : training).push_back(&m);
    fit.fitted = unsigned(training.size());
    fit.validated = unsigned(validation.size());
    // A handful of correlated matches can make a tiny validation improvement
    // look convincing while changing every target from that camera.
    if (training.size() < 10 || validation.size() < 30)
        return fit;

    // Deduplicate adjacency lists once so the IRLS coordinate solver avoids
    // per-sample std::map lookups and repeated heap allocations.
    for (unsigned c = 0; c < cameras; ++c) {
        auto& adj = graph[c];
        std::sort(adj.begin(), adj.end());
        adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
    }
    const bool dense_off = cameras <= 1024;
    std::vector<double> off_dense(dense_off ? size_t(cameras) * cameras : 0, 0.);
    std::vector<std::vector<double>> off_sparse;
    if (!dense_off) {
        off_sparse.resize(cameras);
        for (unsigned c = 0; c < cameras; ++c)
            off_sparse[c].resize(graph[c].size(), 0.);
    }
    std::vector<double> diagonal(cameras);
    std::vector<double> active;
    active.reserve(pending.size());
    std::vector<double> before, after;
    before.reserve(validation.size());
    after.reserve(validation.size());

    for (int channel = 0; channel < 3; ++channel) {
        constexpr double prior = 4.;
        std::vector<double> gains(cameras,1.);
        for (int iteration = 0; iteration < 8; ++iteration) {
            std::fill(diagonal.begin(), diagonal.end(), prior);
            if (dense_off) {
                for (unsigned c : pending)
                    for (unsigned neighbor : graph[c])
                        off_dense[size_t(c) * cameras + neighbor] = 0.;
            } else {
                for (unsigned c : pending)
                    std::fill(off_sparse[c].begin(), off_sparse[c].end(), 0.);
            }
            for (const auto* m : training) {
                const auto a = m->first, b = m->second;
                const double ca = m->first_rgb[channel], cb = m->second_rgb[channel];
                const double error = ca*gains[a]-cb*gains[b];
                const double weight = .02/std::max(.02,std::abs(error));
                diagonal[a] += weight*ca*ca;
                diagonal[b] += weight*cb*cb;
                const double cross = weight*ca*cb;
                if (dense_off) {
                    off_dense[size_t(a) * cameras + b] += cross;
                    off_dense[size_t(b) * cameras + a] += cross;
                } else {
                    const auto ia = size_t(std::lower_bound(graph[a].begin(), graph[a].end(), b) - graph[a].begin());
                    const auto ib = size_t(std::lower_bound(graph[b].begin(), graph[b].end(), a) - graph[b].begin());
                    off_sparse[a][ia] += cross;
                    off_sparse[b][ib] += cross;
                }
            }
            // Coordinate minimization solves the weighted quadratic with box
            // constraints across all connected cameras, then re-centers the
            // rig median to 1.0 so a single dark/bright camera 0 cannot drag
            // the entire rig's exposure away from the true scene level.
            for (int sweep = 0; sweep < 100; ++sweep) {
                double change = 0;
                for (unsigned camera = 0; camera < cameras; ++camera) {
                    if (!connected[camera])
                        continue;
                    double rhs = prior;
                    const auto& adj = graph[camera];
                    if (dense_off) {
                        const size_t row = size_t(camera) * cameras;
                        for (unsigned neighbor : adj)
                            rhs += off_dense[row + neighbor]*gains[neighbor];
                    } else {
                        const auto& coeffs = off_sparse[camera];
                        for (size_t k = 0; k < adj.size(); ++k)
                            rhs += coeffs[k]*gains[adj[k]];
                    }
                    const double gain = std::clamp(rhs/diagonal[camera],.7,1.4);
                    change = std::max(change,std::abs(gain-gains[camera]));
                    gains[camera] = gain;
                }
                if (change < 1e-7)
                    break;
            }
            active.clear();
            for (unsigned id : pending)
                active.push_back(gains[id]);
            const auto mid = active.begin() + active.size()/2;
            std::nth_element(active.begin(), mid, active.end());
            const double median = *mid;
            if (median > 1e-6) {
                for (unsigned id : pending)
                    gains[id] = std::clamp(gains[id] / median, .7, 1.4);
            }
        }
        before.clear();
        after.clear();
        for (const auto* m : validation) {
            const double a = m->first_rgb[channel], b = m->second_rgb[channel];
            before.push_back(std::abs(a-b));
            after.push_back(std::abs(a*gains[m->first]-b*gains[m->second]));
        }
        const double raw = std::accumulate(before.begin(),before.end(),0.)/before.size();
        const double corrected = std::accumulate(after.begin(),after.end(),0.)/after.size();
        const auto tail = [](std::vector<double>& errors) {
            const auto p = errors.begin()+9*(errors.size()-1)/10;
            std::nth_element(errors.begin(),p,errors.end());
            return *p;
        };
        const bool accepted = corrected <= .99*raw && tail(after) <= 1.02*tail(before);
        fit.before_mae[channel] = raw;
        fit.after_mae[channel] = accepted ? corrected : raw;
        if (accepted)
            for (unsigned camera = 0; camera < cameras; ++camera)
                fit.gains[camera][channel] = float(gains[camera]);
    }
    return fit;
}
}
