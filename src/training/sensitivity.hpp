#pragma once
#include "cuda/buffer.hpp"
#include "cuda/pruning.hpp"
#include <cstddef>
#include <filesystem>
#include <map>
#include <vector>

namespace blitz {
struct Dataset;
struct Gaussian;
struct PruningSensitivity;
struct OnlineSensitivity;

class DepthGeometrySupport {
public:
    explicit DepthGeometrySupport(const Dataset& dataset, const std::filesystem::path& studio_support = {});
    DepthGeometryGuard guard() const { return guard_; }

private:
    DeviceBuffer<std::uint64_t> cells_{0};
    DepthGeometryGuard guard_;
};

std::map<int,float> post_growth_sweeps(int growth_stop, int steps, int interval = 100);
std::vector<unsigned> rank_online_sensitivity(const std::vector<Gaussian>& model,
    const std::vector<OnlineSensitivity>& scores, const std::vector<unsigned char>& reasons,
    float fraction = .10f);

struct SensitivityRanking {
    std::vector<unsigned> rows;
    std::size_t unsupported{}, supported{}, low{}, oversized{};
};

SensitivityRanking rank_sensitivity(const Dataset& dataset, const std::vector<Gaussian>& model,
                                    const std::vector<PruningSensitivity>& scores,
                                    float fraction, float invisible_logit,
                                    const std::vector<unsigned char>& geometry_reasons = {},
                                    const std::vector<unsigned char>* studio_supported = nullptr);
}
