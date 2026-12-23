#pragma once

#include "cuda/buffer.hpp"
#include <cstdint>

namespace blitz {

struct ScreenGradient;

class GpuSplitSampler {
public:
    // Sample positive-weight, surviving rows without replacement in race order.
    std::vector<unsigned> select(const ScreenGradient* gradients, const std::vector<unsigned char>& reasons,
                                 size_t limit, unsigned iteration);

    size_t workspace_bytes() const {
        return capacity_*(sizeof(unsigned char)+2*sizeof(std::uint64_t)) + scratch_bytes_;
    }

private:
    size_t capacity_{}, scratch_bytes_{};
    DeviceBuffer<unsigned char> eligibility_{0}, scratch_{0};
    DeviceBuffer<std::uint64_t> keys_{0}, sorted_{0};
};

} // namespace blitz
