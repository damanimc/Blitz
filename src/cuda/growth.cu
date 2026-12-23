#include "cuda/growth.hpp"
#include "cuda/adam_update.cuh"
#include "cuda/pruning.hpp"

#include <algorithm>
#include <cub/device/device_radix_sort.cuh>

namespace blitz {
namespace {

__global__ void split_races(const ScreenGradient* gradients, const unsigned char* reasons,
                            std::uint64_t* keys, unsigned count, unsigned iteration) {
    const unsigned row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    const auto gradient = gradients[row];
    const float weight = gradient.magnitude / max(1u,gradient.views);
    std::uint64_t key = ~std::uint64_t{0};
    if (reasons[row] == keep_row && weight > 0.f && isfinite(weight)) {
        const auto random = adam_noise(iteration,int(row));
        const float uniform = (float(random >> 9) + .5f) * (1.f / 8388608.f);
        // Ranking the logarithm of the exponential race avoids overflow on tiny weights.
        const unsigned bits = __float_as_uint(logf(-logf(uniform))-logf(weight));
        const unsigned ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
        key = (std::uint64_t(ordered) << 32) | row;
    }
    keys[row] = key;
}

} // namespace

std::vector<unsigned> GpuSplitSampler::select(const ScreenGradient* gradients,
                                                 const std::vector<unsigned char>& reasons,
                                                 size_t limit, unsigned iteration) {
    const auto count = reasons.size();
    limit = std::min(count,limit);
    if (!limit)
        return {};
    if (count > capacity_) {
        capacity_ = count + count/8;
        eligibility_ = DeviceBuffer<unsigned char>(capacity_);
        keys_ = DeviceBuffer<std::uint64_t>(capacity_);
        sorted_ = DeviceBuffer<std::uint64_t>(capacity_);
    }
    eligibility_.upload(reasons.data(),count);
    constexpr unsigned block = 256;
    split_races<<<(unsigned(count)+block-1)/block,block>>>(gradients,eligibility_.get(),keys_.get(),
                                                          unsigned(count),iteration);
    cuda_check(cudaPeekAtLastError());
    cub::DoubleBuffer<std::uint64_t> order(keys_.get(),sorted_.get());
    size_t bytes{};
    // The stable sort preserves row order when races tie.
    cuda_check(cub::DeviceRadixSort::SortKeys(nullptr,bytes,order,int(count),32,64));
    if (bytes > scratch_bytes_) {
        scratch_ = DeviceBuffer<unsigned char>(bytes);
        scratch_bytes_ = bytes;
    }
    order.selector = 0;
    cuda_check(cub::DeviceRadixSort::SortKeys(scratch_.get(),bytes,order,int(count),32,64));
    std::vector<std::uint64_t> shortlist(limit);
    cuda_check(cudaMemcpy(shortlist.data(),order.Current(),shortlist.size()*sizeof(shortlist[0]),
                          cudaMemcpyDeviceToHost));
    std::vector<unsigned> selected;
    selected.reserve(shortlist.size());
    for (const auto key : shortlist) {
        if (key == ~std::uint64_t{0})
            break;
        selected.push_back(unsigned(key));
    }
    return selected;
}

} // namespace blitz
