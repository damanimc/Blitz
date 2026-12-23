#pragma once

#include "cuda/buffer.hpp"
#include "cuda/optimizer.hpp"
#include <vector>

namespace blitz {
struct AdamPageTransfer { int page, slot; };

cudaError_t score_adam_pages(const float* values, int rows, float start, float stop, unsigned* scores,
                             const float* cached_values = nullptr, const int* mapping = nullptr,
                             int cached_stride = 0, const float* temporal_metadata = nullptr,
                             const int* row_indices = nullptr, cudaStream_t stream = nullptr);
cudaError_t transfer_adam_pages(unsigned* host, int rows, unsigned* device, int slots,
                                const AdamPageTransfer* transfers, int count, bool load, int fields,
                                cudaStream_t stream = nullptr);

class AdamPages {
public:
    AdamPages(size_t population_cap, size_t bytes, int fields);
    ~AdamPages();
    AdamPages(const AdamPages&) = delete;
    AdamPages& operator=(const AdamPages&) = delete;
    void use(AdamState& state, size_t rows, int window, float start, float stop);
    void prefetch_scores(const AdamState& state, size_t rows, int window, float start, float stop);
    void flush(unsigned* backing);
    void reset(size_t rows);

    size_t bytes() const;
    size_t uploads() const { return uploaded_; }
    size_t writebacks() const { return written_; }

private:
    void transfer(unsigned* backing, bool load);

    const int fields_, slots_;
    const size_t page_bytes_;
    int rows_ = 0;
    int window_ = -1;
    int prefetched_window_ = -1;
    size_t uploaded_ = 0, written_ = 0;
    DeviceBuffer<unsigned> moments_, scores_;
    DeviceBuffer<int> mapping_;
    DeviceBuffer<AdamPageTransfer> transfers_;
    std::vector<int> pages_, slot_page_;
    std::vector<unsigned> prefetched_scores_;
    std::vector<AdamPageTransfer> batch_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t done_ = nullptr;
};
}
