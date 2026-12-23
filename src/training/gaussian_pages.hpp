#pragma once

#include "training/adam_pages.hpp"
#include <vector>

namespace blitz {
// Partition Gaussians into temporal hierarchy tiers so long-lived background
// rows stay pinned together instead of fragmenting short-lived temporal pages.
inline int temporal_hierarchy_tier(float log_width_val) {
    constexpr float global_log_width = -2.5257286f; // exp(-2.5257) = 0.08 (~53% clip support)
    constexpr float medium_log_width = -3.9120230f; // exp(-3.9120) = 0.02 (~13% clip support)
    if (log_width_val >= global_log_width)
        return 0;
    if (log_width_val >= medium_log_width)
        return 1;
    return 2;
}

cudaError_t transfer_gaussian_pages(float* host_values, unsigned short* host_appearance, int rows,
                                   float* device_values, unsigned short* device_appearance, int slots,
                                   const AdamPageTransfer* transfers, int count, bool load,
                                   int value_fields, int appearance_fields, const int* row_indices,
                                   cudaStream_t stream = nullptr);
cudaError_t gather_gaussian_temporal_metadata(const float* values, float* metadata, int rows,
                                            cudaStream_t stream = nullptr);

class GaussianPages {
public:
    GaussianPages(size_t population_cap, size_t budget_bytes, int value_fields, int appearance_fields);
    ~GaussianPages();
    GaussianPages(const GaussianPages&) = delete;
    GaussianPages& operator=(const GaussianPages&) = delete;
    void use(AdamState& state, size_t rows, int window, float start, float stop);
    void prefetch_scores(const AdamState& state, size_t rows, int window, float start, float stop);
    void flush(float* values, unsigned short* appearance);
    void reset(size_t rows, const float* values);

    size_t bytes() const { return size_t(slots_)*page_bytes_; }
    size_t metadata_bytes() const { return metadata_.size()*sizeof(float); }
    size_t auxiliary_bytes() const {
        return mapping_.size()*sizeof(int)+row_indices_.size()*sizeof(int)+
               scores_.size()*sizeof(unsigned)+transfers_.size()*sizeof(AdamPageTransfer);
    }
    size_t uploads() const { return uploaded_; }
    size_t writebacks() const { return written_; }
    const int* row_indices() const { return identity_order_ ? nullptr : row_indices_.get(); }

private:
    void transfer(float* values, unsigned short* appearance, bool load);

    const int value_fields_, appearance_fields_, slots_;
    const size_t page_bytes_;
    int rows_ = 0, window_ = -1, prefetched_window_ = -1;
    bool identity_order_ = false;
    size_t uploaded_ = 0, written_ = 0;
    DeviceBuffer<float> values_;
    DeviceBuffer<float> metadata_;
    DeviceBuffer<unsigned short> appearance_;
    DeviceBuffer<unsigned> scores_;
    DeviceBuffer<int> mapping_;
    DeviceBuffer<int> row_indices_;
    DeviceBuffer<AdamPageTransfer> transfers_;
    std::vector<int> pages_, slot_page_, sorted_rows_, row_to_cache_;
    std::vector<unsigned> prefetched_scores_;
    std::vector<AdamPageTransfer> batch_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t done_ = nullptr;
};
}
