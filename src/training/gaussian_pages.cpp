#include "training/gaussian_pages.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>

namespace blitz {
namespace {
int page_count(size_t rows) {
    return int((rows+adam_page_rows-1)/adam_page_rows);
}
}

GaussianPages::GaussianPages(size_t population_cap, size_t budget_bytes, int value_fields, int appearance_fields)
    : value_fields_(value_fields), appearance_fields_(appearance_fields),
      slots_(int(std::min<size_t>(page_count(population_cap),
          budget_bytes/(size_t(adam_page_rows)*(value_fields*sizeof(float)+appearance_fields*sizeof(unsigned short)))))),
      page_bytes_(size_t(adam_page_rows)*(value_fields*sizeof(float)+appearance_fields*sizeof(unsigned short))),
      values_(size_t(slots_)*adam_page_rows*value_fields),
      metadata_(population_cap*3),
      appearance_(size_t(slots_)*adam_page_rows*appearance_fields), scores_(page_count(population_cap)),
      mapping_(population_cap), row_indices_(size_t(page_count(population_cap))*adam_page_rows),
      transfers_(slots_), slot_page_(slots_,-1) {
    cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    cuda_check(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}

GaussianPages::~GaussianPages() {
    if (done_)
        cudaEventDestroy(done_);
    if (stream_)
        cudaStreamDestroy(stream_);
}

void GaussianPages::reset(size_t rows, const float* values) {
    rows_ = int(rows);
    window_ = -1;
    prefetched_window_ = -1;
    pages_.assign(page_count(rows),-1);
    std::fill(slot_page_.begin(),slot_page_.end(),-1);
    std::vector<float> times(rows), widths(rows);
    if (rows) {
        cuda_check(cudaMemcpy(times.data(),values+time*rows,rows*sizeof(float),cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(widths.data(),values+log_width*rows,rows*sizeof(float),cudaMemcpyDeviceToHost));
    }
    std::vector<int> tiers(rows);
    for (size_t i = 0; i < rows; ++i)
        tiers[i] = temporal_hierarchy_tier(widths[i]);
    sorted_rows_.assign(size_t(page_count(rows))*adam_page_rows,-1);
    std::iota(sorted_rows_.begin(),sorted_rows_.begin()+rows,0);
    bool already_sorted = true;
    for (size_t i = 0; i < rows; ++i) {
        if (!std::isfinite(times[i]) ||
            (i > 0 && (tiers[i-1] > tiers[i] || (tiers[i-1] == tiers[i] && times[i-1] > times[i])))) {
            already_sorted = false;
            break;
        }
    }
    if (!already_sorted) {
        std::stable_sort(sorted_rows_.begin(),sorted_rows_.begin()+rows,[&](int a, int b) {
            const bool finite_a = std::isfinite(times[a]), finite_b = std::isfinite(times[b]);
            if (finite_a != finite_b)
                return finite_a;
            if (!finite_a)
                return a < b;
            if (tiers[a] != tiers[b])
                return tiers[a] < tiers[b];
            return times[a] != times[b] ? times[a] < times[b] : a < b;
        });
        identity_order_ = std::is_sorted(sorted_rows_.begin(),sorted_rows_.begin()+rows);
    } else {
        identity_order_ = true;
    }
    row_indices_.upload(sorted_rows_.data(),sorted_rows_.size());
    row_to_cache_.assign(rows,-1);
    cuda_check(gather_gaussian_temporal_metadata(values,metadata_.get(),rows_,stream_));
    cuda_check(cudaEventRecord(done_,stream_));
    cuda_check(cudaStreamWaitEvent(nullptr,done_,0));
}

void GaussianPages::transfer(float* values, unsigned short* appearance, bool load) {
    if (batch_.empty())
        return;
    const size_t transferred = batch_.size();
    std::vector<AdamPageTransfer> scattered;
    if (identity_order_) {
        std::sort(batch_.begin(),batch_.end(),[](auto a, auto b) { return a.page < b.page; });
        for (size_t first = 0; first < batch_.size();) {
            size_t last = first+1;
            while (last < batch_.size() && batch_[last].page == batch_[last-1].page+1 &&
                   batch_[last].slot == batch_[last-1].slot+1)
                ++last;
            if (last-first >= 2) {
                const size_t first_row = size_t(batch_[first].page)*adam_page_rows;
                const size_t cached_row = size_t(batch_[first].slot)*adam_page_rows;
                const size_t run_rows = std::min(size_t(rows_)-first_row,(last-first)*adam_page_rows);
                const size_t cached_stride = size_t(slots_)*adam_page_rows;
                const auto copy_fields = [&](auto* host, auto* device, int fields) {
                    using T = std::remove_pointer_t<decltype(host)>;
                    if (!fields)
                        return;
                    const size_t host_pitch = size_t(rows_)*sizeof(T);
                    const size_t device_pitch = cached_stride*sizeof(T);
                    auto* destination = load ? device+cached_row : host+first_row;
                    const auto* source = load ? host+first_row : device+cached_row;
                    cuda_check(cudaMemcpy2DAsync(destination,load ? device_pitch : host_pitch,
                                                  source,load ? host_pitch : device_pitch,
                                                  run_rows*sizeof(T),fields,cudaMemcpyDefault,stream_));
                };
                copy_fields(values,values_.get(),value_fields_);
                copy_fields(appearance,appearance_.get(),appearance_fields_);
            } else {
                scattered.push_back(batch_[first]);
            }
            first = last;
        }
    } else {
        scattered = batch_;
    }
    if (!scattered.empty()) {
        cuda_check(cudaMemcpyAsync(transfers_.get(),scattered.data(),scattered.size()*sizeof(AdamPageTransfer),
                                   cudaMemcpyHostToDevice,stream_));
        cuda_check(transfer_gaussian_pages(values,appearance,rows_,values_.get(),appearance_.get(),slots_,
                                           transfers_.get(),int(scattered.size()),load,value_fields_,appearance_fields_,
                                           row_indices_.get(),stream_));
    }
    (load ? uploaded_ : written_) += transferred;
    batch_.clear();
}

void GaussianPages::flush(float* values, unsigned short* appearance) {
    prefetched_window_ = -1;
    cuda_check(cudaEventRecord(done_,nullptr));
    cuda_check(cudaStreamWaitEvent(stream_,done_,0));
    for (int slot = 0; slot < slots_; ++slot)
        if (slot_page_[slot] >= 0)
            batch_.push_back({slot_page_[slot],slot});
    transfer(values,appearance,false);
    cuda_check(cudaStreamSynchronize(stream_));
}

void GaussianPages::prefetch_scores(const AdamState& state, size_t rows, int window, float start, float stop) {
    if (rows_ != int(rows) || window == window_ || window == prefetched_window_ || pages_.empty())
        return;
    prefetched_scores_.resize(pages_.size());
    cuda_check(score_adam_pages(state.value, rows_, start, stop, scores_.get(),
                                nullptr, nullptr, 0, metadata_.get(), row_indices_.get(), stream_));
    cuda_check(cudaMemcpyAsync(prefetched_scores_.data(), scores_.get(),
                               prefetched_scores_.size() * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream_));
    prefetched_window_ = window;
}

void GaussianPages::use(AdamState& state, size_t rows, int window, float start, float stop) {
    if (rows_ != int(rows))
        reset(rows,state.value);
    if (window != window_) {
        std::vector<unsigned> scores;
        if (prefetched_window_ == window && prefetched_scores_.size() == pages_.size()) {
            cuda_check(cudaStreamSynchronize(stream_));
            scores = prefetched_scores_;
            prefetched_window_ = -1;
            cuda_check(cudaEventRecord(done_,nullptr));
            cuda_check(cudaStreamWaitEvent(stream_,done_,0));
        } else {
            prefetched_window_ = -1;
            cuda_check(cudaEventRecord(done_,nullptr));
            cuda_check(cudaStreamWaitEvent(stream_,done_,0));
            cuda_check(score_adam_pages(state.value,rows_,start,stop,scores_.get(),
                                        nullptr,nullptr,0,metadata_.get(),row_indices_.get(),stream_));
            scores.resize(pages_.size());
            cuda_check(cudaMemcpyAsync(scores.data(),scores_.get(),scores.size()*sizeof(unsigned),
                                       cudaMemcpyDeviceToHost,stream_));
            cuda_check(cudaStreamSynchronize(stream_));
        }
        std::vector<int> order(pages_.size());
        std::iota(order.begin(),order.end(),0);
        const int limit = std::min<int>(slots_,int(order.size()));
        const auto priority = [&](int a, int b) {
            if (scores[a] != scores[b])
                return scores[a] > scores[b];
            if ((pages_[a] >= 0) != (pages_[b] >= 0))
                return pages_[a] >= 0;
            return a < b;
        };
        std::partial_sort(order.begin(),order.begin()+limit,order.end(),priority);
        std::vector<bool> keep(pages_.size());
        for (int i = 0; i < limit && scores[order[i]]; ++i)
            keep[order[i]] = true;
        std::vector<int> selected;
        for (int i = 0; i < limit && keep[order[i]]; ++i)
            selected.push_back(order[i]);
        std::sort(selected.begin(),selected.end());
        std::vector<int> free;
        for (int slot = 0; slot < slots_; ++slot)
            if (slot_page_[slot] < 0)
                free.push_back(slot);
        size_t missing = 0;
        for (const int page : selected)
            missing += pages_[page] < 0;
        size_t evict = missing > free.size() ? missing-free.size() : 0;
        for (int slot = 0; slot < slots_; ++slot) {
            const int page = slot_page_[slot];
            if (page >= 0 && !keep[page] && evict) {
                batch_.push_back({page,slot});
                pages_[page] = slot_page_[slot] = -1;
                --evict;
                free.push_back(slot);
                for (int lane = 0; lane < adam_page_rows; ++lane) {
                    const int row = sorted_rows_[page*adam_page_rows+lane];
                    if (row >= 0)
                        row_to_cache_[row] = -1;
                }
            }
        }
        transfer(state.value,state.bf16_sh,false);
        size_t next_free = 0;
        for (const int page : selected) {
            if (pages_[page] < 0) {
                const int slot = free[next_free++];
                pages_[page] = slot;
                slot_page_[slot] = page;
                batch_.push_back({page,slot});
                for (int lane = 0; lane < adam_page_rows; ++lane) {
                    const int row = sorted_rows_[page*adam_page_rows+lane];
                    if (row >= 0)
                        row_to_cache_[row] = slot*adam_page_rows+lane;
                }
            }
        }
        transfer(state.value,state.bf16_sh,true);
        cuda_check(cudaMemcpyAsync(mapping_.get(),row_to_cache_.data(),row_to_cache_.size()*sizeof(int),
                                   cudaMemcpyHostToDevice,stream_));
        cuda_check(cudaEventRecord(done_,stream_));
        cuda_check(cudaStreamWaitEvent(nullptr,done_,0));
        window_ = window;
    }
    state.cached_values = values_.get();
    state.cached_appearance = appearance_.get();
    state.value_pages = mapping_.get();
    state.value_stride = slots_*adam_page_rows;
    state.temporal_metadata = metadata_.get();
    state.gaussian_row_order = row_indices_.get();
}
}
