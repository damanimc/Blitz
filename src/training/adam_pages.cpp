#include "training/adam_pages.hpp"

#include "core/gaussians.hpp"
#include <algorithm>
#include <numeric>

namespace blitz {
namespace {
int page_count(size_t rows) {
    return int((rows + adam_page_rows - 1) / adam_page_rows);
}
}

AdamPages::AdamPages(size_t population_cap, size_t bytes, int fields)
    : fields_(fields), slots_(int(std::min<size_t>(page_count(population_cap), bytes/(size_t(adam_page_rows)*fields*sizeof(unsigned))))),
      page_bytes_(size_t(adam_page_rows)*fields*sizeof(unsigned)), moments_(slots_*page_bytes_/sizeof(unsigned)), scores_(page_count(population_cap)),
      mapping_(page_count(population_cap)), transfers_(slots_), slot_page_(slots_, -1) {
    cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    cuda_check(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}

AdamPages::~AdamPages() {
    if (done_)
        cudaEventDestroy(done_);
    if (stream_)
        cudaStreamDestroy(stream_);
}

void AdamPages::reset(size_t rows) {
    rows_ = int(rows);
    window_ = -1;
    prefetched_window_ = -1;
    pages_.assign(page_count(rows), -1);
    std::fill(slot_page_.begin(), slot_page_.end(), -1);
}

size_t AdamPages::bytes() const { return slots_*page_bytes_; }

void AdamPages::transfer(unsigned* backing, bool load) {
    if (batch_.empty())
        return;
    const size_t transferred = batch_.size();
    std::sort(batch_.begin(), batch_.end(), [](auto a, auto b) { return a.page < b.page; });
    std::vector<AdamPageTransfer> scattered;
    for (size_t first = 0; first < batch_.size();) {
        size_t last = first + 1;
        while (last < batch_.size() && batch_[last].page == batch_[last-1].page+1 &&
               batch_[last].slot == batch_[last-1].slot+1)
            ++last;
        if (last - first >= 2) {
            const size_t first_row = size_t(batch_[first].page) * adam_page_rows;
            const size_t cached_row = size_t(batch_[first].slot) * adam_page_rows;
            const size_t run_rows = std::min(size_t(rows_) - first_row, (last - first) * adam_page_rows);
            const size_t host_pitch = size_t(rows_) * sizeof(unsigned);
            const size_t device_pitch = size_t(slots_) * adam_page_rows * sizeof(unsigned);
            auto* destination = load ? moments_.get() + cached_row : backing + first_row;
            const auto* source = load ? backing + first_row : moments_.get() + cached_row;
            cuda_check(cudaMemcpy2DAsync(destination, load ? device_pitch : host_pitch,
                                         source, load ? host_pitch : device_pitch,
                                         run_rows * sizeof(unsigned), fields_, cudaMemcpyDefault, stream_));
        } else {
            scattered.push_back(batch_[first]);
        }
        first = last;
    }
    if (!scattered.empty()) {
        cuda_check(cudaMemcpyAsync(transfers_.get(), scattered.data(), scattered.size() * sizeof(AdamPageTransfer),
                                   cudaMemcpyHostToDevice, stream_));
        cuda_check(transfer_adam_pages(backing, rows_, moments_.get(), slots_, transfers_.get(),
                                       int(scattered.size()), load, fields_, stream_));
    }
    (load ? uploaded_ : written_) += transferred;
    batch_.clear();
}

void AdamPages::flush(unsigned* backing) {
    prefetched_window_ = -1;
    cuda_check(cudaEventRecord(done_, nullptr));
    cuda_check(cudaStreamWaitEvent(stream_, done_, 0));
    for (int slot = 0; slot < slots_; ++slot)
        if (slot_page_[slot] >= 0)
            batch_.push_back({slot_page_[slot],slot});
    transfer(backing,false);
    cuda_check(cudaStreamSynchronize(stream_));
}

void AdamPages::prefetch_scores(const AdamState& state, size_t rows, int window, float start, float stop) {
    if (rows_ != int(rows) || window == window_ || window == prefetched_window_ || pages_.empty())
        return;
    prefetched_scores_.resize(pages_.size());
    cuda_check(score_adam_pages(state.value, rows_, start, stop, scores_.get(),
                                nullptr, nullptr, 0, state.temporal_metadata, nullptr, stream_));
    cuda_check(cudaMemcpyAsync(prefetched_scores_.data(), scores_.get(),
                               prefetched_scores_.size() * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream_));
    prefetched_window_ = window;
}

void AdamPages::use(AdamState& state, size_t rows, int window, float start, float stop) {
    if (rows_ != int(rows))
        reset(rows);
    if (window != window_) {
        std::vector<unsigned> scores;
        if (prefetched_window_ == window && prefetched_scores_.size() == pages_.size()) {
            cuda_check(cudaStreamSynchronize(stream_));
            scores = prefetched_scores_;
            prefetched_window_ = -1;
            cuda_check(cudaEventRecord(done_, nullptr));
            cuda_check(cudaStreamWaitEvent(stream_, done_, 0));
        } else {
            prefetched_window_ = -1;
            cuda_check(cudaEventRecord(done_, nullptr));
            cuda_check(cudaStreamWaitEvent(stream_, done_, 0));
            cuda_check(score_adam_pages(state.value,rows_,start,stop,scores_.get(),
                                        nullptr,nullptr,0,state.temporal_metadata,nullptr,stream_));
            scores.resize(pages_.size());
            cuda_check(cudaMemcpyAsync(scores.data(),scores_.get(),scores.size()*sizeof(unsigned),
                                       cudaMemcpyDeviceToHost,stream_));
            cuda_check(cudaStreamSynchronize(stream_));
        }
        std::vector<int> order(pages_.size());
        std::iota(order.begin(), order.end(), 0);
        const int limit = std::min<int>(slots_,int(order.size()));
        auto priority = [&](int a, int b) {
            if (scores[a] != scores[b])
                return scores[a] > scores[b];
            if ((pages_[a] >= 0) != (pages_[b] >= 0))
                return pages_[a] >= 0;
            return a < b;
        };
        std::partial_sort(order.begin(), order.begin()+limit, order.end(), priority);
        std::vector<bool> keep(pages_.size());
        for (int i = 0; i < limit && scores[order[i]]; ++i)
            keep[order[i]] = true;
        std::vector<int> free;
        for (int slot = 0; slot < slots_; ++slot) {
            const auto page = slot_page_[slot];
            if (page >= 0 && !keep[page]) {
                batch_.push_back({page,slot});
                pages_[page] = slot_page_[slot] = -1;
            }
            if (slot_page_[slot] < 0)
                free.push_back(slot);
        }
        transfer(state.packed_moments,false);
        for (int i = 0; i < limit && keep[order[i]]; ++i) {
            const auto page = order[i];
            if (pages_[page] < 0) {
                const auto slot = free.back();
                free.pop_back();
                pages_[page] = slot;
                slot_page_[slot] = page;
                batch_.push_back({page,slot});
            }
        }
        transfer(state.packed_moments,true);
        cuda_check(cudaMemcpyAsync(mapping_.get(),pages_.data(),pages_.size()*sizeof(int),
                                   cudaMemcpyHostToDevice,stream_));
        cuda_check(cudaEventRecord(done_,stream_));
        cuda_check(cudaStreamWaitEvent(nullptr,done_,0));
        window_ = window;
    }
    state.cached_moments = moments_.get();
    state.moment_pages = mapping_.get();
    state.moment_stride = slots_*adam_page_rows;
}
}
