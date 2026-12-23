#include "training/target_cache.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace blitz {

struct TargetCache::Decoder {
    using Job = std::packaged_task<std::vector<std::uint8_t>()>;

    explicit Decoder(std::size_t concurrency) {
        workers.reserve(concurrency);
        for (std::size_t i = 0; i < concurrency; ++i) {
            try {
                workers.emplace_back([this] { work(); });
            } catch (const std::system_error&) {
                break;
            }
        }
    }

    ~Decoder() {
        {
            std::lock_guard guard(mutex);
            stop = true;
            jobs.clear();
        }
        ready.notify_all();
        for (auto& worker : workers)
            worker.join();
    }

    std::future<std::vector<std::uint8_t>> submit(const View& view) {
        if (workers.empty())
            return {};
        Job job([source = &view] { return read_training_rgb(*source); });
        auto result = job.get_future();
        {
            std::lock_guard guard(mutex);
            jobs.emplace_back(std::move(job));
        }
        ready.notify_one();
        return result;
    }

private:
    void work() {
        while (true) {
            Job job;
            {
                std::unique_lock guard(mutex);
                ready.wait(guard,[&] { return stop || !jobs.empty(); });
                if (stop)
                    return;
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    }

    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Job> jobs;
    std::vector<std::thread> workers;
    bool stop = false;
};

TargetCache::TargetCache(const std::vector<const View*>& views) {
    constexpr std::size_t mib = 1024*1024;
    std::size_t decoded_bytes = 0;
    for (const auto* view : views) {
        const auto view_bytes = std::size_t(view->camera.width)*view->camera.height*3;
        decoded_bytes += view_bytes;
        max_view_bytes_ = std::max(max_view_bytes_, view_bytes);
    }
    std::size_t free_bytes{}, total_bytes{};
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
        budget_ = std::min(decoded_bytes, std::max(budget_, free_bytes/10));
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (decoded_bytes > budget_ && GlobalMemoryStatusEx(&memory)) {
        constexpr std::uint64_t headroom = 8ull * 1024 * 1024 * 1024;
        std::uint64_t avail_cap = memory.ullAvailPhys > headroom
            ? std::min<std::uint64_t>(memory.ullAvailPhys / 4, memory.ullAvailPhys - headroom)
            : 0;
        if (const char* env_mib = std::getenv("BLITZ_HOST_IMAGE_CACHE_MIB")) {
            const long long mib_val = std::atoll(env_mib);
            if (mib_val >= 0)
                avail_cap = std::uint64_t(mib_val) * mib;
        } else if (memory.ullAvailPhys < 24ull * 1024 * 1024 * 1024) {
            avail_cap = std::min<std::uint64_t>(avail_cap, 2048ull * mib);
        }
        host_budget_ = std::size_t(std::min<std::uint64_t>(avail_cap, decoded_bytes - budget_));
    }
    if (std::any_of(views.begin(),views.end(),[](const View* view) {
            return view->rgb.empty() || view->training_colors != nullptr;
        })) {
        const std::size_t hw = std::thread::hardware_concurrency();
        const std::size_t workers = decoded_bytes > budget_
            ? std::clamp<std::size_t>(hw / 2u, 4u, 16u)
            : std::clamp<std::size_t>(hw / 3u, 3u, 8u);
        lookahead_ = std::clamp<std::size_t>(workers, 6u, 12u);
        max_pending_ = lookahead_ * 3;
        prefetch_budget_ = std::max(3 * max_view_bytes_,
                                    std::clamp<std::size_t>(max_view_bytes_ * max_pending_, 128 * mib, 512 * mib));
        pending_.reserve(max_pending_);
        decoder_ = std::make_unique<Decoder>(workers);
    }
}

TargetCache::~TargetCache() {
    decoder_.reset();
    for (auto& slot : upload_slots_) {
        if (slot.busy && slot.uploaded)
            cudaEventSynchronize(slot.uploaded);
        if (slot.uploaded)
            cudaEventDestroy(slot.uploaded);
        if (slot.pinned)
            cudaFreeHost(slot.pinned);
    }
    if (h2d_stream_)
        cudaStreamSynchronize(h2d_stream_);
    for (auto& slot : neighbor_slots_) {
        if (slot.busy && slot.compute_done)
            cudaEventSynchronize(slot.compute_done);
        if (slot.h2d_done)
            cudaEventDestroy(slot.h2d_done);
        if (slot.compute_done)
            cudaEventDestroy(slot.compute_done);
        if (slot.pinned)
            cudaFreeHost(slot.pinned);
    }
    if (h2d_stream_)
        cudaStreamDestroy(h2d_stream_);
}

void TargetCache::prefetch(const View& view) {
    const auto image_bytes = std::size_t(view.camera.width)*view.camera.height*3;
    if (!decoder_ || (!view.rgb.empty() && !view.training_colors) ||
        pending_bytes_ >= prefetch_budget_ || image_bytes > prefetch_budget_-pending_bytes_ ||
        pending_.size() >= max_pending_ || by_view_.count(&view) || host_by_view_.count(&view) ||
        std::any_of(pending_.begin(),pending_.end(),[&](const auto& entry) { return entry.view == &view; }))
        return;
    auto pixels = decoder_->submit(view);
    if (pixels.valid()) {
        pending_.push_back({&view,std::move(pixels),image_bytes});
        pending_bytes_ += image_bytes;
    }
}

const std::vector<std::uint8_t>* TargetCache::resolve_host_pixels(const View& view,
                                                                  std::vector<std::uint8_t>& transient,
                                                                  const View* keep1, const View* keep2) {
    if (auto cached = host_by_view_.find(&view); cached != host_by_view_.end()) {
        host_entries_.splice(host_entries_.begin(), host_entries_, cached->second);
        ++host_hits_;
        return &cached->second->pixels;
    }
    if (!view.rgb.empty() && !view.training_colors)
        return &view.rgb;

    auto pending = std::find_if(pending_.begin(),pending_.end(),
                                [&](const auto& entry) { return entry.view == &view; });
    const auto started = std::chrono::steady_clock::now();
    if (pending == pending_.end()) {
        transient = read_training_rgb(view);
    } else {
        transient = pending->pixels.get();
        pending_bytes_ -= pending->bytes;
        pending_.erase(pending);
        ++prefetched_reads_;
    }
    decode_wait_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    ++decoded_reads_;

    const auto size = transient.size();
    if (host_budget_ > 0 && (decoded_reads_ & 31u) == 0) {
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        constexpr std::uint64_t low_ram_floor = 4ull * 1024 * 1024 * 1024;
        if (GlobalMemoryStatusEx(&memory) && memory.ullAvailPhys < low_ram_floor) {
            const std::size_t target = host_bytes_ / 2;
            while (!host_entries_.empty() && host_bytes_ > target) {
                auto oldest = std::prev(host_entries_.end());
                while ((oldest->view == keep1 || oldest->view == keep2) && oldest != host_entries_.begin())
                    --oldest;
                if (oldest->view == keep1 || oldest->view == keep2)
                    break;
                host_bytes_ -= oldest->pixels.size();
                host_by_view_.erase(oldest->view);
                host_entries_.erase(oldest);
            }
            host_budget_ = std::min(host_budget_, host_bytes_);
        }
    }
    if (size > 0 && size <= host_budget_) {
        while (!host_entries_.empty() && host_bytes_ + size > host_budget_) {
            auto oldest = std::prev(host_entries_.end());
            while ((oldest->view == keep1 || oldest->view == keep2) && oldest != host_entries_.begin())
                --oldest;
            if (oldest->view == keep1 || oldest->view == keep2)
                break;
            host_bytes_ -= oldest->pixels.size();
            host_by_view_.erase(oldest->view);
            host_entries_.erase(oldest);
        }
        if (size <= host_budget_ - host_bytes_) {
            host_bytes_ += size;
            host_entries_.push_front({&view, std::move(transient)});
            host_by_view_.emplace(&view, host_entries_.begin());
            return &host_entries_.front().pixels;
        }
    }
    return &transient;
}

const unsigned char* TargetCache::get(const View& view, const View* keep, const View* keep2) {
    if (auto found = by_view_.find(&view); found != by_view_.end()) {
        entries_.splice(entries_.begin(), entries_, found->second);
        return found->second->pixels.get();
    }
    std::vector<std::uint8_t> transient;
    const auto* pixels = resolve_host_pixels(view, transient, keep, keep2);
    const auto size = pixels->size();
    DeviceBuffer<unsigned char> storage(0);
    while (!entries_.empty() && bytes_+size > budget_) {
        auto oldest = std::prev(entries_.end());
        while ((oldest->view == keep || oldest->view == keep2) && oldest != entries_.begin())
            --oldest;
        if (oldest->view == keep || oldest->view == keep2)
            break;
        if (!storage.get() && oldest->bytes == size)
            storage = std::move(oldest->pixels);
        bytes_ -= oldest->bytes;
        by_view_.erase(oldest->view);
        entries_.erase(oldest);
    }
    if (!storage.get())
        storage = DeviceBuffer<unsigned char>(size);
    if (size) {
        auto& slot = upload_slots_[upload_cursor_++ % upload_slots_.size()];
        if (slot.busy) {
            cuda_check(cudaEventSynchronize(slot.uploaded));
            slot.busy = false;
        }
        if (slot.capacity < size) {
            if (slot.pinned) {
                cudaFreeHost(slot.pinned);
                slot.pinned = nullptr;
                slot.capacity = 0;
            }
            const auto alloc = std::max(size, max_view_bytes_);
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&slot.pinned), alloc, cudaHostAllocDefault));
            slot.capacity = alloc;
        }
        if (!slot.uploaded)
            cuda_check(cudaEventCreateWithFlags(&slot.uploaded, cudaEventDisableTiming));
        std::memcpy(slot.pinned, pixels->data(), size);
        cuda_check(cudaMemcpyAsync(storage.get(), slot.pinned, size, cudaMemcpyHostToDevice, nullptr));
        cuda_check(cudaEventRecord(slot.uploaded, nullptr));
        slot.busy = true;
    }
    entries_.push_front({&view,std::move(storage),size});
    auto& entry = entries_.front();
    bytes_ += size;
    by_view_.emplace(&view, entries_.begin());
    return entry.pixels.get();
}

const unsigned char* TargetCache::stage_neighbor_one(const View* view, const View* keep1, const View* keep2) {
    if (!view)
        return nullptr;
    if (auto found = by_view_.find(view); found != by_view_.end()) {
        entries_.splice(entries_.begin(), entries_, found->second);
        return found->second->pixels.get();
    }
    std::vector<std::uint8_t> transient;
    const auto* pixels = resolve_host_pixels(*view, transient, keep1, keep2);
    const auto size = pixels->size();
    if (!size)
        return nullptr;
    if (!h2d_stream_)
        cuda_check(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking));
    const std::size_t slot_idx = neighbor_cursor_++ % neighbor_slots_.size();
    auto& slot = neighbor_slots_[slot_idx];
    if (slot.busy) {
        cuda_check(cudaEventSynchronize(slot.compute_done));
        slot.busy = false;
    }
    if (slot.capacity < size) {
        if (slot.pinned) {
            cudaFreeHost(slot.pinned);
            slot.pinned = nullptr;
            slot.capacity = 0;
        }
        const auto alloc = std::max(size, max_view_bytes_);
        slot.device = DeviceBuffer<unsigned char>(alloc);
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&slot.pinned), alloc, cudaHostAllocDefault));
        slot.capacity = alloc;
    }
    if (!slot.h2d_done)
        cuda_check(cudaEventCreateWithFlags(&slot.h2d_done, cudaEventDisableTiming));
    if (!slot.compute_done)
        cuda_check(cudaEventCreateWithFlags(&slot.compute_done, cudaEventDisableTiming));
    std::memcpy(slot.pinned, pixels->data(), size);
    cuda_check(cudaMemcpyAsync(slot.device.get(), slot.pinned, size, cudaMemcpyHostToDevice, h2d_stream_));
    cuda_check(cudaEventRecord(slot.h2d_done, h2d_stream_));
    staged_slots_[staged_count_++] = slot_idx;
    return slot.device.get();
}

NeighborTargets TargetCache::stage_neighbors(const View* previous, const View* following, const View* keep) {
    if (staged_count_ > 0) {
        wait_neighbors();
        record_neighbors_used();
    }
    const unsigned char* prev_ptr = stage_neighbor_one(previous, keep, following);
    const unsigned char* next_ptr = (following && following == previous)
        ? prev_ptr
        : stage_neighbor_one(following, keep, previous);
    return {prev_ptr, next_ptr};
}

void TargetCache::wait_neighbors() {
    for (std::size_t i = 0; i < staged_count_; ++i) {
        auto& slot = neighbor_slots_[staged_slots_[i]];
        cuda_check(cudaStreamWaitEvent(nullptr, slot.h2d_done, 0));
    }
}

void TargetCache::record_neighbors_used() {
    for (std::size_t i = 0; i < staged_count_; ++i) {
        auto& slot = neighbor_slots_[staged_slots_[i]];
        cuda_check(cudaEventRecord(slot.compute_done, nullptr));
        slot.busy = true;
    }
    staged_count_ = 0;
}

}
