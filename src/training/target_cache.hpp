#pragma once

#include "capture/dataset.hpp"
#include "cuda/buffer.hpp"
#include "cuda/target.hpp"
#include <array>
#include <future>
#include <list>
#include <memory>
#include <unordered_map>

namespace blitz {

class TargetCache {
public:
    explicit TargetCache(const std::vector<const View*>& views);
    ~TargetCache();

    std::size_t lookahead() const { return lookahead_; }

    void prefetch(const View& view);
    const unsigned char* get(const View& view, const View* keep = nullptr, const View* keep2 = nullptr);
    NeighborTargets stage_neighbors(const View* previous, const View* following, const View* keep = nullptr);
    void wait_neighbors();
    void record_neighbors_used();
    std::size_t decoded_reads() const { return decoded_reads_; }
    std::size_t prefetched_reads() const { return prefetched_reads_; }
    std::size_t host_hits() const { return host_hits_; }
    double decode_wait_seconds() const { return decode_wait_seconds_; }

private:
    struct Decoder;
    struct Entry {
        const View* view;
        DeviceBuffer<unsigned char> pixels;
        std::size_t bytes;
    };
    struct HostEntry {
        const View* view;
        std::vector<std::uint8_t> pixels;
    };
    struct Pending {
        const View* view;
        std::future<std::vector<std::uint8_t>> pixels;
        std::size_t bytes;
    };
    struct UploadSlot {
        unsigned char* pinned{};
        std::size_t capacity{};
        cudaEvent_t uploaded{};
        bool busy{};
    };
    struct NeighborSlot {
        unsigned char* pinned{};
        std::size_t capacity{};
        DeviceBuffer<unsigned char> device{0};
        cudaEvent_t h2d_done{};
        cudaEvent_t compute_done{};
        bool busy{};
    };
    using EntryList = std::list<Entry>;
    using HostList = std::list<HostEntry>;

    const std::vector<std::uint8_t>* resolve_host_pixels(const View& view, std::vector<std::uint8_t>& transient,
                                                         const View* keep1, const View* keep2);
    const unsigned char* stage_neighbor_one(const View* view, const View* keep1, const View* keep2);

    std::unique_ptr<Decoder> decoder_;
    std::vector<Pending> pending_;
    std::size_t budget_ = 256*1024*1024;
    std::size_t max_view_bytes_{}, prefetch_budget_ = 256*1024*1024;
    std::size_t lookahead_ = 3, max_pending_ = 9, pending_bytes_{};
    std::size_t bytes_{}, host_budget_{}, host_bytes_{}, decoded_reads_{}, prefetched_reads_{}, host_hits_{};
    double decode_wait_seconds_{};
    HostList host_entries_;
    std::unordered_map<const View*,HostList::iterator> host_by_view_;
    EntryList entries_;
    std::unordered_map<const View*,EntryList::iterator> by_view_;

    static constexpr std::size_t kUploadSlots = 4;
    static constexpr std::size_t kNeighborSlots = 8;
    std::array<UploadSlot, kUploadSlots> upload_slots_{};
    std::size_t upload_cursor_{};
    cudaStream_t h2d_stream_{};
    std::array<NeighborSlot, kNeighborSlots> neighbor_slots_{};
    std::size_t neighbor_cursor_{};
    std::array<std::size_t, 2> staged_slots_{};
    std::size_t staged_count_{};
};

}
