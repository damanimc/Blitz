// Minimal row-parallel loop helper for Blitz capture utilities.
#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace blitz {

template <typename Fn>
void parallel_for_rows(size_t count, Fn&& fn) {
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t workers = std::min(count, static_cast<size_t>(hw > 1 ? hw : 1));
    if (workers <= 1 || count < 64) {
        fn(size_t{0}, count);
        return;
    }
    const size_t chunk = (count + workers - 1) / workers;
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    for (size_t w = 1; w < workers; ++w) {
        const size_t begin = w * chunk;
        if (begin >= count) {
            break;
        }
        const size_t end = std::min(count, begin + chunk);
        pool.emplace_back([&, begin, end]() { fn(begin, end); });
    }
    fn(size_t{0}, std::min(count, chunk));
    for (auto& t : pool) {
        t.join();
    }
}

}  // namespace blitz
