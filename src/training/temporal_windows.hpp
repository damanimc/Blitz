#pragma once

#include "capture/dataset.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <random>
#include <utility>

namespace blitz {
class TemporalWindows {
public:
    struct Window {
        std::vector<const View*> views;
        float start() const { return views.front()->time; }
        float end() const { return views.back()->time; }
    };

    TemporalWindows(const Dataset& data, int frames, bool by_capture = false)
        : base_(data.views.data()), index_(data.views.size(), -1) {
        std::vector<const View*> sorted;
        for (const auto& view : data.views)
            if (!view.held_out)
                sorted.push_back(&view);
        const auto by_time = [](const View* a, const View* b) { return a->time < b->time; };
        std::stable_sort(sorted.begin(),sorted.end(),by_time);
        if (by_capture && !sorted.empty() && sorted.front()->time < sorted.back()->time) {
            // Studio groups synchronized views by capture frame before making
            // contiguous windows. Prepared Blitz names also include a camera prefix.
            std::map<std::filesystem::path::string_type,std::vector<const View*>> groups;
            for (const auto* view : sorted) {
                auto label = captured_frame_label(*view);
                if (label.empty()) {
                    groups.clear();
                    break;
                }
                groups[std::move(label)].push_back(view);
            }
            std::vector<const std::vector<const View*>*> ordered;
            for (const auto& group : groups)
                ordered.push_back(&group.second);
            std::stable_sort(ordered.begin(),ordered.end(),[&](const auto* a,const auto* b) {
                return by_time(a->front(),b->front());
            });
            for (std::size_t frame = 0; frame < ordered.size(); ++frame) {
                if (frame%std::size_t(frames) == 0)
                    windows_.emplace_back();
                auto& views = windows_.back().views;
                const auto& group = *ordered[frame];
                views.insert(views.end(),group.begin(),group.end());
            }
            by_capture_ = !windows_.empty();
            for (auto& window : windows_)
                std::stable_sort(window.views.begin(),window.views.end(),by_time);
        }
        if (!by_capture_) {
            int timestamps = frames;
            for (const auto* view : sorted) {
                if (windows_.empty() || view->time != windows_.back().end()) {
                    if (++timestamps >= frames+1) {
                        windows_.emplace_back();
                        timestamps = 1;
                    }
                }
                windows_.back().views.push_back(view);
            }
        }
        for (int i = 0; i < int(windows_.size()); ++i)
            for (const auto* view : windows_[i].views)
                index_[view-base_] = i;
    }

    bool by_capture() const { return by_capture_; }
    std::size_t count() const { return windows_.size(); }
    int for_view(const View& view) const { return index_[&view-base_]; }
    const Window& at(int window) const { return windows_[window]; }

    void shuffle(std::vector<const View*>& destination, std::mt19937& rng) const {
        std::vector<int> order(windows_.size());
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        auto next = destination.begin();
        for (const int index : order) {
            const auto& window = windows_[index].views;
            const auto end = std::copy(window.begin(),window.end(),next);
            std::shuffle(next,end,rng);
            next = end;
        }
    }

private:
    const View* base_;
    std::vector<int> index_;
    std::vector<Window> windows_;
    bool by_capture_{};
};
}
