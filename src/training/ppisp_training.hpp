#pragma once

#include "capture/dataset.hpp"
#include "cuda/buffer.hpp"
#include "cuda/ppisp.hpp"
#include <array>

namespace blitz {
class PpispTraining {
public:
    explicit PpispTraining(const Dataset& dataset);
    PpispStep begin(const View& view) const;
    PpispStep view_step(const View& view) const;
    void update(const PpispStep& step, int iteration);
    std::array<std::vector<float>,3> save() const;
    void restore(const std::array<std::vector<float>,3>& values);
    size_t size() const { return size_; }
    int cameras() const { return cameras_; }
    int frames() const { return frames_; }

private:
    const View* const base_;
    int cameras_ = 0;
    int frames_ = 0;
    std::vector<std::array<int,2>> index_;
    size_t size_ = 0;
    DeviceBuffer<float> values_{0}, gradient_{0}, first_{0}, second_{0};
    DeviceBuffer<float> workspace_{ppisp_regularization_workspace};
};
}
