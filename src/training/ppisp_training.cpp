#include "training/ppisp_training.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace blitz {
PpispTraining::PpispTraining(const Dataset& dataset)
    : base_(dataset.views.data()), index_(dataset.views.size(),{-1,-1}) {
    std::map<std::array<float,16>,int> rig;
    for (size_t i = 0; i < dataset.views.size(); ++i) {
        const auto& view = dataset.views[i];
        if (view.held_out)
            continue;
        const auto& c = view.camera;
        std::array<float,16> key{c.fx,c.fy,c.cx,c.cy};
        std::copy_n(c.world_to_camera,12,key.begin()+4);
        const auto camera = rig.try_emplace(key,int(rig.size())).first->second;
        index_[i] = {camera,frames_++};
    }
    cameras_ = int(rig.size());
    size_ = size_t(cameras_)*ppisp_camera_parameters + size_t(frames_)*ppisp_frame_parameters;
    values_ = DeviceBuffer<float>(size_);
    gradient_ = DeviceBuffer<float>(size_);
    first_ = DeviceBuffer<float>(size_);
    second_ = DeviceBuffer<float>(size_);

    std::vector<float> parameters(size_);
    const auto curve = parameters.size()-size_t(cameras_)*12;
    const float toe = std::log(std::expm1(.7f)), gamma = std::log(std::expm1(.9f));
    for (size_t i = curve; i < parameters.size(); i += 4) {
        parameters[i] = parameters[i+1] = toe;
        parameters[i+2] = gamma;
    }
    values_.upload(parameters.data(),parameters.size());
    first_.clear();
    second_.clear();
    std::array<float,ppisp_regularization_workspace> workspace{};
    workspace.back() = 1.f;
    workspace_.upload(workspace.data(),workspace.size());
}

PpispStep PpispTraining::view_step(const View& view) const {
    const auto key = index_.at(&view-base_);
    return {values_.get(),gradient_.get(),cameras_,frames_,key[0],key[1]};
}

PpispStep PpispTraining::begin(const View& view) const {
    const auto step = view_step(view);
    cuda_check(ppisp_regularize(step,workspace_.get(),nullptr));
    return step;
}

void PpispTraining::update(const PpispStep& state, int iteration) {
    const int step = iteration-1;
    const double factor = step < 500 ? .01+.99*step/500. : std::pow(.01,(step-500)/30000.);
    const double variance = std::sqrt(1.-std::pow(.999,iteration));
    const float scale = float(.002*factor*variance/(1.-std::pow(.9,iteration)));
    cuda_check(ppisp_adam(state,first_.get(),second_.get(),int(size_),scale,float(variance),nullptr));
}

std::array<std::vector<float>,3> PpispTraining::save() const {
    return {values_.download(),first_.download(),second_.download()};
}

void PpispTraining::restore(const std::array<std::vector<float>,3>& values) {
    values_.upload(values[0].data(),values[0].size());
    first_.upload(values[1].data(),values[1].size());
    second_.upload(values[2].data(),values[2].size());
}
}
