#pragma once

#include "capture/dataset.hpp"
#include "capture/frame_masks.hpp"
#include "capture/livewire/livewire.hpp"
#include "preview.hpp"
#include "process.hpp"

#include <atomic>
#include <functional>
#include <future>

namespace blitz::desktop {

class MaskEditor {
public:
    struct SamSettings { std::filesystem::path model, python; };
    MaskEditor(std::filesystem::path manifest, std::filesystem::path folder, ID3D11Device* device,
               std::filesystem::path cli, std::function<SamSettings()> choose_sam);
    ~MaskEditor();
    void draw(ID3D11Device* device, bool training);
    bool open() const { return open_; }
    bool dirty() const { return mask_.dirty(); }
    bool busy() const { return propagation_.valid() || sam_process_.running() || propagation_process_.running(); }

private:
    void load(ID3D11Device* device, int view);
    void refresh(ID3D11Device* device);
    void save();
    void propagate();
    void canvas();
    void trace_edge(MaskPoint point);
    void start_sam();
    void finish_sam(ID3D11Device* device);
    void clear_sam_output();

    struct SamPoint { MaskPoint location; bool foreground; };
    std::filesystem::path folder_, cli_, sam_output_;
    std::function<SamSettings()> choose_sam_;
    SamSettings sam_;
    std::vector<SamPoint> sam_points_;
    Process sam_process_;
    Process propagation_process_;
    bool invert_sam_{}, sam_cancelled_{}, motion_propagation_{};
    Dataset capture_;
    FrameMask mask_;
    Livewire livewire_;
    Preview preview_;
    std::vector<std::uint8_t> rgb_, lens_;
    std::vector<MaskPoint> points_, edge_preview_;
    std::vector<int> edge_grid_;
    int edge_x_ = -1, edge_y_ = -1;
    std::string message_;
    int view_{}, tool_{}, scope_{}, following_ = 10, range_first_{}, range_last_{};
    float radius_ = 30.f;
    bool open_ = true, drawing_{}, replace_existing_{}, preview_dirty_{};
    std::size_t propagation_total_{};
    std::atomic<std::size_t> propagation_done_{};
    std::atomic<bool> cancel_propagation_{};
    std::future<std::string> propagation_;
};

} // namespace blitz::desktop
