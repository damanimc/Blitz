#include "mask_editor.hpp"
#include "theme.hpp"
#include "imgui.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;
constexpr ImU32 brush_color = IM_COL32(255,143,102,230);
constexpr ImU32 keep_color = IM_COL32(93,218,166,230);
}

MaskEditor::MaskEditor(fs::path manifest, fs::path folder, ID3D11Device* device,
                       fs::path cli, std::function<SamSettings()> choose_sam)
    : folder_(std::move(folder)), cli_(std::move(cli)), choose_sam_(std::move(choose_sam)),
      capture_(load_capture_views(fs::absolute(manifest))) {
    const auto first = std::find_if(capture_.views.begin(),capture_.views.end(),
                                     [](const View& view) { return !view.held_out; });
    load(device,int(first-capture_.views.begin()));
    range_last_ = int(capture_.views.size()-1);
}

MaskEditor::~MaskEditor() {
    cancel_propagation_ = true;
    sam_process_.stop();
    propagation_process_.stop();
    clear_sam_output();
}

void MaskEditor::clear_sam_output() {
    if (!sam_output_.empty()) {
        std::error_code ignored;
        fs::remove(sam_output_,ignored);
        sam_output_.clear();
    }
}

void MaskEditor::start_sam() {
    const auto& view = capture_.views[view_];
    std::vector<std::wstring> points;
    for (const auto& point : sam_points_) {
        const int x = std::min(int(point.location.x),view.camera.width-1);
        const int y = std::min(int(point.location.y),view.camera.height-1);
        points.insert(points.end(),{L"--point",std::to_wstring(x)+L","+std::to_wstring(y)+
                                    (point.foreground ? L",1" : L",0")});
    }
    wchar_t pending[MAX_PATH];
    if (!GetTempFileNameW(fs::temp_directory_path().c_str(),L"sam",0,pending))
        throw std::runtime_error("Unable to reserve a SAM mask output");
    sam_output_ = pending;
    std::vector<std::wstring> args{L"segment-image",view.image_path.wstring(),sam_.model.wstring(),
                                   sam_output_.wstring(),L"--python",sam_.python.wstring(),
                                   L"--format",L"ppm",L"--invert",invert_sam_ ? L"1" : L"0"};
    args.insert(args.end(),points.begin(),points.end());
    sam_cancelled_ = false;
    if (!sam_process_.start(cli_,args)) {
        clear_sam_output();
        throw std::runtime_error(sam_process_.log());
    }
    message_ = "Generating SAM mask...";
}

void MaskEditor::finish_sam(ID3D11Device* device) {
    try {
        if (sam_cancelled_) {
            message_ = "SAM cancelled.";
        } else if (sam_process_.exit_code() != 0) {
            message_ = sam_process_.log().empty() ? "SAM failed." : sam_process_.log();
        } else {
            mask_.replace(read_frame_mask(capture_.views[view_],sam_output_));
            refresh(device);
            message_ = "SAM mask ready. Review and save to use it for training.";
        }
    } catch (const std::exception& error) {
        message_ = error.what();
    }
    clear_sam_output();
}

void MaskEditor::load(ID3D11Device* device, int selected) {
    auto& view = capture_.views.at(selected);
    if (!view.camera.width)
        probe_view_image(view);
    const auto path = frame_mask_path(folder_,view.image_path);
    auto pixels = read_frame_mask(view,fs::is_regular_file(path) ? path : fs::path{});
    auto rgb = read_rgb(view);
    auto lens = read_frame_mask(view,view.validity_mask);
    mask_.open(view.camera.width,view.camera.height,std::move(pixels));
    rgb_ = std::move(rgb);
    lens_ = std::move(lens);
    view_ = selected;
    points_.clear();
    sam_points_.clear();
    livewire_.clear();
    drawing_ = false;
    message_.clear();
    refresh(device);
}

void MaskEditor::refresh(ID3D11Device* device) {
    const auto& camera = capture_.views[view_].camera;
    const auto scale = std::min(1.f,1536.f/std::max(camera.width,camera.height));
    const int width = std::max(1,int(camera.width*scale)), height = std::max(1,int(camera.height*scale));
    std::vector<unsigned char> rgba(std::size_t(width)*height*4);
    const auto& pixels = mask_.pixels();
    for (int y = 0; y < height; ++y) {
        const auto row = std::size_t(y*camera.height/height)*camera.width;
        for (int x = 0; x < width; ++x) {
            const auto i = row+x*camera.width/width;
            const auto out = (std::size_t(y)*width+x)*4;
            const auto* rgb = rgb_.data()+3*i;
            const bool invalid = !lens_.empty() && !lens_[i];
            const bool painted = !pixels[i];
            rgba[out] = invalid ? rgb[0]/3 : painted ? (rgb[0]+255)/2 : rgb[0];
            rgba[out+1] = invalid || painted ? rgb[1]/2 : rgb[1];
            rgba[out+2] = invalid || painted ? rgb[2]/2 : rgb[2];
            rgba[out+3] = 255;
        }
    }
    if (!preview_.load_rgba(device,width,height,rgba))
        throw std::runtime_error("Unable to display the edited frame");
    preview_dirty_ = false;
}

void MaskEditor::save() {
    const auto& view = capture_.views[view_];
    if (view.held_out)
        throw std::runtime_error("Select a training view to edit");
    save_frame_mask(folder_,view,mask_.pixels());
    mask_.mark_saved();
    message_ = "Mask saved.";
}

void MaskEditor::propagate() {
    save();
    const auto& reference = capture_.views[view_];
    // Studio's same-camera propagation scopes use the source, a selected
    // view range or the whole camera. Order subsequent views by clip time.
    std::vector<View> targets;
    for (int index = 0; index < int(capture_.views.size()); ++index) {
        const auto& candidate = capture_.views[index];
        if (index == view_ || candidate.held_out || (scope_ == 0 && candidate.time <= reference.time) ||
            (scope_ == 1 && (index < range_first_ || index > range_last_)))
            continue;
        const auto& a = reference.camera;
        const auto& b = candidate.camera;
        if (a.fx == b.fx && a.fy == b.fy && a.cx == b.cx && a.cy == b.cy &&
            std::equal(std::begin(a.world_to_camera),std::end(a.world_to_camera),std::begin(b.world_to_camera)))
            targets.push_back(candidate);
    }
    if (scope_ == 0) {
        std::stable_sort(targets.begin(),targets.end(),[](const View& a,const View& b) { return a.time < b.time; });
        targets.resize(std::min(targets.size(),std::size_t(std::max(1,following_))));
    }
    if (targets.empty()) {
        message_ = "No eligible views of this camera.";
        return;
    }

    if (motion_propagation_) {
        if (scope_ != 0)
            throw std::runtime_error("Motion propagation supports following frames in time order");
        std::vector<std::wstring> args{L"propagate-mask",reference.image_path.wstring(),
                                       frame_mask_path(folder_,reference.image_path).wstring()};
        for (const auto& target : targets) {
            const auto output = frame_mask_path(folder_,target.image_path);
            if (!replace_existing_ && fs::is_regular_file(output))
                throw std::runtime_error("A target mask already exists. Enable replacement to propagate motion.");
            args.insert(args.end(),{target.image_path.wstring(),output.wstring()});
        }
        if (!propagation_process_.start(cli_,args))
            throw std::runtime_error(propagation_process_.log());
        message_ = "Propagating mask with optical flow...";
        return;
    }
    const auto width = reference.camera.width, height = reference.camera.height;
    cancel_propagation_ = false;
    propagation_done_ = 0;
    propagation_total_ = targets.size();
    message_.clear();
    propagation_ = std::async(std::launch::async,[this,targets = std::move(targets),width,height,
                                                 pixels = mask_.pixels(),replace = replace_existing_] () mutable {
        unsigned saved{}, skipped{}, failed{};
        std::string first_error;
        for (auto& target : targets) {
            if (cancel_propagation_)
                break;
            try {
                if (!replace && fs::is_regular_file(frame_mask_path(folder_,target.image_path))) {
                    ++skipped;
                } else {
                    if (!target.camera.width)
                        probe_view_image(target);
                    if (width != target.camera.width || height != target.camera.height)
                        throw std::runtime_error("Frame sizes differ");
                    save_frame_mask(folder_,target,pixels);
                    ++saved;
                }
            } catch (const std::exception& error) {
                ++failed;
                if (first_error.empty())
                    first_error = error.what();
            }
            ++propagation_done_;
        }
        auto result = std::string(cancel_propagation_ && propagation_done_ < targets.size() ? "Cancelled. " : "") +
                      std::to_string(saved) + " saved. " + std::to_string(skipped) + " skipped.";
        if (failed)
            result += " " + std::to_string(failed) + " failed. " + first_error;
        return result;
    });
}

void MaskEditor::trace_edge(MaskPoint point) {
    int x{}, y{};
    livewire_.to_grid(point.x,point.y,x,y);
    if (x == edge_x_ && y == edge_y_)
        return;
    edge_x_ = x;
    edge_y_ = y;
    edge_preview_.clear();
    if (livewire_.path_to(x,y,edge_grid_)) {
        edge_preview_.reserve(edge_grid_.size()/2);
        for (std::size_t i = 2; i < edge_grid_.size(); i += 2) {
            MaskPoint next{};
            livewire_.to_frame(edge_grid_[i],edge_grid_[i+1],next.x,next.y);
            edge_preview_.push_back(next);
        }
    }
}

void MaskEditor::canvas() {
    const auto& camera = capture_.views[view_].camera;
    const auto available = ImGui::GetContentRegionAvail();
    if (!preview_.image || available.x < 8 || available.y < 8)
        return;
    const auto scale = std::min(available.x/camera.width,available.y/camera.height);
    const ImVec2 size(camera.width*scale,camera.height*scale);
    ImGui::Image(ImTextureRef(reinterpret_cast<ImTextureID>(preview_.image.Get())),size);
    if (capture_.views[view_].held_out || busy())
        return;
    const auto frame = ImGui::GetItemRectMin();
    const auto cursor = ImGui::GetMousePos();
    const bool hovered = ImGui::IsItemHovered();
    const MaskPoint point{std::clamp((cursor.x-frame.x)/scale,0.f,float(camera.width)),
                          std::clamp((cursor.y-frame.y)/scale,0.f,float(camera.height))};
    const auto screen = [&](MaskPoint p) { return ImVec2(frame.x+p.x*scale,frame.y+p.y*scale); };
    auto* draw = ImGui::GetWindowDrawList();
    const auto color = tool_ == 1 ? keep_color : brush_color;

    if (tool_ == 6) {
        if (hovered && sam_points_.size() < 64) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left))
                sam_points_.push_back({point,true});
            else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right))
                sam_points_.push_back({point,false});
        }
        for (const auto& prompt : sam_points_) {
            draw->AddCircleFilled(screen(prompt.location),5.f,prompt.foreground ? keep_color : brush_color);
            draw->AddCircle(screen(prompt.location),5.f,IM_COL32_WHITE);
        }
        return;
    }

    if (tool_ == 5) {
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (!livewire_.ready())
                livewire_.build(rgb_.data(),camera.width,camera.height,1024);
            int x{}, y{};
            livewire_.to_grid(point.x,point.y,x,y);
            if (points_.empty()) {
                MaskPoint anchor{};
                livewire_.to_frame(x,y,anchor.x,anchor.y);
                points_.push_back(anchor);
            } else {
                trace_edge(point);
                points_.insert(points_.end(),edge_preview_.begin(),edge_preview_.end());
            }
            livewire_.set_anchor(x,y);
            edge_x_ = edge_y_ = -1;
        }
        if (!points_.empty() && hovered) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && points_.size() >= 3) {
                trace_edge(points_.front());
                points_.insert(points_.end(),edge_preview_.begin(),edge_preview_.end());
                mask_.paint(MaskShape::polygon,points_,0.f,false);
                points_.clear();
                preview_dirty_ = true;
            } else {
                trace_edge(point);
                auto previous = points_.back();
                for (const auto p : edge_preview_) {
                    draw->AddLine(screen(previous),screen(p),keep_color,2.f);
                    previous = p;
                }
            }
        }
        for (std::size_t i = 1; i < points_.size(); ++i)
            draw->AddLine(screen(points_[i-1]),screen(points_[i]),color,2.f);
        return;
    }

    if (tool_ == 4) {
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            points_.push_back(point);
        for (std::size_t i = 1; i < points_.size(); ++i)
            draw->AddLine(screen(points_[i-1]),screen(points_[i]),color,2.f);
        if (!points_.empty() && hovered)
            draw->AddLine(screen(points_.back()),cursor,color,2.f);
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && points_.size() >= 3) {
            mask_.paint(MaskShape::polygon,points_,0.f,false);
            points_.clear();
            preview_dirty_ = true;
        }
        return;
    }

    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        drawing_ = true;
        points_.assign(1,point);
    }
    if (tool_ < 2 && hovered)
        draw->AddCircle(cursor,radius_*scale,color);
    if (!drawing_)
        return;
    if (tool_ < 2) {
        const auto delta = MaskPoint{points_.back().x-point.x,points_.back().y-point.y};
        if (delta.x*delta.x+delta.y*delta.y >= 1.f)
            points_.push_back(point);
        for (std::size_t i = 1; i < points_.size(); ++i)
            draw->AddLine(screen(points_[i-1]),screen(points_[i]),color,2.f);
    } else {
        const auto a = screen({std::min(points_.front().x,point.x),std::min(points_.front().y,point.y)});
        const auto b = screen({std::max(points_.front().x,point.x),std::max(points_.front().y,point.y)});
        if (tool_ == 2)
            draw->AddRect(a,b,color);
        else
            draw->AddEllipse(ImVec2((a.x+b.x)*.5f,(a.y+b.y)*.5f),ImVec2((b.x-a.x)*.5f,(b.y-a.y)*.5f),color);
    }
    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        points_.push_back(point);
        const auto shape = tool_ < 2 ? MaskShape::brush : tool_ == 2 ? MaskShape::rectangle : MaskShape::ellipse;
        mask_.paint(shape,points_,radius_,tool_ == 1);
        points_.clear();
        drawing_ = false;
        preview_dirty_ = true;
    }
}

void MaskEditor::draw(ID3D11Device* device, bool training) {
    if (!open_)
        return;
    if (sam_process_.poll())
        finish_sam(device);
    if (propagation_process_.poll())
        message_ = propagation_process_.exit_code() ? propagation_process_.log() : "Motion masks saved.";
    if (propagation_.valid() && propagation_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            message_ = propagation_.get();
        } catch (const std::exception& error) {
            message_ = error.what();
        }
    }
    ImGui::SetNextWindowSize(ImVec2(945,710),ImGuiCond_FirstUseEver);
    const bool visible = ImGui::Begin("Training masks",&open_);
    if (!open_ && (dirty() || busy())) {
        open_ = true;
        message_ = busy() ? "Cancel or finish the mask operation before closing." :
                            "Save or discard the edit before closing.";
    }
    if (visible) {
        const auto attempt = [&](auto&& action) {
            try {
                action();
            } catch (const std::exception& error) {
                message_ = error.what();
            }
        };
        try {
            if (ImGui::IsWindowFocused() && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                drawing_ = false;
                points_.clear();
            }
            ImGui::BeginDisabled(busy());
            auto selected = view_;
            ImGui::BeginDisabled(dirty() || drawing_ || !points_.empty());
            theme::numeric_int("Frame", selected, 0, int(capture_.views.size()-1));
            ImGui::EndDisabled();
            if (selected != view_)
                attempt([&] { load(device,selected); });
            const auto& view = capture_.views[view_];
            ImGui::TextUnformatted(view.image_path.filename().u8string().c_str());
            if (view.held_out)
                ImGui::TextUnformatted("Held-out view");
            ImGui::BeginDisabled(view.held_out || drawing_);
            if (ImGui::Combo("Tool",&tool_,"Brush\0Eraser\0Rectangle\0Ellipse\0Polygon\0Edge path\0SAM prompts\0"))
                points_.clear();
            if (tool_ < 2)
                theme::numeric_float("Brush radius", radius_, 2.f, 256.f, "%.0f px", 0, "%.0f");
            else if (tool_ == 4)
                ImGui::TextUnformatted("Click to place vertices. Right-click to close the polygon.");
            else if (tool_ == 5)
                ImGui::TextUnformatted("Click edge anchors. Right-click to close along the edge.");
            if (tool_ == 6) {
                ImGui::TextUnformatted("Left-click foreground. Right-click background.");
                if (theme::button(sam_.model.empty() ? "Set up SAM" : "Change SAM model"))
                    attempt([&] {
                        auto selected_sam = choose_sam_();
                        if (!selected_sam.model.empty() && !selected_sam.python.empty())
                            sam_ = std::move(selected_sam);
                    });
                ImGui::SameLine();
                const auto has_foreground = std::any_of(sam_points_.begin(),sam_points_.end(),
                                                        [](const SamPoint& point) { return point.foreground; });
                ImGui::BeginDisabled(training || !has_foreground || sam_.model.empty());
                if (theme::button("Generate SAM mask"))
                    attempt([&] { start_sam(); });
                ImGui::EndDisabled();
                ImGui::SameLine();
                if (theme::button("Clear prompts"))
                    sam_points_.clear();
                ImGui::Checkbox("Mask out prompted subject",&invert_sam_);
            }
            ImGui::BeginDisabled(!mask_.can_undo());
            if (theme::button("Undo"))
                attempt([&] { mask_.undo(); refresh(device); });
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!mask_.can_redo());
            if (theme::button("Redo"))
                attempt([&] { mask_.redo(); refresh(device); });
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (theme::button("Clear mask"))
                attempt([&] {
                    mask_.replace(std::vector<std::uint8_t>(mask_.pixels().size(),255));
                    refresh(device);
                });
            ImGui::SameLine();
            ImGui::BeginDisabled(!dirty());
            if (theme::button("Discard edit"))
                attempt([&] { load(device,view_); });
            ImGui::EndDisabled();
            ImGui::BeginDisabled(training || !points_.empty());
            if (theme::button("Save mask"))
                attempt([&] { save(); });
            ImGui::SameLine();
            if (theme::button("Save and propagate"))
                attempt([&] { propagate(); });
            ImGui::Combo("Propagation",&scope_,"Following frames\0View range\0Entire camera\0");
            if (scope_ == 0) {
                ImGui::SetNextItemWidth(120.f);
                ImGui::InputInt("Following frames",&following_);
            } else if (scope_ == 1) {
                theme::numeric_int("First view", range_first_, 0, range_last_);
                theme::numeric_int("Last view", range_last_, range_first_, int(capture_.views.size()-1));
            }
            ImGui::Checkbox("Replace existing edits when propagating",&replace_existing_);
            ImGui::Checkbox("Follow image motion (optical flow)",&motion_propagation_);
            ImGui::EndDisabled();
            ImGui::EndDisabled();
            ImGui::EndDisabled();
            if (sam_process_.running()) {
                ImGui::BeginDisabled(sam_cancelled_);
                if (theme::button("Cancel SAM")) {
                    sam_cancelled_ = true;
                    sam_process_.stop();
                }
                ImGui::EndDisabled();
            }
            if (propagation_process_.running()) {
                if (theme::button("Cancel motion propagation"))
                    propagation_process_.stop();
            }
            if (propagation_.valid()) {
                ImGui::ProgressBar(float(propagation_done_.load())/float(propagation_total_),ImVec2(-1,0));
                if (theme::button("Cancel propagation"))
                    cancel_propagation_ = true;
            }
            if (training)
                ImGui::TextUnformatted("Finish training before saving masks.");
            if (dirty())
                ImGui::TextUnformatted("Unsaved edit");
            if (!message_.empty())
                ImGui::TextWrapped("%s",message_.c_str());
            if (preview_dirty_)
                refresh(device);
            canvas();
        } catch (const std::exception& error) {
            message_ = error.what();
        }
    }
    ImGui::End();
}

} // namespace blitz::desktop
