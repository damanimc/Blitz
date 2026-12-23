#include "capture/frame_masks.hpp"
#include "capture/dataset.hpp"
#include "capture/lens_validity.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cwctype>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace blitz {
namespace fs = std::filesystem;

fs::path frame_mask_path(const fs::path& folder, const fs::path& image) {
    if (folder.empty())
        return {};
    const auto absolute = fs::absolute(image).lexically_normal();
    const auto relative = absolute.lexically_relative(fs::absolute(folder).lexically_normal().parent_path());
    const auto identity = (relative.empty() ? absolute : relative).generic_wstring();
    std::uint64_t key = 14695981039346656037ull;
    for (const auto c : identity) {
        key ^= std::uint16_t(std::towlower(c));
        key *= 1099511628211ull;
    }
    std::wostringstream name;
    name << std::hex << std::setfill(L'0') << std::setw(16) << key << L".png";
    return folder/name.str();
}

void save_frame_mask(const fs::path& folder, const View& view, const std::vector<std::uint8_t>& pixels) {
    if (folder.empty() || view.camera.width <= 0 || view.camera.height <= 0 ||
        pixels.size() != std::size_t(view.camera.width)*view.camera.height)
        throw std::invalid_argument("Frame mask dimensions do not match the source");
    const auto path = frame_mask_path(folder,view.image_path);
    if (std::all_of(pixels.begin(),pixels.end(),[](auto pixel) { return pixel == 255; })) {
        fs::remove(path);
        return;
    }
    const auto lens = read_frame_mask(view,view.validity_mask);
    bool keeps_pixel = false;
    for (std::size_t i = 0; i < pixels.size() && !keeps_pixel; ++i)
        keeps_pixel = pixels[i] == 255 && (lens.empty() || lens[i]);
    if (!keeps_pixel)
        throw std::runtime_error("Keep at least one valid pixel in this frame");

    fs::create_directories(folder);
    wchar_t pending[MAX_PATH]{};
    if (!GetTempFileNameW(fs::absolute(folder).c_str(),L"msk",0,pending))
        throw std::runtime_error("Cannot reserve a temporary mask file in " + folder.u8string());
    const fs::path temporary(pending);
    try {
        write_validity_png(temporary,view.camera.width,view.camera.height,pixels);
        if (!MoveFileExW(pending,path.c_str(),MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Cannot save mask " + path.u8string());
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary,ignored);
        throw;
    }
}

void FrameMask::open(int width, int height, std::vector<std::uint8_t> pixels) {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384)
        throw std::invalid_argument("Invalid frame mask size");
    const auto count = std::size_t(width)*height;
    if (!pixels.empty() && pixels.size() != count)
        throw std::invalid_argument("Invalid frame mask data");
    if (pixels.empty())
        pixels.assign(count,255);
    width_ = width;
    height_ = height;
    for (auto& pixel : pixels)
        pixel = pixel ? 255 : 0;
    pixels_ = std::move(pixels);
    history_.clear();
    cursor_ = history_bytes_ = 0;
    next_ = revision_ = saved_ = 0;
}

void FrameMask::span(Edit& edit, int y, int left, int right, bool keep) {
    if (y < 0 || y >= height_)
        return;
    const auto value = std::uint8_t(keep ? 255 : 0);
    const auto start = std::uint32_t(y)*width_;
    left = std::max(0,left);
    right = std::min(width_,right);
    while (left < right) {
        if (pixels_[start+left] == value) {
            ++left;
            continue;
        }
        const auto begin = left;
        do { pixels_[start+left++] = value; }
        while (left < right && pixels_[start+left] != value);
        edit.runs.push_back({start+unsigned(begin),unsigned(left-begin),keep});
    }
}

void FrameMask::paint(MaskShape shape, const std::vector<MaskPoint>& points, float radius, bool keep) {
    if (points.empty() || pixels_.empty())
        return;
    Edit edit;
    const auto first = points.front(), last = points.back();
    if (shape == MaskShape::rectangle || shape == MaskShape::ellipse) {
        const float left = std::min(first.x,last.x), right = std::max(first.x,last.x);
        const float top = std::min(first.y,last.y), bottom = std::max(first.y,last.y);
        if (right <= left || bottom <= top)
            return;
        const auto y0 = std::max(0,int(std::ceil(top-.5f)));
        const auto y1 = std::min(height_,int(std::ceil(bottom-.5f)));
        for (int y = y0; y < y1; ++y) {
            float half = .5f*(right-left);
            if (shape == MaskShape::ellipse) {
                const float dy = (2*(y+.5f)-top-bottom)/(bottom-top);
                half *= std::sqrt(std::max(0.f,1.f-dy*dy));
            }
            const float center = .5f*(left+right);
            span(edit,y,int(std::ceil(center-half-.5f)),int(std::ceil(center+half-.5f)),keep);
        }
    } else if (shape == MaskShape::polygon) {
        if (points.size() < 3)
            return;
        const auto bounds = std::minmax_element(points.begin(),points.end(),
                                                [](auto a,auto b) { return a.y < b.y; });
        std::vector<float> edges;
        edges.reserve(points.size());
        for (int y = std::max(0,int(std::ceil(bounds.first->y-.5f)));
             y < std::min(height_,int(std::ceil(bounds.second->y-.5f))); ++y) {
            edges.clear();
            const float center = y+.5f;
            for (std::size_t i = 0, j = points.size()-1; i < points.size(); j = i++) {
                const auto a = points[j], b = points[i];
                if ((a.y > center) != (b.y > center))
                    edges.push_back(a.x+(center-a.y)*(b.x-a.x)/(b.y-a.y));
            }
            std::sort(edges.begin(),edges.end());
            for (std::size_t i = 1; i < edges.size(); i += 2)
                span(edit,y,int(std::ceil(edges[i-1]-.5f)),int(std::ceil(edges[i]-.5f)),keep);
        }
    } else {
        radius = std::max(.5f,radius);
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto a = points[i ? i-1 : 0], b = points[i];
            const auto dy = b.y-a.y, dx = b.x-a.x;
            const float length2 = dx*dx+dy*dy;
            const int y0 = std::max(0,int(std::floor(std::min(a.y,b.y)-radius)));
            const int y1 = std::min(height_,int(std::ceil(std::max(a.y,b.y)+radius)));
            const int x0 = std::max(0,int(std::floor(std::min(a.x,b.x)-radius)));
            const int x1 = std::min(width_,int(std::ceil(std::max(a.x,b.x)+radius)));
            for (int y = y0; y < y1; ++y) {
                int start = -1;
                for (int x = x0; x < x1; ++x) {
                    const auto px = x+.5f-a.x, py = y+.5f-a.y;
                    const auto t = length2 > 0.f ? std::clamp((px*dx+py*dy)/length2,0.f,1.f) : 0.f;
                    const auto distance_x = px-t*dx, distance_y = py-t*dy;
                    if (distance_x*distance_x+distance_y*distance_y <= radius*radius) {
                        if (start < 0)
                            start = x;
                    } else if (start >= 0) {
                        span(edit,y,start,x,keep);
                        start = -1;
                    }
                }
                if (start >= 0)
                    span(edit,y,start,x1,keep);
            }
        }
    }
    commit(std::move(edit));
}

void FrameMask::replace(const std::vector<std::uint8_t>& pixels) {
    if (pixels.size() != pixels_.size())
        throw std::invalid_argument("Replacement mask dimensions do not match");
    Edit edit;
    for (int y = 0; y < height_; ++y) {
        const auto* row = pixels.data()+std::size_t(y)*width_;
        int start = 0;
        while (start < width_) {
            const bool keep = row[start] != 0;
            int end = start+1;
            while (end < width_ && (row[end] != 0) == keep)
                ++end;
            span(edit,y,start,end,keep);
            start = end;
        }
    }
    commit(std::move(edit));
}

void FrameMask::commit(Edit edit) {
    if (edit.runs.empty())
        return;
    for (auto i = cursor_; i < history_.size(); ++i)
        history_bytes_ -= history_[i].runs.size()*sizeof(Run);
    history_.resize(cursor_);
    edit.before = revision_;
    revision_ = edit.after = ++next_;
    history_bytes_ += edit.runs.size()*sizeof(Run);
    history_.push_back(std::move(edit));
    while (history_.size() > 1 && (history_.size() > 64 || history_bytes_ > 32*1024*1024)) {
        history_bytes_ -= history_.front().runs.size()*sizeof(Run);
        history_.erase(history_.begin());
    }
    cursor_ = history_.size();
}

void FrameMask::replay(const Edit& edit, bool redo) {
    for (const auto& run : edit.runs)
        std::fill_n(pixels_.begin()+run.offset,run.length,std::uint8_t(run.keep == redo ? 255 : 0));
    revision_ = redo ? edit.after : edit.before;
}

void FrameMask::undo() {
    if (can_undo())
        replay(history_[--cursor_],false);
}

void FrameMask::redo() {
    if (can_redo())
        replay(history_[cursor_++],true);
}

} // namespace blitz
