#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace blitz {
struct View;

std::filesystem::path frame_mask_path(const std::filesystem::path& folder,
                                      const std::filesystem::path& image);
void save_frame_mask(const std::filesystem::path& folder, const View& view,
                     const std::vector<std::uint8_t>& pixels);

struct MaskPoint { float x, y; };
enum class MaskShape { brush, rectangle, ellipse, polygon };

class FrameMask {
public:
    void open(int width, int height, std::vector<std::uint8_t> pixels = {});
    void paint(MaskShape shape, const std::vector<MaskPoint>& points, float radius, bool keep);
    void replace(const std::vector<std::uint8_t>& pixels);
    void undo();
    void redo();

    const std::vector<std::uint8_t>& pixels() const { return pixels_; }
    bool can_undo() const { return cursor_ != 0; }
    bool can_redo() const { return cursor_ < history_.size(); }
    bool dirty() const { return revision_ != saved_; }
    void mark_saved() { saved_ = revision_; }

private:
    struct Run { std::uint32_t offset, length; bool keep; };
    struct Edit { std::vector<Run> runs; std::uint64_t before{}, after{}; };
    void span(Edit& edit, int y, int left, int right, bool keep);
    void commit(Edit edit);
    void replay(const Edit& edit, bool redo);

    int width_{}, height_{};
    std::vector<std::uint8_t> pixels_;
    std::vector<Edit> history_;
    std::size_t cursor_{}, history_bytes_{};
    std::uint64_t next_{}, revision_{}, saved_{};
};
}
