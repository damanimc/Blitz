#pragma once
#include "viewer_navigation.hpp"

#include "../core/camera.hpp"

#include <d3d11.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <future>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace blitz::desktop {

class GpuPointViewer {
public:
    explicit GpuPointViewer(ID3D11Device* device);

    ~GpuPointViewer();
    bool load(const std::filesystem::path& dataset, std::size_t max_points = 1000000);
    void clear();

    bool ready() const { return point_count_ > 0; }
    bool dense_frames() const { return !raw_frames_.empty(); }
    bool raw_owners() const { return dense_frames(); }
    const std::filesystem::path& source() const { return source_; }
    const std::string& error() const { return error_; }
    std::size_t point_count() const { return point_count_; }
    std::uint64_t source_count() const { return source_count_; }
    std::size_t displayed_raw_frame() const { return raw_current_; }
    std::size_t frame_count() const { return frame_count_; }
    std::size_t camera_count() const {
        return rig_cameras_.size();
    }
    float first_time() const {
        if (!raw_frames_.empty()) return raw_frames_.front().time;
        return frame_times_.empty() ? 0.f : frame_times_.front();
    }
    float last_time() const {
        if (!raw_frames_.empty()) return raw_frames_.back().time;
        return frame_times_.empty() ? 1.f : frame_times_.back();
    }
    float estimated_voxel() const { return estimated_voxel_; }
    std::size_t current_frame_index(float time) const;
    float time_for_frame(std::size_t frame_index) const;

    const std::array<float,3>& scene_center() const { return scene_center_; }
    float playback_fps = 30.f;
    float free_fov = 55.f;
    float camera_speed = 1.f;
    bool first_person = false;
    void reset_camera();
    void snap_to_camera(int camera_index);
    void update(float time, bool playing = false);

    void draw_canvas(float& time, bool& playing, float& speed, bool loop, float& point_size,
                     int& camera_index, bool& show_frustums, int& motion_filter, bool& tint_motion);

private:
    struct GpuPoint {
        float x, y, z;
        float vx, vy, vz;
        float time, width;
        std::uint32_t rgba;
    };
    static_assert(sizeof(GpuPoint) == 36);

    struct RawFrame {
        std::filesystem::path path;
        float time{};
        std::size_t count{};
        std::size_t static_count{};
        std::size_t moving_count{};
        std::uint64_t packed_offset{};
        std::uint64_t packed_size{};
    };

    bool init_pipeline();
    bool ensure_render_target(int width, int height);
    bool upload_points(const std::vector<GpuPoint>& points);
    static std::vector<GpuPoint> read_raw_frame(const RawFrame& frame, std::size_t limit,
                                                const std::atomic_bool& cancelled);
    void apply_raw_frame(std::size_t index, const std::vector<GpuPoint>& points);
    std::future<std::vector<GpuPoint>> frame_read_;
    std::shared_ptr<std::atomic_bool> cancel_read_;
    std::size_t reading_frame_{}, failed_frame_ = std::size_t(-1);
    void orbit_around_target(float dx_rad, float dy_rad);
    void recenter_at_cursor(float u, float v, float fx, float fy, float cx, float cy);
    ViewerNavigation navigation_;
    int snapped_camera_{};

    ID3D11Device* device_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vs_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> point_buf_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> point_srv_;
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> raster_state_;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> depth_state_;
    Microsoft::WRL::ComPtr<ID3D11BlendState> blend_state_;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> color_tex_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> color_rtv_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> color_srv_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> depth_tex_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> depth_staging_;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilView> depth_dsv_;
    int rt_width_ = 0;
    int rt_height_ = 0;
    bool pipeline_ready_ = false;

    std::filesystem::path source_;
    std::string error_;
    std::size_t max_points_ = 1000000;
    std::size_t point_count_ = 0;
    std::uint64_t source_count_ = 0;
    std::size_t frame_count_ = 0;
    std::vector<RawFrame> raw_frames_;
    std::size_t raw_current_ = std::size_t(-1);
    std::vector<blitz::Camera> cameras_;
    std::vector<blitz::Camera> rig_cameras_;
    std::vector<std::size_t> frame_offsets_;
    std::vector<float> frame_times_;

    // Continuous world-space NavCamera state (never snaps back when detaching from a rig camera)
    std::array<float, 3> scene_center_{};
    std::array<float, 3> world_down_{0.f, 1.f, 0.f};
    std::array<float, 3> eye_{0.f, 0.f, -3.f};
    std::array<float, 3> target_{0.f, 0.f, 0.f};
    std::array<float, 3> right_{1.f, 0.f, 0.f};
    std::array<float, 3> up_{0.f, 1.f, 0.f};
    std::array<float, 3> forward_{0.f, 0.f, 1.f};
    float extent_ = 1.f;
    float estimated_voxel_ = 0.05f;
    float frame_step_ = 1.f / 60.f;
};

} // namespace blitz::desktop
