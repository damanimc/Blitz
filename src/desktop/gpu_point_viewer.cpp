#include "gpu_point_viewer.hpp"
#include "../core/json.hpp"
#include "../capture/binary_archive.hpp"
#include "../render/cameras.hpp"

#include "imgui.h"
#include "frustum_overlay.hpp"

#include <d3dcompiler.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <thread>
#include <stdexcept>

namespace blitz::desktop {

namespace {

#pragma pack(push, 1)
struct RawPointDisk {
    float xyz[3], velocity[3];
    std::uint8_t rgb[3];
};
#pragma pack(pop)
static_assert(sizeof(RawPointDisk) == 27);

struct alignas(16) ViewerConstants {
    float eye[4];
    float right[4];
    float up[4];
    float forward[4];
    float proj[4];     // fx, fy, cx, cy
    float viewport[4]; // width, height, point_size, clip_time
    float filter[4];   // motion_cutoff_speed, motion_filter, tint_motion, is_raw
};

constexpr const char* kPointShaderSource = R"(
struct GpuPoint {
    float3 xyz;
    float3 vel;
    float time;
    float width;
    uint rgba;
};

StructuredBuffer<GpuPoint> Points : register(t0);

cbuffer ViewerConstants : register(b0) {
    float4 Eye;
    float4 Right;
    float4 Up;
    float4 Forward;
    float4 Proj;     // fx, fy, cx, cy
    float4 Viewport; // width, height, point_size, clip_time
    float4 Filter;   // motion_cutoff_speed, motion_filter, tint_motion, is_raw
};

struct VSOut {
    float4 pos : SV_POSITION;
    float3 color : COLOR0;
    float2 quad_uv : TEXCOORD0;
};

static const float2 kOffsets[6] = {
    float2(-0.5, -0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
    float2(-0.5, -0.5), float2( 0.5,  0.5), float2(-0.5,  0.5)
};

VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VSOut o;
    o.pos = float4(2.0, 2.0, 2.0, 1.0);
    o.color = float3(0.0, 0.0, 0.0);
    o.quad_uv = float2(0.0, 0.0);

    GpuPoint pt = Points[iid];
    float dt = Viewport.w - pt.time;
    if (Filter.w < 0.5) {
        float max_dt = max(0.001, pt.width) * 3.33;
        if (abs(dt) > max_dt) return o;
    }

    float spd = length(pt.vel);
    bool has_vel = spd > 1e-4;
    bool short_lived = (Filter.w < 0.5) && (pt.width < 2.5);
    int mf = (int)(Filter.y + 0.5);
    if (mf == 1 && (has_vel || short_lived)) return o;
    if (mf == 2 && !short_lived) return o;
    if (mf == 3 && !has_vel) return o;

    float3 world = pt.xyz + pt.vel * dt;
    float3 rel = world - Eye.xyz;
    float cz = dot(rel, Forward.xyz);
    if (cz <= 0.05) return o;
    float cx = dot(rel, Right.xyz);
    float cy = dot(rel, Up.xyz);

    float px = Proj.x * (cx / cz) + Proj.z;
    float py = Proj.y * (cy / cz) + Proj.w;

    float2 off = kOffsets[vid] * Viewport.z;
    float sx = (px + off.x) / Viewport.x * 2.0 - 1.0;
    float sy = 1.0 - (py + off.y) / Viewport.y * 2.0;

    float near_z = 0.05;
    float far_z = 500.0;
    float ndc_z = saturate((far_z / (far_z - near_z)) * (1.0 - near_z / cz));

    o.pos = float4(sx, sy, ndc_z, 1.0);
    float3 rgb = float3(
        float(pt.rgba & 255u) / 255.0,
        float((pt.rgba >> 8) & 255u) / 255.0,
        float((pt.rgba >> 16) & 255u) / 255.0
    );
    if (Filter.z > 0.5) {
        if (has_vel)
            rgb = lerp(rgb, float3(1.0, 0.45, 0.12), 0.78);
        else if (short_lived)
            rgb = lerp(rgb, float3(0.92, 0.25, 0.85), 0.72);
        else
            rgb = lerp(rgb, float3(0.32, 0.55, 0.85), 0.28);
    }
    o.color = rgb;
    o.quad_uv = kOffsets[vid] * 2.0;
    return o;
}

float4 PSMain(VSOut i) : SV_TARGET {
    if (dot(i.quad_uv, i.quad_uv) > 1.15) discard;
    return float4(i.color, 1.0);
}
)";

std::uint32_t pack_rgba(int r, int g, int b) {
    const auto cr = static_cast<std::uint32_t>(std::clamp(r, 0, 255));
    const auto cg = static_cast<std::uint32_t>(std::clamp(g, 0, 255));
    const auto cb = static_cast<std::uint32_t>(std::clamp(b, 0, 255));
    return cr | (cg << 8) | (cb << 16) | (255u << 24);
}

using V3 = std::array<float, 3>;

V3 v_add(const V3& a, const V3& b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
V3 v_sub(const V3& a, const V3& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
V3 v_mul(const V3& a, float s) { return {a[0]*s, a[1]*s, a[2]*s}; }
float v_dot(const V3& a, const V3& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
float v_len(const V3& a) { return std::sqrt(v_dot(a, a)); }
V3 v_cross(const V3& a, const V3& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
V3 v_norm(const V3& a) {
    const float l = v_len(a);
    return l > 1e-8f ? V3{a[0]/l, a[1]/l, a[2]/l} : V3{0.f, 0.f, 1.f};
}
V3 rotate_axis_angle(const V3& v, const V3& axis, float angle) {
    const V3 k = v_norm(axis);
    const float c = std::cos(angle), s = std::sin(angle);
    const V3 kxv = v_cross(k, v);
    const float kdv = v_dot(k, v);
    return {
        v[0]*c + kxv[0]*s + k[0]*kdv*(1.f - c),
        v[1]*c + kxv[1]*s + k[1]*kdv*(1.f - c),
        v[2]*c + kxv[2]*s + k[2]*kdv*(1.f - c)
    };
}

} // namespace

GpuPointViewer::GpuPointViewer(ID3D11Device* device) : device_(device) {
    if (device_) {
        device_->GetImmediateContext(context_.GetAddressOf());
        pipeline_ready_ = init_pipeline();
    }
}

bool GpuPointViewer::init_pipeline() {
    if (!device_ || !context_) return false;
    Microsoft::WRL::ComPtr<ID3DBlob> vs_blob, ps_blob, err_blob;
    if (FAILED(D3DCompile(kPointShaderSource, std::strlen(kPointShaderSource), nullptr, nullptr, nullptr,
                          "VSMain", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                          vs_blob.GetAddressOf(), err_blob.GetAddressOf()))) {
        if (err_blob)
            error_.assign(static_cast<const char*>(err_blob->GetBufferPointer()), err_blob->GetBufferSize());
        return false;
    }
    if (FAILED(D3DCompile(kPointShaderSource, std::strlen(kPointShaderSource), nullptr, nullptr, nullptr,
                          "PSMain", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                          ps_blob.GetAddressOf(), err_blob.GetAddressOf()))) {
        if (err_blob)
            error_.assign(static_cast<const char*>(err_blob->GetBufferPointer()), err_blob->GetBufferSize());
        return false;
    }
    if (FAILED(device_->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, vs_.GetAddressOf())))
        return false;
    if (FAILED(device_->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, ps_.GetAddressOf())))
        return false;

    D3D11_BUFFER_DESC cbd{};
    cbd.ByteWidth = sizeof(ViewerConstants);
    cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateBuffer(&cbd, nullptr, cb_.GetAddressOf())))
        return false;

    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = TRUE;
    if (FAILED(device_->CreateRasterizerState(&rd, raster_state_.GetAddressOf())))
        return false;

    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = TRUE;
    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    if (FAILED(device_->CreateDepthStencilState(&dsd, depth_state_.GetAddressOf())))
        return false;

    D3D11_BLEND_DESC bd{};
    bd.RenderTarget[0].BlendEnable = FALSE;
    bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(device_->CreateBlendState(&bd, blend_state_.GetAddressOf())))
        return false;

    return true;
}

bool GpuPointViewer::ensure_render_target(int width, int height) {
    width = std::clamp(width, 64, 4096);
    height = std::clamp(height, 64, 4096);
    if (width == rt_width_ && height == rt_height_ && color_srv_)
        return true;

    color_tex_.Reset();
    color_rtv_.Reset();
    color_srv_.Reset();
    depth_tex_.Reset();
    depth_staging_.Reset();
    depth_dsv_.Reset();
    rt_width_ = rt_height_ = 0;

    D3D11_TEXTURE2D_DESC td{};
    td.Width = static_cast<UINT>(width);
    td.Height = static_cast<UINT>(height);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(device_->CreateTexture2D(&td, nullptr, color_tex_.GetAddressOf())))
        return false;
    if (FAILED(device_->CreateRenderTargetView(color_tex_.Get(), nullptr, color_rtv_.GetAddressOf())))
        return false;
    if (FAILED(device_->CreateShaderResourceView(color_tex_.Get(), nullptr, color_srv_.GetAddressOf())))
        return false;

    D3D11_TEXTURE2D_DESC dd{};
    dd.Width = static_cast<UINT>(width);
    dd.Height = static_cast<UINT>(height);
    dd.MipLevels = 1;
    dd.ArraySize = 1;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dd.SampleDesc.Count = 1;
    dd.Usage = D3D11_USAGE_DEFAULT;
    dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(device_->CreateTexture2D(&dd, nullptr, depth_tex_.GetAddressOf())))
        return false;
    if (FAILED(device_->CreateDepthStencilView(depth_tex_.Get(), nullptr, depth_dsv_.GetAddressOf())))
        return false;

    rt_width_ = width;
    rt_height_ = height;
    return true;
}

bool GpuPointViewer::upload_points(const std::vector<GpuPoint>& points) {
    Microsoft::WRL::ComPtr<ID3D11Buffer> buffer;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
    if (!device_ || points.empty())
        return false;

    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = static_cast<UINT>(points.size() * sizeof(GpuPoint));
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = sizeof(GpuPoint);

    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem = points.data();
    if (FAILED(device_->CreateBuffer(&bd, &init, buffer.GetAddressOf())))
        return false;

    D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
    srvd.Format = DXGI_FORMAT_UNKNOWN;
    srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    srvd.Buffer.FirstElement = 0;
    srvd.Buffer.NumElements = static_cast<UINT>(points.size());
    if (FAILED(device_->CreateShaderResourceView(buffer.Get(), &srvd, srv.GetAddressOf())))
        return false;

    point_buf_ = std::move(buffer);
    point_srv_ = std::move(srv);
    point_count_ = points.size();
    return true;
}

GpuPointViewer::~GpuPointViewer() {
    if (cancel_read_) cancel_read_->store(true);
}

void GpuPointViewer::clear() {
    if (cancel_read_) cancel_read_->store(true);
    frame_read_ = {};
    failed_frame_ = std::size_t(-1);
    point_buf_.Reset();
    point_srv_.Reset();
    point_count_ = 0;
    source_count_ = 0;
    frame_count_ = 0;
    raw_frames_.clear();
    raw_current_ = std::size_t(-1);
    cameras_.clear();
    rig_cameras_.clear();
    frame_offsets_.clear();
    frame_times_.clear();
    source_.clear();
    error_.clear();
    scene_center_ = {};
    world_down_ = {0.f, 1.f, 0.f};
    extent_ = 1.f;
    estimated_voxel_ = 0.05f;
    frame_step_ = 1.f / 60.f;
    reset_camera();
}

void GpuPointViewer::reset_camera() {
    if (!rig_cameras_.empty()) {
        snap_to_camera(0);
        return;
    }
    target_ = scene_center_;
    const float dist = std::max(0.5f, extent_ * 1.45f);
    eye_ = {target_[0], target_[1] - dist * 0.25f, target_[2] - dist};
    forward_ = v_norm(v_sub(target_, eye_));
    right_ = v_norm(v_cross(world_down_, forward_));
    up_ = v_norm(v_cross(forward_, right_));
}

void GpuPointViewer::snap_to_camera(int camera_index) {
    if (camera_index < 0 || camera_index >= static_cast<int>(rig_cameras_.size()) || rig_cameras_.empty())
        return;
    snapped_camera_ = camera_index;
    const auto& cam = rig_cameras_[static_cast<std::size_t>(camera_index)];
    const auto& m = cam.world_to_camera;
    right_   = v_norm({m[0], m[1], m[2]});
    up_      = v_norm({m[4], m[5], m[6]});
    forward_ = v_norm({m[8], m[9], m[10]});
    eye_     = {
        -(m[0]*m[3] + m[4]*m[7] + m[8]*m[11]),
        -(m[1]*m[3] + m[5]*m[7] + m[9]*m[11]),
        -(m[2]*m[3] + m[6]*m[7] + m[10]*m[11])
    };
    // Place orbit target along camera's look ray at the scene center depth
    const float proj = v_dot(v_sub(scene_center_, eye_), forward_);
    const float pivot = std::clamp(proj, std::max(0.25f, extent_ * 0.25f), std::max(1.0f, extent_ * 4.0f));
    target_ = v_add(eye_, v_mul(forward_, pivot));
}

void GpuPointViewer::orbit_around_target(float dx_rad, float dy_rad) {
    // Turntable orbit about target_ using world_down_ for yaw and camera right_ for pitch
    V3 offset = v_sub(eye_, target_);
    offset = rotate_axis_angle(offset, world_down_, dx_rad);
    right_ = v_norm(rotate_axis_angle(right_, world_down_, dx_rad));
    up_ = v_norm(rotate_axis_angle(up_, world_down_, dx_rad));
    forward_ = v_norm(rotate_axis_angle(forward_, world_down_, dx_rad));

    // Pitch about camera right_, clamped away from poles
    const V3 pitched_off = rotate_axis_angle(offset, right_, -dy_rad);
    const V3 new_fwd = v_norm(v_mul(pitched_off, -1.f));
    if (std::abs(v_dot(new_fwd, world_down_)) < std::sin(1.45f)) {
        offset = pitched_off;
        forward_ = new_fwd;
        right_ = v_norm(v_cross(world_down_, forward_));
        up_ = v_norm(v_cross(forward_, right_));
    }
    eye_ = v_add(target_, offset);
}

void GpuPointViewer::recenter_at_cursor(float u, float v, float fx, float fy, float cx, float cy) {
    if (!device_ || !context_ || !depth_tex_ || rt_width_ <= 0 || rt_height_ <= 0)
        return;
    if (!depth_staging_) {
        D3D11_TEXTURE2D_DESC sd{};
        depth_tex_->GetDesc(&sd);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.BindFlags = 0;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(device_->CreateTexture2D(&sd, nullptr, depth_staging_.GetAddressOf())))
            return;
    }
    const float px = std::clamp(u * float(rt_width_), 0.f, float(rt_width_ - 1));
    const float py = std::clamp(v * float(rt_height_), 0.f, float(rt_height_ - 1));
    float best_ndc = 1.f;
    int best_x = int(px), best_y = int(py);
    context_->CopyResource(depth_staging_.Get(), depth_tex_.Get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(context_->Map(depth_staging_.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        const int ix = int(px), iy = int(py);
        const int radius = 4;
        for (int dy = -radius; dy <= radius; ++dy) {
            const int y = std::clamp(iy + dy, 0, rt_height_ - 1);
            const auto* row = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(mapped.pData) + std::size_t(y) * mapped.RowPitch);
            for (int dx = -radius; dx <= radius; ++dx) {
                const int x = std::clamp(ix + dx, 0, rt_width_ - 1);
                const float ndc = float(row[x] & 0x00FFFFFFu) / 16777215.0f;
                if (ndc < best_ndc) {
                    best_ndc = ndc;
                    best_x = x;
                    best_y = y;
                }
            }
        }
        context_->Unmap(depth_staging_.Get(), 0);
    }
    float cz = std::max(0.25f, v_dot(v_sub(target_, eye_), forward_));
    float hit_px = px, hit_py = py;
    if (best_ndc < 0.99995f) {
        constexpr float near_z = 0.05f;
        constexpr float far_z = 500.0f;
        const float denom = 1.0f - best_ndc * ((far_z - near_z) / far_z);
        cz = std::clamp(near_z / std::max(1e-6f, denom), near_z, far_z);
        hit_px = float(best_x) + 0.5f;
        hit_py = float(best_y) + 0.5f;
    }
    const auto camera_offset = blitz::screen_to_camera_plane(
        hit_px, hit_py, cz, std::max(1.f, fx), std::max(1.f, fy), cx, cy);
    const float cam_x = float(camera_offset[0]);
    const float cam_y = float(camera_offset[1]);
    const V3 hit = v_add(eye_, v_add(v_mul(forward_, cz), v_add(v_mul(right_, cam_x), v_mul(up_, cam_y))));
    // Lateral pan keeping view orientation; the picked point becomes the orbit pivot.
    const V3 rel = v_sub(hit, eye_);
    const float d = v_dot(rel, forward_);
    if (d > 0.f) {
        const V3 lateral = v_sub(rel, v_mul(forward_, d));
        eye_ = v_add(eye_, lateral);
    }
    target_ = hit;
}

bool GpuPointViewer::load(const std::filesystem::path& dataset, std::size_t max_points) {
    clear();
    max_points_ = max_points;
    if (!pipeline_ready_) {
        error_ = "GPU point cloud shaders failed to initialize.";
        return false;
    }
    try {
        std::ifstream input(dataset, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open point dataset.");

        std::vector<GpuPoint> pts;
        pts.reserve(std::min<std::size_t>(max_points, 250000));
        std::uint64_t rng = 0x9e3779b97f4a7c15ull;
        const auto add = [&](const GpuPoint& pt) {
            ++source_count_;
            if (max_points == 0 || pts.size() < max_points) {
                pts.push_back(pt);
            } else {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                const auto slot = (rng * 2685821657736338717ull) % source_count_;
                if (slot < max_points) pts[static_cast<std::size_t>(slot)] = pt;
            }
        };

        std::vector<float> view_times;
        if (blitz::json::starts_with_json(input)) {
            bool has_payload = false;
            const auto root = blitz::json::parse_stream(input, &has_payload);
            const std::uint64_t payload_base = has_payload ? static_cast<std::uint64_t>(input.tellg()) : 0ull;
            if (!root.is_object() ||
                (root.find("format") && root.at("format").as_string_or() != "dataset") ||
                root.at("version").as_int_or(0) != 1)
                throw std::runtime_error("Expected dataset JSON version 1.");
            if (const auto* fi = root.find("frame_interval"); fi && fi->is_number()) {
                const float v = static_cast<float>(fi->as_number());
                if (std::isfinite(v) && v > 0.f) frame_step_ = v;
            }
            if (const auto* views_val = root.find("views"); views_val && views_val->is_array()) {
                for (const auto& v_obj : views_val->as_array()) {
                    if (!v_obj.is_object()) continue;
                    const float t = static_cast<float>(v_obj.at("time").as_number_or(0.0));
                    const auto* intr = v_obj.find("intrinsics");
                    const auto* pose = v_obj.find("world_to_camera");
                    if (!intr || !pose || !intr->is_array() || !pose->is_array() ||
                        intr->as_array().size() != 4 || pose->as_array().size() != 12)
                        continue;
                    blitz::Camera cam{};
                    cam.fx = static_cast<float>(intr->as_array()[0].as_number());
                    cam.fy = static_cast<float>(intr->as_array()[1].as_number());
                    cam.cx = static_cast<float>(intr->as_array()[2].as_number());
                    cam.cy = static_cast<float>(intr->as_array()[3].as_number());
                    for (std::size_t k = 0; k < 12; ++k)
                        cam.world_to_camera[k] = static_cast<float>(pose->as_array()[k].as_number());
                    if (std::isfinite(t) && cam.fx > 0.f && cam.fy > 0.f) {
                        cam.width = std::max(1, int(std::lround(2 * cam.cx)));
                        cam.height = std::max(1, int(std::lround(2 * cam.cy)));
                        cameras_.push_back(cam);
                        view_times.push_back(t);
                    }
                }
            }
            if (const auto* df_val = root.find("dense_frames"); df_val && df_val->is_array() && has_payload) {
                for (const auto& entry : df_val->as_array()) {
                    const auto& arr = entry.as_array();
                    if (arr.size() != 6) continue;
                    RawFrame rf;
                    rf.path = dataset;
                    rf.time = static_cast<float>(arr[1].as_number());
                    rf.static_count = static_cast<std::size_t>(arr[2].as_u64());
                    rf.moving_count = static_cast<std::size_t>(arr[3].as_u64());
                    rf.packed_offset = payload_base + arr[4].as_u64();
                    rf.packed_size = arr[5].as_u64();
                    rf.count = rf.static_count + rf.moving_count;
                    if (rf.packed_size > 0 && rf.count > 0)
                        raw_frames_.push_back(std::move(rf));
                }
            }
            if (const auto* tb_val = root.find("trajectory_blocks"); tb_val && tb_val->is_array() && has_payload) {
                for (const auto& entry : tb_val->as_array()) {
                    const auto& arr = entry.as_array();
                    if (arr.size() != 4) continue;
                    const std::size_t st_count = static_cast<std::size_t>(arr[0].as_u64());
                    const std::size_t mv_count = static_cast<std::size_t>(arr[1].as_u64());
                    const std::uint64_t rel_offset = arr[2].as_u64();
                    const std::uint64_t size = arr[3].as_u64();
                    if (size > 0) {
                        std::vector<blitz::Seed> packed_seeds;
                        blitz::read_packed_trajectory_block(dataset, payload_base + rel_offset, size,
                                                            st_count, mv_count, packed_seeds);
                        for (const auto& s : packed_seeds) {
                            GpuPoint p{};
                            p.x = s.point[0]; p.y = s.point[1]; p.z = s.point[2];
                            p.vx = s.velocity[0]; p.vy = s.velocity[1]; p.vz = s.velocity[2];
                            p.time = s.time; p.width = s.duration;
                            p.rgba = pack_rgba(s.rgb[0], s.rgb[1], s.rgb[2]);
                            add(p);
                        }
                    }
                }
            }
            if (const auto* recs = root.find("records"); recs && recs->is_array()) {
                for (const auto& r_val : recs->as_array()) {
                    std::istringstream row(r_val.as_string());
                    std::string kind;
                    if (!(row >> kind)) continue;
                    if (kind == "trajectory" || kind == "seed") {
                        GpuPoint p{};
                        int r{}, g{}, b{};
                        row >> p.x >> p.y >> p.z >> r >> g >> b >> p.time >> p.width;
                        if (kind == "trajectory") row >> p.vx >> p.vy >> p.vz;
                        if (row && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                            p.rgba = pack_rgba(r, g, b);
                            add(p);
                        }
                    }
                }
            }
        } else {
            std::string magic, line;
            int version{};
            if (!(input >> magic >> version) || magic != "BLITZ_DATASET" || version != 1)
                throw std::runtime_error("Expected BLITZ_DATASET 1.");
            std::getline(input, line);
            while (std::getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "# binary_payload") break;
                if (line.empty() || line[0] == '#') continue;
                std::istringstream row(line);
                std::string kind;
                if (!(row >> kind)) continue;
                if (kind == "frame_interval") {
                    float fi{};
                    if (row >> fi && std::isfinite(fi) && fi > 0.f) frame_step_ = fi;
                    continue;
                }
                if (kind == "view") {
                    std::string path;
                    float t{};
                    int holdout{};
                    blitz::Camera cam;
                    row >> std::quoted(path) >> t >> holdout >> cam.fx >> cam.fy >> cam.cx >> cam.cy;
                    for (float& v : cam.world_to_camera) row >> v;
                    if (row && std::isfinite(t) && cam.fx > 0 && cam.fy > 0) {
                        cam.width = std::max(1, int(std::lround(2 * cam.cx)));
                        cam.height = std::max(1, int(std::lround(2 * cam.cy)));
                        cameras_.push_back(cam);
                        view_times.push_back(t);
                    }
                    continue;
                }
                if (kind == "dense_frame") {
                    std::size_t frame_idx{};
                    RawFrame rf;
                    if (row >> frame_idx >> rf.time >> rf.static_count >> rf.moving_count >> rf.packed_offset >> rf.packed_size &&
                        rf.packed_size > 0 && (rf.static_count + rf.moving_count) > 0) {
                        rf.path = dataset;
                        rf.count = rf.static_count + rf.moving_count;
                        raw_frames_.push_back(std::move(rf));
                    }
                    continue;
                }
                if (kind == "raw_frame") {
                    std::string file;
                    RawFrame rf;
                    if (row >> std::quoted(file) >> rf.time >> rf.count && rf.count > 0) {
                        rf.path = dataset.parent_path() / std::filesystem::u8path(file);
                        raw_frames_.push_back(std::move(rf));
                    }
                    continue;
                }
                if (kind == "trajectory_block") {
                    std::size_t st_count{}, mv_count{};
                    std::uint64_t offset{}, size{};
                    if (row >> st_count >> mv_count >> offset >> size && size > 0) {
                        std::vector<blitz::Seed> packed_seeds;
                        blitz::read_packed_trajectory_block(dataset, offset, size, st_count, mv_count, packed_seeds);
                        for (const auto& s : packed_seeds) {
                            GpuPoint p{};
                            p.x = s.point[0]; p.y = s.point[1]; p.z = s.point[2];
                            p.vx = s.velocity[0]; p.vy = s.velocity[1]; p.vz = s.velocity[2];
                            p.time = s.time; p.width = s.duration;
                            p.rgba = pack_rgba(s.rgb[0], s.rgb[1], s.rgb[2]);
                            add(p);
                        }
                    }
                    continue;
                }
                if (kind == "trajectory" || kind == "seed") {
                    GpuPoint p{};
                    int r{}, g{}, b{};
                    row >> p.x >> p.y >> p.z >> r >> g >> b >> p.time >> p.width;
                    if (kind == "trajectory") row >> p.vx >> p.vy >> p.vz;
                    if (row && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                        p.rgba = pack_rgba(r, g, b);
                        add(p);
                    }
                }
            }
        }

        if (!cameras_.empty()) {
            rig_cameras_ = unique_rig_cameras(cameras_);
            world_down_ = rig_down_axis(rig_cameras_);
            const std::size_t cams_per_frame = std::max<std::size_t>(1, rig_cameras_.size());
            for (std::size_t i = 0; i < cameras_.size(); i += cams_per_frame) {
                frame_offsets_.push_back(i);
                frame_times_.push_back(view_times[i]);
            }
            std::vector<std::size_t> sorted(frame_times_.size());
            std::iota(sorted.begin(), sorted.end(), 0);
            std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
                return frame_times_[a] < frame_times_[b];
            });
            std::vector<std::size_t> offsets;
            std::vector<float> times;
            offsets.reserve(sorted.size());
            times.reserve(sorted.size());
            for (std::size_t index : sorted) {
                offsets.push_back(frame_offsets_[index]);
                times.push_back(frame_times_[index]);
            }
            frame_offsets_.swap(offsets);
            frame_times_.swap(times);
            frame_count_ = frame_offsets_.size();
        }

        if (!raw_frames_.empty()) {
            frame_count_ = raw_frames_.size();
            source_ = dataset;
            apply_raw_frame(0,read_raw_frame(raw_frames_.front(), max_points_, std::atomic_bool{false}));
            if (!ready()) throw std::runtime_error("No points loaded from dense reconstruction.");
            reset_camera();
            return true;
        }

        if (pts.empty()) throw std::runtime_error("No trajectory or seed points in manifest.");

        std::vector<float> xs, ys, zs;
        const std::size_t step = std::max<std::size_t>(1, pts.size() / 20000);
        for (std::size_t i = 0; i < pts.size(); i += step) {
            xs.push_back(pts[i].x);
            ys.push_back(pts[i].y);
            zs.push_back(pts[i].z);
        }
        auto pct = [](std::vector<float>& v, float q) {
            const std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(q * v.size()));
            std::nth_element(v.begin(), v.begin() + idx, v.end());
            return v[idx];
        };
        const float x05 = pct(xs, 0.05f), x50 = pct(xs, 0.50f), x95 = pct(xs, 0.95f);
        const float y05 = pct(ys, 0.05f), y50 = pct(ys, 0.50f), y95 = pct(ys, 0.95f);
        const float z05 = pct(zs, 0.05f), z50 = pct(zs, 0.50f), z95 = pct(zs, 0.95f);
        scene_center_ = {x50, y50, z50};
        const float span = std::max({x95 - x05, y95 - y05, z95 - z05, 1e-2f});
        extent_ = span * 0.5f;
        estimated_voxel_ = span / 256.f;

        if (!upload_points(pts))
            throw std::runtime_error("Failed to upload point cloud to GPU.");

        source_ = dataset;
        reset_camera();
        return true;
    } catch (const std::exception& e) {
        clear();
        error_ = e.what();
        return false;
    }
}

std::vector<GpuPointViewer::GpuPoint> GpuPointViewer::read_raw_frame(
    const RawFrame& frame, std::size_t limit, const std::atomic_bool& cancelled) {
    if (frame.packed_size > 0) {
        const auto count = limit ? std::min(frame.count, limit) : frame.count;
        if (count > std::numeric_limits<UINT>::max() / sizeof(GpuPoint))
            throw std::runtime_error("Point frame exceeds GPU buffer capacity");
        const auto packed = blitz::read_packed_dense_frame(
            frame.path, frame.packed_offset, frame.packed_size,
            frame.static_count, frame.moving_count, limit, &cancelled);
        std::vector<GpuPoint> points;
        points.reserve(packed.size());
        for (const auto& r : packed) {
            points.push_back({r.x, r.y, r.z, r.vx, r.vy, r.vz,
                              frame.time, 1.f, pack_rgba(r.r, r.g, r.b)});
        }
        return points;
    }
    std::ifstream input(frame.path, std::ios::binary | std::ios::ate);
    if (!input || frame.count > std::uintmax_t(input.tellg()) / sizeof(RawPointDisk))
        throw std::runtime_error("Missing or truncated point frame: " + frame.path.u8string());
    input.seekg(0);
    const auto count = limit ? std::min(frame.count,limit) : frame.count;
    if (count > std::numeric_limits<UINT>::max()/sizeof(GpuPoint))
        throw std::runtime_error("Point frame exceeds GPU buffer capacity");
    std::vector<GpuPoint> points;
    points.reserve(count);
    std::array<RawPointDisk,4096> block;
    std::size_t next = 0, remainder = 0;
    for (std::size_t base = 0; base < frame.count;) {
        if (cancelled.load()) return {};
        const auto n = std::min(block.size(),frame.count-base);
        if (!input.read(reinterpret_cast<char*>(block.data()),n*sizeof(RawPointDisk)))
            throw std::runtime_error("Unable to read point frame: " + frame.path.u8string());
        while (next < base+n && points.size() < count) {
            const auto& r = block[next-base];
            points.push_back({r.xyz[0],r.xyz[1],r.xyz[2],r.velocity[0],r.velocity[1],r.velocity[2],
                              frame.time,1.f,pack_rgba(r.rgb[0],r.rgb[1],r.rgb[2])});
            next += frame.count/count;
            remainder += frame.count%count;
            if (remainder >= count) { ++next; remainder -= count; }
        }
        base += n;
    }
    return points;
}

void GpuPointViewer::apply_raw_frame(std::size_t index,const std::vector<GpuPoint>& pts) {
    if (raw_current_ == std::size_t(-1) && !pts.empty()) {
        std::vector<float> xs, ys, zs;
        const std::size_t s = std::max<std::size_t>(1, pts.size() / 20000);
        for (std::size_t i = 0; i < pts.size(); i += s) {
            xs.push_back(pts[i].x); ys.push_back(pts[i].y); zs.push_back(pts[i].z);
        }
        auto pct = [](std::vector<float>& v, float q) {
            const std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(q * v.size()));
            std::nth_element(v.begin(), v.begin() + idx, v.end());
            return v[idx];
        };
        const float x05 = pct(xs, 0.05f), x50 = pct(xs, 0.50f), x95 = pct(xs, 0.95f);
        const float y05 = pct(ys, 0.05f), y50 = pct(ys, 0.50f), y95 = pct(ys, 0.95f);
        const float z05 = pct(zs, 0.05f), z50 = pct(zs, 0.50f), z95 = pct(zs, 0.95f);
        scene_center_ = {x50, y50, z50};
        const float span = std::max({x95 - x05, y95 - y05, z95 - z05, 1e-2f});
        extent_ = span * 0.5f;
        estimated_voxel_ = span / 256.f;
    }

    if (!upload_points(pts)) throw std::runtime_error("Unable to upload point frame");
    source_count_ = raw_frames_[index].count;
    raw_current_ = index;
    error_.clear();
}

std::size_t GpuPointViewer::current_frame_index(float time) const {
    if (!raw_frames_.empty()) {
        const auto next = std::upper_bound(
            raw_frames_.begin(), raw_frames_.end(), time,
            [](float value, const RawFrame& frame) { return value < frame.time; });
        if (next == raw_frames_.begin())
            return 0;
        if (next == raw_frames_.end())
            return raw_frames_.size() - 1;
        return static_cast<std::size_t>(std::distance(raw_frames_.begin(), next) - 1);
    }
    if (!frame_times_.empty()) {
        std::size_t best = 0;
        float best_d = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < frame_times_.size(); ++i) {
            const float d = std::abs(frame_times_[i] - time);
            if (d < best_d) { best_d = d; best = i; }
        }
        return best;
    }
    return 0;
}

float GpuPointViewer::time_for_frame(std::size_t frame_index) const {
    if (!raw_frames_.empty())
        return raw_frames_[std::min(frame_index, raw_frames_.size() - 1)].time;
    if (!frame_times_.empty())
        return frame_times_[std::min(frame_index, frame_times_.size() - 1)];
    return 0.f;
}

void GpuPointViewer::update(float time, bool playing) {
    if (raw_frames_.empty()) return;
    const auto wanted = current_frame_index(time);
    if (wanted != failed_frame_) failed_frame_ = std::size_t(-1);
    if (frame_read_.valid()) {
        if (!playing && wanted != reading_frame_) cancel_read_->store(true);
        if (frame_read_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        try {
            auto points = frame_read_.get();
            if (!points.empty() && (playing || wanted == reading_frame_))
                apply_raw_frame(reading_frame_,points);
        } catch (const std::exception& e) {
            error_ = e.what();
            failed_frame_ = reading_frame_;
        }
    }
    if (wanted == raw_current_ || wanted == failed_frame_) return;
    cancel_read_ = std::make_shared<std::atomic_bool>(false);
    reading_frame_ = wanted;
    std::packaged_task<std::vector<GpuPoint>()> task(
        [frame=raw_frames_[wanted], limit=max_points_, cancelled=cancel_read_] {
            return read_raw_frame(frame,limit,*cancelled);
        });
    frame_read_ = task.get_future();
    std::thread(std::move(task)).detach();
}

void GpuPointViewer::draw_canvas(
    float& time, bool& playing, float& speed, bool loop, float& point_size,
    int& camera_index, bool& show_frustums, int& motion_filter,
    bool& tint_motion) {
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const int width = std::max(64, static_cast<int>(avail.x));
    const int height = std::max(64, static_cast<int>(avail.y));
    const ImVec2 origin = ImGui::GetCursorScreenPos();

    if (!pipeline_ready_ || !ready() || !ensure_render_target(width, height)) {
        ImGui::TextDisabled("%s", error_.empty() ? "No point cloud loaded." : error_.c_str());
        return;
    }

    // Advance playback clock
    const float t0 = first_time(), t1 = last_time();
    if (playing && t1 > t0) {
        const float span = std::max(1e-4f, t1 - t0);
        time += ImGui::GetIO().DeltaTime * playback_fps / float(std::max<size_t>(2,frame_count_)-1) * speed * span;
        if (time >= t1) {
            if (loop) time = t0 + std::fmod(time - t0, t1 - t0);
            else {
                time = t1;
                playing = false;
            }
        }
    }
    update(time,playing);

    // Intrinsics: match selected camera FOV if snapped, else clean 55-deg vertical FOV
    float fx = float(.5 * height / std::tan(free_fov * 3.14159265358979323846 / 360.));
    float fy = fx;
    float cx = width * 0.5f;
    float cy = height * 0.5f;
    if (camera_index >= 0 && camera_index < static_cast<int>(rig_cameras_.size()) && !rig_cameras_.empty()) {
        const auto& cam = rig_cameras_[static_cast<std::size_t>(camera_index)];
        const float scale = std::min(static_cast<float>(width) / std::max(1, cam.width),
                                     static_cast<float>(height) / std::max(1, cam.height));
        fx = cam.fx * scale;
        fy = cam.fy * scale;
        cx = width * 0.5f + (cam.cx - cam.width * 0.5f) * scale;
        cy = height * 0.5f + (cam.cy - cam.height * 0.5f) * scale;
    }

    // Update constant buffer from continuous camera state
    ViewerConstants cb{};
    cb.eye[0] = eye_[0]; cb.eye[1] = eye_[1]; cb.eye[2] = eye_[2];
    cb.right[0] = right_[0]; cb.right[1] = right_[1]; cb.right[2] = right_[2];
    cb.up[0] = up_[0]; cb.up[1] = up_[1]; cb.up[2] = up_[2];
    cb.forward[0] = forward_[0]; cb.forward[1] = forward_[1]; cb.forward[2] = forward_[2];
    cb.proj[0] = fx; cb.proj[1] = fy; cb.proj[2] = cx; cb.proj[3] = cy;
    float render_time = time;
    if (dense_frames() && raw_current_ < raw_frames_.size()) {
        const float cur_t = raw_frames_[raw_current_].time;
        const float max_dt = frame_step_ > 1e-6f ? frame_step_ : 0.05f;
        render_time = std::clamp(time, cur_t - max_dt, cur_t + max_dt);
    }
    cb.viewport[0] = static_cast<float>(width);
    cb.viewport[1] = static_cast<float>(height);
    cb.viewport[2] = point_size;
    cb.viewport[3] = render_time;
    const float cutoff_speed = (frame_step_ > 1e-6f) ? (0.4f * estimated_voxel_ / frame_step_) : 0.f;
    cb.filter[0] = cutoff_speed;
    cb.filter[1] = static_cast<float>(motion_filter);
    cb.filter[2] = tint_motion ? 1.f : 0.f;
    cb.filter[3] = dense_frames() ? 1.f : 0.f;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(context_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        context_->Unmap(cb_.Get(), 0);
    }

    // Save/restore D3D11 state around offscreen pass
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> prev_rtv;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilView> prev_dsv;
    context_->OMGetRenderTargets(1, prev_rtv.GetAddressOf(), prev_dsv.GetAddressOf());
    D3D11_VIEWPORT prev_vp{};
    UINT num_vp = 1;
    context_->RSGetViewports(&num_vp, &prev_vp);

    const float clear_col[4] = {0.018f, 0.017f, 0.027f, 1.0f};
    context_->OMSetRenderTargets(1, color_rtv_.GetAddressOf(), depth_dsv_.Get());
    context_->ClearRenderTargetView(color_rtv_.Get(), clear_col);
    context_->ClearDepthStencilView(depth_dsv_.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);

    D3D11_VIEWPORT vp{0.f, 0.f, static_cast<float>(width), static_cast<float>(height), 0.f, 1.f};
    context_->RSSetViewports(1, &vp);
    context_->RSSetState(raster_state_.Get());
    context_->OMSetDepthStencilState(depth_state_.Get(), 0);
    const float blend_factor[4] = {0, 0, 0, 0};
    context_->OMSetBlendState(blend_state_.Get(), blend_factor, 0xffffffff);
    context_->IASetInputLayout(nullptr);
    context_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context_->VSSetShader(vs_.Get(), nullptr, 0);
    context_->PSSetShader(ps_.Get(), nullptr, 0);
    context_->VSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    context_->VSSetShaderResources(0, 1, point_srv_.GetAddressOf());
    context_->DrawInstanced(6, static_cast<UINT>(point_count_), 0, 0);

    ID3D11ShaderResourceView* null_srv = nullptr;
    context_->VSSetShaderResources(0, 1, &null_srv);
    ID3D11RenderTargetView* prev_rtv_ptr = prev_rtv.Get();
    context_->OMSetRenderTargets(1, &prev_rtv_ptr, prev_dsv.Get());
    if (num_vp > 0) context_->RSSetViewports(1, &prev_vp);

    ImGui::Image(reinterpret_cast<ImTextureID>(color_srv_.Get()),
                 ImVec2(static_cast<float>(width), static_cast<float>(height)));
    const bool canvas_hovered = ImGui::IsItemHovered();

    // Camera frustums overlay (unified with Train / Render)
    if (show_frustums && !rig_cameras_.empty()) {
        blitz::Camera viewer{};
        viewer.width = int(width);
        viewer.height = int(height);
        viewer.fx = fx;
        viewer.fy = fy;
        viewer.cx = cx;
        viewer.cy = cy;
        viewer.world_to_camera[0] = right_[0];   viewer.world_to_camera[1] = right_[1];   viewer.world_to_camera[2] = right_[2];
        viewer.world_to_camera[3] = -v_dot(right_, eye_);
        viewer.world_to_camera[4] = up_[0];      viewer.world_to_camera[5] = up_[1];      viewer.world_to_camera[6] = up_[2];
        viewer.world_to_camera[7] = -v_dot(up_, eye_);
        viewer.world_to_camera[8] = forward_[0]; viewer.world_to_camera[9] = forward_[1]; viewer.world_to_camera[10] = forward_[2];
        viewer.world_to_camera[11] = -v_dot(forward_, eye_);
        const float fsize = compute_frustum_length(rig_cameras_, std::max(0.08f, extent_ * 0.14f));
        const ImVec2 clip_max(origin.x + width, origin.y + height);
        draw_camera_frustums(ImGui::GetWindowDrawList(), origin, clip_max, rig_cameras_, viewer, camera_index, fsize);
    }

    const auto motion = navigation_.read(
        canvas_hovered, camera_speed, first_person, origin, ImVec2(static_cast<float>(width), static_cast<float>(height)),
        v_len(v_sub(target_, eye_)));
    if (motion.recenter) {
        camera_index = -1;
        recenter_at_cursor(motion.recenter_u, motion.recenter_v, fx, fy, cx, cy);
    }
    if (motion.moved()) {
        camera_index = -1;
        if (motion.yaw || motion.pitch) {
            const auto previous_eye = eye_;
            orbit_around_target(motion.yaw, -motion.pitch);
            if (first_person) {
                target_ = v_add(target_, v_sub(previous_eye, eye_));
                eye_ = previous_eye;
            }
        }
        if (first_person) {
            const auto move = v_add(v_mul(forward_, motion.forward),
                                    v_add(v_mul(right_, motion.right), v_mul(up_, motion.down)));
            target_ = v_add(target_, move);
            eye_ = v_add(eye_, move);
        } else {
            const auto pan_move = v_add(v_mul(right_, motion.right), v_mul(up_, motion.down));
            target_ = v_add(target_, pan_move);
            eye_ = v_add(eye_, pan_move);
            if (motion.forward != 0.f) {
                const float dist = v_len(v_sub(target_, eye_));
                constexpr float min_orbit = 0.05f;
                eye_ = v_add(eye_, v_mul(forward_, motion.forward));
                if (dist - motion.forward < min_orbit)
                    target_ = v_add(eye_, v_mul(forward_, min_orbit));
            }
        }
    }
    if (motion.snap) {
        if (camera_count()) {
            camera_index = std::clamp(snapped_camera_ + motion.camera_step, 0, int(camera_count())-1);
            snap_to_camera(camera_index);
        } else reset_camera();
    }
    if (motion.frustums) show_frustums = !show_frustums;
    if (motion.play && t1 > t0) playing = !playing;

    // -------------------------------------------------------------------------
    // Properly Padded & Vertically Centered Floating HUD Bars
    // -------------------------------------------------------------------------

}

} // namespace blitz::desktop
