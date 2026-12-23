#include "capture/native_dense.hpp"
#include "capture/dataset.hpp"
#include "inference/onnx_pt_loader.hpp"
#include "inference/ort_session.hpp"
#include "inference/pt_reader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace blitz {
namespace fs = std::filesystem;

namespace {

inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f)));
}

// Compute camera center C = -R^T * t from row-major 3x4 world_to_camera.
std::array<float, 3> camera_center(const Camera& cam) {
    const auto& m = cam.world_to_camera;
    const float tx = m[3], ty = m[7], tz = m[11];
    return {
        -(m[0] * tx + m[4] * ty + m[8] * tz),
        -(m[1] * tx + m[5] * ty + m[9] * tz),
        -(m[2] * tx + m[6] * ty + m[10] * tz),
    };
}

// Unproject pixel (px, py) to unit world ray direction.
std::array<float, 3> world_ray(const Camera& cam, float px, float py) {
    const float dx = (px - cam.cx) / cam.fx;
    const float dy = (py - cam.cy) / cam.fy;
    const float dz = 1.0f;
    const auto& m = cam.world_to_camera;
    // R^T * d
    float wx = m[0] * dx + m[4] * dy + m[8] * dz;
    float wy = m[1] * dx + m[5] * dy + m[9] * dz;
    float wz = m[2] * dx + m[6] * dy + m[10] * dz;
    const float len = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (len > 1e-8f) {
        wx /= len;
        wy /= len;
        wz /= len;
    }
    return {wx, wy, wz};
}

// Project world point X into camera, returning (u, v, z).
std::array<float, 3> project_point(const Camera& cam, const std::array<float, 3>& X) {
    const auto& m = cam.world_to_camera;
    const float xc = m[0] * X[0] + m[1] * X[1] + m[2] * X[2] + m[3];
    const float yc = m[4] * X[0] + m[5] * X[1] + m[6] * X[2] + m[7];
    const float zc = m[8] * X[0] + m[9] * X[1] + m[10] * X[2] + m[11];
    if (zc <= 1e-6f)
        return {0.0f, 0.0f, zc};
    return {cam.fx * (xc / zc) + cam.cx, cam.fy * (yc / zc) + cam.cy, zc};
}

// Midpoint two-ray triangulation. Returns false if parallel or behind either camera.
bool triangulate_midpoint(const Camera& ca, float xa, float ya,
                          const Camera& cb, float xb, float yb,
                          float max_reproj_px,
                          std::array<float, 3>& out_xyz,
                          float& out_depth_a,
                          float& out_depth_b) {
    const auto o1 = camera_center(ca);
    const auto o2 = camera_center(cb);
    const auto d1 = world_ray(ca, xa, ya);
    const auto d2 = world_ray(cb, xb, yb);

    const float dot12 = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
    // Require parallax angle >= ~1.5 degrees (cos < 0.99965)
    if (std::abs(dot12) > 0.99965f)
        return false;

    const float denom = 1.0f - dot12 * dot12;
    if (denom < 1e-6f)
        return false;

    const float wx = o2[0] - o1[0];
    const float wy = o2[1] - o1[1];
    const float wz = o2[2] - o1[2];
    const float w_d1 = wx * d1[0] + wy * d1[1] + wz * d1[2];
    const float w_d2 = wx * d2[0] + wy * d2[1] + wz * d2[2];

    const float t1 = (w_d1 - dot12 * w_d2) / denom;
    const float t2 = (dot12 * w_d1 - w_d2) / denom;
    if (t1 <= 0.05f || t2 <= 0.05f)
        return false;

    out_xyz = {
        0.5f * ((o1[0] + t1 * d1[0]) + (o2[0] + t2 * d2[0])),
        0.5f * ((o1[1] + t1 * d1[1]) + (o2[1] + t2 * d2[1])),
        0.5f * ((o1[2] + t1 * d1[2]) + (o2[2] + t2 * d2[2])),
    };

    const auto pa = project_point(ca, out_xyz);
    const auto pb = project_point(cb, out_xyz);
    if (pa[2] <= 0.05f || pb[2] <= 0.05f)
        return false;
    const float err_a = std::hypot(pa[0] - xa, pa[1] - ya);
    const float err_b = std::hypot(pb[0] - xb, pb[1] - yb);
    if (err_a > max_reproj_px || err_b > max_reproj_px)
        return false;

    out_depth_a = pa[2];
    out_depth_b = pb[2];
    return true;
}

// Bilinear resize uint8 RGB -> CHW float32 in [0, 1].
std::vector<float> resize_rgb_01_chw(const std::vector<std::uint8_t>& rgb, int src_w, int src_h, int dst_w, int dst_h) {
    const std::size_t plane = std::size_t(dst_w) * dst_h;
    std::vector<float> out(plane * 3);
    for (int y = 0; y < dst_h; ++y) {
        const float sy = std::clamp((float(y) + 0.5f) * float(src_h) / float(dst_h) - 0.5f, 0.0f, float(src_h - 1));
        const int y0 = int(std::floor(sy));
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float fy = sy - float(y0);
        for (int x = 0; x < dst_w; ++x) {
            const float sx = std::clamp((float(x) + 0.5f) * float(src_w) / float(dst_w) - 0.5f, 0.0f, float(src_w - 1));
            const int x0 = int(std::floor(sx));
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float fx = sx - float(x0);
            const std::size_t o00 = (std::size_t(y0) * src_w + x0) * 3;
            const std::size_t o10 = (std::size_t(y0) * src_w + x1) * 3;
            const std::size_t o01 = (std::size_t(y1) * src_w + x0) * 3;
            const std::size_t o11 = (std::size_t(y1) * src_w + x1) * 3;
            const std::size_t dst_off = std::size_t(y) * dst_w + x;
            for (int c = 0; c < 3; ++c) {
                const float v = (float(rgb[o00 + c]) * (1.0f - fx) + float(rgb[o10 + c]) * fx) * (1.0f - fy) +
                                (float(rgb[o01 + c]) * (1.0f - fx) + float(rgb[o11 + c]) * fx) * fy;
                out[std::size_t(c) * plane + dst_off] = v * (1.0f / 255.0f);
            }
        }
    }
    return out;
}

std::array<float, 3> sample_rgb_u8(const std::vector<std::uint8_t>& rgb, int w, int h, float px, float py) {
    const int x = std::clamp(int(std::lround(px)), 0, w - 1);
    const int y = std::clamp(int(std::lround(py)), 0, h - 1);
    const std::size_t o = (std::size_t(y) * w + x) * 3;
    return {float(rgb[o + 0]), float(rgb[o + 1]), float(rgb[o + 2])};
}

float sample_grid_ch(const std::vector<float>& tensor, int ph, int pw, int channels, int ch, float gx, float gy) {
    if (!std::isfinite(gx) || !std::isfinite(gy) || ph <= 0 || pw <= 0 || channels <= 0)
        return 0.0f;
    gx = std::clamp(gx, 0.0f, float(pw - 1));
    gy = std::clamp(gy, 0.0f, float(ph - 1));
    const int x0 = std::clamp(int(std::floor(gx)), 0, pw - 1);
    const int y0 = std::clamp(int(std::floor(gy)), 0, ph - 1);
    const int x1 = std::min(x0 + 1, pw - 1);
    const int y1 = std::min(y0 + 1, ph - 1);
    const float fx = gx - float(x0);
    const float fy = gy - float(y0);
    const auto at = [&](int x, int y) {
        return tensor[(std::size_t(y) * pw + x) * channels + ch];
    };
    return (at(x0, y0) * (1.0f - fx) + at(x1, y0) * fx) * (1.0f - fy) +
           (at(x0, y1) * (1.0f - fx) + at(x1, y1) * fx) * fy;
}

fs::path roma_trt_cache_dir() {
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata)
        return fs::path(appdata) / "trt-cache" / "romav2-native";
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local)
        return fs::path(local) / "Blitz" / "trt-cache" / "romav2-native";
    return {};
}

struct VoxelKey {
    int64_t x, y, z;
    bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelHash {
    std::size_t operator()(const VoxelKey& k) const noexcept {
        uint64_t h = uint64_t(k.x) * 73856093ull ^ uint64_t(k.y) * 19349663ull ^ uint64_t(k.z) * 83492791ull;
        return std::size_t(h ^ (h >> 33));
    }
};

struct FusedPoint {
    std::array<float, 3> xyz{};
    std::array<float, 3> rgb{};
    float scale{};
    int count{};
};

struct TrajectoryRecord {
    std::array<float, 3> xyz{};
    std::array<int, 3> rgb{};
    float time{};
    float duration{};
    std::array<float, 3> vel{};
    float scale{};
};

} // namespace

fs::path find_roma_onnx_dir(const fs::path& requested_dir) {
    auto has_files = [](const fs::path& d) {
        return !d.empty() &&
               fs::is_regular_file(d / "romav2_dinov3.onnx") &&
               fs::is_regular_file(d / "romav2_matcher.onnx");
    };
    if (has_files(requested_dir))
        return requested_dir;
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata) {
        const fs::path p = fs::path(appdata) / "models" / "romav2-onnx";
        if (has_files(p)) return p;
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        const fs::path p = fs::path(local) / "Blitz" / "models" / "romav2-onnx";
        if (has_files(p)) return p;
    }
    return {};
}

fs::path find_roma_pt_model(const fs::path& requested_pt) {
    if (!requested_pt.empty() && fs::is_regular_file(requested_pt))
        return requested_pt;
    if (const char* appdata = std::getenv("BLITZ_APPDATA"); appdata && *appdata) {
        const fs::path p = fs::path(appdata) / "models" / "romav2.pt";
        if (fs::is_regular_file(p)) return p;
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        const fs::path p = fs::path(local) / "Blitz" / "models" / "romav2.pt";
        if (fs::is_regular_file(p)) return p;
    }
    return {};
}

fs::path find_roma_skeleton_dir(const fs::path& engine_dir) {
    auto has_skels = [](const fs::path& d) {
        return !d.empty() &&
               fs::is_regular_file(d / "romav2_dinov3.skel.onnx") &&
               fs::is_regular_file(d / "romav2_matcher.skel.onnx");
    };
    const std::array<fs::path, 5> candidates = {
        engine_dir / "graphs",
        engine_dir.parent_path() / "graphs",
        engine_dir.parent_path().parent_path() / "src" / "inference" / "graphs",
        engine_dir.parent_path().parent_path().parent_path() / "src" / "inference" / "graphs",
        fs::current_path() / "src" / "inference" / "graphs",
    };
    for (const auto& c : candidates) {
        if (has_skels(c)) return c;
    }
    return {};
}

void reconstruct_dense_roma_native(const fs::path& dataset_manifest,
                                   const fs::path& output_init_path,
                                   const fs::path& roma_source,
                                   const NativeDenseOptions& opts,
                                   const fs::path& skeleton_dir) {
    if (!inference::ort_available())
        throw std::runtime_error("Native ONNX Runtime support is not compiled into this binary");

    const auto t_start = std::chrono::steady_clock::now();
    Dataset dataset = load_capture_views(dataset_manifest);
    if (dataset.views.empty())
        throw std::runtime_error("Dataset has no views: " + dataset_manifest.string());

    // Probe image dimensions for all views.
    for (auto& v : dataset.views) {
        if (v.camera.width <= 0 || v.camera.height <= 0)
            probe_view_image(v);
    }

    // Group non-held-out training views by timestamp (quantized to 1e-5).
    std::map<int64_t, std::vector<std::size_t>> time_groups;
    for (std::size_t i = 0; i < dataset.views.size(); ++i) {
        if (dataset.views[i].held_out)
            continue;
        const int64_t key = int64_t(std::llround(double(dataset.views[i].time) * 100000.0));
        time_groups[key].push_back(i);
    }

    std::vector<std::vector<std::size_t>> all_groups;
    for (auto& [_, indices] : time_groups) {
        if (indices.size() >= 2)
            all_groups.push_back(std::move(indices));
    }

    // Fallback for slightly staggered multi-camera captures (e.g. SelfCap): group by per-camera cadence/frame index.
    if (all_groups.empty()) {
        std::map<std::array<int64_t, 3>, std::vector<std::pair<float, std::size_t>>> by_cam;
        for (std::size_t i = 0; i < dataset.views.size(); ++i) {
            if (dataset.views[i].held_out)
                continue;
            const auto c = camera_center(dataset.views[i].camera);
            const std::array<int64_t, 3> ckey{
                int64_t(std::llround(double(c[0]) * 1000.0)),
                int64_t(std::llround(double(c[1]) * 1000.0)),
                int64_t(std::llround(double(c[2]) * 1000.0)),
            };
            by_cam[ckey].emplace_back(dataset.views[i].time, i);
        }
        std::size_t max_frames = 0;
        for (auto& [_, seq] : by_cam) {
            std::sort(seq.begin(), seq.end());
            max_frames = std::max(max_frames, seq.size());
        }
        for (std::size_t f = 0; f < max_frames; ++f) {
            std::vector<std::size_t> group;
            for (const auto& [_, seq] : by_cam) {
                if (f < seq.size())
                    group.push_back(seq[f].second);
            }
            if (group.size() >= 2)
                all_groups.push_back(std::move(group));
        }
    }

    std::vector<std::vector<std::size_t>> groups;
    for (std::size_t gi = 0; gi < all_groups.size(); ++gi) {
        if (opts.frame_step <= 1 || (int(gi) % opts.frame_step == 0))
            groups.push_back(std::move(all_groups[gi]));
    }
    if (groups.empty())
        throw std::runtime_error("No synchronized multi-view frames found in dataset");

    // Load RoMa v2 ONNX sessions on CUDA EP (FP32 avoids DINOv3 ViT-L/16 LayerNorm FP16 overflow).
    inference::SessionOptions s_opts;
    s_opts.use_trt = false;
    s_opts.use_cuda = true;
    s_opts.fp16 = false;

    inference::OrtSession dino_sess, match_sess;
    if (fs::is_regular_file(roma_source)) {
        const fs::path skels = skeleton_dir.empty() ? find_roma_skeleton_dir() : skeleton_dir;
        if (skels.empty())
            throw std::runtime_error("Missing RoMa v2 graph skeletons (romav2_*.skel.onnx)");
        std::cout << "Init: Loading RoMa v2 weights directly from " << roma_source.filename().string()
                  << " (native C++ .pt reader, zero Python)..." << std::endl;
        inference::PtArchive pt;
        if (!pt.open(roma_source))
            throw std::runtime_error("Failed to open PyTorch checkpoint: " + roma_source.string());
        if (!inference::load_session_from_pt(dino_sess, skels / "romav2_dinov3.skel.onnx", pt, s_opts))
            throw std::runtime_error("Failed to load romav2_dinov3 from " + roma_source.string());
        if (!inference::load_session_from_pt(match_sess, skels / "romav2_matcher.skel.onnx", pt, s_opts))
            throw std::runtime_error("Failed to load romav2_matcher from " + roma_source.string());
    } else {
        std::cout << "Init: Loading native RoMa v2 ONNX models..." << std::endl;
        if (!dino_sess.load(roma_source / "romav2_dinov3.onnx", s_opts))
            throw std::runtime_error("Failed to load romav2_dinov3.onnx");
        if (!match_sess.load(roma_source / "romav2_matcher.onnx", s_opts))
            throw std::runtime_error("Failed to load romav2_matcher.onnx");
    }

    std::cout << "Init: RoMa v2 native backend = " << dino_sess.provider_name()
              << " (" << groups.size() << " synchronized frames)" << std::endl;

    // Infer input resolution from DINOv3 model (512x512 for RoMa v2 fast).
    constexpr int kImgH = 512;
    constexpr int kImgW = 512;

    const float frame_dt = dataset.frame_interval > 0.0f
        ? dataset.frame_interval * float(std::max(1, opts.frame_step))
        : (groups.size() > 1 ? 1.0f / float(groups.size() - 1) : 1.0f);

    struct FrameCloud {
        float time{};
        std::vector<FusedPoint> points;
    };
    std::vector<FrameCloud> frame_clouds;
    frame_clouds.reserve(groups.size());

    std::size_t total_raw_tri = 0;

    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& g = groups[gi];
        const float frame_time = dataset.views[g[0]].time;

        // 1. Decode RGB and run DINOv3 encoder ONCE per view in this frame.
        std::vector<std::vector<std::uint8_t>> rgbs(g.size());
        std::vector<inference::TensorF32> f0s(g.size()), f1s(g.size());
        std::vector<std::array<float, 3>> centers(g.size());

        for (std::size_t k = 0; k < g.size(); ++k) {
            const auto& view = dataset.views[g[k]];
            centers[k] = camera_center(view.camera);
            rgbs[k] = read_rgb(view);
            if (rgbs[k].size() < std::size_t(view.camera.width) * view.camera.height * 3)
                throw std::runtime_error("Decoded RGB buffer too small for view " + std::to_string(g[k]));
            std::vector<float> img_chw = resize_rgb_01_chw(rgbs[k], view.camera.width, view.camera.height, kImgW, kImgH);
            std::vector<inference::NamedInput> ins;
            ins.push_back(inference::NamedInput::from_f32("image", {1, 3, kImgH, kImgW}, std::move(img_chw)));
            auto outs = dino_sess.run_f32(ins, {"feat_0", "feat_1"});
            if (outs.size() != 2)
                throw std::runtime_error("Unexpected romav2_dinov3.onnx outputs");
            f0s[k] = std::move(outs[0]);
            f1s[k] = std::move(outs[1]);
        }
        std::cout << "Init: Encoded " << g.size() << " views for frame " << (gi + 1) << std::endl;

        // 2. Build spatial neighbor pair graph (k nearest cameras per camera).
        std::set<std::pair<std::size_t, std::size_t>> pair_set;
        const int nn = std::clamp(opts.spatial_neighbors, 1, int(g.size()) - 1);
        for (std::size_t i = 0; i < g.size(); ++i) {
            std::vector<std::pair<float, std::size_t>> dists;
            for (std::size_t j = 0; j < g.size(); ++j) {
                if (i == j) continue;
                const float dx = centers[i][0] - centers[j][0];
                const float dy = centers[i][1] - centers[j][1];
                const float dz = centers[i][2] - centers[j][2];
                dists.emplace_back(dx * dx + dy * dy + dz * dz, j);
            }
            std::sort(dists.begin(), dists.end());
            for (int n = 0; n < nn && n < int(dists.size()); ++n) {
                const std::size_t j = dists[n].second;
                pair_set.emplace(std::min(i, j), std::max(i, j));
            }
        }

        // 3. Run RoMa v2 bidirectional matcher on each pair and triangulate reciprocal matches.
        std::vector<FusedPoint> raw_pts;
        std::vector<float> scales;

        for (const auto& [ia, ib] : pair_set) {
            const auto& va = dataset.views[g[ia]];
            const auto& vb = dataset.views[g[ib]];

            std::vector<inference::NamedInput> mins;
            mins.push_back(inference::NamedInput::from_f32("fA0", f0s[ia].shape, f0s[ia].data));
            mins.push_back(inference::NamedInput::from_f32("fA1", f1s[ia].shape, f1s[ia].data));
            mins.push_back(inference::NamedInput::from_f32("fB0", f0s[ib].shape, f0s[ib].data));
            mins.push_back(inference::NamedInput::from_f32("fB1", f1s[ib].shape, f1s[ib].data));

            auto mouts = match_sess.run_f32(mins, {"warp_AB", "confidence_AB", "warp_BA", "confidence_BA"});
            if (mouts.size() != 4)
                throw std::runtime_error("Unexpected romav2_matcher.onnx outputs");

            const auto& warp_ab = mouts[0].data;
            const auto& conf_ab = mouts[1].data;
            const auto& warp_ba = mouts[2].data;
            const auto& conf_ba = mouts[3].data;
            const int warp_h = int(mouts[0].shape[1]);
            const int warp_w = int(mouts[0].shape[2]);
            const int conf_ch = int(mouts[1].shape.back());
            const int grid_stride = (warp_h >= 128) ? 2 : 1;

            const float wa = float(va.camera.width), ha = float(va.camera.height);
            const float wb = float(vb.camera.width), hb = float(vb.camera.height);
            const float patch_px_a = std::max(wa / float(warp_w / grid_stride), ha / float(warp_h / grid_stride));
            const float patch_px_b = std::max(wb / float(warp_w / grid_stride), hb / float(warp_h / grid_stride));

            for (int gy = 0; gy < warp_h; gy += grid_stride) {
                const float ny_a = (float(gy) + 0.5f) / float(warp_h) * 2.0f - 1.0f;
                const float py_a = (ny_a + 1.0f) * 0.5f * ha;
                for (int gx = 0; gx < warp_w; gx += grid_stride) {
                    const std::size_t cell = std::size_t(gy) * warp_w + gx;
                    const float c_ab = sigmoidf_fast(conf_ab[cell * conf_ch]);
                    if (c_ab < opts.confidence_threshold)
                        continue;

                    const float nx_b = warp_ab[cell * 2 + 0];
                    const float ny_b = warp_ab[cell * 2 + 1];
                    if (!std::isfinite(nx_b) || !std::isfinite(ny_b) ||
                        nx_b < -0.99f || nx_b > 0.99f || ny_b < -0.99f || ny_b > 0.99f)
                        continue;

                    // Cycle consistency check via warp_BA & conf_BA.
                    const float gx_b = (nx_b + 1.0f) * 0.5f * float(warp_w) - 0.5f;
                    const float gy_b = (ny_b + 1.0f) * 0.5f * float(warp_h) - 0.5f;
                    const float c_ba = sigmoidf_fast(sample_grid_ch(conf_ba, warp_h, warp_w, conf_ch, 0, gx_b, gy_b));
                    if (!std::isfinite(c_ba) || c_ba < opts.confidence_threshold)
                        continue;
                    const float back_x = sample_grid_ch(warp_ba, warp_h, warp_w, 2, 0, gx_b, gy_b);
                    const float back_y = sample_grid_ch(warp_ba, warp_h, warp_w, 2, 1, gx_b, gy_b);
                    if (!std::isfinite(back_x) || !std::isfinite(back_y))
                        continue;
                    const float nx_a = (float(gx) + 0.5f) / float(warp_w) * 2.0f - 1.0f;
                    const float cycle_err = std::hypot((back_x - nx_a) * 0.5f * float(warp_w),
                                                       (back_y - ny_a) * 0.5f * float(warp_h));
                    if (cycle_err > 3.0f)
                        continue;

                    const float px_a = (nx_a + 1.0f) * 0.5f * wa;
                    const float px_b = (nx_b + 1.0f) * 0.5f * wb;
                    const float py_b = (ny_b + 1.0f) * 0.5f * hb;

                    std::array<float, 3> xyz{};
                    float za = 0.0f, zb = 0.0f;
                    if (!triangulate_midpoint(va.camera, px_a, py_a, vb.camera, px_b, py_b,
                                              opts.max_reproj_error_px, xyz, za, zb)) {
                        continue;
                    }

                    const auto col_a = sample_rgb_u8(rgbs[ia], va.camera.width, va.camera.height, px_a, py_a);
                    const auto col_b = sample_rgb_u8(rgbs[ib], vb.camera.width, vb.camera.height, px_b, py_b);
                    const float sc = 0.35f * std::max((za / va.camera.fx) * patch_px_a,
                                                      (zb / vb.camera.fx) * patch_px_b);

                    FusedPoint fp;
                    fp.xyz = xyz;
                    fp.rgb = {0.5f * (col_a[0] + col_b[0]),
                              0.5f * (col_a[1] + col_b[1]),
                              0.5f * (col_a[2] + col_b[2])};
                    fp.scale = std::clamp(sc, 1e-4f, 1.0f);
                    fp.count = 1;
                    raw_pts.push_back(fp);
                    scales.push_back(fp.scale);
                }
            }
        }

        total_raw_tri += raw_pts.size();

        // 4. Voxel fusion within this frame.
        FrameCloud fc;
        fc.time = frame_time;
        if (!raw_pts.empty()) {
            std::nth_element(scales.begin(), scales.begin() + scales.size() / 2, scales.end());
            const float voxel = std::max(1e-4f, scales[scales.size() / 2] * 1.25f);
            const float inv_v = 1.0f / voxel;
            std::unordered_map<VoxelKey, FusedPoint, VoxelHash> grid;
            grid.reserve(raw_pts.size());
            for (const auto& p : raw_pts) {
                const VoxelKey key{
                    int64_t(std::floor(p.xyz[0] * inv_v)),
                    int64_t(std::floor(p.xyz[1] * inv_v)),
                    int64_t(std::floor(p.xyz[2] * inv_v)),
                };
                auto& acc = grid[key];
                acc.xyz[0] += p.xyz[0];
                acc.xyz[1] += p.xyz[1];
                acc.xyz[2] += p.xyz[2];
                acc.rgb[0] += p.rgb[0];
                acc.rgb[1] += p.rgb[1];
                acc.rgb[2] += p.rgb[2];
                acc.scale += p.scale;
                acc.count += 1;
            }
            fc.points.reserve(grid.size());
            for (auto& [_, acc] : grid) {
                const float inv_c = 1.0f / float(acc.count);
                acc.xyz[0] *= inv_c;
                acc.xyz[1] *= inv_c;
                acc.xyz[2] *= inv_c;
                acc.rgb[0] *= inv_c;
                acc.rgb[1] *= inv_c;
                acc.rgb[2] *= inv_c;
                acc.scale *= inv_c;
                fc.points.push_back(acc);
            }
        }
        frame_clouds.push_back(std::move(fc));

        if ((gi + 1) % 5 == 0 || gi + 1 == groups.size()) {
            std::cout << "Init: Reconstructed frame " << (gi + 1) << "/" << groups.size()
                      << " (" << frame_clouds.back().points.size() << " fused seeds)" << std::endl;
        }
    }

    // 5. Build 4D trajectories: fuse persistent static voxels across frames, emit timed dynamic seeds.
    std::vector<TrajectoryRecord> trajectories;
    std::vector<float> all_scales;
    for (const auto& fc : frame_clouds)
        for (const auto& p : fc.points)
            all_scales.push_back(p.scale);
    if (all_scales.empty())
        throw std::runtime_error("Native RoMa v2 dense reconstruction produced zero 3D points");

    std::nth_element(all_scales.begin(), all_scales.begin() + all_scales.size() / 2, all_scales.end());
    const float static_voxel = std::max(1e-4f, all_scales[all_scales.size() / 2] * 1.5f);
    const float inv_sv = 1.0f / static_voxel;

    struct StaticAccum {
        FusedPoint sum;
        int frames_seen{};
        float first_t{};
        float last_t{};
    };
    std::unordered_map<VoxelKey, StaticAccum, VoxelHash> temporal_grid;
    for (const auto& fc : frame_clouds) {
        std::set<std::array<int64_t, 3>> seen_this_frame;
        for (const auto& p : fc.points) {
            const VoxelKey key{
                int64_t(std::floor(p.xyz[0] * inv_sv)),
                int64_t(std::floor(p.xyz[1] * inv_sv)),
                int64_t(std::floor(p.xyz[2] * inv_sv)),
            };
            auto& st = temporal_grid[key];
            if (st.sum.count == 0)
                st.first_t = fc.time;
            st.last_t = fc.time;
            st.sum.xyz[0] += p.xyz[0];
            st.sum.xyz[1] += p.xyz[1];
            st.sum.xyz[2] += p.xyz[2];
            st.sum.rgb[0] += p.rgb[0];
            st.sum.rgb[1] += p.rgb[1];
            st.sum.rgb[2] += p.rgb[2];
            st.sum.scale += p.scale;
            st.sum.count += 1;
            if (seen_this_frame.insert({key.x, key.y, key.z}).second)
                st.frames_seen += 1;
        }
    }

    const int static_thresh = std::max(2, int(frame_clouds.size()) / 3);
    for (const auto& [_, st] : temporal_grid) {
        if (st.frames_seen >= static_thresh || frame_clouds.size() == 1) {
            const float inv = 1.0f / float(st.sum.count);
            TrajectoryRecord rec;
            rec.xyz = {st.sum.xyz[0] * inv, st.sum.xyz[1] * inv, st.sum.xyz[2] * inv};
            rec.rgb = {
                std::clamp(int(std::lround(st.sum.rgb[0] * inv)), 0, 255),
                std::clamp(int(std::lround(st.sum.rgb[1] * inv)), 0, 255),
                std::clamp(int(std::lround(st.sum.rgb[2] * inv)), 0, 255),
            };
            rec.time = 0.5f * (st.first_t + st.last_t);
            rec.duration = 1.0f;
            rec.vel = {0.0f, 0.0f, 0.0f};
            rec.scale = st.sum.scale * inv;
            trajectories.push_back(rec);
        }
    }

    // Dynamic points: points whose voxel wasn't stationary across the clip.
    if (frame_clouds.size() > 1) {
        const float dyn_dur = std::max(frame_dt * 1.5f, 0.02f);
        for (const auto& fc : frame_clouds) {
            for (const auto& p : fc.points) {
                const VoxelKey key{
                    int64_t(std::floor(p.xyz[0] * inv_sv)),
                    int64_t(std::floor(p.xyz[1] * inv_sv)),
                    int64_t(std::floor(p.xyz[2] * inv_sv)),
                };
                if (temporal_grid[key].frames_seen < static_thresh) {
                    TrajectoryRecord rec;
                    rec.xyz = p.xyz;
                    rec.rgb = {
                        std::clamp(int(std::lround(p.rgb[0])), 0, 255),
                        std::clamp(int(std::lround(p.rgb[1])), 0, 255),
                        std::clamp(int(std::lround(p.rgb[2])), 0, 255),
                    };
                    rec.time = fc.time;
                    rec.duration = dyn_dur;
                    rec.vel = {0.0f, 0.0f, 0.0f};
                    rec.scale = p.scale;
                    trajectories.push_back(rec);
                }
            }
        }
    }

    // Subsample uniformly if exceeding max_trajectories.
    if (opts.max_trajectories > 0 && int(trajectories.size()) > opts.max_trajectories) {
        std::vector<TrajectoryRecord> sub;
        sub.reserve(std::size_t(opts.max_trajectories));
        const double step = double(trajectories.size()) / double(opts.max_trajectories);
        for (int i = 0; i < opts.max_trajectories; ++i)
            sub.push_back(trajectories[std::size_t(double(i) * step)]);
        trajectories.swap(sub);
    }

    // 6. Write output init.bin (Blitz dataset manifest format readable directly by blitz-cli train).
    if (output_init_path.has_parent_path())
        fs::create_directories(output_init_path.parent_path());
    const fs::path out_dir = fs::absolute(output_init_path).parent_path();

    std::ofstream out(output_init_path);
    if (!out)
        throw std::runtime_error("Cannot open output init file: " + output_init_path.string());
    out << "BLITZ_DATASET 1\n";
    out << std::setprecision(9);

    if (dataset.frame_interval > 0.0f)
        out << "frame_interval " << dataset.frame_interval << '\n';

    for (const auto& v : dataset.views) {
        std::error_code ec;
        fs::path rel = fs::relative(fs::absolute(v.image_path), out_dir, ec);
        const std::string img_str = (ec || rel.empty()) ? fs::absolute(v.image_path).generic_u8string() : rel.generic_u8string();
        out << "view " << std::quoted(img_str) << ' ' << v.time << ' ' << (v.held_out ? 1 : 0)
            << ' ' << v.camera.fx << ' ' << v.camera.fy << ' ' << v.camera.cx << ' ' << v.camera.cy;
        for (float m : v.camera.world_to_camera)
            out << ' ' << m;
        out << '\n';
    }

    for (const auto& t : trajectories) {
        out << "trajectory "
            << t.xyz[0] << ' ' << t.xyz[1] << ' ' << t.xyz[2] << ' '
            << t.rgb[0] << ' ' << t.rgb[1] << ' ' << t.rgb[2] << ' '
            << t.time << ' ' << t.duration << ' '
            << t.vel[0] << ' ' << t.vel[1] << ' ' << t.vel[2] << ' '
            << t.scale << '\n';
    }
    if (!out)
        throw std::runtime_error("Failed writing output init file: " + output_init_path.string());

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Init: Native RoMa v2 dense reconstruction complete in " << elapsed << " s ("
              << total_raw_tri << " triangulated -> " << trajectories.size() << " trajectories)" << std::endl;
}

} // namespace blitz
