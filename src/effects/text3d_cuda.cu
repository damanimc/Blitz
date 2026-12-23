#include "effects/text3d_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace blitz::effects {
namespace {

struct TextCacheKey {
    std::string text;
    std::string font;
    bool bold = true;
    std::array<float, 3> color{};
    std::array<float, 3> glow_color{};
    float glow_strength = 0.0f;
    float glow_radius = 0.0f;
    int reveal_chars = -1;

    bool operator==(const TextCacheKey& o) const {
        return text == o.text && font == o.font && bold == o.bold &&
               color == o.color && glow_color == o.glow_color &&
               std::fabs(glow_strength - o.glow_strength) < 1e-4f &&
               std::fabs(glow_radius - o.glow_radius) < 1e-3f &&
               reveal_chars == o.reveal_chars;
    }
};

static void separable_blur_alpha(const std::vector<float>& src,
                                 std::vector<float>& dst,
                                 std::vector<float>& tmp,
                                 int w, int h, float sigma) {
    if (sigma < 0.5f) {
        dst = src;
        return;
    }
    const int rad = std::clamp(int(std::ceil(sigma * 2.5f)), 1, 64);
    std::vector<float> kern(2 * rad + 1);
    float sum = 0.0f;
    const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int i = -rad; i <= rad; ++i) {
        const float v = std::exp(-float(i * i) * inv2s2);
        kern[i + rad] = v;
        sum += v;
    }
    for (float& v : kern) v /= sum;

    tmp.assign(std::size_t(w) * h, 0.0f);
    for (int y = 0; y < h; ++y) {
        const float* row = &src[std::size_t(y) * w];
        float* out = &tmp[std::size_t(y) * w];
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const int xx = std::clamp(x + k, 0, w - 1);
                acc += row[xx] * kern[k + rad];
            }
            out[x] = acc;
        }
    }
    dst.assign(std::size_t(w) * h, 0.0f);
    for (int y = 0; y < h; ++y) {
        float* out = &dst[std::size_t(y) * w];
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const int yy = std::clamp(y + k, 0, h - 1);
                acc += tmp[std::size_t(yy) * w + x] * kern[k + rad];
            }
            out[x] = acc;
        }
    }
}

static bool rasterize_glowing_text_rgba(const TextCacheKey& key,
                                        std::vector<float>& out_rgba,
                                        int& out_w,
                                        int& out_h) {
#ifdef _WIN32
    // Split lines on '\n'
    std::vector<std::wstring> lines;
    {
        std::string cur;
        for (char ch : key.text) {
            if (ch == '\r') continue;
            if (ch == '\n') {
                int n = MultiByteToWideChar(CP_UTF8, 0, cur.c_str(), int(cur.size()), nullptr, 0);
                std::wstring ws(n, L'\0');
                if (n > 0) MultiByteToWideChar(CP_UTF8, 0, cur.c_str(), int(cur.size()), ws.data(), n);
                lines.push_back(std::move(ws));
                cur.clear();
            } else {
                cur.push_back(ch);
            }
        }
        int n = MultiByteToWideChar(CP_UTF8, 0, cur.c_str(), int(cur.size()), nullptr, 0);
        std::wstring ws(n, L'\0');
        if (n > 0) MultiByteToWideChar(CP_UTF8, 0, cur.c_str(), int(cur.size()), ws.data(), n);
        lines.push_back(std::move(ws));
    }
    if (lines.empty()) return false;

    std::wstring wfont;
    {
        int n = MultiByteToWideChar(CP_UTF8, 0, key.font.c_str(), int(key.font.size()), nullptr, 0);
        wfont.resize(n);
        if (n > 0) MultiByteToWideChar(CP_UTF8, 0, key.font.c_str(), int(key.font.size()), wfont.data(), n);
        if (wfont.empty()) wfont = L"Segoe UI";
    }

    const int font_px = 148;
    const int pad = std::clamp(int(std::ceil(key.glow_radius * 2.8f)) + 28, 36, 160);

    HDC hdc = CreateCompatibleDC(nullptr);
    if (!hdc) return false;

    HFONT hfont = CreateFontW(
        -font_px, 0, 0, 0,
        key.bold ? FW_HEAVY : FW_NORMAL,
        FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_OUTLINE_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
        DEFAULT_PITCH | FF_DONTCARE, wfont.c_str());
    HGDIOBJ old_font = SelectObject(hdc, hfont);

    int max_lw = 16;
    int line_h = font_px;
    const int line_gap = int(font_px * 0.14f);
    std::vector<SIZE> sizes(lines.size());
    for (std::size_t i = 0; i < lines.size(); ++i) {
        SIZE sz{0, font_px};
        if (!lines[i].empty())
            GetTextExtentPoint32W(hdc, lines[i].c_str(), int(lines[i].size()), &sz);
        sizes[i] = sz;
        max_lw = std::max(max_lw, int(sz.cx));
        line_h = std::max(line_h, int(sz.cy));
    }
    const int total_th = int(lines.size()) * line_h + int(lines.size() - 1) * line_gap;
    out_w = std::clamp(max_lw + 2 * pad, 64, 2048);
    out_h = std::clamp(total_th + 2 * pad, 64, 1536);

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = out_w;
    bmi.bmiHeader.biHeight = -out_h; // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HBITMAP hbmp = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!hbmp || !bits) {
        SelectObject(hdc, old_font);
        DeleteObject(hfont);
        DeleteDC(hdc);
        return false;
    }
    HGDIOBJ old_bmp = SelectObject(hdc, hbmp);
    std::memset(bits, 0, std::size_t(out_w) * out_h * 4);

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(255, 255, 255));
    int y = (out_h - total_th) / 2;
    int remaining = key.reveal_chars; // < 0 means draw full string
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const int x = (out_w - int(sizes[i].cx)) / 2;
        if (!lines[i].empty()) {
            int draw_len = int(lines[i].size());
            if (remaining >= 0) {
                draw_len = std::min(draw_len, remaining);
                remaining -= draw_len;
            }
            if (draw_len > 0)
                TextOutW(hdc, x, y, lines[i].c_str(), draw_len);
        }
        y += line_h + line_gap;
    }
    GdiFlush();

    // Extract grayscale coverage alpha in [0, 1]
    const auto* bgra = static_cast<const std::uint8_t*>(bits);
    const std::size_t npix = std::size_t(out_w) * out_h;
    std::vector<float> core_a(npix, 0.0f);
    for (std::size_t i = 0; i < npix; ++i) {
        // Use green channel of antialiased white-on-black text
        core_a[i] = float(bgra[i * 4 + 1]) * (1.0f / 255.0f);
    }

    SelectObject(hdc, old_bmp);
    SelectObject(hdc, old_font);
    DeleteObject(hbmp);
    DeleteObject(hfont);
    DeleteDC(hdc);

    // Multi-radius outer glow (inner halo + wide soft bloom)
    std::vector<float> g_inner, g_outer, tmp;
    if (key.glow_strength > 1e-3f && key.glow_radius > 0.5f) {
        separable_blur_alpha(core_a, g_inner, tmp, out_w, out_h, std::max(1.5f, key.glow_radius * 0.35f));
        separable_blur_alpha(core_a, g_outer, tmp, out_w, out_h, std::max(3.0f, key.glow_radius));
    }

    out_rgba.resize(npix * 4);
    const float cr = key.color[0], cg = key.color[1], cb = key.color[2];
    const float gr = key.glow_color[0], gg = key.glow_color[1], gb = key.glow_color[2];
    const float gs = key.glow_strength;

    for (std::size_t i = 0; i < npix; ++i) {
        const float ca = core_a[i];
        const float ga = (!g_outer.empty())
            ? std::clamp((g_inner[i] * 0.90f + g_outer[i] * 1.15f) * gs, 0.0f, 1.0f)
            : 0.0f;
        // Porter-Duff over: core text over glow halo
        const float out_a = ca + ga * (1.0f - ca);
        float rr = 0.0f, rg = 0.0f, rb = 0.0f;
        if (out_a > 1e-5f) {
            rr = (cr * ca + gr * ga * (1.0f - ca)) / out_a;
            rg = (cg * ca + gg * ga * (1.0f - ca)) / out_a;
            rb = (cb * ca + gb * ga * (1.0f - ca)) / out_a;
        }
        out_rgba[i * 4 + 0] = std::clamp(rr, 0.0f, 1.0f);
        out_rgba[i * 4 + 1] = std::clamp(rg, 0.0f, 1.0f);
        out_rgba[i * 4 + 2] = std::clamp(rb, 0.0f, 1.0f);
        out_rgba[i * 4 + 3] = std::clamp(out_a, 0.0f, 1.0f);
    }
    return true;
#else
    (void)key; (void)out_rgba; (void)out_w; (void)out_h;
    return false;
#endif
}

struct Text3DParams {
    float cam_o[3];
    float cam_r[3];
    float cam_d[3];
    float cam_f[3];
    float fx, fy, cx, cy;
    float center[3];
    float right[3];
    float up[3];
    float normal[3];
    float half_w, half_h;
    float alpha;
    float depth_feather;
    int tex_w, tex_h;
    int depth_test;
};

__device__ inline float smoothstep_f(float e0, float e1, float x) {
    const float t = fminf(fmaxf((x - e0) / fmaxf(e1 - e0, 1e-5f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__global__ void composite_text3d_kernel(float* rgb,
                                        const float* depth,
                                        const float* tex_rgba,
                                        int width,
                                        int height,
                                        Text3DParams p) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u >= width || v >= height) return;

    const float dx = (float(u) + 0.5f - p.cx) / p.fx;
    const float dy = (float(v) + 0.5f - p.cy) / p.fy;
    // Ray direction in world space scaled so ray parameter == camera-space Z depth!
    const float rx = p.cam_r[0] * dx + p.cam_d[0] * dy + p.cam_f[0];
    const float ry = p.cam_r[1] * dx + p.cam_d[1] * dy + p.cam_f[1];
    const float rz = p.cam_r[2] * dx + p.cam_d[2] * dy + p.cam_f[2];

    const float denom = rx * p.normal[0] + ry * p.normal[1] + rz * p.normal[2];
    if (fabsf(denom) < 1e-6f) return;

    const float ox = p.center[0] - p.cam_o[0];
    const float oy = p.center[1] - p.cam_o[1];
    const float oz = p.center[2] - p.cam_o[2];
    const float z_text = (ox * p.normal[0] + oy * p.normal[1] + oz * p.normal[2]) / denom;
    if (z_text <= 1e-3f) return;

    const float hx = p.cam_o[0] + rx * z_text - p.center[0];
    const float hy = p.cam_o[1] + ry * z_text - p.center[1];
    const float hz = p.cam_o[2] + rz * z_text - p.center[2];

    const float lx = (hx * p.right[0] + hy * p.right[1] + hz * p.right[2]) / p.half_w;
    const float ly = (hx * p.up[0]    + hy * p.up[1]    + hz * p.up[2])    / p.half_h;
    const float tu = 0.5f + 0.5f * lx;
    const float tv = 0.5f - 0.5f * ly;
    if (tu < 0.0f || tu > 1.0f || tv < 0.0f || tv > 1.0f) return;

    // Bilinear sample RGBA text texture
    const float fx_t = tu * float(p.tex_w - 1);
    const float fy_t = tv * float(p.tex_h - 1);
    const int x0 = min(max(int(floorf(fx_t)), 0), p.tex_w - 1);
    const int y0 = min(max(int(floorf(fy_t)), 0), p.tex_h - 1);
    const int x1 = min(x0 + 1, p.tex_w - 1);
    const int y1 = min(y0 + 1, p.tex_h - 1);
    const float wx = fx_t - float(x0);
    const float wy = fy_t - float(y0);

    auto fetch = [&](int x, int y, int c) {
        return tex_rgba[(std::size_t(y) * p.tex_w + x) * 4 + c];
    };
    float tr = (1.f - wy) * ((1.f - wx) * fetch(x0, y0, 0) + wx * fetch(x1, y0, 0)) +
               wy * ((1.f - wx) * fetch(x0, y1, 0) + wx * fetch(x1, y1, 0));
    float tg = (1.f - wy) * ((1.f - wx) * fetch(x0, y0, 1) + wx * fetch(x1, y0, 1)) +
               wy * ((1.f - wx) * fetch(x0, y1, 1) + wx * fetch(x1, y1, 1));
    float tb = (1.f - wy) * ((1.f - wx) * fetch(x0, y0, 2) + wx * fetch(x1, y0, 2)) +
               wy * ((1.f - wx) * fetch(x0, y1, 2) + wx * fetch(x1, y1, 2));
    float ta = (1.f - wy) * ((1.f - wx) * fetch(x0, y0, 3) + wx * fetch(x1, y0, 3)) +
               wy * ((1.f - wx) * fetch(x0, y1, 3) + wx * fetch(x1, y1, 3));

    ta *= p.alpha;
    if (ta <= 1e-4f) return;

    // True 3D depth test against the 4DGS surface depth buffer!
    if (p.depth_test && depth) {
        const float z_scene = depth[std::size_t(v) * width + u];
        const float feather = fmaxf(0.01f, z_text * p.depth_feather);
        const float vis = smoothstep_f(z_text - feather, z_text + feather, z_scene);
        ta *= vis;
        if (ta <= 1e-4f) return;
    }

    const std::size_t idx = (std::size_t(v) * width + u) * 3;
    const float inv = 1.0f - ta * 0.88f;
    rgb[idx + 0] = fminf(1.0f, fmaxf(0.0f, rgb[idx + 0] * inv + tr * ta));
    rgb[idx + 1] = fminf(1.0f, fmaxf(0.0f, rgb[idx + 1] * inv + tg * ta));
    rgb[idx + 2] = fminf(1.0f, fmaxf(0.0f, rgb[idx + 2] * inv + tb * ta));
}

} // namespace

struct GpuText3DRenderer::Impl {
    bool has_cache = false;
    TextCacheKey cache_key;
    int tex_w = 0;
    int tex_h = 0;
    float* d_tex = nullptr;
    std::size_t d_tex_cap = 0;

    ~Impl() {
        if (d_tex) cudaFree(d_tex);
    }
};

GpuText3DRenderer::GpuText3DRenderer() : impl_(std::make_unique<Impl>()) {}
GpuText3DRenderer::~GpuText3DRenderer() = default;

void GpuText3DRenderer::composite(float* d_rgb,
                                  const float* d_depth,
                                  int width,
                                  int height,
                                  const Camera& camera,
                                  const std::array<double, 12>& c2w,
                                  const EvaluatedText3D& text3d,
                                  cudaStream_t stream) {
    if (!d_rgb || width <= 0 || height <= 0 || text3d.text.empty() || text3d.alpha <= 1e-4f)
        return;

    TextCacheKey key{
        text3d.text, text3d.font, text3d.bold,
        text3d.color, text3d.glow_color,
        text3d.glow_strength, text3d.glow_radius,
        text3d.reveal_chars
    };
    if (!impl_->has_cache || !(impl_->cache_key == key)) {
        std::vector<float> rgba;
        int tw = 0, th = 0;
        if (!rasterize_glowing_text_rgba(key, rgba, tw, th) || tw <= 0 || th <= 0)
            return;
        const std::size_t needed = rgba.size();
        if (needed > impl_->d_tex_cap) {
            if (impl_->d_tex) cudaFree(impl_->d_tex);
            impl_->d_tex = nullptr;
            if (cudaMalloc(&impl_->d_tex, needed * sizeof(float)) != cudaSuccess)
                return;
            impl_->d_tex_cap = needed;
        }
        cudaMemcpyAsync(impl_->d_tex, rgba.data(), needed * sizeof(float), cudaMemcpyHostToDevice, stream);
        impl_->tex_w = tw;
        impl_->tex_h = th;
        impl_->cache_key = std::move(key);
        impl_->has_cache = true;
    }

    Text3DParams p{};
    p.cam_o[0] = float(c2w[3]);  p.cam_o[1] = float(c2w[7]);  p.cam_o[2] = float(c2w[11]);
    p.cam_r[0] = float(c2w[0]);  p.cam_r[1] = float(c2w[4]);  p.cam_r[2] = float(c2w[8]);
    p.cam_d[0] = float(c2w[1]);  p.cam_d[1] = float(c2w[5]);  p.cam_d[2] = float(c2w[9]);
    p.cam_f[0] = float(c2w[2]);  p.cam_f[1] = float(c2w[6]);  p.cam_f[2] = float(c2w[10]);
    p.fx = camera.fx;
    p.fy = camera.fy;
    p.cx = camera.cx;
    p.cy = camera.cy;

    p.center[0] = text3d.center[0]; p.center[1] = text3d.center[1]; p.center[2] = text3d.center[2];
    p.right[0] = text3d.right[0];   p.right[1] = text3d.right[1];   p.right[2] = text3d.right[2];
    p.up[0] = text3d.up[0];         p.up[1] = text3d.up[1];         p.up[2] = text3d.up[2];
    // Plane normal = right x up
    float nx = p.right[1] * p.up[2] - p.right[2] * p.up[1];
    float ny = p.right[2] * p.up[0] - p.right[0] * p.up[2];
    float nz = p.right[0] * p.up[1] - p.right[1] * p.up[0];
    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen < 1e-6f) return;
    p.normal[0] = nx / nlen; p.normal[1] = ny / nlen; p.normal[2] = nz / nlen;

    const float aspect = float(impl_->tex_w) / float(std::max(1, impl_->tex_h));
    p.half_h = std::max(0.01f, text3d.height_world * 0.5f);
    p.half_w = p.half_h * aspect;
    p.alpha = text3d.alpha;
    p.depth_feather = text3d.depth_feather;
    p.tex_w = impl_->tex_w;
    p.tex_h = impl_->tex_h;
    p.depth_test = (text3d.depth_test && d_depth != nullptr) ? 1 : 0;

    const dim3 block(16, 16);
    const dim3 grid((width + 15) / 16, (height + 15) / 16);
    composite_text3d_kernel<<<grid, block, 0, stream>>>(d_rgb, d_depth, impl_->d_tex, width, height, p);
}

} // namespace blitz::effects
