#include "mf_media.hpp"

#ifdef _WIN32

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <propvarutil.h>
#include <wrl/client.h>

namespace blitz::mf {
namespace {

using Microsoft::WRL::ComPtr;

class MfScope {
public:
    MfScope() {
        const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        co_ok_ = SUCCEEDED(co);
        // RPC_E_CHANGED_MODE means the thread is already initialized as STA; COM is still usable.
        mf_ok_ = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
    }
    ~MfScope() {
        if (mf_ok_) MFShutdown();
        if (co_ok_) CoUninitialize();
    }
    MfScope(const MfScope&) = delete;
    MfScope& operator=(const MfScope&) = delete;
    bool ok() const { return mf_ok_; }

private:
    bool co_ok_{false};
    bool mf_ok_{false};
};

HRESULT make_reader(const std::filesystem::path& path, bool video_processing,
                    ComPtr<IMFSourceReader>& reader) {
    ComPtr<IMFAttributes> attrs;
    if (video_processing) {
        const HRESULT hr = MFCreateAttributes(&attrs, 2);
        if (FAILED(hr)) return hr;
        attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    }
    return MFCreateSourceReaderFromURL(path.c_str(), attrs.Get(), &reader);
}

void unpack_rgb32_to_rgb24(const BYTE* src, LONG stride, int width, int height,
                           std::vector<unsigned char>& dst) {
    dst.resize(std::size_t(width) * std::size_t(height) * 3);
    const bool bottom_up = stride < 0;
    const std::ptrdiff_t abs_stride = bottom_up ? -static_cast<std::ptrdiff_t>(stride)
                                                : static_cast<std::ptrdiff_t>(stride);
    for (int y = 0; y < height; ++y) {
        const int sy = bottom_up ? (height - 1 - y) : y;
        const BYTE* row = src + std::ptrdiff_t(sy) * abs_stride;
        unsigned char* out = dst.data() + std::size_t(y) * std::size_t(width) * 3;
        for (int x = 0; x < width; ++x) {
            out[x * 3 + 0] = row[x * 4 + 2]; // R
            out[x * 3 + 1] = row[x * 4 + 1]; // G
            out[x * 3 + 2] = row[x * 4 + 0]; // B
        }
    }
}

void pack_rgb24_to_rgb32_bottom_up(const unsigned char* src, int width, int height,
                                   BYTE* dst) {
    const std::size_t row_bytes = std::size_t(width) * 4;
    for (int y = 0; y < height; ++y) {
        const unsigned char* in = src + std::size_t(y) * std::size_t(width) * 3;
        BYTE* out = dst + std::size_t(height - 1 - y) * row_bytes;
        for (int x = 0; x < width; ++x) {
            out[x * 4 + 0] = in[x * 3 + 2]; // B
            out[x * 4 + 1] = in[x * 3 + 1]; // G
            out[x * 4 + 2] = in[x * 3 + 0]; // R
            out[x * 4 + 3] = 255;           // A
        }
    }
}

} // namespace

bool probe_video(const std::filesystem::path& path, ProbeResult& out) {
    out = {};
    MfScope mf;
    if (!mf.ok()) return false;

    ComPtr<IMFSourceReader> reader;
    if (FAILED(make_reader(path, false, reader))) return false;

    ComPtr<IMFMediaType> type;
    if (FAILED(reader->GetCurrentMediaType(DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &type)))
        return false;

    UINT32 w = 0, h = 0;
    if (FAILED(MFGetAttributeSize(type.Get(), MF_MT_FRAME_SIZE, &w, &h)) || !w || !h)
        return false;
    out.width = int(w);
    out.height = int(h);

    UINT32 num = 0, den = 0;
    if (SUCCEEDED(MFGetAttributeRatio(type.Get(), MF_MT_FRAME_RATE, &num, &den)) && den > 0)
        out.fps = double(num) / double(den);

    PROPVARIANT var;
    PropVariantInit(&var);
    if (SUCCEEDED(reader->GetPresentationAttribute(DWORD(MF_SOURCE_READER_MEDIASOURCE),
                                                   MF_PD_DURATION, &var))) {
        if (var.vt == VT_UI8)
            out.duration = double(var.uhVal.QuadPart) / 1e7;
        else if (var.vt == VT_I8)
            out.duration = double(var.hVal.QuadPart) / 1e7;
    }
    PropVariantClear(&var);

    ComPtr<IMFMediaType> audio_type;
    out.has_audio = SUCCEEDED(
        reader->GetCurrentMediaType(DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM), &audio_type));
    return true;
}

bool extract_mono_pcm(const std::filesystem::path& path, int sample_rate,
                      double max_seconds, std::vector<float>& out) {
    out.clear();
    if (sample_rate <= 0) return false;
    MfScope mf;
    if (!mf.ok()) return false;

    ComPtr<IMFSourceReader> reader;
    if (FAILED(make_reader(path, false, reader))) return false;

    ComPtr<IMFMediaType> req_type;
    if (FAILED(MFCreateMediaType(&req_type))) return false;
    req_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    req_type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float);
    req_type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 1);
    req_type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, UINT32(sample_rate));

    bool direct = SUCCEEDED(reader->SetCurrentMediaType(
        DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM), nullptr, req_type.Get()));
    int src_rate = sample_rate;
    int src_channels = 1;
    if (!direct) {
        ComPtr<IMFMediaType> fallback;
        if (FAILED(MFCreateMediaType(&fallback))) return false;
        fallback->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
        fallback->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float);
        if (FAILED(reader->SetCurrentMediaType(
                DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM), nullptr, fallback.Get())))
            return false;
    }

    ComPtr<IMFMediaType> actual;
    if (SUCCEEDED(reader->GetCurrentMediaType(DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM), &actual))) {
        UINT32 ch = 0, sr = 0;
        if (SUCCEEDED(actual->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch)) && ch > 0)
            src_channels = int(ch);
        if (SUCCEEDED(actual->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &sr)) && sr > 0)
            src_rate = int(sr);
    }

    std::vector<float> mono_src;
    const std::size_t max_src_samples = max_seconds > 0.0
        ? std::size_t(std::ceil(max_seconds * double(src_rate)))
        : SIZE_MAX;

    for (;;) {
        DWORD stream_idx = 0, flags = 0;
        LONGLONG ts = 0;
        ComPtr<IMFSample> sample;
        const HRESULT hr = reader->ReadSample(
            DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM), 0, &stream_idx, &flags, &ts, &sample);
        if (FAILED(hr)) return false;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (!sample) continue;

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(&buf))) continue;
        BYTE* data = nullptr;
        DWORD max_len = 0, cur_len = 0;
        if (FAILED(buf->Lock(&data, &max_len, &cur_len))) continue;
        const std::size_t frames = cur_len / (sizeof(float) * std::size_t(src_channels));
        const float* f = reinterpret_cast<const float*>(data);
        const std::size_t old_size = mono_src.size();
        mono_src.resize(old_size + frames);
        const float inv_ch = 1.f / float(src_channels);
        for (std::size_t i = 0; i < frames; ++i) {
            float sum = 0.f;
            for (int c = 0; c < src_channels; ++c)
                sum += f[i * std::size_t(src_channels) + std::size_t(c)];
            mono_src[old_size + i] = sum * inv_ch;
        }
        buf->Unlock();
        if (mono_src.size() >= max_src_samples) {
            mono_src.resize(max_src_samples);
            break;
        }
    }

    if (mono_src.empty()) return false;
    if (src_rate == sample_rate) {
        out = std::move(mono_src);
        return true;
    }

    const double ratio = double(src_rate) / double(sample_rate);
    const std::size_t out_len = std::size_t(std::floor(double(mono_src.size()) / ratio));
    out.resize(out_len);
    for (std::size_t i = 0; i < out_len; ++i) {
        const double pos = double(i) * ratio;
        const std::size_t idx = std::min(std::size_t(pos), mono_src.size() - 1);
        const std::size_t next = std::min(idx + 1, mono_src.size() - 1);
        const float t = float(pos - double(idx));
        out[i] = mono_src[idx] * (1.f - t) + mono_src[next] * t;
    }
    return !out.empty();
}

bool extract_still_rgb(const std::filesystem::path& path, double seek_seconds,
                       int& width, int& height, std::vector<unsigned char>& rgb) {
    width = 0;
    height = 0;
    rgb.clear();
    MfScope mf;
    if (!mf.ok()) return false;

    ComPtr<IMFSourceReader> reader;
    if (FAILED(make_reader(path, true, reader))) return false;

    ComPtr<IMFMediaType> rgb_type;
    if (FAILED(MFCreateMediaType(&rgb_type))) return false;
    rgb_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    rgb_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    if (FAILED(reader->SetCurrentMediaType(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, rgb_type.Get())))
        return false;

    ComPtr<IMFMediaType> actual;
    if (FAILED(reader->GetCurrentMediaType(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &actual)))
        return false;

    UINT32 w = 0, h = 0;
    if (FAILED(MFGetAttributeSize(actual.Get(), MF_MT_FRAME_SIZE, &w, &h)) || !w || !h)
        return false;

    INT32 default_stride = 0;
    if (FAILED(actual->GetUINT32(MF_MT_DEFAULT_STRIDE, reinterpret_cast<UINT32*>(&default_stride))))
        default_stride = INT32(w) * 4;

    if (seek_seconds > 0.0) {
        PROPVARIANT pos;
        PropVariantInit(&pos);
        pos.vt = VT_I8;
        pos.hVal.QuadPart = LONGLONG(seek_seconds * 1e7);
        reader->SetCurrentPosition(GUID_NULL, pos);
        PropVariantClear(&pos);
    }

    const LONGLONG target_hns = seek_seconds > 0.0 ? LONGLONG(seek_seconds * 1e7) : 0;
    for (;;) {
        DWORD stream_idx = 0, flags = 0;
        LONGLONG ts = 0;
        ComPtr<IMFSample> sample;
        const HRESULT hr = reader->ReadSample(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), 0, &stream_idx, &flags, &ts, &sample);
        if (FAILED(hr)) return false;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) return false;
        if (!sample) continue;
        if (target_hns > 0 && ts + 50000 < target_hns) continue;

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(&buf))) continue;

        BYTE* data = nullptr;
        LONG pitch = default_stride;
        ComPtr<IMF2DBuffer> buf2d;
        if (SUCCEEDED(buf.As(&buf2d))) {
            if (FAILED(buf2d->Lock2D(&data, &pitch))) continue;
            unpack_rgb32_to_rgb24(data, pitch, int(w), int(h), rgb);
            buf2d->Unlock2D();
        } else {
            DWORD max_len = 0, cur_len = 0;
            if (FAILED(buf->Lock(&data, &max_len, &cur_len))) continue;
            unpack_rgb32_to_rgb24(data, default_stride, int(w), int(h), rgb);
            buf->Unlock();
        }
        width = int(w);
        height = int(h);
        return true;
    }
}

bool decode_video_frames(
    const std::filesystem::path& path, double start_sec, double end_sec, double target_fps,
    const std::function<bool(int index, double pts_sec, int width, int height, const unsigned char* rgb)>& on_frame) {
    if (target_fps <= 0.0 || !on_frame) return false;
    MfScope mf;
    if (!mf.ok()) return false;

    ComPtr<IMFSourceReader> reader;
    if (FAILED(make_reader(path, true, reader))) return false;

    ComPtr<IMFMediaType> rgb_type;
    if (FAILED(MFCreateMediaType(&rgb_type))) return false;
    rgb_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    rgb_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    if (FAILED(reader->SetCurrentMediaType(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, rgb_type.Get())))
        return false;

    ComPtr<IMFMediaType> actual;
    if (FAILED(reader->GetCurrentMediaType(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &actual)))
        return false;

    UINT32 w = 0, h = 0;
    if (FAILED(MFGetAttributeSize(actual.Get(), MF_MT_FRAME_SIZE, &w, &h)) || !w || !h)
        return false;

    INT32 default_stride = 0;
    if (FAILED(actual->GetUINT32(MF_MT_DEFAULT_STRIDE, reinterpret_cast<UINT32*>(&default_stride))))
        default_stride = INT32(w) * 4;

    if (start_sec > 0.0) {
        PROPVARIANT pos;
        PropVariantInit(&pos);
        pos.vt = VT_I8;
        pos.hVal.QuadPart = LONGLONG(start_sec * 1e7);
        reader->SetCurrentPosition(GUID_NULL, pos);
        PropVariantClear(&pos);
    }

    const double step = 1.0 / target_fps;
    double next_target = std::max(0.0, start_sec);
    const double limit_end = end_sec > start_sec ? end_sec : 1e12;
    int emitted = 0;
    std::vector<unsigned char> rgb;

    for (;;) {
        DWORD stream_idx = 0, flags = 0;
        LONGLONG ts = 0;
        ComPtr<IMFSample> sample;
        const HRESULT hr = reader->ReadSample(
            DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM), 0, &stream_idx, &flags, &ts, &sample);
        if (FAILED(hr)) return false;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (!sample) continue;

        const double pts = double(ts) / 1e7;
        if (pts + 1e-4 < next_target) continue;
        if (pts > limit_end + step * 0.5) break;

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(&buf))) continue;

        BYTE* data = nullptr;
        LONG pitch = default_stride;
        ComPtr<IMF2DBuffer> buf2d;
        if (SUCCEEDED(buf.As(&buf2d))) {
            if (FAILED(buf2d->Lock2D(&data, &pitch))) continue;
            unpack_rgb32_to_rgb24(data, pitch, int(w), int(h), rgb);
            buf2d->Unlock2D();
        } else {
            DWORD max_len = 0, cur_len = 0;
            if (FAILED(buf->Lock(&data, &max_len, &cur_len))) continue;
            unpack_rgb32_to_rgb24(data, default_stride, int(w), int(h), rgb);
            buf->Unlock();
        }

        if (!on_frame(emitted, pts, int(w), int(h), rgb.data()))
            break;
        ++emitted;
        next_target = std::max(next_target + step, pts + step * 0.25);
    }
    return emitted > 0;
}

bool extract_visual_motion(const std::filesystem::path& path, double max_seconds,
                           std::vector<float>& out) {
    out.clear();
    constexpr int kGridW = 160;
    constexpr int kGridH = 90;
    std::vector<float> prev(kGridW * kGridH);
    bool has_prev = false;

    const bool ok = decode_video_frames(
        path, 0.0, max_seconds > 0.0 ? max_seconds : 120.0, 50.0,
        [&](int, double, int w, int h, const unsigned char* rgb) {
            std::vector<float> curr(kGridW * kGridH);
            for (int y = 0; y < kGridH; ++y) {
                const int sy = std::min(h - 1, (y * h) / kGridH);
                const unsigned char* row = rgb + std::size_t(sy) * std::size_t(w) * 3;
                for (int x = 0; x < kGridW; ++x) {
                    const int sx = std::min(w - 1, (x * w) / kGridW);
                    const unsigned char* px = row + sx * 3;
                    curr[std::size_t(y) * kGridW + x] =
                        (0.299f * px[0] + 0.587f * px[1] + 0.114f * px[2]) / 255.f;
                }
            }
            if (has_prev) {
                double sum = 0.0;
                for (std::size_t i = 0; i < curr.size(); ++i)
                    sum += std::abs(double(curr[i] - prev[i]));
                out.push_back(float(sum / double(curr.size())));
            }
            prev = std::move(curr);
            has_prev = true;
            return true;
        });
    return ok && !out.empty();
}

struct Mp4Writer::Impl {
    MfScope mf;
    ComPtr<IMFSinkWriter> writer;
    DWORD stream_idx{0};
    int width{0};
    int height{0};
    double fps{30.0};
    LONGLONG frame_duration{0};
    int frame_index{0};
    bool opened{false};
    bool finished{false};
};

Mp4Writer::~Mp4Writer() {
    if (impl_) {
        if (impl_->opened && !impl_->finished)
            finish();
        delete impl_;
        impl_ = nullptr;
    }
}

bool Mp4Writer::open(const std::filesystem::path& output, int width, int height, double fps) {
    if (impl_) { delete impl_; impl_ = nullptr; }
    if (width <= 0 || height <= 0 || (width % 2) != 0 || (height % 2) != 0 || fps <= 0.0)
        return false;

    auto* s = new Impl();
    if (!s->mf.ok()) { delete s; return false; }

    std::error_code ec;
    if (output.has_parent_path())
        std::filesystem::create_directories(output.parent_path(), ec);

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 1))) { delete s; return false; }
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);

    if (FAILED(MFCreateSinkWriterFromURL(output.c_str(), nullptr, attrs.Get(), &s->writer))) {
        delete s;
        return false;
    }

    const UINT32 fps_num = UINT32(std::max<long long>(1, std::llround(fps * 1000.0)));
    const UINT32 fps_den = 1000;
    const UINT32 bitrate = UINT32(std::clamp(
        double(width) * double(height) * fps * 0.25, 4'000'000.0, 40'000'000.0));

    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(&out_type))) { delete s; return false; }
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    out_type->SetUINT32(MF_MT_AVG_BITRATE, bitrate);
    out_type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(out_type.Get(), MF_MT_FRAME_SIZE, UINT32(width), UINT32(height));
    MFSetAttributeRatio(out_type.Get(), MF_MT_FRAME_RATE, fps_num, fps_den);
    MFSetAttributeRatio(out_type.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);

    if (FAILED(s->writer->AddStream(out_type.Get(), &s->stream_idx))) {
        delete s;
        return false;
    }

    ComPtr<IMFMediaType> in_type;
    if (FAILED(MFCreateMediaType(&in_type))) { delete s; return false; }
    in_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    in_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    in_type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(in_type.Get(), MF_MT_FRAME_SIZE, UINT32(width), UINT32(height));
    MFSetAttributeRatio(in_type.Get(), MF_MT_FRAME_RATE, fps_num, fps_den);
    MFSetAttributeRatio(in_type.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    if (FAILED(s->writer->SetInputMediaType(s->stream_idx, in_type.Get(), nullptr))) {
        delete s;
        return false;
    }

    if (FAILED(s->writer->BeginWriting())) {
        delete s;
        return false;
    }

    s->width = width;
    s->height = height;
    s->fps = fps;
    s->frame_duration = LONGLONG(std::llround(1e7 / fps));
    s->opened = true;
    impl_ = s;
    return true;
}

bool Mp4Writer::write_frame(const unsigned char* rgb, std::size_t bytes) {
    if (!impl_ || !impl_->opened || impl_->finished || !rgb) return false;
    const std::size_t expected = std::size_t(impl_->width) * std::size_t(impl_->height) * 3;
    if (bytes != expected) return false;

    const DWORD frame_bytes = DWORD(std::size_t(impl_->width) * std::size_t(impl_->height) * 4);
    ComPtr<IMFMediaBuffer> buf;
    if (FAILED(MFCreateMemoryBuffer(frame_bytes, &buf))) return false;
    BYTE* dst = nullptr;
    if (FAILED(buf->Lock(&dst, nullptr, nullptr))) return false;
    pack_rgb24_to_rgb32_bottom_up(rgb, impl_->width, impl_->height, dst);
    buf->Unlock();
    buf->SetCurrentLength(frame_bytes);

    ComPtr<IMFSample> sample;
    if (FAILED(MFCreateSample(&sample))) return false;
    sample->AddBuffer(buf.Get());
    sample->SetSampleTime(LONGLONG(impl_->frame_index) * impl_->frame_duration);
    sample->SetSampleDuration(impl_->frame_duration);
    if (FAILED(impl_->writer->WriteSample(impl_->stream_idx, sample.Get()))) return false;
    ++impl_->frame_index;
    return true;
}

bool Mp4Writer::finish() {
    if (!impl_ || !impl_->opened || impl_->finished) return false;
    impl_->finished = true;
    if (impl_->frame_index == 0) return false;
    return SUCCEEDED(impl_->writer->Finalize());
}

bool encode_mp4_from_rgb_frames(
    const std::filesystem::path& output, int width, int height, double fps,
    const std::function<bool(int index, std::vector<unsigned char>& rgb)>& next_frame) {
    Mp4Writer writer;
    if (!writer.open(output, width, height, fps)) return false;
    std::vector<unsigned char> rgb;
    for (int i = 0; next_frame(i, rgb); ++i) {
        if (!writer.write_frame(rgb.data(), rgb.size())) return false;
    }
    return writer.finish();
}

} // namespace blitz::mf

#else

namespace blitz::mf {
bool probe_video(const std::filesystem::path&, ProbeResult&) { return false; }
bool extract_mono_pcm(const std::filesystem::path&, int, double, std::vector<float>&) { return false; }
bool extract_visual_motion(const std::filesystem::path&, double, std::vector<float>&) { return false; }
bool extract_still_rgb(const std::filesystem::path&, double, int&, int&, std::vector<unsigned char>&) { return false; }
bool decode_video_frames(
    const std::filesystem::path&, double, double, double,
    const std::function<bool(int, double, int, int, const unsigned char*)>&) { return false; }
bool encode_mp4_from_rgb_frames(const std::filesystem::path&, int, int, double,
                                const std::function<bool(int, std::vector<unsigned char>&)>&) { return false; }
struct Mp4Writer::Impl {};
Mp4Writer::~Mp4Writer() = default;
bool Mp4Writer::open(const std::filesystem::path&, int, int, double) { return false; }
bool Mp4Writer::write_frame(const unsigned char*, std::size_t) { return false; }
bool Mp4Writer::finish() { return false; }
} // namespace blitz::mf

#endif
