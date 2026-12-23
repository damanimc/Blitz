#include "capture/binary_archive.hpp"
#include "core/json.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <compressapi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace blitz {
namespace {

const std::array<std::uint32_t, 256>& crc32_table() {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    return table;
}

std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t size) {
    const auto& table = crc32_table();
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i)
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

void read_slice_bytes(const std::filesystem::path& path, std::uint64_t offset,
                      std::uint64_t size, std::vector<char>& buffer) {
    if (!size)
        throw std::runtime_error("Empty binary archive block in " + path.u8string());
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open binary archive " + path.u8string());
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    buffer.resize(static_cast<std::size_t>(size));
    if (!in || !in.read(buffer.data(), static_cast<std::streamsize>(size)))
        throw std::runtime_error("Truncated binary archive block in " + path.u8string());
}

void untranspose_planes(const std::uint8_t* planes, std::uint8_t* dst,
                        std::size_t rows, std::size_t stride) {
    for (std::size_t first = 0; first < rows; first += 64) {
        const std::size_t last = std::min(first + 64, rows);
        for (std::size_t col = 0; col < stride; ++col) {
            const std::uint8_t* col_ptr = planes + col * rows;
            for (std::size_t row = first; row < last; ++row)
                dst[row * stride + col] = col_ptr[row];
        }
    }
}

class XpressDecompressor {
public:
    XpressDecompressor() {
        if (!CreateDecompressor(COMPRESS_ALGORITHM_XPRESS_HUFF, nullptr, &handle_))
            throw std::runtime_error("Cannot initialize XPRESS_HUFF decompressor");
    }
    ~XpressDecompressor() {
        if (handle_)
            CloseDecompressor(handle_);
    }
    XpressDecompressor(const XpressDecompressor&) = delete;
    XpressDecompressor& operator=(const XpressDecompressor&) = delete;

    void decompress(const void* src, std::size_t src_size, void* dst, std::size_t dst_size) {
        SIZE_T actual = 0;
        if (!Decompress(handle_, src, src_size, dst, dst_size, &actual) || actual != dst_size)
            throw std::runtime_error("Cannot decompress binary archive block");
    }

private:
    DECOMPRESSOR_HANDLE handle_{};
};

} // namespace

float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t(h & 0x8000u)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            float v = float(mant) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out{};
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::size_t decompress_planes(const char* src, std::size_t src_bytes,
                              std::size_t rows, std::size_t stride,
                              std::vector<std::uint8_t>& out) {
    if (rows == 0 || stride == 0) {
        out.clear();
        return 0;
    }
    if (src_bytes < 16 || std::memcmp(src, "BZP1", 4) != 0) {
        char hex[32]{};
        const std::size_t show = std::min<std::size_t>(src_bytes, 8);
        for (std::size_t i = 0; i < show; ++i)
            std::snprintf(hex + 2*i, sizeof(hex) - 2*i, "%02x", static_cast<unsigned char>(src[i]));
        throw std::runtime_error("Invalid binary archive chunk magic (bytes=" + std::to_string(src_bytes) +
                                 " rows=" + std::to_string(rows) + " stride=" + std::to_string(stride) +
                                 " head=" + std::string(hex) + ")");
    }
    std::uint32_t raw_bytes{}, comp_bytes{}, expected_crc{};
    std::memcpy(&raw_bytes, src + 4, 4);
    std::memcpy(&comp_bytes, src + 8, 4);
    std::memcpy(&expected_crc, src + 12, 4);
    const std::size_t expected_raw = rows * stride;
    if (std::size_t(raw_bytes) != expected_raw || comp_bytes == 0 ||
        comp_bytes > raw_bytes || 16 + std::size_t(comp_bytes) > src_bytes)
        throw std::runtime_error("Invalid binary archive chunk header");

    out.resize(expected_raw);
    if (comp_bytes == raw_bytes) {
        std::memcpy(out.data(), src + 16, expected_raw);
    } else {
        std::vector<std::uint8_t> planes(expected_raw);
        thread_local XpressDecompressor decompressor;
        decompressor.decompress(src + 16, comp_bytes, planes.data(), expected_raw);
        untranspose_planes(planes.data(), out.data(), rows, stride);
    }
    if (crc32_ieee(out.data(), out.size()) != expected_crc)
        throw std::runtime_error("Binary archive chunk CRC mismatch");
    return 16 + std::size_t(comp_bytes);
}

void read_packed_depth_block(const std::filesystem::path& path,
                             std::uint64_t offset, std::uint64_t size,
                             int width, int height,
                             std::vector<float>& pixels) {
    if (width < 1 || height < 1 || width > 16384 || height > 16384)
        throw std::runtime_error("Invalid packed depth dimensions");
    std::vector<char> chunk;
    read_slice_bytes(path, offset, size, chunk);
    const std::size_t samples = std::size_t(width) * std::size_t(height);
    std::vector<std::uint8_t> raw;
    const bool full = chunk.size() >= 4 && std::memcmp(chunk.data(), "BDP4", 4) == 0;
    const auto prefix = full ? 4u : 0u;
    decompress_planes(chunk.data()+prefix, chunk.size()-prefix, samples, full ? 4u : 2u, raw);
    pixels.resize(samples);
    if (full) {
        std::memcpy(pixels.data(), raw.data(), samples*sizeof(float));
    } else {
        const auto* halves = reinterpret_cast<const std::uint16_t*>(raw.data());
        for (std::size_t i = 0; i < samples; ++i) pixels[i] = fp16_to_fp32(halves[i]);
    }
    for (auto& z : pixels) if (!(z > 0.f && std::isfinite(z))) z = 0.f;
}

std::vector<PackedDenseFrame> read_packed_dense_index(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return {};
    if (json::starts_with_json(stream)) {
        bool has_payload = false;
        const auto root = json::parse_stream(stream, &has_payload);
        if (!has_payload || !root.is_object())
            return {};
        const auto payload_base = static_cast<std::uint64_t>(stream.tellg());
        const auto* df = root.find("dense_frames");
        if (!df || !df->is_array())
            return {};
        std::vector<PackedDenseFrame> frames;
        frames.reserve(df->as_array().size());
        for (const auto& entry : df->as_array()) {
            const auto& arr = entry.as_array();
            if (arr.size() != 6)
                throw std::runtime_error("Invalid dense spawning pool index");
            PackedDenseFrame frame;
            frame.time = static_cast<float>(arr[1].as_number());
            frame.static_count = static_cast<std::size_t>(arr[2].as_u64());
            frame.moving_count = static_cast<std::size_t>(arr[3].as_u64());
            frame.offset = payload_base + arr[4].as_u64();
            frame.size = arr[5].as_u64();
            if (!std::isfinite(frame.time) || frame.time < 0.f || frame.time > 1.f ||
                (!frames.empty() && frame.time <= frames.back().time) || !frame.size)
                throw std::runtime_error("Invalid dense spawning pool index");
            frames.push_back(frame);
        }
        return frames;
    }
    std::string line;
    if (!std::getline(stream, line) || line.find("BLITZ_DATASET 1") != 0)
        return {};
    std::vector<PackedDenseFrame> frames;
    while (std::getline(stream, line)) {
        if (line.rfind("# binary_payload", 0) == 0)
            break;
        if (line.rfind("dense_frame ", 0) != 0)
            continue;
        std::istringstream row(line.substr(12));
        std::size_t index{};
        PackedDenseFrame frame;
        if (!(row >> index >> frame.time >> frame.static_count >> frame.moving_count >> frame.offset >> frame.size) ||
            !std::isfinite(frame.time) || frame.time < 0.f || frame.time > 1.f ||
            (!frames.empty() && frame.time <= frames.back().time) || !frame.size)
            throw std::runtime_error("Invalid dense spawning pool index");
        frames.push_back(frame);
    }
    return frames;
}

std::vector<PackedTimedFrame> read_packed_timed_index(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream || !json::starts_with_json(stream))
        return {};
    bool has_payload = false;
    const auto root = json::parse_stream(stream, &has_payload);
    if (!has_payload || !root.is_object())
        return {};
    const auto payload_base = static_cast<std::uint64_t>(stream.tellg());
    const auto* tf = root.find("timed_frames");
    if (!tf || !tf->is_array())
        return {};
    std::vector<PackedTimedFrame> frames;
    frames.reserve(tf->as_array().size());
    for (const auto& entry : tf->as_array()) {
        const auto& arr = entry.as_array();
        if (arr.size() != 9 || !arr[4].is_array())
            throw std::runtime_error("Invalid timed spawning pool index");
        PackedTimedFrame frame;
        frame.index = static_cast<int>(arr[0].as_i64());
        frame.time = static_cast<float>(arr[1].as_number());
        frame.grid_width = static_cast<int>(arr[2].as_i64());
        frame.grid_height = static_cast<int>(arr[3].as_i64());
        const auto& varr = arr[4].as_array();
        frame.views.reserve(varr.size());
        for (const auto& v : varr)
            frame.views.push_back(static_cast<std::uint32_t>(v.as_u64()));
        frame.track_count = static_cast<std::size_t>(arr[5].as_u64());
        frame.obs_count = static_cast<std::size_t>(arr[6].as_u64());
        frame.offset = payload_base + arr[7].as_u64();
        frame.size = arr[8].as_u64();
        if (!std::isfinite(frame.time) || frame.time < 0.f || frame.time > 1.f ||
            frame.grid_width < 1 || frame.grid_height < 1 ||
            frame.grid_width > 16384 || frame.grid_height > 16384 ||
            frame.views.size() < 2 || frame.views.size() > 255 ||
            !frame.track_count || !frame.obs_count || !frame.size)
            throw std::runtime_error("Invalid timed spawning pool index");
        frames.push_back(std::move(frame));
    }
    return frames;
}

PackedTimedTrackSet read_packed_timed_frame(
    const std::filesystem::path& path,
    std::uint64_t offset, std::uint64_t size,
    std::size_t track_count, std::size_t obs_count) {
    PackedTimedTrackSet out;
    if (!track_count || !obs_count)
        return out;
    std::vector<char> chunk;
    read_slice_bytes(path, offset, size, chunk);
    std::vector<std::uint8_t> raw_tr, raw_ob;
    std::size_t pos = decompress_planes(chunk.data(), chunk.size(), track_count, 13, raw_tr);
    pos += decompress_planes(chunk.data() + pos, chunk.size() - pos, obs_count, 8, raw_ob);
    out.xyz.resize(track_count);
    out.obs_deg.resize(track_count);
    std::size_t deg_sum = 0;
    for (std::size_t i = 0; i < track_count; ++i) {
        const std::uint8_t* p = raw_tr.data() + i * 13;
        std::memcpy(out.xyz[i].data(), p, 12);
        out.obs_deg[i] = p[12];
        deg_sum += p[12];
    }
    if (deg_sum != obs_count)
        throw std::runtime_error("Timed frame observation degree sum mismatch");
    out.obs.resize(obs_count);
    for (std::size_t i = 0; i < obs_count; ++i) {
        const std::uint8_t* p = raw_ob.data() + i * 8;
        auto& o = out.obs[i];
        o.cam_slot = p[0];
        std::memcpy(&o.gx, p + 1, 2);
        std::memcpy(&o.gy, p + 3, 2);
        o.r = p[5];
        o.g = p[6];
        o.b = p[7];
    }
    return out;
}

std::vector<PackedDensePoint> read_packed_dense_frame(
    const std::filesystem::path& path,
    std::uint64_t offset, std::uint64_t size,
    std::size_t static_count, std::size_t moving_count,
    std::size_t max_points,
    const std::atomic_bool* cancelled) {
    const std::size_t total = static_count + moving_count;
    if (!total)
        return {};
    if (size < 24)
        throw std::runtime_error("Invalid packed dense frame header");
    std::vector<char> chunk;
    read_slice_bytes(path, offset, size, chunk);
    if (cancelled && cancelled->load())
        return {};

    float bbox_min[3]{}, bbox_span[3]{};
    std::memcpy(bbox_min, chunk.data(), 12);
    std::memcpy(bbox_span, chunk.data() + 12, 12);
    const float sx = bbox_span[0] * (1.0f / 65535.0f);
    const float sy = bbox_span[1] * (1.0f / 65535.0f);
    const float sz = bbox_span[2] * (1.0f / 65535.0f);

    const std::size_t target = (max_points > 0 && max_points < total) ? max_points : total;
    std::vector<PackedDensePoint> result;
    result.reserve(target);

    std::size_t pos = 24;
    std::size_t emitted_source = 0, next_pick = 0, remainder = 0;
    auto should_take = [&]() {
        const std::size_t cur = emitted_source++;
        if (cur != next_pick || result.size() >= target)
            return false;
        next_pick += total / target;
        remainder += total % target;
        if (remainder >= target) {
            ++next_pick;
            remainder -= target;
        }
        return true;
    };

    std::vector<std::uint8_t> raw;
    if (std::memcmp(chunk.data(), "\x00\x00\xc0\x7f" "BDF3", 8) == 0) {
        decompress_planes(chunk.data()+8, chunk.size()-8, total, 21, raw);
        auto half_to_float = [](std::uint16_t h) -> float {
            const std::uint32_t s = (h & 0x8000u) << 16;
            const std::uint32_t e = (h >> 10) & 0x1fu;
            const std::uint32_t m = h & 0x03ffu;
            std::uint32_t bits = 0;
            if (e == 0) {
                if (m != 0) {
                    float f = float(m) * (1.f / 16777216.f);
                    return (h & 0x8000u) ? -f : f;
                }
                bits = s;
            } else if (e == 31) {
                bits = s | 0x7f800000u | (m << 13);
            } else {
                bits = s | ((e + 112u) << 23) | (m << 13);
            }
            float out = 0.f;
            std::memcpy(&out, &bits, sizeof(out));
            return out;
        };
        for (std::size_t i = 0; i < total; ++i) {
            if (!should_take()) continue;
            const std::uint8_t* p = raw.data() + 21 * i;
            float xyz[3];
            std::uint16_t vh[3];
            std::memcpy(xyz, p, 12);
            std::memcpy(vh, p + 12, 6);
            result.push_back({xyz[0], xyz[1], xyz[2],
                              half_to_float(vh[0]), half_to_float(vh[1]), half_to_float(vh[2]),
                              p[18], p[19], p[20]});
        }
        return result;
    }
    if (std::memcmp(chunk.data(), "\x00\x00\xc0\x7f" "BDF2", 8) == 0) {
        decompress_planes(chunk.data()+8, chunk.size()-8, total, 36, raw);
        for (std::size_t i = 0; i < total; ++i) {
            if (!should_take()) continue;
            float v[9];
            std::memcpy(v,raw.data()+36*i,sizeof(v));
            const auto color = [](float x) { return std::uint8_t(std::clamp(x,0.f,1.f)*255.f + .5f); };
            result.push_back({v[0],v[1],v[2],v[3],v[4],v[5],color(v[6]),color(v[7]),color(v[8])});
        }
        return result;
    }
    if (static_count > 0) {
        pos += decompress_planes(chunk.data() + pos, chunk.size() - pos, static_count, 9, raw);
        if (cancelled && cancelled->load())
            return {};
        std::uint16_t qx = 0, qy = 0, qz = 0;
        std::uint8_t cr = 0, cg = 0, cb = 0;
        for (std::size_t i = 0; i < static_count; ++i) {
            const std::uint8_t* p = raw.data() + i * 9;
            std::uint16_t dx{}, dy{}, dz{};
            std::memcpy(&dx, p, 2);
            std::memcpy(&dy, p + 2, 2);
            std::memcpy(&dz, p + 4, 2);
            qx = static_cast<std::uint16_t>(qx + dx);
            qy = static_cast<std::uint16_t>(qy + dy);
            qz = static_cast<std::uint16_t>(qz + dz);
            cr = static_cast<std::uint8_t>(cr + p[6]);
            cg = static_cast<std::uint8_t>(cg + p[7]);
            cb = static_cast<std::uint8_t>(cb + p[8]);
            if (should_take()) {
                result.push_back({
                    bbox_min[0] + float(qx) * sx,
                    bbox_min[1] + float(qy) * sy,
                    bbox_min[2] + float(qz) * sz,
                    0.f, 0.f, 0.f,
                    cr, cg, cb
                });
            }
        }
    }
    if (moving_count > 0) {
        pos += decompress_planes(chunk.data() + pos, chunk.size() - pos, moving_count, 15, raw);
        if (cancelled && cancelled->load())
            return {};
        std::uint16_t qx = 0, qy = 0, qz = 0;
        std::uint8_t cr = 0, cg = 0, cb = 0;
        for (std::size_t i = 0; i < moving_count; ++i) {
            const std::uint8_t* p = raw.data() + i * 15;
            std::uint16_t dx{}, dy{}, dz{}, hvx{}, hvy{}, hvz{};
            std::memcpy(&dx, p, 2);
            std::memcpy(&dy, p + 2, 2);
            std::memcpy(&dz, p + 4, 2);
            qx = static_cast<std::uint16_t>(qx + dx);
            qy = static_cast<std::uint16_t>(qy + dy);
            qz = static_cast<std::uint16_t>(qz + dz);
            cr = static_cast<std::uint8_t>(cr + p[6]);
            cg = static_cast<std::uint8_t>(cg + p[7]);
            cb = static_cast<std::uint8_t>(cb + p[8]);
            std::memcpy(&hvx, p + 9, 2);
            std::memcpy(&hvy, p + 11, 2);
            std::memcpy(&hvz, p + 13, 2);
            if (should_take()) {
                result.push_back({
                    bbox_min[0] + float(qx) * sx,
                    bbox_min[1] + float(qy) * sy,
                    bbox_min[2] + float(qz) * sz,
                    fp16_to_fp32(hvx), fp16_to_fp32(hvy), fp16_to_fp32(hvz),
                    cr, cg, cb
                });
            }
        }
    }
    return result;
}

void read_packed_trajectory_block(const std::filesystem::path& path,
                                  std::uint64_t offset, std::uint64_t size,
                                  std::size_t static_count, std::size_t moving_count,
                                  std::vector<Seed>& seeds) {
    const std::size_t total = static_count + moving_count;
    if (!total)
        return;
    std::vector<char> chunk;
    read_slice_bytes(path, offset, size, chunk);
    seeds.reserve(seeds.size() + total);

    std::size_t pos = 0;
    std::vector<std::uint8_t> raw;
    auto decode_common = [](const std::uint8_t* p, Seed& s, bool full = false) {
        std::memcpy(s.point.data(), p, 12);
        std::memcpy(&s.time, p + 12, 4);
        std::memcpy(&s.duration, p + 16, 4);
        std::memcpy(&s.depth_scale, p + 20, 4);
        if (full) {
            std::memcpy(s.precise_rgb.data(), p + 24, 12);
            std::memcpy(s.velocity.data(), p + 36, 12);
            for (int c = 0; c < 3; ++c) {
                if (!(s.precise_rgb[c] >= 0 && s.precise_rgb[c] <= 1) || !std::isfinite(s.velocity[c]))
                    throw std::runtime_error("Invalid packed trajectory colour or velocity");
                s.rgb[c] = static_cast<std::uint8_t>(std::lround(s.precise_rgb[c]*255.f));
            }
        } else s.rgb = {p[24], p[25], p[26]};
        s.reconstructed_trajectory = true;
        if (!std::isfinite(s.point[0]) || !std::isfinite(s.point[1]) || !std::isfinite(s.point[2]) ||
            !(s.time >= 0.f && s.time <= 1.f) || !(s.duration > 0.f && std::isfinite(s.duration)) ||
            !(s.depth_scale >= 0.f && std::isfinite(s.depth_scale)))
            throw std::runtime_error("Invalid packed Gaussian trajectory");
    };

    if (chunk.size() >= 4 && std::memcmp(chunk.data(), "BTR2", 4) == 0) {
        decompress_planes(chunk.data()+4, chunk.size()-4, total, 48, raw);
        for (std::size_t i = 0; i < total; ++i) {
            Seed seed;
            decode_common(raw.data()+48*i, seed, true);
            seeds.push_back(seed);
        }
        return;
    }
    if (static_count > 0) {
        pos += decompress_planes(chunk.data() + pos, chunk.size() - pos, static_count, 27, raw);
        for (std::size_t i = 0; i < static_count; ++i) {
            Seed s;
            decode_common(raw.data() + i * 27, s);
            seeds.push_back(s);
        }
    }
    if (moving_count > 0) {
        pos += decompress_planes(chunk.data() + pos, chunk.size() - pos, moving_count, 33, raw);
        for (std::size_t i = 0; i < moving_count; ++i) {
            const std::uint8_t* p = raw.data() + i * 33;
            Seed s;
            decode_common(p, s);
            std::uint16_t hvx{}, hvy{}, hvz{};
            std::memcpy(&hvx, p + 27, 2);
            std::memcpy(&hvy, p + 29, 2);
            std::memcpy(&hvz, p + 31, 2);
            s.velocity = {fp16_to_fp32(hvx), fp16_to_fp32(hvy), fp16_to_fp32(hvz)};
            if (!std::isfinite(s.velocity[0]) || !std::isfinite(s.velocity[1]) || !std::isfinite(s.velocity[2]))
                throw std::runtime_error("Invalid packed Gaussian trajectory velocity");
            seeds.push_back(s);
        }
    }
}

std::size_t apply_knn_velocity_correction(const std::filesystem::path& path,
                                          std::vector<Seed>& seeds) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open KNN correction file " + path.string());
    bool has_bin = false;
    const auto root = json::parse_stream(in, &has_bin);
    if (!root.is_object() ||
        root.at("format").as_string_or() != "blitz_knn_correction" ||
        root.at("version").as_int_or(0) != 1)
        throw std::runtime_error("Unsupported KNN correction file format");
    const std::size_t seed_count = static_cast<std::size_t>(root.at("seed_count").as_u64());
    const std::size_t updated_count = static_cast<std::size_t>(root.at("updated_count").as_u64());
    const std::uint64_t payload_size = root.at("payload_size").as_u64();
    if (seed_count != seeds.size())
        throw std::runtime_error("KNN correction seed count does not match init.bin (" +
                                 std::to_string(seed_count) + " vs " + std::to_string(seeds.size()) + ")");
    if (!updated_count)
        return 0;
    if (!has_bin || !payload_size)
        throw std::runtime_error("Missing KNN correction binary payload");
    const auto payload_offset = static_cast<std::uint64_t>(in.tellg());
    std::vector<char> chunk;
    read_slice_bytes(path, payload_offset, payload_size, chunk);
    std::vector<std::uint8_t> raw;
    decompress_planes(chunk.data(), chunk.size(), updated_count, 16, raw);
    for (std::size_t i = 0; i < updated_count; ++i) {
        const std::uint8_t* p = raw.data() + i * 16;
        std::uint32_t idx{};
        float v[3]{};
        std::memcpy(&idx, p, 4);
        std::memcpy(v, p + 4, 12);
        if (idx >= seeds.size() ||
            !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]) ||
            std::abs(v[0]) > 65504.f || std::abs(v[1]) > 65504.f || std::abs(v[2]) > 65504.f)
            throw std::runtime_error("Invalid KNN velocity correction entry");
        seeds[idx].velocity = {v[0], v[1], v[2]};
    }
    return updated_count;
}

} // namespace blitz
