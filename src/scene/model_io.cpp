#include "scene/model_io.hpp"
#include "scene/compression.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace blitz {
namespace {
constexpr std::string_view legacy_tags[] = {
    "BLITZ01\n","BLITZ02\n","BLITZ03\n","BLITZ04\n","BLITZ05\n","BLITZ06\n","BLITZ07\n","BLITZ08\n",
    "BLITZ09\n","BLITZ10\n","BLITZ11\n","BLITZ12\n","BLITZ13\n","BLITZ14\n","BLITZ15\n","BLITZ16\n",
    "BLITZ17\n","BLITZ18\n","BLITZ19\n","BLITZ20\n","BLITZ21\n","BLITZ22\n","BLITZ23\n","BLITZ24\n",
    "BLITZ25\n","BLITZ26\n","BLITZ27\n","BLITZ28\n","BLITZ29\n","BLITZ30\n","BLITZ31\n","BLITZ32\n",
    "BLITZ33\n","BLITZ34\n","BLITZ35\n","BLITZ36\n","BLITZ37\n","BLITZ38\n","BLITZ39\n","BLITZ40\n",
    "BLITZ41\n","BLITZ42\n","BLITZ43\n","BLITZ44\n","BLITZ45\n","BLITZ46\n","BLITZ47\n","BLITZ48\n",
    "BLITZ49\n","BLITZ50\n","BLITZ51\n","BLITZ52\n","BLITZ53\n","BLITZ54\n","BLITZ55\n","BLITZ56\n",
    "BLITZ57\n","BLITZ58\n","BLITZ59\n","BLITZ60\n","BLITZ61\n","BLITZ62\n","BLITZ63\n","BLITZ64\n",
    "BLITZ65\n","BLITZ66\n","BLITZ67\n","BLITZ68\n","BLITZ69\n","BLITZ70\n","BLITZ71\n","BLITZ72\n",
    "BLITZ73\n","BLITZ74\n","BLITZ75\n","BLITZ76\n","BLITZ77\n","BLITZ78\n","BLITZ79\n","BLITZ80\n",
    "BLITZ81\n","BLITZ82\n","BLITZ83\n","BLITZ84\n","BLITZ85\n","BLITZ86\n","BLITZ87\n","BLITZ88\n",
    "BLITZ89\n","BLITZ90\n","BLITZ91\n","BLITZ92\n","BLITZ93\n","BLITZ94\n","BLITZ95\n","BLITZ96\n"
};
constexpr uint32_t dc_only_flag = 1u << 31;
constexpr uint32_t max_rows = 500'000'000;
constexpr size_t center_bytes = 3 * sizeof(float);
constexpr size_t batch_rows = 1024, block_rows = 16 * batch_rows;
using AppearanceScales = std::array<float, max_parameter_count - sh_dc>;

struct SceneHeader {
    uint32_t count{};
    bool antialiasing{}, quantized{}, compressed{}, clamped_projection{};
    int sh_degree = 1;
    bool epanechnikov{};
    bool legacy_layout{};
    std::uintmax_t data_offset{};
    std::uintmax_t compressed_bytes{};

    int fields() const { return parameters_for_sh(sh_degree); }
    int sh_channels() const { return fields() - int(sh_dc); }
    int half_end() const { return quantized ? int(sh_dc) : fields(); }
    size_t scales_count() const { return quantized ? size_t(sh_channels()) : 0; }
    size_t scales_bytes() const { return sizeof(float) * scales_count(); }
    size_t stride() const { return center_bytes + (half_end() - 3) * sizeof(uint16_t) + scales_count(); }
    size_t prefix(size_t rows) const { return ((rows + batch_rows - 1) / batch_rows) * scales_bytes(); }
    size_t total_batches() const { return (size_t(count) + batch_rows - 1) / batch_rows; }
};

bool finite_half(uint16_t bits) {
    return (bits & 0x7c00u) != 0x7c00u;
}

AppearanceScales appearance_scales(const Gaussian* rows, size_t count, size_t channels) {
    AppearanceScales scales{};
    for (size_t i = 0; i < count; ++i)
        for (size_t channel = 0; channel < channels; ++channel) {
            const float magnitude = std::abs(rows[i].values[sh_dc + channel]);
            if (!(magnitude <= 65504.f))
                throw std::runtime_error("Scene appearance exceeds binary16 range");
            scales[channel] = std::max(scales[channel], magnitude);
        }
    for (size_t channel = 0; channel < channels; ++channel)
        scales[channel] = std::max(scales[channel] / 127.f, 1e-20f);
    return scales;
}

SceneHeader read_legacy_header(std::istream& in, const std::filesystem::path& path) {
    std::array<char, 8> header{};
    uint32_t count{};
    in.read(header.data(), header.size());
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    const auto tag = std::find(std::begin(legacy_tags), std::end(legacy_tags),
                               std::string_view(header.data(), header.size()));
    const bool dc_only = (count & dc_only_flag) != 0;
    count &= ~dc_only_flag;
    if (tag == std::end(legacy_tags) || !count || count > max_rows)
        throw std::runtime_error("Invalid Blitz scene");
    const auto version = tag - std::begin(legacy_tags);
    const auto format = version % 48;
    if (dc_only && format >= 16)
        throw std::runtime_error("Invalid DC-only scene format");
    SceneHeader scene{
        count,
        bool(format & 1),
        bool(format & 2),
        bool(format & 4),
        bool(format & 8),
        dc_only ? 0 : 1 + int(format / 16),
        version >= 48,
        true,
        12,
        0
    };
    const auto size = std::filesystem::file_size(path);
    if ((!scene.compressed && size != 12 + count * scene.stride() + scene.prefix(count)) ||
        (scene.compressed && size < 12 + 9 * ((count + block_rows - 1) / block_rows)))
        throw std::runtime_error("Invalid Blitz scene size");
    return scene;
}

SceneHeader read_ply_header(std::istream& in, const std::filesystem::path& path) {
    std::string line;
    if (!std::getline(in, line))
        throw std::runtime_error("Invalid PLY scene header");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "ply")
        throw std::runtime_error("Invalid PLY magic");

    bool binary_le = false;
    bool blitz_scene = false;
    bool saw_end = false;
    SceneHeader scene{};
    uint64_t element_vertices = 0;
    uint64_t comment_vertices = 0;
    uint64_t scale_batches = 0;
    uint64_t stream_bytes = 0;

    for (int lines = 0; lines < 512 && std::getline(in, line); ++lines) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") {
            saw_end = true;
            break;
        }
        std::istringstream row(line);
        std::string kind;
        if (!(row >> kind)) continue;
        if (kind == "format") {
            std::string fmt, ver;
            if ((row >> fmt >> ver) && fmt == "binary_little_endian" && ver == "1.0")
                binary_le = true;
        } else if (kind == "comment") {
            std::string key;
            if (!(row >> key)) continue;
            if (key == "blitz_4d_scene") {
                int ver = 0;
                if ((row >> ver) && ver == 1) blitz_scene = true;
            } else if (key == "vertex_count") {
                row >> comment_vertices;
            } else if (key == "sh_degree") {
                row >> scene.sh_degree;
            } else if (key == "antialiasing") {
                int v = 0; if (row >> v) scene.antialiasing = (v != 0);
            } else if (key == "quantized") {
                int v = 0; if (row >> v) scene.quantized = (v != 0);
            } else if (key == "compressed") {
                int v = 0; if (row >> v) scene.compressed = (v != 0);
            } else if (key == "clamped_projection") {
                int v = 0; if (row >> v) scene.clamped_projection = (v != 0);
            } else if (key == "epanechnikov") {
                int v = 0; if (row >> v) scene.epanechnikov = (v != 0);
            }
        } else if (kind == "element") {
            std::string name;
            uint64_t cnt = 0;
            if (!(row >> name >> cnt))
                throw std::runtime_error("Invalid PLY element declaration");
            if (name == "vertex") element_vertices = cnt;
            else if (name == "sh_scale") scale_batches = cnt;
            else if (name == "compressed_stream") stream_bytes = cnt;
        }
    }

    if (!saw_end || !binary_le || !blitz_scene)
        throw std::runtime_error("Invalid Blitz 4D PLY scene");
    if (scene.sh_degree < 0 || scene.sh_degree > max_sh_degree)
        throw std::runtime_error("Invalid scene SH degree in PLY header");

    const uint64_t total_count = scene.compressed ? comment_vertices : element_vertices;
    if (total_count == 0 || total_count > max_rows)
        throw std::runtime_error("Invalid PLY scene vertex count");
    scene.count = static_cast<uint32_t>(total_count);
    scene.legacy_layout = false;
    scene.data_offset = static_cast<std::uintmax_t>(in.tellg());
    scene.compressed_bytes = stream_bytes;

    const auto size = std::filesystem::file_size(path);
    if (!scene.compressed) {
        if (scene.quantized && scale_batches != scene.total_batches())
            throw std::runtime_error("Invalid PLY scene SH scale count");
        const auto expected = scene.data_offset +
                              std::uintmax_t(scene.count) * scene.stride() +
                              scene.prefix(scene.count);
        if (size != expected)
            throw std::runtime_error("Invalid Blitz PLY scene size");
    } else {
        const auto min_compressed = 9 * ((std::uintmax_t(scene.count) + block_rows - 1) / block_rows);
        if (stream_bytes < min_compressed || size != scene.data_offset + stream_bytes)
            throw std::runtime_error("Invalid compressed Blitz PLY scene size");
    }
    return scene;
}

SceneHeader read_header(std::istream& in, const std::filesystem::path& path) {
    char peek_buf[5]{};
    in.read(peek_buf, 4);
    const auto got = in.gcount();
    in.clear();
    in.seekg(0);
    if (got == 4 && (std::memcmp(peek_buf, "ply\n", 4) == 0 || std::memcmp(peek_buf, "ply\r", 4) == 0))
        return read_ply_header(in, path);
    return read_legacy_header(in, path);
}

std::streamoff write_ply_header(std::ostream& out, const SceneHeader& scene) {
    out << "ply\n"
        << "format binary_little_endian 1.0\n"
        << "comment blitz_4d_scene 1\n"
        << "comment sh_degree " << scene.sh_degree << '\n'
        << "comment antialiasing " << int(scene.antialiasing) << '\n'
        << "comment quantized " << int(scene.quantized) << '\n'
        << "comment compressed " << int(scene.compressed) << '\n'
        << "comment clamped_projection " << int(scene.clamped_projection) << '\n'
        << "comment epanechnikov " << int(scene.epanechnikov) << '\n';

    std::streamoff stream_count_pos = -1;
    if (scene.compressed) {
        out << "comment vertex_count " << scene.count << '\n';
        out << "element compressed_stream ";
        out.flush();
        stream_count_pos = out.tellp();
        out << "           0\n"
            << "property uchar data\n";
    } else {
        out << "element vertex " << scene.count << '\n'
            << "property float x\n"
            << "property float y\n"
            << "property float z\n"
            << "property ushort vx\n"
            << "property ushort vy\n"
            << "property ushort vz\n"
            << "property ushort time_center\n"
            << "property ushort time_duration\n"
            << "property ushort scale_0\n"
            << "property ushort scale_1\n"
            << "property ushort scale_2\n"
            << "property ushort rot_0\n"
            << "property ushort rot_1\n"
            << "property ushort rot_2\n"
            << "property ushort rot_3\n"
            << "property ushort opacity\n";
        const char* sh_type = scene.quantized ? "uchar" : "ushort";
        const int sh_count = scene.sh_channels();
        for (int c = 0; c < sh_count; ++c)
            out << "property " << sh_type << " sh_" << c << '\n';
        if (scene.quantized) {
            out << "element sh_scale " << scene.total_batches() << '\n';
            for (int c = 0; c < sh_count; ++c)
                out << "property float scale_" << c << '\n';
        }
    }
    out << "end_header\n";
    return stream_count_pos;
}

void encode_block(std::vector<char>& packed, const Gaussian* rows, size_t count, const SceneHeader& scene) {
    const int half_end = scene.half_end();
    const auto channels = scene.scales_count();
    const auto stride = scene.stride(), prefix = scene.prefix(count);
    packed.resize(prefix + count * stride);
    for (size_t first = 0; first < count; first += batch_rows) {
        const auto length = std::min(batch_rows, count - first);
        AppearanceScales scales{};
        if (scene.quantized) {
            scales = appearance_scales(rows + first, length, channels);
            std::memcpy(packed.data() + (first / batch_rows) * scene.scales_bytes(),
                        scales.data(), scene.scales_bytes());
        }
        for (size_t j = first; j < first + length; ++j) {
            const auto& row = rows[j];
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(row.values[i]))
                    throw std::runtime_error("Nonfinite scene center");
            auto* output = packed.data() + prefix + j * stride;
            std::memcpy(output, row.values, center_bytes);
            output += center_bytes;
            for (int i = 3; i < half_end; ++i) {
                const __half_raw value = __float2half(row.values[i]);
                if (!finite_half(value.x))
                    throw std::runtime_error("Scene value exceeds binary16 range");
                std::memcpy(output, &value.x, sizeof(value.x));
                output += sizeof(value.x);
            }
            if (scene.quantized)
                for (size_t channel = 0; channel < channels; ++channel) {
                    const auto value = int(std::round(row.values[sh_dc + channel] / scales[channel]));
                    output[channel] = char(std::clamp(value, -127, 127) + 127);
                }
        }
    }
}

void decode_block(const std::vector<char>& packed, Gaussian* rows, size_t count, const SceneHeader& scene) {
    const int half_end = scene.half_end();
    const auto channels = scene.scales_count();
    const auto stride = scene.stride(), prefix = scene.prefix(count);
    for (size_t first = 0; first < count; first += batch_rows) {
        const auto length = std::min(batch_rows, count - first);
        AppearanceScales scales{};
        if (scene.quantized) {
            std::memcpy(scales.data(),
                        packed.data() + (first / batch_rows) * scene.scales_bytes(),
                        scene.scales_bytes());
            for (size_t channel = 0; channel < channels; ++channel)
                if (!(scales[channel] > 0.f && scales[channel] <= 65504.f / 127.f))
                    throw std::runtime_error("Invalid scene appearance scale");
        }
        for (size_t j = first; j < first + length; ++j) {
            auto& row = rows[j];
            const auto* input = packed.data() + prefix + j * stride;
            std::memcpy(row.values, input, center_bytes);
            input += center_bytes;
            for (int i = 0; i < 3; ++i)
                if (!std::isfinite(row.values[i]))
                    throw std::runtime_error("Nonfinite scene center");
            for (int i = 3; i < half_end; ++i) {
                __half_raw value;
                std::memcpy(&value.x, input, sizeof(value.x));
                if (!finite_half(value.x))
                    throw std::runtime_error("Nonfinite scene value");
                row.values[i] = __half2float(__half(value));
                input += sizeof(value.x);
            }
            if (scene.quantized)
                for (size_t channel = 0; channel < channels; ++channel) {
                    const auto code = static_cast<unsigned char>(input[channel]);
                    if (code > 254)
                        throw std::runtime_error("Invalid scene appearance coefficient");
                    row.values[sh_dc + channel] = std::clamp((int(code) - 127) * scales[channel], -65504.f, 65504.f);
                }
        }
    }
}

void read_block(std::istream& in, std::vector<char>& packed, size_t first_row, size_t count,
                const SceneHeader& scene, std::optional<scene_io::SceneCompression>& codec,
                const std::vector<char>& ply_scales) {
    const auto stride = scene.stride(), prefix = scene.prefix(count);
    packed.resize(prefix + count * stride);
    if (codec) {
        codec->read(in, packed, prefix, stride, count);
        return;
    }
    if (!scene.quantized) {
        in.read(packed.data(), packed.size());
        return;
    }
    if (!scene.legacy_layout) {
        const size_t first_batch = first_row / batch_rows;
        std::memcpy(packed.data(), ply_scales.data() + first_batch * scene.scales_bytes(), prefix);
        in.read(packed.data() + prefix, count * stride);
        return;
    }
    for (size_t first = 0; first < count; first += batch_rows) {
        in.read(packed.data() + (first / batch_rows) * scene.scales_bytes(), scene.scales_bytes());
        in.read(packed.data() + prefix + first * stride, std::min(batch_rows, count - first) * stride);
    }
}

void write_block(std::ostream& out, const std::vector<char>& packed, size_t count, const SceneHeader& scene,
                 std::optional<scene_io::SceneCompression>& codec, std::vector<char>& ply_scales) {
    const auto stride = scene.stride(), prefix = scene.prefix(count);
    if (codec) {
        codec->write(out, packed, prefix, stride, count);
        return;
    }
    if (!scene.quantized) {
        out.write(packed.data(), packed.size());
        return;
    }
    ply_scales.insert(ply_scales.end(), packed.data(), packed.data() + prefix);
    out.write(packed.data() + prefix, count * stride);
}

void verify_end(std::istream& in) {
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Unexpected data after Blitz scene");
}

std::filesystem::path reserve_pending_scene(const std::filesystem::path& target) {
    static std::atomic<unsigned> sequence{};
    auto pending = target;
    pending += ".tmp";
    for (;;) {
        const auto file = CreateFileW(pending.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
            return pending;
        }
        const auto error = GetLastError();
        if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS)
            throw std::runtime_error("Cannot create pending scene");
        pending = target;
        pending += ".tmp." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(sequence++);
    }
}

template<class Blocks>
void write_scene(const std::filesystem::path& path, SceneHeader scene, Blocks blocks, bool replace = true) {
    const auto temporary = reserve_pending_scene(path);
    try {
        std::vector<char> io_buffer(4u << 20);
        std::ofstream out;
        out.rdbuf()->pubsetbuf(io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));
        out.open(temporary, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        const auto stream_count_pos = write_ply_header(out, scene);
        out.flush();
        const auto data_start = out.tellp();
        std::optional<scene_io::SceneCompression> codec;
        if (scene.compressed)
            codec.emplace(true);
        std::vector<char> ply_scales;
        if (!scene.compressed && scene.quantized)
            ply_scales.reserve(scene.prefix(scene.count));
        blocks(out, codec, ply_scales);
        if (!scene.compressed && scene.quantized && !ply_scales.empty())
            out.write(ply_scales.data(), static_cast<std::streamsize>(ply_scales.size()));
        if (scene.compressed && stream_count_pos >= 0) {
            out.flush();
            const auto compressed_bytes = static_cast<unsigned long long>(out.tellp() - data_start);
            char patched[16]{};
            const int n = std::snprintf(patched, sizeof(patched), "%12llu", compressed_bytes);
            if (n != 12)
                throw std::runtime_error("Compressed PLY scene exceeds header field width");
            out.seekp(stream_count_pos);
            out.write(patched, 12);
        }
        out.close();
        if (!MoveFileExW(temporary.c_str(), path.c_str(), replace ? MOVEFILE_REPLACE_EXISTING : 0))
            throw std::system_error(int(GetLastError()), std::system_category(), "Cannot publish scene");
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}
} // namespace

void save_scene(const std::filesystem::path& path, const std::vector<Gaussian>& rows,
                bool spatial_antialiasing, bool quantize_sh, bool compress, bool clamped_projection, int sh_degree,
                bool epanechnikov) {
    if (rows.empty() || rows.size() > max_rows)
        throw std::invalid_argument("Invalid scene population");
    if (sh_degree < 0 || sh_degree > max_sh_degree)
        throw std::invalid_argument("Scene SH degree must be 0, 1, 2, or 3");
    const SceneHeader descriptor{
        uint32_t(rows.size()), spatial_antialiasing, quantize_sh, compress,
        clamped_projection, sh_degree, epanechnikov, false, 0, 0
    };
    write_scene(path, descriptor,
        [&](std::ostream& out, auto& codec, std::vector<char>& ply_scales) {
            const size_t total_blocks = (rows.size() + block_rows - 1) / block_rows;
            if (total_blocks <= 1) {
                std::vector<char> packed;
                for (size_t first = 0; first < rows.size(); first += block_rows) {
                    const auto length = std::min(block_rows, rows.size() - first);
                    encode_block(packed, rows.data() + first, length, descriptor);
                    write_block(out, packed, length, descriptor, codec, ply_scales);
                }
                return;
            }
            const size_t workers = std::clamp<size_t>(std::thread::hardware_concurrency(), 2,
                                                      std::min<size_t>(total_blocks, 16));
            const size_t window = workers * 2;
            struct BlockSlot {
                bool ready = false;
                std::vector<char> data;
                std::vector<char> scales;
            };
            std::vector<BlockSlot> ring(window);
            std::mutex mutex;
            std::condition_variable cv_free, cv_ready;
            size_t next_block = 0, next_write = 0;
            bool aborted = false;
            std::exception_ptr worker_error;

            auto worker = [&] {
                try {
                    std::optional<scene_io::SceneCompression> worker_codec;
                    if (descriptor.compressed)
                        worker_codec.emplace(true);
                    std::vector<char> packed;
                    for (;;) {
                        size_t block_index = 0;
                        {
                            std::unique_lock lock(mutex);
                            cv_free.wait(lock, [&] {
                                return aborted || next_block >= total_blocks || (next_block - next_write) < window;
                            });
                            if (aborted || next_block >= total_blocks)
                                return;
                            block_index = next_block++;
                        }
                        const size_t first = block_index * block_rows;
                        const size_t length = std::min(block_rows, rows.size() - first);
                        encode_block(packed, rows.data() + first, length, descriptor);
                        std::vector<char> out_data, out_scales;
                        if (worker_codec) {
                            worker_codec->compress_block(packed, descriptor.prefix(length), descriptor.stride(),
                                                         length, out_data);
                        } else if (!descriptor.quantized) {
                            out_data.swap(packed);
                        } else {
                            const size_t prefix = descriptor.prefix(length);
                            out_scales.assign(packed.data(), packed.data() + prefix);
                            out_data.assign(packed.data() + prefix, packed.data() + prefix + length * descriptor.stride());
                        }
                        {
                            std::lock_guard lock(mutex);
                            auto& slot = ring[block_index % window];
                            slot.data = std::move(out_data);
                            slot.scales = std::move(out_scales);
                            slot.ready = true;
                        }
                        cv_ready.notify_one();
                    }
                } catch (...) {
                    std::lock_guard lock(mutex);
                    if (!worker_error)
                        worker_error = std::current_exception();
                    aborted = true;
                    cv_free.notify_all();
                    cv_ready.notify_all();
                }
            };

            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (size_t i = 0; i < workers; ++i)
                pool.emplace_back(worker);

            std::exception_ptr write_error;
            try {
                for (size_t b = 0; b < total_blocks; ++b) {
                    std::vector<char> data, scales;
                    {
                        std::unique_lock lock(mutex);
                        cv_ready.wait(lock, [&] {
                            return aborted || ring[b % window].ready;
                        });
                        if (aborted)
                            break;
                        auto& slot = ring[b % window];
                        data = std::move(slot.data);
                        scales = std::move(slot.scales);
                        slot.ready = false;
                        next_write = b + 1;
                    }
                    cv_free.notify_all();
                    if (!scales.empty())
                        ply_scales.insert(ply_scales.end(), scales.begin(), scales.end());
                    if (!data.empty())
                        out.write(data.data(), static_cast<std::streamsize>(data.size()));
                }
            } catch (...) {
                write_error = std::current_exception();
                std::lock_guard lock(mutex);
                aborted = true;
                cv_free.notify_all();
            }

            for (auto& t : pool)
                t.join();
            if (write_error)
                std::rethrow_exception(write_error);
            if (worker_error)
                std::rethrow_exception(worker_error);
        });
}

std::vector<Gaussian> load_scene(const std::filesystem::path& path, bool* spatial_antialiasing,
                                 bool* quantized_sh, bool* compressed, bool* clamped_projection, int* sh_degree,
                                 bool* epanechnikov) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const auto scene = read_header(in, path);
    std::optional<scene_io::SceneCompression> codec;
    if (scene.compressed)
        codec.emplace(false);
    std::vector<char> ply_scales;
    if (!scene.compressed && scene.quantized && !scene.legacy_layout) {
        ply_scales.resize(scene.prefix(scene.count));
        in.seekg(static_cast<std::streamoff>(scene.data_offset + std::uintmax_t(scene.count) * scene.stride()));
        in.read(ply_scales.data(), static_cast<std::streamsize>(ply_scales.size()));
        in.seekg(static_cast<std::streamoff>(scene.data_offset));
    }
    std::vector<Gaussian> rows(scene.count);
    std::vector<char> packed;
    for (size_t first = 0; first < rows.size(); first += block_rows) {
        const auto length = std::min(block_rows, rows.size() - first);
        read_block(in, packed, first, length, scene, codec, ply_scales);
        decode_block(packed, rows.data() + first, length, scene);
    }
    if (!scene.compressed && scene.quantized && !scene.legacy_layout)
        in.seekg(static_cast<std::streamoff>(scene.data_offset +
                                             std::uintmax_t(scene.count) * scene.stride() +
                                             ply_scales.size()));
    verify_end(in);
    if (spatial_antialiasing)
        *spatial_antialiasing = scene.antialiasing;
    if (quantized_sh)
        *quantized_sh = scene.quantized;
    if (compressed)
        *compressed = scene.compressed;
    if (clamped_projection)
        *clamped_projection = scene.clamped_projection;
    if (sh_degree)
        *sh_degree = scene.sh_degree;
    if (epanechnikov)
        *epanechnikov = scene.epanechnikov;
    return rows;
}

void repack_scene(const std::filesystem::path& input, const std::filesystem::path& output,
                  std::optional<bool> quantized_sh, std::optional<bool> compressed,
                  std::optional<bool> clamped_projection) {
    std::ifstream in(input, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const auto source = read_header(in, input);
    const auto target = SceneHeader{
        source.count, source.antialiasing, quantized_sh.value_or(source.quantized),
        compressed.value_or(source.compressed), clamped_projection.value_or(source.clamped_projection),
        source.sh_degree, source.epanechnikov, false, 0, 0
    };
    std::optional<scene_io::SceneCompression> decoder;
    if (source.compressed)
        decoder.emplace(false);
    std::vector<char> source_scales;
    if (!source.compressed && source.quantized && !source.legacy_layout) {
        source_scales.resize(source.prefix(source.count));
        in.seekg(static_cast<std::streamoff>(source.data_offset + std::uintmax_t(source.count) * source.stride()));
        in.read(source_scales.data(), static_cast<std::streamsize>(source_scales.size()));
        in.seekg(static_cast<std::streamoff>(source.data_offset));
    }
    write_scene(output, target, [&](std::ostream& out, auto& encoder, std::vector<char>& target_scales) {
        std::vector<char> packed;
        std::vector<Gaussian> validated(std::min<size_t>(block_rows, source.count));
        for (size_t first = 0; first < source.count; first += block_rows) {
            const auto length = std::min<size_t>(block_rows, source.count - first);
            read_block(in, packed, first, length, source, decoder, source_scales);
            decode_block(packed, validated.data(), length, source);
            if (source.quantized != target.quantized)
                encode_block(packed, validated.data(), length, target);
            write_block(out, packed, length, target, encoder, target_scales);
        }
        if (!source.compressed && source.quantized && !source.legacy_layout)
            in.seekg(static_cast<std::streamoff>(source.data_offset +
                                                 std::uintmax_t(source.count) * source.stride() +
                                                 source_scales.size()));
        verify_end(in);
    }, false);
}
} // namespace blitz
