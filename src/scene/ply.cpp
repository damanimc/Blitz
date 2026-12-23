#include "scene/ply.hpp"
#include "core/temporal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace blitz {
void export_ply(const std::filesystem::path& path, const std::vector<Gaussian>& rows, float timestamp, int sh_degree) {
    if (!(timestamp >= 0 && timestamp <= 1))
        throw std::invalid_argument("Scene time must be in [0, 1]");
    const int rest = (sh_degree+1)*(sh_degree+1)-1;
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "ply\nformat binary_little_endian 1.0\nelement vertex " << rows.size() << '\n';
    for (const char* name : {"x","y","z","nx","ny","nz","f_dc_0","f_dc_1","f_dc_2"})
        file << "property float " << name << '\n';
    for (int i = 0; i < 3*rest; ++i)
        file << "property float f_rest_" << i << '\n';
    file << "property float opacity\nproperty float scale_0\nproperty float scale_1\n"
         << "property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
         << "property float rot_2\nproperty float rot_3\nend_header\n";
    for (const auto& row : rows) {
        const auto evaluated = slice(row, timestamp);
        std::array<float, 17+max_parameter_count-sh_dc-3> packed{};
        const int geometry = 9+3*rest;
        for (int i = 0; i < 3; ++i) {
            packed[i] = evaluated.center[i];
            packed[6+i] = row.values[sh_dc+i];
            packed[geometry+1+i] = row.values[log_scale_x+i];
            for (int j = 0; j < rest; ++j)
                packed[9+i*rest+j] = row.values[sh_dc+3+3*j+i];
        }
        const float opacity = std::clamp(evaluated.opacity, 1e-8f, 1-1e-7f);
        packed[geometry] = std::log(opacity/(1-opacity));
        std::copy_n(row.values+qw, 4, packed.begin()+geometry+4);
        file.write(reinterpret_cast<const char*>(packed.data()), (geometry+8)*sizeof(float));
    }
}

namespace {
struct StandardPlyHeader {
    std::size_t vertex_count = 0;
    std::size_t row_bytes = 0;
    int sh_degree = 0;
    int rest_per_channel = 0;
    std::map<std::string, std::size_t> float_offsets;
};

bool parse_standard_ply_header(std::istream& in, StandardPlyHeader& out) {
    std::string line;
    if (!std::getline(in, line))
        return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "ply")
        return false;
    bool binary_le = false;
    bool in_vertex = false;
    bool saw_end = false;
    std::size_t offset = 0;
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
            if ((row >> key) && key == "blitz_4d_scene")
                return false;
        } else if (kind == "element") {
            std::string name;
            std::size_t cnt = 0;
            if (!(row >> name >> cnt))
                return false;
            in_vertex = (name == "vertex");
            if (in_vertex)
                out.vertex_count = cnt;
        } else if (kind == "property" && in_vertex) {
            std::string ptype, pname;
            if (!(row >> ptype >> pname))
                return false;
            std::size_t psize = 0;
            if (ptype == "float" || ptype == "float32" || ptype == "int" || ptype == "uint") psize = 4;
            else if (ptype == "double" || ptype == "float64") psize = 8;
            else if (ptype == "short" || ptype == "ushort" || ptype == "int16" || ptype == "uint16") psize = 2;
            else if (ptype == "char" || ptype == "uchar" || ptype == "int8" || ptype == "uint8") psize = 1;
            else return false;
            if (ptype == "float" || ptype == "float32")
                out.float_offsets[pname] = offset;
            offset += psize;
        }
    }
    if (!saw_end || !binary_le || out.vertex_count == 0 || out.vertex_count > 500'000'000)
        return false;
    out.row_bytes = offset;
    for (const char* req : {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2",
                            "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"}) {
        if (out.float_offsets.find(req) == out.float_offsets.end())
            return false;
    }
    int rest_count = 0;
    while (out.float_offsets.count("f_rest_" + std::to_string(rest_count)))
        ++rest_count;
    out.rest_per_channel = std::min(rest_count / 3, (max_sh_degree + 1) * (max_sh_degree + 1) - 1);
    if (out.rest_per_channel >= 15) out.sh_degree = 3;
    else if (out.rest_per_channel >= 8) out.sh_degree = 2;
    else if (out.rest_per_channel >= 3) out.sh_degree = 1;
    else out.sh_degree = 0;
    out.rest_per_channel = (out.sh_degree + 1) * (out.sh_degree + 1) - 1;
    return true;
}
} // namespace

bool is_standard_gaussian_ply(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec)
        return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    StandardPlyHeader hdr{};
    return parse_standard_ply_header(in, hdr);
}

std::vector<Gaussian> load_standard_gaussian_ply(const std::filesystem::path& path, int* sh_degree) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open Gaussian PLY file");
    StandardPlyHeader hdr{};
    if (!parse_standard_ply_header(in, hdr))
        throw std::runtime_error("Not a supported standard binary Gaussian PLY");

    const auto read_f = [](const char* base, std::size_t off) {
        float v{};
        std::memcpy(&v, base + off, sizeof(float));
        return v;
    };
    const std::size_t ox[3] = {hdr.float_offsets["x"], hdr.float_offsets["y"], hdr.float_offsets["z"]};
    const std::size_t odc[3] = {hdr.float_offsets["f_dc_0"], hdr.float_offsets["f_dc_1"], hdr.float_offsets["f_dc_2"]};
    const std::size_t osc[3] = {hdr.float_offsets["scale_0"], hdr.float_offsets["scale_1"], hdr.float_offsets["scale_2"]};
    const std::size_t orot[4] = {hdr.float_offsets["rot_0"], hdr.float_offsets["rot_1"], hdr.float_offsets["rot_2"], hdr.float_offsets["rot_3"]};
    const std::size_t oop = hdr.float_offsets["opacity"];
    std::vector<std::size_t> orest(std::size_t(3 * hdr.rest_per_channel));
    for (int i = 0; i < 3 * hdr.rest_per_channel; ++i)
        orest[std::size_t(i)] = hdr.float_offsets["f_rest_" + std::to_string(i)];

    std::vector<Gaussian> rows(hdr.vertex_count);
    std::vector<char> buf(hdr.row_bytes);
    for (std::size_t idx = 0; idx < hdr.vertex_count; ++idx) {
        in.read(buf.data(), static_cast<std::streamsize>(hdr.row_bytes));
        if (std::size_t(in.gcount()) != hdr.row_bytes)
            throw std::runtime_error("Truncated Gaussian PLY vertex stream");
        auto& g = rows[idx];
        for (int a = 0; a < 3; ++a) {
            g.values[x + a] = read_f(buf.data(), ox[a]);
            g.values[vx + a] = 0.0f;
            g.values[log_scale_x + a] = read_f(buf.data(), osc[a]);
            g.values[sh_dc + a] = read_f(buf.data(), odc[a]);
            for (int j = 0; j < hdr.rest_per_channel; ++j)
                g.values[sh_dc + 3 + 3 * j + a] = read_f(buf.data(), orest[std::size_t(a * hdr.rest_per_channel + j)]);
        }
        g.values[time] = 0.5f;
        g.values[log_width] = 15.0f;
        for (int q = 0; q < 4; ++q)
            g.values[qw + q] = read_f(buf.data(), orot[q]);
        g.values[opacity_logit] = read_f(buf.data(), oop);
    }
    if (sh_degree)
        *sh_degree = hdr.sh_degree;
    return rows;
}
}
