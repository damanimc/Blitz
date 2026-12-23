#include "capture/point_cloud.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace blitz {
namespace {
enum class Scalar { i8, u8, i16, u16, i32, u32, f32, f64 };
struct Property { std::string name; Scalar type; };

Scalar scalar_type(const std::string& name) {
    if (name == "char" || name == "int8") return Scalar::i8;
    if (name == "uchar" || name == "uint8") return Scalar::u8;
    if (name == "short" || name == "int16") return Scalar::i16;
    if (name == "ushort" || name == "uint16") return Scalar::u16;
    if (name == "int" || name == "int32") return Scalar::i32;
    if (name == "uint" || name == "uint32") return Scalar::u32;
    if (name == "float" || name == "float32") return Scalar::f32;
    if (name == "double" || name == "float64") return Scalar::f64;
    throw std::runtime_error("Unsupported PLY property type");
}

template<class T> double read_value(std::istream& in) {
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("Truncated PLY vertex data");
    return static_cast<double>(value);
}
double binary_value(std::istream& in, Scalar type) {
    switch (type) {
    case Scalar::i8: return read_value<std::int8_t>(in);
    case Scalar::u8: return read_value<std::uint8_t>(in);
    case Scalar::i16: return read_value<std::int16_t>(in);
    case Scalar::u16: return read_value<std::uint16_t>(in);
    case Scalar::i32: return read_value<std::int32_t>(in);
    case Scalar::u32: return read_value<std::uint32_t>(in);
    case Scalar::f32: return read_value<float>(in);
    case Scalar::f64: return read_value<double>(in);
    }
    throw std::runtime_error("Invalid PLY scalar type");
}
}

std::size_t read_point_cloud(const std::filesystem::path& path,
                             const std::function<void(const CloudPoint&)>& accept,
                             std::size_t max_points) {
    if (!max_points) throw std::invalid_argument("Point limit must be positive");
    std::ifstream input(path, std::ios::binary);
    std::string line;
    if (!std::getline(input, line) || (line != "ply" && line != "ply\r"))
        throw std::runtime_error("Expected a PLY point cloud");
    bool format_seen = false, ascii = false, vertex_seen = false, in_vertex = false, end = false;
    std::uint64_t vertices{};
    std::vector<Property> properties;
    std::size_t header_bytes = 0;
    while (std::getline(input, line)) {
        header_bytes += line.size() + 1;
        if (header_bytes > 65536) throw std::runtime_error("PLY header is too large");
        std::istringstream row(line);
        std::string kind;
        row >> kind;
        if (kind == "format") {
            std::string encoding, version;
            if (!(row >> encoding >> version) || format_seen || version != "1.0" ||
                (encoding != "ascii" && encoding != "binary_little_endian"))
                throw std::runtime_error("Unsupported PLY format");
            format_seen = true; ascii = encoding == "ascii";
        } else if (kind == "element") {
            std::string name;
            std::uint64_t count{};
            if (!(row >> name >> count)) throw std::runtime_error("Invalid PLY element");
            in_vertex = name == "vertex";
            if (in_vertex) {
                if (vertex_seen || count == 0 || count > 100'000'000)
                    throw std::runtime_error("Invalid PLY vertex count");
                vertex_seen = true; vertices = count;
            } else if (!vertex_seen && count) {
                throw std::runtime_error("PLY vertices must be the first element");
            }
        } else if (kind == "property" && in_vertex) {
            std::string type, name;
            if (!(row >> type >> name) || type == "list" || properties.size() >= 64)
                throw std::runtime_error("Unsupported PLY vertex property");
            properties.push_back({name, scalar_type(type)});
        } else if (kind == "end_header") {
            end = true; break;
        }
    }
    if (!end || !format_seen || !vertex_seen) throw std::runtime_error("Incomplete PLY header");
    std::array<int, 6> indices{};
    const char* names[] = {"x", "y", "z", "red", "green", "blue"};
    for (int i = 0; i < 6; ++i) {
        const auto found = std::find_if(properties.begin(), properties.end(), [&](const auto& p) { return p.name == names[i]; });
        if (found == properties.end()) throw std::runtime_error("PLY needs XYZ positions and RGB colors");
        indices[i] = int(found - properties.begin());
        if (i >= 3 && found->type != Scalar::u8) throw std::runtime_error("PLY colors must be 8-bit unsigned values");
    }
    const std::uint64_t stride = std::max<std::uint64_t>(1, (vertices - 1) / max_points + 1);
    std::size_t accepted = 0;
    for (std::uint64_t i = 0; i < vertices; ++i) {
        std::istringstream row;
        if (ascii) {
            if (!std::getline(input, line)) throw std::runtime_error("Truncated PLY vertex data");
            row.str(line);
        }
        std::array<double, 6> values{};
        for (std::size_t j = 0; j < properties.size(); ++j) {
            double value{};
            if (ascii) {
                if (!(row >> value)) throw std::runtime_error("Invalid PLY vertex data");
            } else value = binary_value(input, properties[j].type);
            for (int k = 0; k < 6; ++k) if (indices[k] == int(j)) values[k] = value;
        }
        if (i % stride) continue;
        if (!std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }) ||
            std::any_of(values.begin() + 3, values.end(), [](double v) { return v < 0 || v > 255 || std::floor(v) != v; }))
            throw std::runtime_error("Invalid PLY point or color");
        CloudPoint point;
        for (int k = 0; k < 3; ++k) {
            point.position[k] = values[k];
            point.rgb[k] = static_cast<std::uint8_t>(values[k + 3]);
        }
        accept(point);
        ++accepted;
    }
    return accepted;
}
}
