#include "inference/onnx_pt_loader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace blitz::inference {

namespace {

inline std::uint64_t read_varint(const std::uint8_t* data, std::size_t size, std::size_t& pos) {
    std::uint64_t val = 0;
    int shift = 0;
    while (pos < size) {
        const std::uint8_t b = data[pos++];
        val |= std::uint64_t(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return val;
        shift += 7;
    }
    throw std::runtime_error("Truncated protobuf varint");
}

inline void write_varint(std::vector<std::uint8_t>& out, std::uint64_t val) {
    while (val >= 0x80u) {
        out.push_back(std::uint8_t((val & 0x7Fu) | 0x80u));
        val >>= 7;
    }
    out.push_back(std::uint8_t(val));
}

inline void skip_field(const std::uint8_t* data, std::size_t size, std::size_t& pos, int wire_type) {
    switch (wire_type) {
        case 0: (void)read_varint(data, size, pos); break;
        case 1: pos += 8; break;
        case 2: { const auto len = read_varint(data, size, pos); pos += std::size_t(len); break; }
        case 5: pos += 4; break;
        default: throw std::runtime_error("Unsupported protobuf wire type");
    }
}

// Hydrate a single TensorProto: if doc_string (field 12) matches a key in pt_archive, inject raw_data (field 9).
std::vector<std::uint8_t> hydrate_tensor_proto(const std::uint8_t* data, std::size_t size,
                                               const PtArchive& pt) {
    int data_type = 1; // FLOAT
    std::string pt_key;
    std::vector<std::uint8_t> kept;
    kept.reserve(size);

    std::size_t pos = 0;
    while (pos < size) {
        const std::size_t field_start = pos;
        const std::uint64_t tag = read_varint(data, size, pos);
        const int field_num = int(tag >> 3);
        const int wire_type = int(tag & 7);

        if (field_num == 2 && wire_type == 0) {
            data_type = int(read_varint(data, size, pos));
            kept.insert(kept.end(), data + field_start, data + pos);
        } else if (field_num == 12 && wire_type == 2) {
            const auto len = std::size_t(read_varint(data, size, pos));
            pt_key.assign(reinterpret_cast<const char*>(data + pos), len);
            pos += len;
            kept.insert(kept.end(), data + field_start, data + pos);
        } else if (field_num == 9 || field_num == 4 || field_num == 5 || field_num == 7) {
            // Skip any existing data fields (will be replaced from pt_archive).
            skip_field(data, size, pos, wire_type);
        } else {
            skip_field(data, size, pos, wire_type);
            kept.insert(kept.end(), data + field_start, data + pos);
        }
    }

    if (pt_key.empty() || !pt.contains(pt_key)) {
        // Not a weight slot — return original TensorProto bytes untouched.
        return std::vector<std::uint8_t>(data, data + size);
    }

    std::vector<std::uint8_t> raw = (data_type == 7)
        ? pt.read_as_i64_bytes(pt_key)
        : pt.read_as_f32_bytes(pt_key);

    kept.reserve(kept.size() + 16 + raw.size());
    write_varint(kept, (9ull << 3) | 2ull); // field 9: raw_data (bytes)
    write_varint(kept, raw.size());
    kept.insert(kept.end(), raw.begin(), raw.end());
    return kept;
}

std::vector<std::uint8_t> hydrate_graph_proto(const std::uint8_t* data, std::size_t size,
                                              const PtArchive& pt) {
    std::vector<std::uint8_t> out;
    out.reserve(size + 64 * 1024);

    std::size_t pos = 0;
    while (pos < size) {
        const std::size_t field_start = pos;
        const std::uint64_t tag = read_varint(data, size, pos);
        const int field_num = int(tag >> 3);
        const int wire_type = int(tag & 7);

        if (field_num == 5 && wire_type == 2) {
            // GraphProto.initializer (repeated TensorProto)
            const auto len = std::size_t(read_varint(data, size, pos));
            auto hydrated = hydrate_tensor_proto(data + pos, len, pt);
            pos += len;
            write_varint(out, (5ull << 3) | 2ull);
            write_varint(out, hydrated.size());
            out.insert(out.end(), hydrated.begin(), hydrated.end());
        } else {
            skip_field(data, size, pos, wire_type);
            out.insert(out.end(), data + field_start, data + pos);
        }
    }
    return out;
}

} // namespace

std::vector<std::uint8_t> hydrate_onnx_from_pt(const std::filesystem::path& skeleton_onnx_path,
                                               const PtArchive& pt_archive) {
    std::ifstream file(skeleton_onnx_path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open ONNX skeleton: " + skeleton_onnx_path.string());
    const std::size_t skel_size = std::size_t(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> skel(skel_size);
    file.read(reinterpret_cast<char*>(skel.data()), std::streamsize(skel_size));

    std::vector<std::uint8_t> out;
    out.reserve(skel_size + 64 * 1024);

    std::size_t pos = 0;
    while (pos < skel_size) {
        const std::size_t field_start = pos;
        const std::uint64_t tag = read_varint(skel.data(), skel_size, pos);
        const int field_num = int(tag >> 3);
        const int wire_type = int(tag & 7);

        if (field_num == 7 && wire_type == 2) {
            // ModelProto.graph (GraphProto)
            const auto len = std::size_t(read_varint(skel.data(), skel_size, pos));
            auto hydrated_graph = hydrate_graph_proto(skel.data() + pos, len, pt_archive);
            pos += len;
            write_varint(out, (7ull << 3) | 2ull);
            write_varint(out, hydrated_graph.size());
            out.insert(out.end(), hydrated_graph.begin(), hydrated_graph.end());
        } else {
            skip_field(skel.data(), skel_size, pos, wire_type);
            out.insert(out.end(), skel.data() + field_start, skel.data() + pos);
        }
    }
    return out;
}

bool load_session_from_pt(OrtSession& session,
                          const std::filesystem::path& skeleton_onnx_path,
                          const PtArchive& pt_archive,
                          const SessionOptions& opts) {
    auto model_bytes = hydrate_onnx_from_pt(skeleton_onnx_path, pt_archive);
    return session.load_from_memory(model_bytes.data(), model_bytes.size(), opts);
}

} // namespace blitz::inference
