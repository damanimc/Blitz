#include "inference/ort_session.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Minimal hand-encoded protobuf for an ONNX ModelProto (ir_version=8, opset=13)
// implementing y = Add(x, x) on float[4]. Zero Python or external files needed.
std::vector<std::uint8_t> build_add_self_onnx() {
    auto varint = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
        while (v >= 0x80) { b.push_back(std::uint8_t((v & 0x7F) | 0x80)); v >>= 7; }
        b.push_back(std::uint8_t(v));
    };
    auto tag = [&](std::vector<std::uint8_t>& b, int field, int wire) {
        varint(b, (std::uint64_t(field) << 3) | std::uint64_t(wire));
    };
    auto bytes_field = [&](std::vector<std::uint8_t>& b, int field, const std::vector<std::uint8_t>& payload) {
        tag(b, field, 2);
        varint(b, payload.size());
        b.insert(b.end(), payload.begin(), payload.end());
    };
    auto str_field = [&](std::vector<std::uint8_t>& b, int field, const std::string& s) {
        tag(b, field, 2);
        varint(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    };
    auto int_field = [&](std::vector<std::uint8_t>& b, int field, std::uint64_t v) {
        tag(b, field, 0);
        varint(b, v);
    };

    // TensorShapeProto.Dimension { dim_value = 4 }
    std::vector<std::uint8_t> dim;
    int_field(dim, 1, 4);
    std::vector<std::uint8_t> shape;
    bytes_field(shape, 1, dim);

    // TypeProto.Tensor { elem_type = FLOAT(1), shape = [4] }
    std::vector<std::uint8_t> tensor_type;
    int_field(tensor_type, 1, 1);
    bytes_field(tensor_type, 2, shape);

    // TypeProto { tensor_type = ... }
    std::vector<std::uint8_t> type_proto;
    bytes_field(type_proto, 1, tensor_type);

    auto make_vi = [&](const std::string& name) {
        std::vector<std::uint8_t> vi;
        str_field(vi, 1, name);
        bytes_field(vi, 2, type_proto);
        return vi;
    };

    // NodeProto { input: ["x", "x"], output: ["y"], op_type: "Add" }
    std::vector<std::uint8_t> node;
    str_field(node, 1, "x");
    str_field(node, 1, "x");
    str_field(node, 2, "y");
    str_field(node, 4, "Add");

    // GraphProto { node: [node], name: "add_self", input: [x], output: [y] }
    std::vector<std::uint8_t> graph;
    bytes_field(graph, 1, node);
    str_field(graph, 2, "add_self");
    bytes_field(graph, 11, make_vi("x"));
    bytes_field(graph, 12, make_vi("y"));

    // OperatorSetIdProto { domain: "", version: 13 }
    std::vector<std::uint8_t> opset;
    str_field(opset, 1, "");
    int_field(opset, 2, 13);

    // ModelProto { ir_version: 8, graph: graph, opset_import: [opset] }
    std::vector<std::uint8_t> model;
    int_field(model, 1, 8);
    bytes_field(model, 7, graph);
    bytes_field(model, 8, opset);
    return model;
}

} // namespace

int main() {
    if (!blitz::inference::ort_available()) {
        std::cout << "SKIP: ONNX Runtime C++ SDK not configured\n";
        return 77;
    }

    const auto onnx_bytes = build_add_self_onnx();
    blitz::inference::SessionOptions opts;
    opts.use_trt = false; // Fast deterministic check on CUDA EP
    opts.use_cuda = true;

    blitz::inference::OrtSession session;
    check(session.load_from_memory(onnx_bytes.data(), onnx_bytes.size(), opts),
          "OrtSession::load_from_memory failed");

    const auto outputs = session.run_f32({
        blitz::inference::NamedInput::from_f32("x", {4}, {1.f, 2.f, 3.f, 4.f})
    });
    check(outputs.size() == 1 && outputs[0].data.size() == 4, "Unexpected output count/size");
    for (int i = 0; i < 4; ++i) {
        const float expected = float(i + 1) * 2.f;
        check(std::abs(outputs[0].data[i] - expected) < 1e-5f, "Output value mismatch");
    }

    std::cout << "PASS: native ONNX Runtime C++ inference on " << session.provider_name()
              << " EP (y = [2, 4, 6, 8], zero Python)\n";
    return 0;
}
