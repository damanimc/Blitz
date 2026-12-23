#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace blitz::inference {

struct TensorF32 {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct TensorI64 {
    std::vector<int64_t> shape;
    std::vector<int64_t> data;
};

struct NamedInput {
    std::string name;
    bool is_i64{false};
    TensorF32 f32;
    TensorI64 i64;

    static NamedInput from_f32(std::string n, std::vector<int64_t> shape, std::vector<float> data) {
        NamedInput in;
        in.name = std::move(n);
        in.is_i64 = false;
        in.f32.shape = std::move(shape);
        in.f32.data = std::move(data);
        return in;
    }

    static NamedInput from_i64(std::string n, std::vector<int64_t> shape, std::vector<int64_t> data) {
        NamedInput in;
        in.name = std::move(n);
        in.is_i64 = true;
        in.i64.shape = std::move(shape);
        in.i64.data = std::move(data);
        return in;
    }
};

struct TensorOut {
    bool is_i64{false};
    TensorF32 f32;
    TensorI64 i64;
};

struct SessionOptions {
    bool use_trt{true};
    bool use_cuda{true};
    bool fp16{true};
    int device_id{0};
    std::filesystem::path trt_cache_dir;
};

class OrtSession {
public:
    OrtSession() = default;
    ~OrtSession();
    OrtSession(const OrtSession&) = delete;
    OrtSession& operator=(const OrtSession&) = delete;
    OrtSession(OrtSession&& other) noexcept;
    OrtSession& operator=(OrtSession&& other) noexcept;

    bool load(const std::filesystem::path& onnx_path, const SessionOptions& opts = {});
    bool load_from_memory(const void* data, std::size_t bytes, const SessionOptions& opts = {});

    bool loaded() const { return impl_ != nullptr; }
    std::string provider_name() const;
    std::vector<std::string> input_names() const;
    std::vector<std::string> output_names() const;

    // Run inference and return float32 outputs matching requested output_names (empty = all outputs).
    std::vector<TensorF32> run_f32(const std::vector<NamedInput>& inputs,
                                   const std::vector<std::string>& output_names = {}) const;

    // Run inference and return mixed float32 / int64 outputs.
    std::vector<TensorOut> run_outputs(const std::vector<NamedInput>& inputs,
                                       const std::vector<std::string>& output_names = {}) const;

private:
    struct Impl;
    Impl* impl_{nullptr};
};

// Returns true if Blitz was compiled with ONNX Runtime C++ support.
bool ort_available();

} // namespace blitz::inference
