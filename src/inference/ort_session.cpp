#include "inference/ort_session.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef BLITZ_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace blitz::inference {

bool ort_available() {
#ifdef BLITZ_HAS_ONNXRUNTIME
    return true;
#else
    return false;
#endif
}

#ifdef BLITZ_HAS_ONNXRUNTIME

namespace {
void register_cuda_runtime_dll_dirs() {
#ifdef _WIN32
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<std::filesystem::path> dirs;
        if (const char* app = std::getenv("BLITZ_APPDATA"); app && *app)
            dirs.push_back(std::filesystem::path(app) / "sdk" / "cuda-runtime");
        if (const char* local = std::getenv("LOCALAPPDATA"); local && *local)
            dirs.push_back(std::filesystem::path(local) / "Blitz" / "sdk" / "cuda-runtime");
        std::wstring path_prepend;
        for (const auto& d : dirs) {
            std::error_code ec;
            if (std::filesystem::is_directory(d, ec)) {
                AddDllDirectory(d.c_str());
                if (!path_prepend.empty()) path_prepend += L';';
                path_prepend += d.wstring();
            }
        }
        if (!path_prepend.empty()) {
            const DWORD cur_len = GetEnvironmentVariableW(L"PATH", nullptr, 0);
            std::wstring cur(cur_len > 0 ? cur_len - 1 : 0, L'\0');
            if (cur_len > 1)
                GetEnvironmentVariableW(L"PATH", cur.data(), cur_len);
            const std::wstring updated = cur.empty() ? path_prepend : (path_prepend + L";" + cur);
            SetEnvironmentVariableW(L"PATH", updated.c_str());
        }
    });
#endif
}

Ort::Env& shared_env() {
    register_cuda_runtime_dll_dirs();
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BlitzInference");
    return env;
}

Ort::SessionOptions make_options(const SessionOptions& opts, std::string& provider_out) {
    (void)shared_env();
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    provider_out = "CPU";

    if (opts.use_trt) {
        try {
            OrtTensorRTProviderOptionsV2* trt_opts = nullptr;
            Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&trt_opts));
            struct Guard {
                OrtTensorRTProviderOptionsV2* p;
                ~Guard() { if (p) Ort::GetApi().ReleaseTensorRTProviderOptions(p); }
            } guard{trt_opts};

            std::vector<const char*> keys;
            std::vector<const char*> vals;
            const std::string dev_str = std::to_string(opts.device_id);
            keys.push_back("device_id");
            vals.push_back(dev_str.c_str());
            keys.push_back("trt_fp16_enable");
            vals.push_back(opts.fp16 ? "1" : "0");
            std::string cache_str;
            if (!opts.trt_cache_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(opts.trt_cache_dir, ec);
                cache_str = opts.trt_cache_dir.generic_u8string();
                keys.push_back("trt_engine_cache_enable");
                vals.push_back("1");
                keys.push_back("trt_engine_cache_path");
                vals.push_back(cache_str.c_str());
            }
            Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(
                trt_opts, keys.data(), vals.data(), keys.size()));
            so.AppendExecutionProvider_TensorRT_V2(*trt_opts);
            provider_out = "TensorRT";
        } catch (...) {
            // Fall through to CUDA EP cleanly.
        }
    }

    if (opts.use_cuda) {
        try {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = opts.device_id;
            so.AppendExecutionProvider_CUDA(cuda_opts);
            if (provider_out == "CPU")
                provider_out = "CUDA";
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[OrtSession] CUDA EP unavailable (%s), falling back to CPU\n", e.what());
        } catch (...) {
            // Fall through to CPU EP.
        }
    }
    return so;
}
} // namespace

struct OrtSession::Impl {
    Ort::Session session{nullptr};
    std::string provider{"CPU"};
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;

    void populate_io() {
        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t n_in = session.GetInputCount();
        inputs.clear();
        inputs.reserve(n_in);
        for (std::size_t i = 0; i < n_in; ++i)
            inputs.emplace_back(session.GetInputNameAllocated(i, alloc).get());

        const std::size_t n_out = session.GetOutputCount();
        outputs.clear();
        outputs.reserve(n_out);
        for (std::size_t i = 0; i < n_out; ++i)
            outputs.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
    }
};

OrtSession::~OrtSession() {
    delete impl_;
    impl_ = nullptr;
}

OrtSession::OrtSession(OrtSession&& other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

OrtSession& OrtSession::operator=(OrtSession&& other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool OrtSession::load(const std::filesystem::path& onnx_path, const SessionOptions& opts) {
    delete impl_;
    impl_ = nullptr;
    auto* next = new Impl();
    try {
        auto so = make_options(opts, next->provider);
#ifdef _WIN32
        next->session = Ort::Session(shared_env(), onnx_path.c_str(), so);
#else
        next->session = Ort::Session(shared_env(), onnx_path.c_str(), so);
#endif
        next->populate_io();
        impl_ = next;
        return true;
    } catch (...) {
        delete next;
        throw;
    }
}

bool OrtSession::load_from_memory(const void* data, std::size_t bytes, const SessionOptions& opts) {
    delete impl_;
    impl_ = nullptr;
    auto* next = new Impl();
    try {
        auto so = make_options(opts, next->provider);
        next->session = Ort::Session(shared_env(), data, bytes, so);
        next->populate_io();
        impl_ = next;
        return true;
    } catch (...) {
        delete next;
        throw;
    }
}

std::string OrtSession::provider_name() const {
    return impl_ ? impl_->provider : std::string{};
}

std::vector<std::string> OrtSession::input_names() const {
    return impl_ ? impl_->inputs : std::vector<std::string>{};
}

std::vector<std::string> OrtSession::output_names() const {
    return impl_ ? impl_->outputs : std::vector<std::string>{};
}

std::vector<TensorF32> OrtSession::run_f32(const std::vector<NamedInput>& inputs,
                                           const std::vector<std::string>& requested_outputs) const {
    if (!impl_)
        throw std::runtime_error("OrtSession is not loaded");

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> in_names;
    std::vector<Ort::Value> in_values;
    in_names.reserve(inputs.size());
    in_values.reserve(inputs.size());

    for (const auto& item : inputs) {
        in_names.push_back(item.name.c_str());
        if (item.is_i64) {
            in_values.push_back(Ort::Value::CreateTensor<int64_t>(
                mem_info, const_cast<int64_t*>(item.i64.data.data()), item.i64.data.size(),
                item.i64.shape.data(), item.i64.shape.size()));
        } else {
            in_values.push_back(Ort::Value::CreateTensor<float>(
                mem_info, const_cast<float*>(item.f32.data.data()), item.f32.data.size(),
                item.f32.shape.data(), item.f32.shape.size()));
        }
    }

    const auto& out_list = requested_outputs.empty() ? impl_->outputs : requested_outputs;
    std::vector<const char*> out_names;
    out_names.reserve(out_list.size());
    for (const auto& n : out_list)
        out_names.push_back(n.c_str());

    auto ort_outputs = impl_->session.Run(
        Ort::RunOptions{nullptr},
        in_names.data(), in_values.data(), in_values.size(),
        out_names.data(), out_names.size());

    std::vector<TensorF32> results;
    results.reserve(ort_outputs.size());
    for (auto& val : ort_outputs) {
        auto info = val.GetTensorTypeAndShapeInfo();
        TensorF32 out;
        out.shape = info.GetShape();
        const std::size_t count = info.GetElementCount();
        out.data.resize(count);
        if (count > 0) {
            const float* ptr = val.GetTensorData<float>();
            std::memcpy(out.data.data(), ptr, count * sizeof(float));
        }
        results.push_back(std::move(out));
    }
    return results;
}

std::vector<TensorOut> OrtSession::run_outputs(const std::vector<NamedInput>& inputs,
                                               const std::vector<std::string>& requested_outputs) const {
    if (!impl_)
        throw std::runtime_error("OrtSession is not loaded");

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> in_names;
    std::vector<Ort::Value> in_values;
    in_names.reserve(inputs.size());
    in_values.reserve(inputs.size());

    for (const auto& item : inputs) {
        in_names.push_back(item.name.c_str());
        if (item.is_i64) {
            in_values.push_back(Ort::Value::CreateTensor<int64_t>(
                mem_info, const_cast<int64_t*>(item.i64.data.data()), item.i64.data.size(),
                item.i64.shape.data(), item.i64.shape.size()));
        } else {
            in_values.push_back(Ort::Value::CreateTensor<float>(
                mem_info, const_cast<float*>(item.f32.data.data()), item.f32.data.size(),
                item.f32.shape.data(), item.f32.shape.size()));
        }
    }

    const auto& out_list = requested_outputs.empty() ? impl_->outputs : requested_outputs;
    std::vector<const char*> out_names;
    out_names.reserve(out_list.size());
    for (const auto& n : out_list)
        out_names.push_back(n.c_str());

    auto ort_outputs = impl_->session.Run(
        Ort::RunOptions{nullptr},
        in_names.data(), in_values.data(), in_values.size(),
        out_names.data(), out_names.size());

    std::vector<TensorOut> results;
    results.reserve(ort_outputs.size());
    for (auto& val : ort_outputs) {
        auto info = val.GetTensorTypeAndShapeInfo();
        TensorOut out;
        const auto elem_type = info.GetElementType();
        const std::size_t count = info.GetElementCount();
        if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            out.is_i64 = true;
            out.i64.shape = info.GetShape();
            out.i64.data.resize(count);
            if (count > 0)
                std::memcpy(out.i64.data.data(), val.GetTensorData<int64_t>(), count * sizeof(int64_t));
        } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            out.is_i64 = true;
            out.i64.shape = info.GetShape();
            out.i64.data.resize(count);
            const auto* ptr = val.GetTensorData<int32_t>();
            for (std::size_t i = 0; i < count; ++i)
                out.i64.data[i] = int64_t(ptr[i]);
        } else {
            out.is_i64 = false;
            out.f32.shape = info.GetShape();
            out.f32.data.resize(count);
            if (count > 0)
                std::memcpy(out.f32.data.data(), val.GetTensorData<float>(), count * sizeof(float));
        }
        results.push_back(std::move(out));
    }
    return results;
}

#else

struct OrtSession::Impl {};
OrtSession::~OrtSession() = default;
OrtSession::OrtSession(OrtSession&&) noexcept = default;
OrtSession& OrtSession::operator=(OrtSession&&) noexcept = default;
bool OrtSession::load(const std::filesystem::path&, const SessionOptions&) {
    throw std::runtime_error("Blitz was built without ONNX Runtime C++ support");
}
bool OrtSession::load_from_memory(const void*, std::size_t, const SessionOptions&) {
    throw std::runtime_error("Blitz was built without ONNX Runtime C++ support");
}
std::string OrtSession::provider_name() const { return {}; }
std::vector<std::string> OrtSession::input_names() const { return {}; }
std::vector<std::string> OrtSession::output_names() const { return {}; }
std::vector<TensorF32> OrtSession::run_f32(const std::vector<NamedInput>&,
                                           const std::vector<std::string>&) const {
    throw std::runtime_error("Blitz was built without ONNX Runtime C++ support");
}
std::vector<TensorOut> OrtSession::run_outputs(const std::vector<NamedInput>&,
                                               const std::vector<std::string>&) const {
    throw std::runtime_error("Blitz was built without ONNX Runtime C++ support");
}

#endif

} // namespace blitz::inference
