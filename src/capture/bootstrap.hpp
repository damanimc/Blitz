#pragma once

#include <filesystem>
#include <functional>
#include <string>

namespace blitz::bootstrap {

struct ToolStatus {
    bool mf_native{true};
    bool ffmpeg_found{};
    bool cudnn_ready{};
    bool python_ready{};
    bool torch_cuda_ready{};
    bool colmap_ready{};
    bool roma_weights{};
    bool ufm_weights{};
    bool loma_weights{};
    bool sam_weights{};
    std::filesystem::path python_path;
    std::filesystem::path colmap_path;
    std::string python_source;
    std::string torch_version;
};

struct BootstrapOptions {
    bool install_cuda_runtime{true};
    bool install_python{false};
    bool install_trt{false};
    bool install_colmap{true};
    bool download_models{true};
    std::string torch_index{"https://download.pytorch.org/whl/cu128"};
};

// Inspect installed tools, CUDA PyTorch availability, and cached model weights.
ToolStatus inspect_environment(const std::filesystem::path& engine_dir = {});

// Download and configure isolated Python 3.11 (via uv), CUDA PyTorch, COLMAP, and non-gated models.
// Runs without PowerShell, winget, system Python, or admin rights.
void run_bootstrap(const std::filesystem::path& engine_dir,
                   const BootstrapOptions& opts,
                   const std::function<void(int percent, const std::string& message)>& log);

} // namespace blitz::bootstrap
