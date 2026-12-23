#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace blitz::inference {

enum class PtDtype {
    Float32,
    BFloat16,
    Float16,
    Int64,
    Int32,
    UInt8,
};

struct PtTensorInfo {
    std::string name;
    std::string storage_key;
    PtDtype dtype{PtDtype::Float32};
    std::uint64_t storage_offset_elems{};
    std::uint64_t file_data_offset{};
    std::uint64_t file_data_bytes{};
    std::vector<int64_t> shape;
};

// Pure-C++ zero-dependency reader for uncompressed PyTorch .pt ZIP checkpoints (no Python/PyTorch).
class PtArchive {
public:
    bool open(const std::filesystem::path& pt_path);
    bool contains(const std::string& key) const;
    const PtTensorInfo* find(const std::string& key) const;
    std::size_t tensor_count() const { return tensors_.size(); }

    // Read tensor data into raw float32 bytes (converts bfloat16/float16 -> float32 automatically).
    std::vector<std::uint8_t> read_as_f32_bytes(const std::string& key) const;

    // Read tensor data as raw int64 bytes.
    std::vector<std::uint8_t> read_as_i64_bytes(const std::string& key) const;

private:
    std::filesystem::path path_;
    std::unordered_map<std::string, PtTensorInfo> tensors_;
};

} // namespace blitz::inference
