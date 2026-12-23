#pragma once

#include "capture/dataset.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace blitz {

struct PackedDensePoint {
    float x, y, z;
    float vx, vy, vz;
    std::uint8_t r, g, b;
};

struct PackedDenseFrame {
    float time{};
    std::size_t static_count{}, moving_count{};
    std::uint64_t offset{}, size{};
};

struct PackedTimedFrame {
    int index{};
    float time{};
    int grid_width{}, grid_height{};
    std::vector<std::uint32_t> views;
    std::size_t track_count{}, obs_count{};
    std::uint64_t offset{}, size{};
};

struct PackedTimedObs {
    std::uint8_t cam_slot{};
    std::uint16_t gx{}, gy{};
    std::uint8_t r{}, g{}, b{};
};

struct PackedTimedTrackSet {
    std::vector<std::array<float, 3>> xyz;
    std::vector<std::uint8_t> obs_deg;
    std::vector<PackedTimedObs> obs;
};

std::vector<PackedDenseFrame> read_packed_dense_index(const std::filesystem::path& path);
std::vector<PackedTimedFrame> read_packed_timed_index(const std::filesystem::path& path);

PackedTimedTrackSet read_packed_timed_frame(
    const std::filesystem::path& path,
    std::uint64_t offset, std::uint64_t size,
    std::size_t track_count, std::size_t obs_count);

float fp16_to_fp32(std::uint16_t h);

std::size_t decompress_planes(const char* src, std::size_t src_bytes,
                              std::size_t rows, std::size_t stride,
                              std::vector<std::uint8_t>& out);

void read_packed_depth_block(const std::filesystem::path& path,
                             std::uint64_t offset, std::uint64_t size,
                             int width, int height,
                             std::vector<float>& pixels);

std::vector<PackedDensePoint> read_packed_dense_frame(
    const std::filesystem::path& path,
    std::uint64_t offset, std::uint64_t size,
    std::size_t static_count, std::size_t moving_count,
    std::size_t max_points = 0,
    const std::atomic_bool* cancelled = nullptr);

void read_packed_trajectory_block(const std::filesystem::path& path,
                                  std::uint64_t offset, std::uint64_t size,
                                  std::size_t static_count, std::size_t moving_count,
                                  std::vector<Seed>& seeds);

std::size_t apply_knn_velocity_correction(const std::filesystem::path& path,
                                          std::vector<Seed>& seeds);

} // namespace blitz
