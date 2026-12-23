#include "scene/compression.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <compressapi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace blitz::scene_io {
namespace {

std::uint32_t checksum(const std::vector<char>& bytes) {
    std::uint32_t hash = 2166136261u;
    for (const unsigned char byte : bytes)
        hash = (hash ^ byte)*16777619u;
    return hash;
}

// Work on small rectangles so both sides of the transpose stay in cache.
template<bool inverse>
void transpose(const std::vector<char>& in, std::vector<char>& out,
               std::size_t prefix, std::size_t stride, std::size_t rows) {
    std::memcpy(out.data(),in.data(),prefix);
    const auto* source = in.data()+prefix;
    auto* destination = out.data()+prefix;
    for (std::size_t first = 0; first < rows; first += 64) {
        const auto last = std::min(first+64,rows);
        for (std::size_t column = 0; column < stride; ++column)
            for (std::size_t row = first; row < last; ++row)
                if constexpr (inverse)
                    destination[row*stride+column] = source[column*rows+row];
                else
                    destination[column*rows+row] = source[row*stride+column];
    }
}
}

SceneCompression::SceneCompression(bool writing) : writing_(writing) {
    COMPRESSOR_HANDLE handle{};
    const bool ready = writing ? CreateCompressor(COMPRESS_ALGORITHM_XPRESS_HUFF,nullptr,&handle)
                               : CreateDecompressor(COMPRESS_ALGORITHM_XPRESS_HUFF,nullptr,&handle);
    if (!ready)
        throw std::runtime_error("Cannot initialize scene compression");
    handle_ = handle;
}

SceneCompression::~SceneCompression() {
    const auto handle = static_cast<COMPRESSOR_HANDLE>(handle_);
    if (writing_)
        CloseCompressor(handle);
    else
        CloseDecompressor(handle);
}

void SceneCompression::compress_block(const std::vector<char>& raw, std::size_t prefix, std::size_t stride,
                                      std::size_t rows, std::vector<char>& packet) {
    planes_.resize(raw.size());
    payload_.resize(raw.size()-1);
    transpose<false>(raw,planes_,prefix,stride,rows);
    SIZE_T bytes{};
    const bool compressed = Compress(static_cast<COMPRESSOR_HANDLE>(handle_),planes_.data(),planes_.size(),
                                     payload_.data(),payload_.size(),&bytes);
    if (!compressed && GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        throw std::runtime_error("Cannot compress scene block");
    const auto size = std::uint32_t(compressed ? bytes : raw.size());
    const auto hash = checksum(raw);
    packet.resize(sizeof(size)+sizeof(hash)+size);
    std::memcpy(packet.data(),&size,sizeof(size));
    std::memcpy(packet.data()+sizeof(size),&hash,sizeof(hash));
    std::memcpy(packet.data()+sizeof(size)+sizeof(hash),compressed ? payload_.data() : raw.data(),size);
}

void SceneCompression::write(std::ostream& out, const std::vector<char>& raw,
                             std::size_t prefix, std::size_t stride, std::size_t rows) {
    std::vector<char> packet;
    compress_block(raw,prefix,stride,rows,packet);
    out.write(packet.data(),static_cast<std::streamsize>(packet.size()));
}

void SceneCompression::read(std::istream& in, std::vector<char>& raw,
                            std::size_t prefix, std::size_t stride, std::size_t rows) {
    std::uint32_t size{}, hash{};
    in.read(reinterpret_cast<char*>(&size),sizeof(size));
    in.read(reinterpret_cast<char*>(&hash),sizeof(hash));
    if (!size || size > raw.size())
        throw std::runtime_error("Invalid compressed scene block size");
    if (size == raw.size()) {
        in.read(raw.data(),size);
    } else {
        payload_.resize(size);
        planes_.resize(raw.size());
        in.read(payload_.data(),size);
        SIZE_T bytes{};
        if (!Decompress(static_cast<DECOMPRESSOR_HANDLE>(handle_),payload_.data(),payload_.size(),
                        planes_.data(),planes_.size(),&bytes) || bytes != raw.size())
            throw std::runtime_error("Cannot decompress scene block");
        transpose<true>(planes_,raw,prefix,stride,rows);
    }
    if (checksum(raw) != hash)
        throw std::runtime_error("Scene block checksum mismatch");
}

}
