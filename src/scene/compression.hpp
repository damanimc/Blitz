#pragma once

#include <cstddef>
#include <iosfwd>
#include <vector>

namespace blitz::scene_io {

// A compressed frame preserves the packed values. The float scales form a
// prefix, and each byte position in the packed rows is contiguous on disk.
class SceneCompression {
public:
    explicit SceneCompression(bool writing);
    ~SceneCompression();
    SceneCompression(const SceneCompression&) = delete;
    SceneCompression& operator=(const SceneCompression&) = delete;

    void compress_block(const std::vector<char>& raw, std::size_t prefix, std::size_t stride, std::size_t rows,
                        std::vector<char>& packet);
    void write(std::ostream& out, const std::vector<char>& raw,
               std::size_t prefix, std::size_t stride, std::size_t rows);
    void read(std::istream& in, std::vector<char>& raw,
              std::size_t prefix, std::size_t stride, std::size_t rows);

private:
    void* handle_{};
    bool writing_;
    std::vector<char> payload_, planes_;
};

}
