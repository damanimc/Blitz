#include "capture/colmap_binary.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace blitz {
namespace {
namespace fs = std::filesystem;

class Reader {
public:
    explicit Reader(const fs::path& file) : input_(file, std::ios::binary) {
        if (!input_)
            throw std::runtime_error("Missing COLMAP file: "+file.string());
        input_.exceptions(std::ios::badbit | std::ios::failbit);
        input_.seekg(0, std::ios::end);
        size_ = input_.tellg();
        input_.seekg(0);
    }
    template<class T>
    T read() {
        T value{};
        input_.read(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }

    void skip(uint64_t count, unsigned bytes) {
        const auto left = uint64_t(size_-input_.tellg());
        if (count > left/bytes)
            throw std::runtime_error("Truncated COLMAP observations");
        input_.seekg(std::streamoff(count*bytes), std::ios::cur);
    }

    std::string name() {
        std::string filename;
        while (const auto ch = read<char>()) {
            if (filename.size() == 32767)
                throw std::runtime_error("COLMAP image name is too long");
            filename.push_back(ch);
        }
        return filename;
    }

private:
    std::ifstream input_;
    std::streamoff size_{};
};

std::ofstream text_file(const fs::path& path) {
    std::ofstream stream(path);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream << std::setprecision(17);
    return stream;
}
}

void decode_colmap_cameras_and_views(const fs::path& model, const fs::path& output) {
    {
        Reader in(model/"cameras.bin");
        auto out = text_file(output/"cameras.txt");
        for (auto count = in.read<uint64_t>(); count; --count) {
            const auto id = in.read<uint32_t>();
            const auto kind = in.read<int32_t>();
            constexpr const char* models[] = {"SIMPLE_PINHOLE","PINHOLE","SIMPLE_RADIAL","RADIAL","OPENCV",
                                               "OPENCV_FISHEYE","FULL_OPENCV"};
            constexpr int fields[] = {3,4,4,5,8,8,12};
            if (kind < 0 || kind >= int(std::size(models)))
                throw std::runtime_error("Unsupported COLMAP camera model ID "+std::to_string(kind));
            const auto width = in.read<uint64_t>();
            const auto height = in.read<uint64_t>();
            out << id << ' ' << models[kind] << ' ' << width << ' ' << height;
            for (int i = 0; i < fields[kind]; ++i)
                out << ' ' << in.read<double>();
            out << '\n';
        }
        out.close();
    }
    {
        Reader in(model/"images.bin");
        auto out = text_file(output/"images.txt");
        for (auto count = in.read<uint64_t>(); count; --count) {
            out << in.read<uint32_t>();
            for (int i = 0; i < 7; ++i)
                out << ' ' << in.read<double>();
            out << ' ' << in.read<uint32_t>() << ' ' << in.name() << "\n\n";
            in.skip(in.read<uint64_t>(), 24);
        }
        out.close();
    }
}

void decode_colmap_model(const fs::path& model, const fs::path& output) {
    decode_colmap_cameras_and_views(model,output);
    {
        Reader in(model/"points3D.bin");
        auto out = text_file(output/"points3D.txt");
        for (auto count = in.read<uint64_t>(); count; --count) {
            out << in.read<uint64_t>();
            for (int i = 0; i < 3; ++i)
                out << ' ' << in.read<double>();
            for (int i = 0; i < 3; ++i)
                out << ' ' << unsigned(in.read<uint8_t>());
            out << '\n';
            in.read<double>();
            in.skip(in.read<uint64_t>(), 8);
        }
        out.close();
    }
}
}
