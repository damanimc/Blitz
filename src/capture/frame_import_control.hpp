#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace blitz {

// Poll a private control file at a bounded rate while importing frames.
class FrameImportControl {
public:
    explicit FrameImportControl(std::filesystem::path path) : path_(std::move(path)) {}

    void check() {
        if (path_.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_check_ < std::chrono::milliseconds(100)) return;
        last_check_ = now;
        std::ifstream input(path_);
        std::string command;
        if (input >> command && command == "stop")
            throw std::runtime_error("Frame import cancelled");
    }

private:
    std::filesystem::path path_;
    std::chrono::steady_clock::time_point last_check_{};
};

}
