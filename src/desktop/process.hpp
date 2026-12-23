#pragma once

#include <windows.h>

#include <filesystem>
#include <string>
#include <vector>

namespace blitz::desktop {

class Process {
public:
    Process() = default;
    ~Process();
    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    bool start(const std::filesystem::path& executable, const std::vector<std::wstring>& args);
    bool poll();
    bool running() const { return process_ != nullptr; }
    void stop();
    const std::string& log() const { return log_; }
    DWORD exit_code() const { return exit_code_; }

private:
    void drain();
    void close();
    HANDLE process_{};
    HANDLE stdout_{};
    HANDLE job_{};
    DWORD exit_code_{};
    std::string log_;
};

std::wstring quote_argument(const std::wstring& argument);
std::wstring wide(const std::string& value);
std::string utf8(const std::wstring& value);

}
