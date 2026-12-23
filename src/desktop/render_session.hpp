#pragma once

#include <windows.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace blitz::desktop {

class RenderSession {
public:
    struct Frame {
        std::uint64_t id{};
        int width{}, height{};
        std::vector<unsigned char> rgba;
    };
    RenderSession() = default;
    ~RenderSession();
    RenderSession(const RenderSession&) = delete;
    RenderSession& operator=(const RenderSession&) = delete;

    bool start(const std::filesystem::path& executable, const std::filesystem::path& cameras,
               const std::filesystem::path& scene);
    bool start_edit(const std::filesystem::path& executable, const std::wstring& cameras_or_dash,
                    const std::filesystem::path& scene, const std::wstring& backend = {},
                    const std::filesystem::path& python_exe = {});
    void set_optics(std::string json_line);
    void stop();
    void poll();
    bool running() const { return process_ != nullptr; }
    bool ready() const { return ready_; }
    bool busy() const { return busy_; }
    bool request(std::uint64_t id, int view, double time, double yaw, double pitch,
                 double distance, double pan_x, double pan_y, double dolly, int renderer,
                 double roll = 0, double fov = 0);
    std::optional<Frame> take_frame();
    const std::string& error() const { return error_; }

private:
    bool launch(const std::filesystem::path& program, std::wstring command);
    void drain(HANDLE pipe, std::vector<unsigned char>& buffer, std::size_t budget);
    void parse();
    void close();
    HANDLE process_{}, job_{}, input_{}, output_{}, errors_{};
    bool ready_{}, busy_{};
    std::uint64_t requested_{};
    std::size_t payload_bytes_{};
    int payload_width_{}, payload_height_{};
    std::uint64_t payload_id_{};
    std::vector<unsigned char> incoming_, diagnostics_;
    std::optional<Frame> frame_;
    std::string pending_optics_;
    std::string last_optics_;
    std::string error_;
};

}
