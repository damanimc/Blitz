#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace blitz::desktop {

class AudioPlayer {
public:
    AudioPlayer();
    ~AudioPlayer();
    AudioPlayer(const AudioPlayer&) = delete;
    AudioPlayer& operator=(const AudioPlayer&) = delete;

    bool open(const std::filesystem::path& wav);
    void close();
    bool ready() const { return bool(state_); }
    bool playing() const;
    double duration() const;
    bool play(double seconds);
    bool pause();
    bool seek(double seconds);
    bool set_rate(double rate);
    std::optional<double> position() const;
    const std::string& error() const { return error_; }

private:
    struct State;
    std::unique_ptr<State> state_;
    std::string error_;
    double rate_ = 1.;
};

}
