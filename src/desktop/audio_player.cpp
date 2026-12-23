#include "audio_player.hpp"
#include <windows.h>
#include <xaudio2.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace blitz::desktop {
struct AudioPlayer::State {
    Microsoft::WRL::ComPtr<IXAudio2> engine;
    IXAudio2MasteringVoice* master{};
    IXAudio2SourceVoice* voice{};
    const BYTE* mapping{};
    const BYTE* samples{};
    WAVEFORMATEXTENSIBLE format{};
    std::uint64_t frames{}, start{};

    ~State() {
        drop_voice();
        if (master) master->DestroyVoice();
        if (mapping) UnmapViewOfFile(mapping);
    }
    void drop_voice() {
        if (voice) voice->DestroyVoice();
        voice = nullptr;
    }
    std::uint64_t frame() const {
        if (!voice) return start;
        XAUDIO2_VOICE_STATE state{};
        voice->GetState(&state);
        return state.BuffersQueued ? (std::min)(frames,start+state.SamplesPlayed) : frames;
    }

    bool load(const std::filesystem::path& wav) {
        HANDLE file = CreateFileW(wav.c_str(),GENERIC_READ,FILE_SHARE_READ | FILE_SHARE_DELETE,nullptr,
                                  OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER length{};
        const bool valid = GetFileSizeEx(file,&length) && length.QuadPart >= 12;
        HANDLE section = valid ? CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr) : nullptr;
        CloseHandle(file);
        if (!section) return false;
        mapping = static_cast<const BYTE*>(MapViewOfFile(section,FILE_MAP_READ,0,0,0));
        CloseHandle(section);
        if (!mapping || std::memcmp(mapping,"RIFF",4) || std::memcmp(mapping+8,"WAVE",4)) return false;
        std::uint32_t bytes = 0;
        const auto end = static_cast<std::uint64_t>(length.QuadPart);
        for (std::uint64_t offset=12; offset+8<=end;) {
            const BYTE* chunk = mapping+offset;
            std::uint32_t size{};
            std::memcpy(&size,chunk+4,4);
            offset += 8;
            if (size > end-offset) return false;
            if (!std::memcmp(chunk,"fmt ",4)) {
                if (size < 16 || size > sizeof(format)) return false;
                std::memcpy(&format,chunk+8,size);
                if (format.Format.cbSize && sizeof(WAVEFORMATEX)+format.Format.cbSize > size) return false;
            } else if (!std::memcmp(chunk,"data",4)) {
                samples = chunk+8;
                bytes = size;
            }
            offset += std::uint64_t(size)+(size&1u);
        }
        if (!samples || !format.Format.nBlockAlign || !format.Format.nSamplesPerSec) return false;
        frames = bytes/format.Format.nBlockAlign;
        return frames && bytes%format.Format.nBlockAlign == 0;
    }
};

AudioPlayer::AudioPlayer() = default;
AudioPlayer::~AudioPlayer() = default;

bool AudioPlayer::open(const std::filesystem::path& wav) {
    close();
    error_.clear();
    auto audio = std::make_unique<State>();
    if (!audio->load(wav)) {
        error_ = "Cannot read decoded WAV audio.";
        return false;
    }
    if (FAILED(XAudio2Create(audio->engine.GetAddressOf())) ||
        FAILED(audio->engine->CreateMasteringVoice(&audio->master))) {
        error_ = "Cannot open audio output.";
        return false;
    }
    state_ = std::move(audio);
    return true;
}

void AudioPlayer::close() { state_.reset(); }

double AudioPlayer::duration() const {
    return ready() ? double(state_->frames)/state_->format.Format.nSamplesPerSec : 0.;
}

bool AudioPlayer::playing() const {
    return ready() && state_->voice && state_->frame() < state_->frames;
}

std::optional<double> AudioPlayer::position() const {
    if (!ready()) return {};
    return double(state_->frame())/state_->format.Format.nSamplesPerSec;
}

bool AudioPlayer::set_rate(double rate) {
    if (!(rate >= .25 && rate <= 8.)) return false;
    if (state_ && state_->voice && FAILED(state_->voice->SetFrequencyRatio(float(rate)))) {
        error_ = "Cannot change audio playback speed.";
        return false;
    }
    rate_ = rate;
    return true;
}

bool AudioPlayer::play(double seconds) {
    if (!ready() || !std::isfinite(seconds)) return false;
    auto& s = *state_;
    s.drop_voice();
    const auto& fmt = s.format.Format;
    s.start = std::llround(std::clamp(seconds,0.,duration())*fmt.nSamplesPerSec);
    if (s.start == s.frames) return true;
    HRESULT result = s.engine->CreateSourceVoice(&s.voice,&fmt,0,8.f);
    if (SUCCEEDED(result)) result = s.voice->SetFrequencyRatio(float(rate_));
    const auto max_frames = XAUDIO2_MAX_BUFFER_BYTES/fmt.nBlockAlign;
    for (auto at = s.start; SUCCEEDED(result) && at < s.frames;) {
        const auto count = (std::min)(s.frames-at,std::uint64_t(max_frames));
        XAUDIO2_BUFFER buffer{};
        buffer.pAudioData = s.samples+at*fmt.nBlockAlign;
        buffer.AudioBytes = UINT32(count*fmt.nBlockAlign);
        at += count;
        if (at == s.frames) buffer.Flags = XAUDIO2_END_OF_STREAM;
        result = s.voice->SubmitSourceBuffer(&buffer);
    }
    if (SUCCEEDED(result)) result = s.voice->Start();
    if (FAILED(result)) {
        s.drop_voice();
        error_ = "Cannot start WAV audio playback.";
        return false;
    }
    return true;
}

bool AudioPlayer::pause() {
    if (!ready()) return false;
    state_->start = state_->frame();
    state_->drop_voice();
    return true;
}

bool AudioPlayer::seek(double seconds) {
    if (!ready() || !std::isfinite(seconds)) return false;
    if (playing()) return play(seconds);
    state_->drop_voice();
    state_->start = std::llround(std::clamp(seconds,0.,duration())*state_->format.Format.nSamplesPerSec);
    return true;
}
}
