#include "desktop/audio_player.hpp"
#include "desktop/playback_transport.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>

int main() {
    CoInitializeEx(nullptr,COINIT_MULTITHREADED);
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path()/
        (L"blitz-audio-test-"+std::to_wstring(GetCurrentProcessId())+L".wav");
    {
        std::ofstream file(path,std::ios::binary);
        const std::uint32_t data_bytes = 48000*2*2;
        auto write16 = [&](std::uint16_t value) { file.write(reinterpret_cast<const char*>(&value),2); };
        auto write32 = [&](std::uint32_t value) { file.write(reinterpret_cast<const char*>(&value),4); };
        file.write("RIFF",4); write32(data_bytes+36);
        file.write("WAVEfmt ",8); write32(16); write16(1); write16(2);
        write32(48000); write32(48000*4); write16(4); write16(16);
        file.write("data",4); write32(data_bytes);
        const char zeros[4096]{};
        for (std::uint32_t n=0;n<data_bytes;n+=sizeof(zeros))
            file.write(zeros,std::min<std::uint32_t>(sizeof(zeros),data_bytes-n));
    }
    blitz::desktop::PlaybackTransport transport;
    transport.duration = 4.;
    transport.rate = .5f;
    transport.set_playing(true,10.);
    if (!transport.advance(12.) || transport.time != .25f) return 1;
    transport.set_playing(false,12.);
    if (transport.advance(30.) || transport.time != .25f) return 1;
    transport.rate = 2.f;
    transport.set_playing(true,30.);
    if (!transport.advance(32.) || transport.playing || transport.time != 1.f) return 1;
    transport.set_playing(true,33.);
    if (!transport.playing || transport.time != 0.f) return 1;
    blitz::desktop::AudioPlayer player;
    auto fail = [&](const char* message) {
        std::cerr << message << ": " << player.error() << '\n';
        player.close();
        std::error_code error;
        fs::remove(path,error);
        return 1;
    };
    if (!player.open(path) || std::abs(player.duration()-1.)>.02) return fail("open/duration");
    if (!player.play(.2)) return fail("play");
    Sleep(200);
    const auto position = player.position();
    if (!position || *position < .3 || *position > .7) return fail("playing position");
    if (!player.seek(.5)) return fail("seek while playing");
    const auto playing_seek = player.position();
    if (!playing_seek || std::abs(*playing_seek-.5)>.1) return fail("playing seek position");
    if (!player.pause() || !player.seek(.8)) return fail("pause/seek");
    const auto seeked = player.position();
    if (!seeked || std::abs(*seeked-.8)>.05) return fail("seek position");
    if (!player.set_rate(.25) || !player.play(.1)) return fail("quarter speed");
    Sleep(300);
    auto slow = player.position();
    if (!slow || *slow < .13 || *slow > .25) return fail("quarter-speed position");
    if (!player.set_rate(2.)) return fail("double speed");
    Sleep(200);
    auto fast = player.position();
    if (!fast || *fast-*slow < .26 || *fast-*slow > .58) return fail("double-speed position");
    if (!player.pause()) return fail("pause at double speed");
    auto frozen = player.position();
    Sleep(60);
    if (!frozen || player.position() != frozen) return fail("pause stability");
    if (!player.play(.9)) return fail("seek to end");
    Sleep(200);
    if (player.playing() || !player.position() || *player.position() != player.duration())
        return fail("end position");
    player.close();
    std::error_code error;
    fs::remove(path,error);
    return 0;
}
