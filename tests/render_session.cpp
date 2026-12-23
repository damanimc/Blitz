#include "desktop/render_session.hpp"
#include "core/json.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    int width{}, height{};
    try {
        std::ifstream cameras(argv[2], std::ios::binary);
        const auto root = blitz::json::parse_stream(cameras);
        const auto& list = root.at("cameras").as_array();
        if (list.empty()) return 1;
        width = list.front().at("width").as_int();
        height = list.front().at("height").as_int();
    } catch (...) {
        return 1;
    }
    blitz::desktop::RenderSession session;
    if (!session.start(argv[1],argv[2],argv[3])) return 2;
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(15);
    while (session.running() && !session.ready() && std::chrono::steady_clock::now() < until) {
        session.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!session.ready() || !session.request(1,0,.5,0,0,1,0,0,0,0)) return 3;
    std::optional<blitz::desktop::RenderSession::Frame> first;
    while (session.running() && !first && std::chrono::steady_clock::now() < until) {
        session.poll();
        first = session.take_frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!first || first->id != 1 || first->width != width || first->height != height ||
        first->rgba.size() != std::size_t(width)*height*4 || !session.request(2,0,.5,0,0,1,0,0,0,0)) return 4;
    std::optional<blitz::desktop::RenderSession::Frame> second;
    while (session.running() && !second && std::chrono::steady_clock::now() < until) {
        session.poll();
        second = session.take_frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!second || second->id != 2 || second->rgba != first->rgba) return 5;
    if (!session.request(3,0,.5,0,0,1,0,0,0,0,90)) return 7;
    std::optional<blitz::desktop::RenderSession::Frame> rolled;
    while (session.running() && !rolled && std::chrono::steady_clock::now() < until) {
        session.poll();
        rolled = session.take_frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!rolled || rolled->id != 3 || rolled->rgba == first->rgba) return 8;
    session.stop();
    if (session.running()) return 6;
    return 0;
}
