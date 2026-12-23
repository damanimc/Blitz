#include "desktop/gpu_point_viewer.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;
using blitz::desktop::GpuPointViewer;

int main(int argc,char** argv) {
    Microsoft::WRL::ComPtr<ID3D11Device> device;
    const auto driver = argc == 2 ? D3D_DRIVER_TYPE_HARDWARE : D3D_DRIVER_TYPE_WARP;
    if (FAILED(D3D11CreateDevice(nullptr,driver,nullptr,0,nullptr,0,D3D11_SDK_VERSION,
                                 device.GetAddressOf(),nullptr,nullptr))) return 1;
    if (argc == 2) {
        using Clock = std::chrono::steady_clock;
        auto ms = [](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
        GpuPointViewer viewer(device.Get());
        auto start = Clock::now();
        if (!viewer.load(argv[1]) || !viewer.raw_owners() || viewer.frame_count() < 2) {
            std::cerr << "Raw clip unavailable: " << viewer.error() << '\n';
            return 11;
        }
        std::cout << "First load " << ms(Clock::now()-start) << " ms, "
                  << viewer.source_count() << " source points, " << viewer.point_count() << " displayed\n";
        for (auto index : {viewer.frame_count()-1,std::size_t(1),std::size_t(0)}) {
            const float time = viewer.time_for_frame(index);
            start = Clock::now();
            viewer.update(time);
            const double queued = ms(Clock::now()-start);
            double longest_poll = queued;
            while (viewer.displayed_raw_frame() != index && viewer.error().empty() && ms(Clock::now()-start)<30000.) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const auto tick = Clock::now();
                viewer.update(time);
                longest_poll = (std::max)(longest_poll,ms(Clock::now()-tick));
            }
            if (viewer.displayed_raw_frame()!=index) { std::cerr << viewer.error(); return 12; }
            std::cout << "Frame " << index+1 << ", enqueue " << queued << " ms, GPU buffer ready "
                      << ms(Clock::now()-start) << " ms, longest UI poll " << longest_poll << " ms\n";
        }
        return 0;
    }
    const auto root = fs::temp_directory_path()/("blitz-point-test-"+std::to_string(GetCurrentProcessId()));
    if (!fs::create_directory(root)) return 2;
    struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir,ec); } } cleanup{root};
    const auto manifest = root/"raw.blitzdata";
    std::ofstream spec(manifest);
    spec << "BLITZ_DATASET 1\n";
    for (int f=0;f<4;++f) {
        const int count = 10003+f;
        const auto filename = std::to_string(f)+".bin";
        spec << "raw_frame \"" << filename << "\" " << f << ' ' << count << '\n';
        std::ofstream data(root/filename,std::ios::binary);
        for (int i=0; i<(f==3?1:count); ++i) {
            float xyzv[6] = {float(i),float(f),2.f,0,0,0};
            data.write(reinterpret_cast<char*>(xyzv),sizeof(xyzv));
            data.write("RGB",3);
        }
    }
    spec.close();
    GpuPointViewer viewer(device.Get());
    if (!viewer.load(manifest,7500) || viewer.point_count()!=7500 || viewer.source_count()!=10003) return 3;
    auto wait_for = [&](float t,auto check) {
        const auto start = std::chrono::steady_clock::now();
        while (!check() && std::chrono::steady_clock::now()-start<std::chrono::seconds(5)) {
            viewer.update(t);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return check();
    };
    viewer.update(1.f);
    if (!wait_for(2.f,[&]{return viewer.source_count()==10005;})) return 4;
    if (viewer.point_count()!=7500) return 5;
    if (!wait_for(3.f,[&]{return !viewer.error().empty();})) return 6;
    if (!viewer.ready() || viewer.source_count()!=10005) return 7;
    if (!wait_for(0.f,[&]{return viewer.source_count()==10003;})) return 8;
    viewer.update(1.f);
    viewer.clear();
    if (viewer.ready()) return 9;
    std::ofstream(manifest) << "BLITZ_DATASET 1\nseed 0 0 1 100 80 120 0 1\n";
    if (!viewer.load(manifest) || viewer.point_count()!=1 || viewer.raw_owners()) return 10;
    return 0;
}
