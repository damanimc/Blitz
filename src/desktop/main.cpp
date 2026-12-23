#include "workspace.hpp"
#include "theme.hpp"
#include "resource_ids.h"

#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx11.h"

#include <dxgi.h>

#include <filesystem>
#include <vector>

#include <shellapi.h>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace {
using Microsoft::WRL::ComPtr;

struct Graphics {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGISwapChain> chain;
    ComPtr<ID3D11RenderTargetView> target;

    bool init(HWND window) {
        DXGI_SWAP_CHAIN_DESC desc{};
        desc.BufferCount = 2;
        desc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.OutputWindow = window;
        desc.SampleDesc.Count = 1;
        desc.Windowed = TRUE;
        desc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        auto create = [&](D3D_DRIVER_TYPE driver) {
            return D3D11CreateDeviceAndSwapChain(nullptr, driver, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                                 &desc, chain.ReleaseAndGetAddressOf(),
                                                 device.ReleaseAndGetAddressOf(), nullptr,
                                                 context.ReleaseAndGetAddressOf());
        };
        if (FAILED(create(D3D_DRIVER_TYPE_HARDWARE)) && FAILED(create(D3D_DRIVER_TYPE_WARP)))
            return false;
        return create_target();
    }

    bool create_target() {
        ComPtr<ID3D11Texture2D> buffer;
        return SUCCEEDED(chain->GetBuffer(0, IID_PPV_ARGS(&buffer))) &&
               SUCCEEDED(device->CreateRenderTargetView(buffer.Get(), nullptr, &target));
    }

    bool resize(UINT width, UINT height) {
        context->OMSetRenderTargets(0, nullptr, nullptr);
        target.Reset();
        return SUCCEEDED(chain->ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, 0)) && create_target();
    }

    void draw() {
        constexpr auto bg = blitz::desktop::theme::background;
        constexpr float color[] = {bg.x, bg.y, bg.z, bg.w};
        context->OMSetRenderTargets(1, target.GetAddressOf(), nullptr);
        context->ClearRenderTargetView(target.Get(), color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    }
};

UINT width{}, height{};
bool close_requested = false;
std::vector<std::filesystem::path> dropped_sources;

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    if (ImGui_ImplWin32_WndProcHandler(window, message, wparam, lparam))
        return true;
    switch (message) {
    case WM_SIZE:
        width = wparam == SIZE_MINIMIZED ? 0 : LOWORD(lparam);
        height = wparam == SIZE_MINIMIZED ? 0 : HIWORD(lparam);
        return 0;
    case WM_GETMINMAXINFO: {
        auto* sizes = reinterpret_cast<MINMAXINFO*>(lparam);
        sizes->ptMinTrackSize = POINT{720, 530};
        return 0;
    }
    case WM_DROPFILES: {
        const auto drop = reinterpret_cast<HDROP>(wparam);
        const UINT count = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
        std::vector<std::filesystem::path> paths;
        for (UINT i = 0; i < count; ++i) {
            const UINT length = DragQueryFileW(drop, i, nullptr, 0);
            if (!length)
                continue;
            std::wstring path(length + 1, L'\0');
            if (DragQueryFileW(drop, i, path.data(), length + 1)) {
                path.resize(length);
                paths.emplace_back(std::move(path));
            }
        }
        dropped_sources = std::move(paths);
        DragFinish(drop);
        return 0;
    }
    case WM_CLOSE:
        close_requested = true;
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        return DefWindowProcW(window, message, wparam, lparam);
    }
}

std::filesystem::path sibling_cli() {
    std::vector<wchar_t> path(32768);
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (length == 0 || length >= path.size())
        return {};
    const auto directory = std::filesystem::path(std::wstring(path.data(), length)).parent_path();
    const auto packaged = directory / "engine" / "blitz-cli.exe";
    return std::filesystem::exists(packaged) ? packaged : directory / "blitz-cli.exe";
}


}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    ImGui_ImplWin32_EnableDpiAwareness();
    const bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE));
    constexpr wchar_t class_name[] = L"BlitzDesktop";
    WNDCLASSEXW type{};
    type.cbSize = sizeof(type);
    type.lpfnWndProc = window_proc;
    type.hInstance = instance;
    const auto icon = [&](int width_metric, int height_metric) {
        return static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_BLITZ), IMAGE_ICON,
            GetSystemMetrics(width_metric), GetSystemMetrics(height_metric), LR_SHARED));
    };
    type.hIcon = icon(SM_CXICON, SM_CYICON);
    type.hIconSm = icon(SM_CXSMICON, SM_CYSMICON);
    type.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    type.lpszClassName = class_name;
    RegisterClassExW(&type);
    HWND window = CreateWindowExW(0, class_name, L"Blitz", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                  1260, 820, nullptr, nullptr, instance, nullptr);
    Graphics gpu;
    if (!window || !gpu.init(window)) {
        MessageBoxW(window, L"Unable to create the Blitz desktop graphics device.", L"Blitz", MB_ICONERROR);
        if (window)
            DestroyWindow(window);
        if (com)
            CoUninitialize();
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::GetIO().LogFilename = nullptr;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    blitz::desktop::theme::initialize(instance);
    ImGui_ImplWin32_Init(window);
    ImGui_ImplDX11_Init(gpu.device.Get(), gpu.context.Get());
    ShowWindow(window, show);
    DragAcceptFiles(window, TRUE);
    UpdateWindow(window);

    {
        blitz::desktop::Workspace workspace(window, gpu.device.Get(), sibling_cli());
        int argc = 0;
        if (LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc)) {
            if (argc >= 2)
                workspace.import_source(std::filesystem::path(argv[1]));
            LocalFree(argv);
        }
        UINT active_width{}, active_height{};
        bool done = false;
        while (!done) {
            MSG message{};
            while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
                if (message.message == WM_QUIT) {
                    done = true;
                    break;
                }
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            if (done)
                break;
            workspace.poll();
            if (!dropped_sources.empty()) {
                auto sources = std::move(dropped_sources);
                dropped_sources.clear();
                workspace.import_sources(sources);
            }
            if (close_requested) {
                close_requested = false;
                workspace.request_close();
            }
            if (workspace.closing())
                break;
            if (!width || !height) {
                MsgWaitForMultipleObjects(0, nullptr, FALSE, 40, QS_ALLINPUT);
                continue;
            }
            if (width != active_width || height != active_height) {
                if (!gpu.resize(width, height))
                    break;
                active_width = width;
                active_height = height;
            }
            ImGui_ImplDX11_NewFrame();
            ImGui_ImplWin32_NewFrame();
            ImGui::NewFrame();
            workspace.draw();
            ImGui::Render();
            if (workspace.closing())
                break;
            gpu.draw();
            const auto present = gpu.chain->Present(1, 0);
            if (present == DXGI_STATUS_OCCLUDED)
                Sleep(25);
            else if (FAILED(present))
                break;
        }
    }

    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    if (IsWindow(window))
        DestroyWindow(window);
    UnregisterClassW(class_name, instance);
    if (com)
        CoUninitialize();
    return 0;
}
