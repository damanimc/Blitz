#pragma once

#include <d3d11.h>
#include <wrl/client.h>

#include <filesystem>
#include <vector>

namespace blitz::desktop {

class Preview {
public:
    bool load(ID3D11Device* device, const std::filesystem::path& path);
    bool load_photo(ID3D11Device* device, const std::filesystem::path& path);
    bool load_rgba(ID3D11Device* device, int w, int h, const std::vector<unsigned char>& rgba);
    void reset() { image.Reset(); }
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> image;
    int width{};
    int height{};
};

}
