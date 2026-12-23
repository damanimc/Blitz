#include "recent_projects.hpp"

#include <shlobj.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;
constexpr size_t limit = 6;

bool same(const fs::path& a, const fs::path& b) {
    return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL;
}
}

ProjectHistory load_recent_projects() {
    PWSTR recent{};
    if (FAILED(SHGetKnownFolderPath(FOLDERID_Recent, 0, nullptr, &recent))) return {};
    const fs::path folder(recent);
    CoTaskMemFree(recent);
    std::vector<std::pair<fs::file_time_type, fs::path>> links;
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& path = it->path();
        if (!same(path.extension(), L".lnk") ||
            (!same(path.stem().extension(), L".blitz") && !same(path.stem().extension(), L".blitzproject")))
            continue;
        std::error_code error;
        const auto time = it->last_write_time(error);
        if (!error) links.emplace_back(time, path);
    }
    std::sort(links.rbegin(), links.rend());
    ProjectHistory history;
    for (const auto& entry : links) {
        Microsoft::WRL::ComPtr<IShellLinkW> link;
        Microsoft::WRL::ComPtr<IPersistFile> file;
        std::array<wchar_t, 32768> target{};
        if (FAILED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&link))) ||
            FAILED(link.As(&file)) || FAILED(file->Load(entry.second.c_str(), STGM_READ)) ||
            link->GetPath(target.data(), int(target.size()), nullptr, 0) != S_OK) continue;
        const fs::path project(target.data());
        if ((!same(project.extension(), L".blitz") && !same(project.extension(), L".blitzproject")) ||
            !fs::is_regular_file(project, ec))
            continue;
        if (std::none_of(history.begin(), history.end(), [&](const auto& p) { return same(p, project); }))
            history.push_back(project);
        if (history.size() == limit) break;
    }
    return history;
}

void remember_project(ProjectHistory& history, const fs::path& project) {
    std::error_code ec;
    const auto path = fs::absolute(project, ec).lexically_normal();
    if (ec || path.empty()) return;
    history.erase(std::remove_if(history.begin(), history.end(), [&](const auto& p) { return same(p, path); }), history.end());
    history.insert(history.begin(), path);
    if (history.size() > limit) history.resize(limit);
    SHAddToRecentDocs(SHARD_PATHW, path.c_str());
}
}
