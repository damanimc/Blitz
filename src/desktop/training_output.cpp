#include "training_output.hpp"

#include <windows.h>
#include <array>
#include <system_error>
#include <utility>
#include <vector>

namespace blitz::desktop {
namespace {
namespace fs = std::filesystem;
constexpr std::array<const wchar_t*, 6> outputs{L"scene.ply", L"cameras.json", L"preview.ppm",
                                               L"metrics.json", L"training.ckpt", L"color_selection.json"};

bool plain_directory(const fs::path& path) {
    const DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) && !(attr & FILE_ATTRIBUTE_REPARSE_POINT);
}
void clean_known(const fs::path& folder) {
    if (!plain_directory(folder)) return;
    std::error_code ignored;
    for (const auto* name : outputs) fs::remove(folder / name, ignored);
    for (const auto* name : {L"live-preview.ppm", L"live-preview.pending", L"training.ckpt.pending"})
        fs::remove(folder / name, ignored);
    fs::remove(folder, ignored);
}
}

bool reserve_training_output(fs::path& path, std::string& error) {
    wchar_t directory[MAX_PATH]{}, name[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"blz", 0, name)) {
        error = "Unable to reserve a temporary training folder.";
        return false;
    }
    path = name;
    std::error_code ec;
    if (!fs::remove(path, ec) || ec) {
        error = "Unable to reserve a temporary training folder.";
        path.clear();
        return false;
    }
    return true;
}

bool publish_training_output(const fs::path& staging, const fs::path& destination, std::string& error) {
    std::error_code ec;
    if (!plain_directory(staging)) {
        error = "The temporary training folder is unavailable.";
        return false;
    }
    for (std::size_t i = 0; i < 4; ++i) {
        if (!fs::is_regular_file(staging / outputs[i], ec) || ec) {
            error = "Training did not produce all required output files.";
            return false;
        }
    }
    if (fs::exists(destination, ec)) {
        if (ec || !fs::is_directory(destination, ec) || ec) {
            error = "The selected output is not a directory.";
            return false;
        }
    } else if (ec || !fs::create_directories(destination, ec) || ec) {
        error = "Unable to create the selected output folder.";
        return false;
    }
    struct File { fs::path dest, pending, backup; bool existed = false; bool published = false; };
    std::vector<File> files;
    const auto token = staging.filename().wstring();
    const auto backup_dir = staging / L"previous-output";
    if (!fs::create_directory(backup_dir, ec) || ec) {
        error = "Unable to preserve the previous training output.";
        return false;
    }
    auto cleanup_pending = [&] {
        std::error_code ignored;
        for (const auto& file : files) fs::remove(file.pending, ignored);
    };
    for (const auto* name : outputs) {
        const auto source = staging / name;
        if (!fs::exists(source, ec)) {
            if (ec) { error = "Unable to inspect training output."; cleanup_pending(); return false; }
            continue;
        }
        if (!fs::is_regular_file(source, ec) || ec) {
            error = "A training output is not a regular file."; cleanup_pending(); return false;
        }
        File item;
        item.dest = destination / name;
        item.pending = destination / (L"." + token + L"-" + name + L".pending");
        item.backup = backup_dir / name;
        item.existed = fs::exists(item.dest, ec);
        if (ec || (item.existed && (!fs::is_regular_file(item.dest, ec) || ec)) ||
            (item.existed && (!fs::copy_file(item.dest, item.backup, fs::copy_options::none, ec) || ec))) {
            error = "Unable to preserve the previous training output."; cleanup_pending(); return false;
        }
        if (!fs::copy_file(source, item.pending, fs::copy_options::none, ec) || ec) {
            error = "Unable to stage the new training output."; cleanup_pending(); return false;
        }
        files.push_back(std::move(item));
    }
    for (auto& file : files) {
        if (!MoveFileExW(file.pending.c_str(), file.dest.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            bool restored = true;
            for (auto& previous : files) {
                if (!previous.published) continue;
                if (previous.existed) {
                    std::error_code copy_error;
                    if (!fs::copy_file(previous.backup, previous.pending, fs::copy_options::none, copy_error) ||
                        copy_error || !MoveFileExW(previous.pending.c_str(), previous.dest.c_str(),
                                                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                        restored = false;
                } else {
                    std::error_code remove_error;
                    if (!fs::remove(previous.dest, remove_error) || remove_error) restored = false;
                }
            }
            cleanup_pending();
            error = restored ? "Unable to publish the new output; the previous output was restored." :
                               "Unable to publish or fully restore the previous output; recovery files remain in the temporary training folder.";
            return false;
        }
        file.published = true;
    }
    for (const auto& file : files) fs::remove(file.backup, ec);
    fs::remove(backup_dir, ec);
    return true;
}

void clean_training_output(const fs::path& staging) {
    if (!plain_directory(staging)) return;
    clean_known(staging / L"previous-output");
    clean_known(staging / L"raw");
    clean_known(staging / L"gain");
    clean_known(staging);
}
}
