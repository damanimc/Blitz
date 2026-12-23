#include "workspace.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <utility>

namespace blitz::desktop {

void Workspace::select_frame_folder(const std::filesystem::path& folder) {
    if (folder.empty())
        return;
    frame_folder_source_ = folder;
    frame_selected_folders_.clear();
    import_source_kind_ = 1;
    frame_folder_summary_.clear();
    shared_frame_first_ = 0;
    shared_frame_count_ = 0;
    frame_use_shared_range_ = false;
    frame_scan_error_.clear();
    frame_scan_pending_ = true;
    if (frame_scan_process_.running())
        frame_scan_process_.stop();
}

void Workspace::select_frame_folders(const std::vector<std::filesystem::path>& folders, bool append) {
    if (folders.empty()) return;
    auto chosen = append ? frame_selected_folders_ : std::vector<std::filesystem::path>{};
    for (const auto& folder : folders) {
        std::error_code error;
        if (!std::filesystem::is_directory(folder, error) || error) {
            status_ = "One of the selected camera folders is unavailable.";
            return;
        }
        const bool duplicate = std::any_of(chosen.begin(), chosen.end(), [&](const auto& existing) {
            std::error_code compare_error;
            return std::filesystem::equivalent(existing, folder, compare_error) && !compare_error;
        });
        if (!duplicate) chosen.push_back(folder);
    }
    if (chosen.size() > 256) {
        status_ = "Select at most 256 camera folders.";
        return;
    }
    frame_folder_source_.clear();
    frame_selected_folders_ = std::move(chosen);
    import_source_kind_ = 1;
    frame_folder_summary_.clear();
    shared_frame_first_ = 0;
    shared_frame_count_ = 0;
    frame_use_shared_range_ = false;
    frame_scan_error_ = frame_selected_folders_.size() < 2 ? "Select at least two camera folders." : "";
    frame_scan_pending_ = frame_selected_folders_.size() >= 2;
    if (frame_scan_process_.running()) frame_scan_process_.stop();
}

void Workspace::change_frame_folder(std::size_t index, bool remove) {
    if (index >= frame_selected_folders_.size() || (!remove && index == 0)) return;
    auto chosen = frame_selected_folders_;
    if (remove) chosen.erase(chosen.begin() + index);
    else std::swap(chosen[index], chosen[index - 1]);
    if (!chosen.empty()) {
        select_frame_folders(chosen);
    } else {
        frame_selected_folders_.clear();
        frame_folder_summary_.clear();
        frame_scan_error_.clear();
        frame_scan_pending_ = false;
        shared_frame_first_ = 0;
        shared_frame_count_ = 0;
        frame_use_shared_range_ = false;
        if (frame_scan_process_.running()) frame_scan_process_.stop();
    }
    frame_selection_pending_ = !frame_selected_folders_.empty();
    invalidate_prepared_capture();
    autosave_project();
}

void Workspace::poll_frame_folder_scan() {
    namespace fs = std::filesystem;
    if (frame_scan_process_.poll()) {
        if (!frame_scan_pending_ && frame_scan_job_source_ == frame_folder_source_ &&
            frame_scan_job_folders_ == frame_selected_folders_) {
            if (frame_scan_process_.exit_code() == 0) {
                std::ifstream input(frame_scan_file_, std::ios::binary);
                std::string tag;
                std::size_t count{};
                std::uint64_t shared_first{};
                std::size_t shared_count{};
                std::vector<FrameFolderSummary> result;
                bool header_ok = bool(input >> tag >> count) &&
                    (tag == "BLITZ_FRAME_SCAN_1" || tag == "BLITZ_FRAME_SCAN_2" || tag == "BLITZ_FRAME_SCAN_3") &&
                    count >= 2 && count <= 256;
                if (header_ok && tag == "BLITZ_FRAME_SCAN_3") {
                    header_ok = bool(input >> shared_first >> shared_count) && shared_count <= 50000 &&
                        (!shared_count || shared_count - 1 <= std::numeric_limits<std::uint64_t>::max() - shared_first);
                }
                if (header_ok) {
                    for (std::size_t i = 0; i < count; ++i) {
                        FrameFolderSummary item;
                        if (!(input >> std::quoted(item.name) >> item.count >> std::quoted(item.first) >>
                              std::quoted(item.last)) || item.count > 50000) {
                            result.clear();
                            break;
                        }
                        if (tag == "BLITZ_FRAME_SCAN_2" || tag == "BLITZ_FRAME_SCAN_3") {
                            int numbered{}, gaps{}, differs{};
                            if (!(input >> numbered >> gaps >> differs) || numbered < 0 || numbered > 1 ||
                                gaps < 0 || gaps > 1 || differs < 0 || differs > 1) {
                                result.clear();
                                break;
                            }
                            item.numbered = numbered != 0;
                            item.has_gaps = gaps != 0;
                            item.numbers_differ = differs != 0;
                        }
                        result.push_back(std::move(item));
                    }
                }
                if (header_ok && result.size() == count && count >= 2) {
                    frame_folder_summary_ = std::move(result);
                    shared_frame_first_ = shared_first;
                    shared_frame_count_ = shared_count;
                } else
                    frame_scan_error_ = "Unable to read the camera folder scan.";
            } else {
                frame_scan_error_ = frame_scan_process_.log();
                while (!frame_scan_error_.empty() && (frame_scan_error_.back() == '\r' || frame_scan_error_.back() == '\n'))
                    frame_scan_error_.pop_back();
                if (frame_scan_error_.size() > 400)
                    frame_scan_error_.resize(400);
                if (frame_scan_error_.empty())
                    frame_scan_error_ = "Unable to scan the camera folders.";
            }
        }
        std::error_code ignored;
        fs::remove(frame_scan_file_, ignored);
        frame_scan_file_.clear();
        frame_scan_job_source_.clear();
        frame_scan_job_folders_.clear();
    }
    if (!frame_scan_pending_ || frame_scan_process_.running())
        return;
    frame_scan_pending_ = false;
    wchar_t directory[MAX_PATH]{}, filename[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory) || !GetTempFileNameW(directory, L"blz", 0, filename)) {
        frame_scan_error_ = "Unable to create a temporary camera folder scan.";
        return;
    }
    frame_scan_file_ = filename;
    frame_scan_job_source_ = frame_folder_source_;
    frame_scan_job_folders_ = frame_selected_folders_;
    std::vector<std::wstring> args;
    if (!frame_scan_job_folders_.empty()) {
        args = {L"inspect-camera-folders", frame_scan_file_.wstring()};
        for (const auto& folder : frame_scan_job_folders_)
            args.insert(args.end(), {L"--folder", folder.wstring()});
    } else {
        args = {L"inspect-frame-folders", frame_scan_job_source_.wstring(), frame_scan_file_.wstring()};
    }
    if (!frame_scan_process_.start(cli_, args)) {
        std::error_code ignored;
        fs::remove(frame_scan_file_, ignored);
        frame_scan_file_.clear();
        frame_scan_job_source_.clear();
        frame_scan_job_folders_.clear();
        frame_scan_error_ = "Unable to start the camera folder scan.";
    }
}

void Workspace::rebase_video_reference() {
    if (manual_offsets_.empty())
        return;
    const double reference = manual_offsets_.front();
    for (auto& offset : manual_offsets_)
        offset -= reference;
    clip_sync_mark_set_ = false;
    if (trim_) {
        if (sync_mode_ == 3) {
            clip_start_ -= reference;
            clip_end_ -= reference;
            status_ = clip_start_ < 0 ? "Reference changed. Adjust the clip in point for the new reference." :
                                        "Reference changed. Clip times were adjusted to the new reference.";
        } else {
            status_ = "Reference changed. Review clip times for the new reference camera.";
        }
    }
}

void Workspace::move_video_up(std::size_t index) {
    if (index == 0 || index >= input_videos_.size() || manual_offsets_.size() != input_videos_.size())
        return;
    invalidate_prepared_capture();
    std::swap(input_videos_[index - 1], input_videos_[index]);
    std::swap(manual_offsets_[index - 1], manual_offsets_[index]);
    const int from = int(index), to = from - 1;
    if (clip_camera_ == from) clip_camera_ = to;
    else if (clip_camera_ == to) clip_camera_ = from;
    if (hold_out_ && holdout_ == from) holdout_ = to;
    else if (hold_out_ && holdout_ == to) holdout_ = from;
    if (index == 1)
        rebase_video_reference();
    if (clip_all_cameras_) {
        clip_sheet_page_ = std::clamp(clip_sheet_page_,0,std::max(0,int((input_videos_.size()+3)/4)-1));
        clip_preview_.reset();
        request_clip_frame();
    }
    autosave_project();
}

void Workspace::remove_video(std::size_t index) {
    if (index >= input_videos_.size() || manual_offsets_.size() != input_videos_.size())
        return;
    invalidate_prepared_capture();
    const int removed = int(index);
    const bool preview_removed = clip_camera_ == removed;
    input_videos_.erase(input_videos_.begin() + index);
    manual_offsets_.erase(manual_offsets_.begin() + index);
    if (hold_out_ && holdout_ == removed) {
        hold_out_ = false;
        status_ = "The held-out camera was removed.";
    } else if (hold_out_ && holdout_ > removed) {
        --holdout_;
    }
    if (preview_removed) {
        clip_camera_ = input_videos_.empty() ? 0 : std::min(removed, int(input_videos_.size()) - 1);
        request_clip_probe();
    } else if (clip_camera_ > removed) {
        --clip_camera_;
    }
    if (index == 0) {
        clip_sync_mark_set_ = false;
        rebase_video_reference();
    }
    if (clip_all_cameras_) {
        clip_sheet_page_ = std::clamp(clip_sheet_page_,0,std::max(0,int((input_videos_.size()+3)/4)-1));
        clip_preview_.reset();
        if (!input_videos_.empty()) request_clip_frame();
    }
    autosave_project();
}

}
