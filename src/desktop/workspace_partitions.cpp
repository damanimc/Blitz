#include "workspace.hpp"
#include "theme.hpp"
#include "core/json.hpp"

#include "imgui.h"
#include "imgui_stdlib.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace blitz::desktop {
namespace {

namespace fs = std::filesystem;

fs::path full_path(const std::string& value) {
    if (value.empty())
        return {};
    std::error_code error;
    return fs::absolute(fs::path(wide(value)),error).lexically_normal();
}

bool file_exists(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path,error);
}

fs::path part_file(const fs::path& folder, std::size_t part) {
    const auto json_path = folder/("part-"+std::to_string(part+1)+".json");
    if (file_exists(json_path)) return json_path;
    const auto legacy = folder/("part-"+std::to_string(part+1)+".blitzdata");
    return file_exists(legacy) ? legacy : json_path;
}

fs::path part_scene_file(const fs::path& run_dir) {
    const auto ply = run_dir/"scene.ply";
    if (file_exists(ply)) return ply;
    const auto legacy = run_dir/"scene.blitz";
    return file_exists(legacy) ? legacy : ply;
}

fs::path part_run(const fs::path& folder, std::size_t part) {
    return folder/("run-"+std::to_string(part+1));
}

} // namespace

bool Workspace::load_partitions() {
    auto plan_file = partition_folder_/"partitions.json";
    if (!file_exists(plan_file)) plan_file = partition_folder_/"partition.blitzparts";
    std::ifstream in(plan_file, std::ios::binary);
    if (!in) return false;
    std::string source;
    std::vector<PartitionPart> parts;
    if (blitz::json::starts_with_json(in)) {
        try {
            const auto root = blitz::json::parse_stream(in);
            if (!root.is_object() ||
                (root.find("format") && root.at("format").as_string_or() != "partitions") ||
                root.at("version").as_int_or(0) != 1)
                return false;
            source = root.at("source").as_string();
            const auto& p_arr = root.at("parts").as_array();
            const auto& f_arr = root.at("field").as_array();
            if (p_arr.size() < 2 || p_arr.size() > 64 || f_arr.empty())
                return false;
            parts.resize(p_arr.size());
            for (std::size_t i = 0; i < p_arr.size(); ++i) {
                auto& p = parts[i];
                p.core = static_cast<unsigned>(p_arr[i].at("core").as_u64());
                p.ring = static_cast<unsigned>(p_arr[i].at("ring").as_u64());
                p.owned = static_cast<unsigned>(p_arr[i].at("owned").as_u64());
                p.seeds = static_cast<unsigned>(p_arr[i].at("seeds").as_u64());
                p.views = static_cast<unsigned>(p_arr[i].at("views").as_u64());
                if (!file_exists(part_file(partition_folder_, i)))
                    return false;
            }
        } catch (...) {
            return false;
        }
    } else {
        std::string magic;
        int version{}, count{};
        std::size_t points{};
        if (!(in >> magic >> version >> count >> points >> std::quoted(source)) ||
            magic != "BLITZ_PARTITIONS" || version != 1 || count < 2 || count > 64 || !points)
            return false;
        parts.resize(count);
        for (int i = 0; i < count; ++i) {
            auto& p = parts[i];
            if (!(in >> p.core >> p.ring >> p.owned >> p.seeds >> p.views) ||
                !file_exists(part_file(partition_folder_, i)))
                return false;
        }
    }
    std::error_code error;
    if (!fs::equivalent(fs::u8path(source),partition_source_,error)) {
        status_ = "The plan belongs to a different prepared dataset.";
        return false;
    }
    partition_parts_ = std::move(parts);
    partition_selection_ = 0;
    partition_preview_.reset();
    return true;
}

void Workspace::start_next_partition() {
    while (partition_queue_ < partition_parts_.size() &&
           file_exists(part_scene_file(part_run(partition_folder_,partition_queue_))))
        ++partition_queue_;
    if (partition_queue_ == partition_parts_.size()) {
        status_ = "All partition scenes are ready to merge.";
        return;
    }
    const auto output = part_run(partition_folder_,partition_queue_);
    std::error_code error;
    if (fs::exists(output,error) || error) {
        status_ = "A partial run folder exists. Move it before retrying this part.";
        return;
    }
    const auto args = training_arguments(part_file(partition_folder_,partition_queue_),output,true);
    if (!process_.start(cli_,args)) {
        status_ = "Unable to start partition training. See the log.";
        return;
    }
    partition_job_ = PartitionJob::train;
    status_ = "Training part "+std::to_string(partition_queue_+1)+" of "+std::to_string(partition_parts_.size());
}

void Workspace::finish_partition_job() {
    const auto job = partition_job_;
    partition_job_ = PartitionJob::idle;
    const bool success = process_.exit_code() == 0;
    if (!success)
        status_ = process_.exit_code() == ERROR_CANCELLED ? "Partition job cancelled." : "Partition job failed. See the log.";
    if (job == PartitionJob::preview) {
        if (success)
            status_ = partition_preview_.load(device_,partition_preview_file_) ? "Partition preview ready." : "Unable to load partition preview.";
        std::error_code error;
        fs::remove(partition_preview_file_,error);
        partition_preview_file_.clear();
    } else if (success && job == PartitionJob::split) {
        status_ = load_partitions() ? "Partition plan ready." : "Unable to load the partition plan.";
    } else if (success && job == PartitionJob::train && !close_after_job_) {
        if (file_exists(part_scene_file(part_run(partition_folder_,partition_queue_)))) {
            ++partition_queue_;
            start_next_partition();
        } else {
            status_ = "The partition run ended without a scene.";
        }
    } else if (success && job == PartitionJob::merge) {
        output_ = utf8(partition_folder_.wstring());
        reconstruction_confirmed_ = true;
        stage_ = Stage::render;
        preview_.reset();
        showing_comparison_ = false;
        autosave_project();
        status_ = "Merged partition scene ready.";
    }
    closing_ = close_after_job_;
}

void Workspace::draw_partitions() {
    const auto source = full_path(dataset_);
    if (source.empty() || !file_exists(source))
        return;
    if (source != partition_source_ && partition_job_ == PartitionJob::idle) {
        partition_source_ = source;
        partition_folder_ = source.parent_path()/(source.stem().wstring()+L"-parts");
        partition_path_ = utf8(partition_folder_.wstring());
        partition_parts_.clear();
        partition_preview_.reset();
        if (file_exists(partition_folder_/"partitions.json") || file_exists(partition_folder_/"partition.blitzparts"))
            load_partitions();
    }
    if (!ImGui::CollapsingHeader("Scene partitions"))
        return;

    ImGui::BeginDisabled(process_.running());
    if (ImGui::InputText("Partition folder", &partition_path_)) {
        partition_folder_ = full_path(partition_path_);
        partition_parts_.clear();
        partition_preview_.reset();
    }
    theme::numeric_int("Parts", partition_count_, 2, 64);
    ImGui::Checkbox("Mask outside each region", &partition_masks_);
    if (theme::button("Build partition plan") && !partition_folder_.empty()) {
        std::vector<std::wstring> args{L"partition",source.wstring(),partition_folder_.wstring(),
                                       L"--parts",std::to_wstring(partition_count_),L"--region-masks",
                                       partition_masks_ ? L"1" : L"0"};
        std::error_code error;
        if (!mask_folder_.empty() && fs::is_directory(mask_folder_,error))
            args.insert(args.end(), {L"--mask-edits",mask_folder_.wstring()});
        if (process_.start(cli_,args)) {
            partition_job_ = PartitionJob::split;
            status_ = "Splitting reconstructed scene.";
        } else {
            status_ = "Unable to start partitioning. See the log.";
        }
    }
    ImGui::SameLine();
    if (theme::button("Load partition plan") && !load_partitions())
        status_ = "Unable to load a partition plan for this dataset.";
    ImGui::EndDisabled();

    if (!partition_parts_.empty()) {
        ImGui::BeginDisabled(process_.running());
        int part_number = partition_selection_+1;
        if (theme::numeric_int("Preview part", part_number, 1, int(partition_parts_.size()))) {
            partition_selection_ = part_number-1;
            partition_preview_.reset();
        }
        const auto& p = partition_parts_[partition_selection_];
        ImGui::Text("%u core cameras, %u shared, %u views",p.core,p.ring,p.views);
        ImGui::Text("%u owned seeds, %u total",p.owned,p.seeds);
        if (theme::button("Preview partition seeds")) {
            partition_preview_file_ = partition_folder_/(L".preview-"+std::to_wstring(GetCurrentProcessId())+L".ppm");
            if (process_.start(cli_,{L"preview-seeds",part_file(partition_folder_,partition_selection_).wstring(),
                                    partition_preview_file_.wstring(), L"--overlay",L"0"})) {
                partition_job_ = PartitionJob::preview;
                status_ = "Rendering partition seeds.";
            } else {
                partition_preview_file_.clear();
                status_ = "Unable to start the partition preview. See the log.";
            }
        }

        bool ready = true;
        for (std::size_t i = 0; i < partition_parts_.size(); ++i)
            ready &= file_exists(part_scene_file(part_run(partition_folder_,i)));
        ImGui::BeginDisabled(ready);
        if (theme::button("Train remaining parts")) {
            if (steps_ > 0 && cap_ > 0 &&
                std::isfinite(ssim_weight_) && ssim_weight_ >= 0 && ssim_weight_ <= 1 &&
                resolution_index_ >= 0 && resolution_index_ <= 5 &&
                (resolution_index_ != 5 || custom_resolution_ > 0)) {
                partition_queue_ = 0;
                start_next_partition();
            } else {
                status_ = "Check the project's training settings.";
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        const auto output = partition_folder_/"scene.ply";
        const auto plan_path = file_exists(partition_folder_/"partitions.json")
            ? (partition_folder_/"partitions.json")
            : (partition_folder_/"partition.blitzparts");
        ImGui::BeginDisabled(!ready || file_exists(output));
        if (theme::button("Merge part scenes")) {
            std::vector<std::wstring> args{L"merge-partitions",plan_path.wstring(),
                                         output.wstring()};
            for (std::size_t i = 0; i < partition_parts_.size(); ++i)
                args.push_back(part_scene_file(part_run(partition_folder_,i)).wstring());
            if (process_.start(cli_,args)) {
                partition_job_ = PartitionJob::merge;
                status_ = "Merging partition scenes.";
            } else {
                status_ = "Unable to start the partition merge. See the log.";
            }
        }
        ImGui::EndDisabled();
        if (file_exists(output) && theme::button("Open merged scene")) {
            output_ = utf8(partition_folder_.wstring());
            reconstruction_confirmed_ = true;
            stage_ = Stage::render;
            preview_.reset();
            showing_comparison_ = false;
            autosave_project();
        }
        ImGui::EndDisabled();
    }
    if (partition_job_ != PartitionJob::idle) {
        if (theme::button("Cancel partition job"))
            process_.stop();
        draw_log("Partition log");
    }
    if (partition_preview_.image && partition_preview_.width > 0) {
        const float width = std::min(ImGui::GetContentRegionAvail().x, float(partition_preview_.width));
        ImGui::Image((ImTextureID)(intptr_t)partition_preview_.image.Get(),
                     {width,width*partition_preview_.height/partition_preview_.width});
    }
}

} // namespace blitz::desktop
