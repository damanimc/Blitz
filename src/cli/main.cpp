#include "capture/bootstrap.hpp"
#include "capture/dataset.hpp"
#include "capture/binary_archive.hpp"
#include "core/json.hpp"
#include "capture/frame_masks.hpp"
#include "capture/media.hpp"
#include "capture/native_dense.hpp"
#include "capture/native_pose.hpp"
#include "capture/native_sam.hpp"
#include "capture/lens_validity.hpp"
#include <cwctype>
#include "capture/frame_folders.hpp"
#include "capture/colmap.hpp"
#include "reconstruction/defaults.hpp"
#include "reconstruction/pose_options.hpp"
#include "render/ppm.hpp"
#include "render/seed_preview.hpp"
#include "render/cameras.hpp"
#include "render/path.hpp"
#include "scene/model_io.hpp"
#include "scene/partition.hpp"
#include "scene/ply.hpp"
#include "scene/transform.hpp"
#include "training/session.hpp"
#include "cli/edit_commands.hpp"

#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <optional>
#include <set>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using Path = std::filesystem::path;

blitz::RayRenderMode render_mode(const Path& name) {
    using Mode = blitz::RayRenderMode;
    if (name == "splat") return Mode::splat;
    if (name == "ray-global") return Mode::global;
    if (name == "ray-sorted") return Mode::hybrid;
    if (name == "ellipsoid") return Mode::ellipsoid;
    throw std::invalid_argument("Renderer must be splat, ray-global, ray-sorted, or ellipsoid");
}

void usage(std::ostream& stream) {
    stream << "blitz-cli align-media OUTPUT aligned|timecode|audio|manual|auto|visual START END [OFFSETS] VIDEO...\n"
           << "blitz-cli import-frame-folders ROOT OUTPUT_FOLDER --fps HZ [--number-start N --number-count N] [--control FILE]\n"
           << "blitz-cli import-camera-folders OUTPUT_FOLDER --fps HZ --folder FOLDER --folder FOLDER [...]\n"
           << "blitz-cli inspect-frame-folders ROOT OUTPUT.txt\n"
           << "blitz-cli inspect-camera-folders OUTPUT.txt --folder FOLDER --folder FOLDER [...]\n"
           << "blitz-cli reconstruct-dense DATASET.json OUTPUT.bin [--python EXE] [--method ufm|roma|depth] [--depth-cache FOLDER] [--depth-backend auto|cpu|cuda] [--depth-normals 0|1] [--generate-depth 0|1] [--save-depth 0|1] [--depth-resolution N] [--depth-match-stride N] [--depth-first-frame N] [--preset 560|980] [--ufm-weights FOLDER] [--feature-cache-mib N] [--native-refine 0|1] [--ufm-trt-cache FOLDER] [--ufm-trt-resize area|antialias] [--subframe-fps FPS|auto] [--spatial-neighbors 0-7] [--subframe-motion 6dof|static|temporal-knn] [--max-exposure-gap-ms MS] [--exposure-selection nearest|frame-index] [--max-exposure-groups N] [--knn-after 0|1] [--frame-step N] [--stride N] [--source-lenses JSON] [--owner-projection measured|projected] [--depth-edge-relative F] [--cross-view-filter 0|1] [--occupancy-retirement 0|1] [--stationary-backbone 0|1] [--verify-depth-color 0|1|2] [--calibrate-colors 0|1] [--max-matches N] [--seed-selection support|uniform] [--max-trajectories N] [--dynamic-voxel-scale F] [--static-voxel-scale F] [--trajectory-memory-mib N] [--matches-per-pair N] [--motion-init 0|1] [--multi-view-fusion 0|1]\n"
           << "blitz-cli reconstruct-poses IMAGES OUTPUT [--colmap EXE] [--method loma-torch|loma|sift] [--python EXE] [--loma-weights FILE] [--loma-trt-cache FOLDER] [--features N] [--camera-model SIMPLE_RADIAL|PINHOLE|OPENCV] [--metadata auto|off] [--metadata-sources JSON] [--fixed-intrinsics JSON] [--pairs exhaustive|sequential] [--loma-models FOLDER]\n"
           << "blitz-cli capture-from-colmap DATASET.json IMAGES.txt CAPTURE.json [--source-model FOLDER] VIDEO...\n"
           << "blitz-cli import-colmap FOLDER DATASET.json [--holdout-stride N] [--images FOLDER] [--colmap EXE] [--dense-points PLY] [--source-model FOLDER]\n"
           << "blitz-cli extract-stills STILLS.json [--ffmpeg EXE]\n"
           << "blitz-cli prepare CALIBRATION.json DATASET.json [--sync aligned|timecode|audio|manual|auto|visual] [--offsets SEC,SEC,...] [--start SEC] [--end SEC] [--fps HZ] [--resolution-divisor N] [--frame-format jpeg|png|ppm] [--capture-clock 0|1] [--holdout INDEX]\n"
           << "blitz-cli segment-image IMAGE SAM_MODEL MASK.png [--python EXE] [--point X,Y,0|1] [--box X0,Y0,X1,Y1] [--invert 0|1]\n"
           << "blitz-cli mask DATASET.json VIEW MASK_DIRECTORY MASK.png|--clear\n"
           << "blitz-cli propagate-mask SOURCE MASK TARGET OUTPUT [TARGET OUTPUT...] [--python EXE]\n"
           << "blitz-cli train DATASET.json|INIT.bin OUTPUT [--renderer splat|ray-global|ray-sorted|ellipsoid] [--steps N] [--cap N] [--report N] [--resolution-divisor N | --resolution-stages N | --spectral-resolution-ramp 0|1] [--initial-model SCENE.ply] [--learning-rates FILE | --rate-schedule extent-scaled] [--densify-from N] [--densify-until N] [--densify-schedule fixed|quadratic] [--densify-growth F] [--prune-opacity F] [--near-camera-pruning 0|1] [--depth-geometry-pruning 0|1] [--validated-prune-interval N] [--opacity-prune-period N] [--post-growth-pruning off|sweep|online] [--gaussian-dropout P] [--sh-schedule legacy|resolution-ramp] [--sh-degree 0|1|2|3] [--sh-start N] [--sh-dropout P] [--dropout-steps N] [--aggressive-export-pruning 0|1 | --validated-export-pruning 0|1 | --sensitivity-export-pruning F] [--screen-densification 0|1] [--population-recycling 0|1] [--gpu-split-selection 0|1] [--observation-clock 0|1] [--temporal-nyquist 0|1] [--velocity-constraints 0|1] [--offload-adam 0|1] [--offload-gaussians 0|1] [--adam-cache-mib N] [--temporal-window N] [--window-grouping exposure|timestamp] [--projection legacy|clamped] [--spatial-antialiasing 0|1] [--quantize-sh 0|1] [--compress-scene 0|1] [--bf16-sh 0|1] [--spatial-nyquist 0|1] [--color-correction 0|1|auto] [--mask-edits DIRECTORY] [--motion-spawning 0|1] [--neighbor-motion-score 0|1] [--timed-seed-catalogue DIRECTORY] [--spawning-reserve N] [--spawning-budget divided|per-timestamp] [--spawning-timestamp-fraction F] [--sensitivity-pruning 0|1] [--spawning-rounds N] [--adaptive-init 0|1] [--normal-thickness F] [--ppisp-train 0|1] [--resume-checkpoint FILE] [--write-checkpoint 1] [--checkpoint-interval SEC] [--ssim W] [--anisotropy-weight W] [--erank-weight W] [--shape-warmup N] [--depth-supervision W] [--visibility-supervision W] [--normal-supervision W] [--normal-mode depth|gaussian] [--depth-distortion-reg W] [--rgb-distortion-reg W] [--core-distortion-reg W] [--core-color-variance-reg W] [--core-reg-interval N] [--ellipsoid-opacity-reg W] [--ellipsoid-scale-reg W] [--normal-consistency-weight W] [--distortion-reg-warmup N] [--control FILE] [--preview-interval SEC]\n"
           << "blitz-cli partition DATASET.json|INIT.bin NEW_FOLDER [--parts N] [--ring F] [--outside F] [--region-masks 0|1] [--mask-edits DIRECTORY]\n"
           << "  --gaussian-cache-mib N limits the Gaussian GPU page cache (default: 0 = auto from free VRAM).\n"
           << "blitz-cli merge-partitions PARTITIONS.json OUTPUT.ply SCENE.ply SCENE.ply [...]\n"
           << "blitz-cli export-seeds DATASET.json|INIT.bin [--velocity]\n"
           << "blitz-cli render CAMERAS.json|DATASET.json SCENE.ply OUTPUT.png|OUTPUT.jpg|OUTPUT.ppm [--fov DEG] [--view N] [--time T] [--yaw DEG] [--pitch DEG] [--roll DEG] [--orbit-distance D] [--pan-x X] [--pan-y Y] [--dolly D] [--renderer MODE]\n"
           << "blitz-cli render-interactive CAMERAS.json|DATASET.json SCENE.ply  (stdin commands, stdout RGB frames)\n"
           << "blitz-cli preview-initial DATASET.json|INIT.bin OUTPUT.ppm [--view N] [--cap N] [--adaptive-init 0|1] [--spatial-nyquist 0|1] [--temporal-nyquist 0|1]\n"
           << "blitz-cli preview-seeds DATASET.json|INIT.bin OUTPUT.ppm [--view N] [--overlay 0|1] [--yaw DEG] [--pitch DEG] [--pan-x X] [--pan-y Y] [--dolly D]\n"
           << "blitz-cli render-sequence CAMERAS.json SCENE.ply OUTPUT [--float] [--renderer MODE]\n"
           << "blitz-cli render-sequence CAMERAS.json SCENE.ply --float-stdout [--renderer MODE]\n"
           << "blitz-cli export-ply SCENE.ply OUTPUT.ply [--time T]\n"
           << "blitz-cli camera-path KEYFRAMES.json OUTPUT.json --frames N\n"
           << "blitz-cli encode FRAMES OUTPUT.mp4 [--fps HZ] [--audio-source FILE] [--audio-start SEC]\n"
           << "blitz-cli repack-scene INPUT.ply OUTPUT.ply [--sh preserve|int8|fp16] [--compression lossless|none] [--projection preserve|legacy|clamped]\n"
           << "blitz-cli edit SCENE.ply OUTPUT.ply --bounds X0 Y0 Z0 X1 Y1 Z1 --delete|--translate DX DY DZ|--transform DX DY DZ AX AY AZ DEG SCALE\n"
           << "blitz-cli merge OUTPUT.ply SCENE.ply SCENE.ply [...]\n"
           << "blitz-cli setup [--check] [--no-python] [--no-trt] [--no-colmap] [--no-models] [--torch-index URL]\n";
    blitz::cli::print_edit_usage(stream);
}

bool clamped_projection(const Path& value) {
    if (value == "clamped")
        return true;
    if (value == "legacy")
        return false;
    throw std::invalid_argument("Choose --projection legacy or clamped");
}

int integer(const Path& input) {
    const auto value = input.string();
    size_t end{};
    const int number = std::stoi(value, &end);
    if (end != value.size())
        throw std::invalid_argument("Expected an integer");
    return number;
}

double numeric(const Path& input) {
    const auto value = input.string();
    size_t end{};
    const auto number = std::stod(value, &end);
    if (end != value.size())
        throw std::invalid_argument("Expected a number");
    return number;
}

std::vector<double> parse_offsets(const Path& value) {
    std::istringstream input(value.string());
    std::string token;
    std::vector<double> offsets;
    while (std::getline(input, token, ',')) {
        if (token.empty())
            throw std::invalid_argument("Invalid manual offsets");
        offsets.push_back(numeric(Path(token)));
    }
    if (offsets.empty() || value.string().back() == ',')
        throw std::invalid_argument("Invalid manual offsets");
    return offsets;
}

void capture_from_colmap(const Path& dataset_path, const Path& images_path,
                         const Path& output, const std::vector<Path>& videos, const Path& source_model, const Path& selection) {
    if (videos.size() < 2 || std::filesystem::exists(output))
        throw std::runtime_error("Select at least two videos and a new capture file");
    const bool direct_model = images_path.empty();
    std::vector<std::string> model_names;
    const auto dataset = direct_model
        ? blitz::read_colmap_calibration(dataset_path, Path(output.wstring() + L".undistorted-model"), model_names)
        : blitz::load_dataset(dataset_path);
    if (dataset.views.size() < videos.size() || dataset.seeds.empty())
        throw std::runtime_error("Reconstruction must register every video and produce seed points");

    std::vector<size_t> representative(videos.size(),dataset.views.size());
    std::vector<std::string> selected;
    if (!selection.empty()) {
        std::ifstream in(selection);
        const auto chosen = blitz::json::parse_stream(in);
        for (const auto& name : chosen.at("images").as_array()) selected.push_back(name.as_string());
        if (selected.size() != videos.size()) throw std::runtime_error("Incomplete static rig selection");
    }
    std::vector<std::string> names;
    std::set<std::string> seen;
    auto record_name = [&](const std::string& name) {
        const std::string prefix = "camera_";
        if (name.compare(0, prefix.size(), prefix) != 0 ||
            name.size() <= prefix.size() + 4 || name.substr(name.size()-4) != ".png")
            throw std::runtime_error("Unexpected calibration frame name");
        const auto folder = Path(name).parent_path();
        const auto number = folder.empty() ? name.substr(prefix.size(),name.size()-prefix.size()-4)
                                           : folder.string().substr(prefix.size());
        size_t consumed{};
        const auto index = std::stoul(number, &consumed);
        if (consumed != number.size() || index >= videos.size() || !seen.insert(name).second ||
            (folder.empty() && representative[index] != dataset.views.size()) || names.size() >= dataset.views.size())
            throw std::runtime_error("Invalid or duplicate calibration frame");
        auto& best = representative[index];
        if (selected.empty() ? (best == dataset.views.size() || name < names[best]) : name == selected[index])
            best = names.size();
        names.push_back(name);
    };
    if (direct_model) {
        for (const auto& name : model_names)
            record_name(name);
    } else {
        std::ifstream images(images_path);
        if (!images)
            throw std::runtime_error("Cannot read COLMAP image records");
        std::string line;
        while (std::getline(images, line)) {
            const auto begin = line.find_first_not_of(" \t\r");
            if (begin == std::string::npos || line[begin] == '#')
                continue;
            std::istringstream row(line);
            int image_id, camera_id;
            double qw, qx, qy, qz, tx, ty, tz;
            std::string name;
            if (!(row >> image_id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> camera_id >> name))
                throw std::runtime_error("Invalid COLMAP image record");
            record_name(name);
            if (!std::getline(images, line))
                throw std::runtime_error("Missing COLMAP observations");
        }
    }
    if (names.size() != dataset.views.size())
        throw std::runtime_error("COLMAP records do not match the reconstructed dataset");

    const auto original = source_model.empty() ? std::vector<blitz::Lens>{} :
        blitz::original_colmap_lenses(source_model,Path(output.wstring()+L".source-model"),names);
    const auto pending = Path(output.wstring() + L".pending");
    if (std::filesystem::exists(pending))
        throw std::runtime_error("Capture temporary file already exists");
    try {
        std::ofstream out(pending, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        blitz::json::Value root;
        root["format"] = "capture";
        root["version"] = original.empty() ? 1 : 2;
        blitz::json::Array video_list;
        video_list.reserve(videos.size());
        for (size_t video_index = 0; video_index < videos.size(); ++video_index) {
            const auto index = representative[video_index];
            if (index == dataset.views.size()) throw std::runtime_error("Reconstruction must register every video");
            const auto& camera = dataset.views[index].camera;
            blitz::json::Value v;
            v["path"] = std::filesystem::absolute(videos[video_index]).generic_u8string();
            blitz::json::Array cal;
            cal.reserve(16);
            cal.emplace_back(double(camera.fx));
            cal.emplace_back(double(camera.fy));
            cal.emplace_back(double(camera.cx));
            cal.emplace_back(double(camera.cy));
            for (const auto value : camera.world_to_camera)
                cal.emplace_back(double(value));
            v["calibration"] = std::move(cal);
            if (!original.empty()) {
                const auto& lens = original[index];
                v["rectified_width"] = camera.width;
                v["rectified_height"] = camera.height;
                blitz::json::Value src_lens;
                src_lens["width"] = lens.width;
                src_lens["height"] = lens.height;
                src_lens["fx"] = lens.fx;
                src_lens["fy"] = lens.fy;
                src_lens["cx"] = lens.cx;
                src_lens["cy"] = lens.cy;
                src_lens["fisheye"] = lens.fisheye;
                blitz::json::Array dist;
                dist.reserve(lens.distortion.size());
                for (const auto value : lens.distortion)
                    dist.emplace_back(value);
                src_lens["distortion"] = std::move(dist);
                v["source_lens"] = std::move(src_lens);
            }
            video_list.push_back(std::move(v));
        }
        root["videos"] = std::move(video_list);
        blitz::json::Array seed_records;
        seed_records.reserve(dataset.seeds.size());
        for (const auto& seed : dataset.seeds) {
            std::ostringstream rec;
            rec << std::setprecision(17)
                << "seed " << seed.point[0] << ' ' << seed.point[1] << ' ' << seed.point[2]
                << ' ' << int(seed.rgb[0]) << ' ' << int(seed.rgb[1]) << ' ' << int(seed.rgb[2])
                << ' ' << seed.time << ' ' << seed.duration;
            seed_records.emplace_back(rec.str());
        }
        root["records"] = std::move(seed_records);
        blitz::json::dump(out, root, 2);
        out.put('\n');
        out.close();
        std::filesystem::rename(pending, output);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(pending, ignored);
        throw;
    }
}

int run(const std::vector<Path>& args, const Path& binary) {
    if (args.empty() || args[0] == "--help") {
        usage(std::cout);
        return 0;
    }
    if (blitz::cli::is_edit_command(args[0]))
        return blitz::cli::run_edit_command(args, binary);
    if ((args[0] == "import-frame-folders" || args[0] == "import-camera-folders") && args.size() >= 5) {
        const bool selected = args[0] == "import-camera-folders";
        const std::size_t first_option = selected ? 2 : 3;
        if ((args.size() - first_option) % 2 != 0)
            throw std::invalid_argument("Frame import options require values");
        double fps = 0;
        Path control;
        std::vector<Path> folders;
        std::optional<std::uint64_t> first;
        std::optional<std::size_t> count;
        const auto unsigned_value = [](const Path& value) {
            const auto token = value.string();
            if (token.empty() || !std::all_of(token.begin(), token.end(), [](char c) { return c >= '0' && c <= '9'; }))
                throw std::invalid_argument("Expected a nonnegative frame number");
            return std::stoull(token);
        };
        for (std::size_t i = first_option; i < args.size(); i += 2) {
            if (args[i] == "--fps") fps = numeric(args[i+1]);
            else if (selected && args[i] == "--folder") folders.push_back(args[i+1]);
            else if (args[i] == "--number-start") first = unsigned_value(args[i+1]);
            else if (args[i] == "--number-count") {
                const auto value = unsigned_value(args[i+1]);
                if (value > 50000) throw std::invalid_argument("Frame range is too large");
                count = std::size_t(value);
            } else if (args[i] == "--control") control = args[i+1];
            else throw std::invalid_argument("Unknown frame import option: " + args[i].string());
        }
        if (first.has_value() != count.has_value())
            throw std::invalid_argument("Both shared frame range values are required");
        const auto range = first ? std::optional<blitz::FrameNumberRange>{{*first, *count}} : std::nullopt;
        if (selected)
            blitz::import_camera_folders(folders, args[1], fps, range, control);
        else
            blitz::import_frame_folders(args[1], args[2], fps, range, control);
        return 0;
    }
    if ((args[0] == "inspect-frame-folders" && args.size() == 3) ||
        (args[0] == "inspect-camera-folders" && args.size() >= 6 && (args.size()-2)%2 == 0)) {
        const bool selected = args[0] == "inspect-camera-folders";
        std::vector<Path> folders;
        if (selected) {
            for (std::size_t i = 2; i < args.size(); i += 2) {
                if (args[i] != "--folder") throw std::invalid_argument("Expected camera folders");
                folders.push_back(args[i+1]);
            }
        }
        const auto cameras = selected ? blitz::discover_camera_folders(folders) : blitz::discover_frame_folders(args[1]);
        std::ofstream output(selected ? args[1] : args[2], std::ios::binary | std::ios::trunc);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        const auto range = blitz::shared_frame_number_range(cameras);
        output << "BLITZ_FRAME_SCAN_3 " << cameras.size() << ' ' << range.first << ' ' << range.count << '\n';
        for (const auto& camera : cameras) {
            const auto label = selected ? camera.folder.parent_path().filename() / camera.folder.filename() : camera.folder.filename();
            output << std::quoted(label.generic_u8string()) << ' ' << camera.frames.size() << ' '
                   << std::quoted(camera.frames.empty() ? std::string{} : camera.frames.front().filename().u8string()) << ' '
                   << std::quoted(camera.frames.empty() ? std::string{} : camera.frames.back().filename().u8string()) << ' '
                   << camera.numbered << ' ' << camera.has_gaps << ' ' << camera.numbers_differ << '\n';
        }
        return 0;
    }
    if (args[0] == "align-media" && args.size() >= 7) {
        blitz::MediaOptions options;
        if (args[2] == "aligned") options.sync = blitz::SyncMode::aligned;
        else if (args[2] == "timecode") options.sync = blitz::SyncMode::timecode;
        else if (args[2] == "audio") options.sync = blitz::SyncMode::audio;
        else if (args[2] == "manual") options.sync = blitz::SyncMode::manual;
        else if (args[2] == "auto") options.sync = blitz::SyncMode::automatic;
        else if (args[2] == "visual") options.sync = blitz::SyncMode::visual;
        else throw std::invalid_argument("Unknown synchronization mode");
        if (args[3] != "-") options.start = numeric(args[3]);
        if (args[4] != "-") options.end = numeric(args[4]);
        auto first_video = args.begin()+5;
        if (options.sync == blitz::SyncMode::manual) {
            if (args.size() < 8)
                throw std::invalid_argument("Manual synchronization requires offsets and two videos");
            options.offsets = parse_offsets(*first_video++);
        }
        blitz::align_media({first_video, args.end()}, args[1], options);
        return 0;
    }
    if (args[0] == "reconstruct-dense" && ((args.size() == 2 && args[1] == "--help") ||
        (args.size() >= 3 && (args.size()-3)%2 == 0))) {
        Path interpreter;
        std::string method = "roma";
        blitz::NativeDenseOptions native_opts;
        std::vector<std::wstring> options;
        const size_t positional = std::min<size_t>(3, args.size());
        for (size_t i = 1; i < positional; ++i)
            options.push_back(args[i].wstring());
        for (size_t i = positional; i < args.size(); i += 2) {
            if (args[i] == "--python") {
                interpreter = args[i+1];
            } else {
                options.push_back(args[i].wstring());
                options.push_back(args[i+1].wstring());
                const std::string key = args[i].string();
                const std::string val = args[i+1].string();
                if (key == "--method") method = val;
                else if (key == "--frame-step") native_opts.frame_step = std::max(1, integer(args[i+1]));
                else if (key == "--spatial-neighbors") native_opts.spatial_neighbors = std::max(1, integer(args[i+1]));
                else if (key == "--max-trajectories") native_opts.max_trajectories = std::max(1000, integer(args[i+1]));
            }
        }
        if (args.size() >= 3 && interpreter.empty() && method == "roma") {
            const auto engine_dir = std::filesystem::absolute(binary).parent_path();
            const auto roma_pt = blitz::find_roma_pt_model();
            const auto skel_dir = blitz::find_roma_skeleton_dir(engine_dir);
            if (!roma_pt.empty() && !skel_dir.empty()) {
                blitz::reconstruct_dense_roma_native(args[1], args[2], roma_pt, native_opts, skel_dir);
                return 0;
            }
            const auto roma_onnx = blitz::find_roma_onnx_dir();
            if (!roma_onnx.empty()) {
                blitz::reconstruct_dense_roma_native(args[1], args[2], roma_onnx, native_opts);
                return 0;
            }
        }
        blitz::run_python_worker(interpreter, std::filesystem::absolute(binary).parent_path()/"dense.py", options);
        return 0;
    }
    if (args[0] == "loma-correspondences" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        Path interpreter;
        std::vector<std::wstring> options{args[1].wstring(),args[2].wstring()};
        for (std::size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--python")
                interpreter = args[i+1];
            else
                options.insert(options.end(), {args[i].wstring(),args[i+1].wstring()});
        }
        blitz::run_python_worker(interpreter,std::filesystem::absolute(binary).parent_path()/"loma_pose.py",options);
        return 0;
    }
    if (args[0] == "reconstruct-poses" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        Path configured, models, interpreter, weights, loma_trt_cache, fixed_intrinsics, metadata_sources;
        std::wstring metadata = L"auto";
        std::string method;
        std::wstring camera_model = blitz::reconstruction_defaults::camera_model_w;
        int count = 0;
        bool sequential = false;
        for (std::size_t i = 3; i < args.size(); i += 2) {
            const auto& key = args[i];
            const auto& value = args[i+1];
            if (key == "--colmap")
                configured = value;
            else if (key == "--loma-models")
                models = std::filesystem::absolute(value);
            else if (key == "--python")
                interpreter = value;
            else if (key == "--loma-weights")
                weights = std::filesystem::absolute(value);
            else if (key == "--loma-trt-cache")
                loma_trt_cache = std::filesystem::absolute(value);
            else if (key == "--metadata" && (value == "auto" || value == "off"))
                metadata = value.wstring();
            else if (key == "--metadata-sources")
                metadata_sources = std::filesystem::absolute(value);
            else if (key == "--fixed-intrinsics")
                fixed_intrinsics = std::filesystem::absolute(value);
            else if (key == "--method" && (value == "sift" || value == "loma" || value == "loma-torch")) {
                method = value.string();
            } else if (key == "--features") {
                count = integer(value);
                if (count < 1 || count > 32768)
                    throw std::invalid_argument("Feature budget must be in [1,32768]");
            } else if (key == "--camera-model" && (value == "SIMPLE_RADIAL" || value == "PINHOLE" || value == "OPENCV"))
                camera_model = value.wstring();
            else if (key == "--pairs" && (value == "exhaustive" || value == "sequential"))
                sequential = value == "sequential";
            else
                throw std::invalid_argument("Invalid pose reconstruction option: "+key.string());
        }
        if (method.empty())
            method = models.empty() ? "loma-torch" : "loma";
        const bool loma_torch = method == "loma-torch", loma = method != "sift";
        const auto features = loma ? blitz::PoseFeatures::loma_b128 : blitz::PoseFeatures::sift;
        if ((!metadata_sources.empty() || metadata != L"auto") && !loma_torch)
            throw std::invalid_argument("Metadata source overrides require --method loma-torch (including TensorRT)");
        if (!fixed_intrinsics.empty() && (!loma_torch || camera_model != L"PINHOLE" ||
                                         !std::filesystem::is_regular_file(fixed_intrinsics)))
            throw std::invalid_argument("Fixed intrinsics require LoMa Torch, the PINHOLE model, and a calibration JSON");
        if (!models.empty() && (!loma || loma_torch || !std::filesystem::is_directory(models)))
            throw std::invalid_argument("The LoMa ONNX folder requires --method loma and an existing directory");
        if ((!interpreter.empty() || !weights.empty()) && !loma_torch)
            throw std::invalid_argument("--python and --loma-weights require --method loma-torch");
        if (!loma_trt_cache.empty() && (!loma_torch || !std::filesystem::is_directory(loma_trt_cache)))
            throw std::invalid_argument("The LoMa TensorRT cache requires --method loma-torch and an existing directory");
        if (!weights.empty() && !std::filesystem::is_regular_file(weights))
            throw std::invalid_argument("Cannot find the specified LoMa weights");
        if (!models.empty())
            for (const auto* name : {"loma_detector.onnx","loma_descriptor_dedode_b.onnx","loma_matcher_B128.onnx"})
                if (!std::filesystem::is_regular_file(models/name))
                    throw std::invalid_argument(std::string("Missing LoMa model ")+name);
        const auto executable = blitz::colmap_program(configured);
        const auto native_loma_dir = (loma && interpreter.empty() && weights.empty() &&
                                      fixed_intrinsics.empty() && metadata_sources.empty())
                                         ? blitz::find_loma_onnx_dir(models)
                                         : Path{};
        const bool use_native_loma = !native_loma_dir.empty();
        if (loma && !loma_torch && !use_native_loma &&
            blitz::run_colmap(executable,{L"feature_extractor",L"-h"}).find("LomaExtraction") == std::string::npos)
            throw std::runtime_error("LoMa-B128 requires an ONNX-enabled COLMAP 4.2 or newer (or LoMa ONNX models in the Blitz models folder)");
        const auto images = std::filesystem::absolute(args[1]);
        const auto output = std::filesystem::absolute(args[2]);
        if (!std::filesystem::is_directory(images) || !std::filesystem::create_directories(output))
            throw std::runtime_error("Select an image folder and a new output directory");
        const auto database = output/"database.db";
        const auto sparse = output/"sparse";
        const auto undistorted = output/"undistorted";
        std::filesystem::create_directory(sparse);
        const auto run_stage = [&](const char* label, const std::vector<std::wstring>& command) {
            const auto started = std::chrono::steady_clock::now();
            blitz::run_colmap(executable,command);
            std::cout << label << ' ' << std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
                      << " s" << std::endl;
        };
        if (use_native_loma) {
            blitz::extract_and_match_loma_native(
                images, database, executable, native_loma_dir, camera_model,
                count ? count : blitz::reconstruction_defaults::loma_features, sequential);
        } else if (loma_torch) {
            std::vector<std::wstring> options{images.wstring(),database.wstring(),L"--camera-model",camera_model,
                L"--features",std::to_wstring(count ? count : (loma_trt_cache.empty() ? blitz::reconstruction_defaults::loma_features : 2048)),L"--pairs",sequential ? L"sequential" : L"exhaustive"};
            options.insert(options.end(),{L"--metadata",metadata});
            if (!metadata_sources.empty())
                options.insert(options.end(),{L"--metadata-sources",metadata_sources.wstring()});
            if (!weights.empty())
                options.insert(options.end(),{L"--loma-weights",weights.wstring()});
            if (!loma_trt_cache.empty())
                options.insert(options.end(),{L"--loma-trt-cache",loma_trt_cache.wstring()});
            if (!fixed_intrinsics.empty())
                options.insert(options.end(),{L"--fixed-intrinsics",fixed_intrinsics.wstring()});
            blitz::run_python_worker(interpreter,std::filesystem::absolute(binary).parent_path()/"loma_pose.py",options);
        } else {
            run_stage("Features",blitz::pose_feature_args(database,images,camera_model,features,count ? count : (loma ? blitz::reconstruction_defaults::loma_features : 8192),models));
            run_stage("Matching",blitz::pose_match_args(database,features,sequential,models));
        }
        const auto mapper_help = blitz::run_colmap(executable, {L"mapper", L"-h"});
        const std::wstring ratio_flag = mapper_help.find("ba_global_frames_ratio") != std::string::npos
            ? L"--Mapper.ba_global_frames_ratio"
            : L"--Mapper.ba_global_images_ratio";
        std::vector<std::wstring> mapper{L"mapper",L"--database_path",database.wstring(),L"--image_path",images.wstring(),
                                         L"--output_path",sparse.wstring(),
                                         ratio_flag,L"1.5",
                                         L"--Mapper.ba_global_points_ratio",L"1.5",
                                         L"--Mapper.ba_local_max_num_iterations",L"15",
                                         L"--Mapper.ba_global_max_num_iterations",L"30"};
        if (!fixed_intrinsics.empty())
            mapper.insert(mapper.end(),{L"--Mapper.ba_refine_focal_length",L"0",
                                       L"--Mapper.ba_refine_principal_point",L"0",
                                       L"--Mapper.ba_refine_extra_params",L"0"});
        run_stage("Mapping",mapper);
        const auto registered = blitz::registered_colmap_model(sparse);
        if (registered.empty())
            throw std::runtime_error("COLMAP did not register a camera model");
        if (loma_torch && !use_native_loma) {
            const auto started = std::chrono::steady_clock::now();
            blitz::run_python_worker(interpreter,std::filesystem::absolute(binary).parent_path()/"loma_pose.py",
                                     {L"--undistort",registered.wstring(),images.wstring(),undistorted.wstring()});
            std::cout << "Undistortion " << std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
                      << " s" << std::endl;
        } else {
            run_stage("Undistortion",{L"image_undistorter",L"--image_path",images.wstring(),L"--input_path",registered.wstring(),
                                     L"--output_path",undistorted.wstring(),L"--output_type",L"COLMAP"});
        }
        std::cout << "Calibrated reconstruction " << undistorted.string() << std::endl;
        return 0;
    }
    if (args[0] == "capture-from-colmap" && args.size() >= 5) {
        if (args[1] == "--undistorted-model") {
            if (args.size() < 6)
                throw std::invalid_argument("Supply the undistorted model, output path, and at least two videos");
            const bool original = args[4] == "--source-model";
            if (original && args.size() < 8)
                throw std::invalid_argument("Supply the original model and at least two videos");
            const size_t first = original ? 6 : 4;
            const bool selected = args.size() > first+1 && args[first] == "--rig-selection";
            capture_from_colmap(args[2], Path{}, args[3], {args.begin()+first+(selected ? 2 : 0), args.end()},
                                original ? args[5] : Path{}, selected ? args[first+1] : Path{});
            return 0;
        }
        if (args.size() < 6)
            throw std::invalid_argument("Supply the calibration dataset, images.txt, output path, and at least two videos");
        const bool original = args[4] == "--source-model";
        if (original && args.size() < 8)
            throw std::invalid_argument("Supply the original model and at least two videos");
        const size_t first = original ? 6 : 4;
        const bool selected = args.size() > first+1 && args[first] == "--rig-selection";
        capture_from_colmap(args[1], args[2], args[3], {args.begin()+first+(selected ? 2 : 0), args.end()},
                            original ? args[5] : Path{}, selected ? args[first+1] : Path{});
        return 0;
    }
    if (args[0] == "import-colmap" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        Path converter, images, dense_points, source_model;
        int holdout = 0;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--holdout-stride") holdout = integer(args[i+1]);
            else if (args[i] == "--images") images = args[i+1];
            else if (args[i] == "--colmap") converter = args[i+1];
            else if (args[i] == "--dense-points") dense_points = args[i+1];
            else if (args[i] == "--source-model") source_model = args[i+1];
            else throw std::invalid_argument("Unknown option: "+args[i].string());
        }
        blitz::import_colmap(args[1], args[2], holdout, converter, images, dense_points, source_model);
        return 0;
    }
    if (args[0] == "extract-stills" && args.size() >= 2 && args.size()%2 == 0) {
        Path ffmpeg;
        for (size_t i = 2; i < args.size(); i += 2) {
            if (args[i] == "--ffmpeg") ffmpeg = args[i+1];
            else throw std::invalid_argument("Unknown option: "+args[i].string());
        }
        std::ifstream in(args[1], std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot read the still extraction list");
        const auto root = blitz::json::parse_stream(in);
        std::vector<blitz::StillRequest> requests;
        for (const auto& item : root.at("stills").as_array()) {
            const auto& seek = item.at("seek").as_string();
            if (seek.empty() || seek.find_first_not_of("0123456789.eE+-") != std::string::npos)
                throw std::invalid_argument("Invalid still seek time");
            requests.push_back({std::filesystem::u8path(item.at("video").as_string()),
                                std::wstring(seek.begin(), seek.end()),
                                std::filesystem::u8path(item.at("output").as_string())});
        }
        blitz::extract_stills(requests, ffmpeg);
        std::cout << "Extracted " << requests.size() << " stills" << std::endl;
        return 0;
    }
    if (args[0] == "prepare" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        blitz::MediaOptions options;
        for (size_t i = 3; i < args.size(); i += 2) {
            const auto& value = args[i+1];
            if (args[i] == "--sync") {
                if (value == "aligned") options.sync = blitz::SyncMode::aligned;
                else if (value == "timecode") options.sync = blitz::SyncMode::timecode;
                else if (value == "audio") options.sync = blitz::SyncMode::audio;
                else if (value == "manual") options.sync = blitz::SyncMode::manual;
                else if (value == "auto") options.sync = blitz::SyncMode::automatic;
                else if (value == "visual") options.sync = blitz::SyncMode::visual;
                else throw std::invalid_argument("Unknown synchronization mode");
            } else if (args[i] == "--offsets") options.offsets = parse_offsets(value);
            else if (args[i] == "--start") options.start = numeric(value);
            else if (args[i] == "--end") options.end = numeric(value);
            else if (args[i] == "--fps") options.fps = numeric(value);
            else if (args[i] == "--resolution-divisor") options.resolution_divisor = integer(value);
            else if (args[i] == "--capture-clock") {
                const auto enabled = integer(value);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Capture clock must be 0 or 1");
                options.capture_clock = enabled != 0;
            }
            else if (args[i] == "--frame-format") {
                if (value == "jpeg" || value == "jpg") options.frame_format = blitz::FrameFormat::jpeg;
                else if (value == "png") options.frame_format = blitz::FrameFormat::png;
                else if (value == "ppm") options.frame_format = blitz::FrameFormat::ppm;
                else throw std::invalid_argument("Frame format must be jpeg, png or ppm");
            }
            else if (args[i] == "--holdout") options.holdout = integer(value);
            else if (args[i] == "--ffmpeg") options.ffmpeg = value;
            else if (args[i] == "--ffprobe") options.ffprobe = value;
            else throw std::invalid_argument("Unknown option: "+args[i].string());
        }
        blitz::prepare_media(args[1], args[2], options);
        return 0;
    }
    if (args[0] == "segment-image" && ((args.size() == 2 && args[1] == "--help") ||
        (args.size() >= 4 && (args.size()-4)%2 == 0))) {
        if (args.size() == 2 && args[1] == "--help") {
            std::cout << "usage: blitz-cli segment-image IMAGE SAM_MODEL MASK.png [--point X,Y,0|1] [--box X0,Y0,X1,Y1] [--device auto|cpu|cuda] [--invert 0|1] [--format png|ppm] [--python EXE]\n";
            return 0;
        }
        Path interpreter;
        blitz::SamOptions sam_opts;
        std::vector<std::wstring> options;
        for (std::size_t i = 1; i < 4; ++i)
            options.push_back(args[i].wstring());
        auto parse_csv = [](const std::string& text, std::size_t count) {
            std::vector<float> vals;
            std::stringstream ss(text);
            std::string tok;
            while (std::getline(ss, tok, ','))
                vals.push_back(std::stof(tok));
            if (vals.size() != count)
                throw std::invalid_argument("Expected " + std::to_string(count) + " comma-separated values");
            return vals;
        };
        for (std::size_t i = 4; i < args.size(); i += 2) {
            if (args[i] == "--python") {
                interpreter = args[i+1];
            } else {
                options.insert(options.end(), {args[i].wstring(), args[i+1].wstring()});
                const std::string key = args[i].string();
                const std::string val = args[i+1].string();
                if (key == "--point") {
                    const auto v = parse_csv(val, 3);
                    const int lbl = int(std::lround(v[2]));
                    if (lbl != 0 && lbl != 1)
                        throw std::invalid_argument("Point label must be 1 (foreground) or 0 (background)");
                    sam_opts.points.push_back({v[0], v[1], lbl});
                } else if (key == "--box") {
                    const auto v = parse_csv(val, 4);
                    sam_opts.has_box = true;
                    sam_opts.box = {v[0], v[1], v[2], v[3]};
                } else if (key == "--invert") {
                    sam_opts.invert = (val == "1");
                } else if (key == "--device") {
                    sam_opts.cpu_only = (val == "cpu");
                } else if (key == "--format") {
                    sam_opts.format = val;
                }
            }
        }
        const auto onnx_dir = blitz::find_sam_onnx_dir(args[2]);
        if (onnx_dir.empty())
            throw std::runtime_error("SAM ViT-B ONNX models not found. Run `blitz-cli setup` to download them.");
        blitz::segment_image_native(args[1], onnx_dir, args[3], sam_opts);
        return 0;
    }
    if (args[0] == "remove-background" && ((args.size() == 2 && args[1] == "--help") ||
        (args.size() >= 3 && (args.size()-3)%2 == 0))) {
        Path interpreter;
        const auto count = std::min<std::size_t>(3, args.size());
        std::vector<std::wstring> options;
        for (std::size_t i = 1; i < count; ++i)
            options.push_back(args[i].wstring());
        for (std::size_t i = count; i < args.size(); i += 2) {
            if (args[i] == "--python")
                interpreter = args[i+1];
            else
                options.insert(options.end(), {args[i].wstring(), args[i+1].wstring()});
        }
        blitz::run_python_worker(interpreter, std::filesystem::absolute(binary).parent_path()/"remove_background.py", options);
        return 0;
    }
    if (args[0] == "propagate-mask" && args.size() >= 5) {
        Path interpreter;
        std::vector<Path> positional;
        std::vector<std::wstring> options;
        for (std::size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--python" && i+1 < args.size())
                interpreter = args[++i];
            else {
                positional.push_back(args[i]);
                options.push_back(args[i].wstring());
            }
        }
        if (options.size() < 4 || options.size()%2 != 0)
            throw std::invalid_argument("Expected target and output pairs");
        std::vector<Path> targets, outputs;
        for (std::size_t i = 2; i < positional.size(); i += 2) {
            targets.push_back(positional[i]);
            outputs.push_back(positional[i + 1]);
        }
        blitz::propagate_mask_native(positional[0], positional[1], targets, outputs);
        return 0;
    }
    if (args[0] == "mask" && args.size() == 5) {
        auto capture = blitz::load_capture_views(std::filesystem::absolute(args[1]));
        const auto index = integer(args[2]);
        if (index < 0 || std::size_t(index) >= capture.views.size() || capture.views[index].held_out)
            throw std::invalid_argument("Choose a training view by its zero-based dataset index");
        auto& view = capture.views[index];
        blitz::probe_view_image(view);
        std::vector<std::uint8_t> pixels;
        if (args[4] == "--clear") {
            pixels.assign(std::size_t(view.camera.width)*view.camera.height,255);
        } else {
            pixels = blitz::read_frame_mask(view,args[4]);
            for (auto& pixel : pixels)
                pixel *= 255;
        }
        blitz::save_frame_mask(args[3],view,pixels);
        return 0;
    }
    if (args[0] == "partition" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        blitz::PartitionOptions options;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--parts")
                options.parts = integer(args[i+1]);
            else if (args[i] == "--ring")
                options.ring_fraction = float(numeric(args[i+1]));
            else if (args[i] == "--outside")
                options.outside_fraction = float(numeric(args[i+1]));
            else if (args[i] == "--mask-edits")
                options.mask_edits = args[i+1];
            else if (args[i] == "--region-masks") {
                const auto on = integer(args[i+1]);
                if (on != 0 && on != 1)
                    throw std::invalid_argument("Region masks must be 0 or 1");
                options.region_masks = on != 0;
            } else
                throw std::invalid_argument("Unknown partition option " + args[i].string());
        }
        blitz::partition_scene(args[1], args[2], options);
        return 0;
    }
    if (args[0] == "merge-partitions" && args.size() >= 5) {
        blitz::merge_partitions(args[1], args[2], {args.begin()+3, args.end()});
        return 0;
    }
    if (args[0] == "apply-knn-correction" && args.size() >= 4 && (args.size()-4)%2 == 0) {
        std::filesystem::path interpreter;
        for (size_t i = 4; i < args.size(); i += 2) {
            if (args[i] == "--python") interpreter = args[i+1];
            else throw std::invalid_argument("Unknown option: " + args[i].string());
        }
        const std::vector<std::wstring> worker_args{
            std::filesystem::absolute(args[1]).wstring(),
            std::filesystem::absolute(args[2]).wstring(),
            std::filesystem::absolute(args[3]).wstring(),
        };
        blitz::run_python_worker(interpreter, std::filesystem::absolute(binary).parent_path()/"knn_correction.py", worker_args);
        return 0;
    }
    if (args[0] == "export-seeds" && (args.size() == 2 || (args.size() == 3 && args[2] == "--velocity"))) {
        const auto data = blitz::load_dataset(args[1]);
        auto& out = std::cout;
        out << std::setprecision(9);
        for (const auto& seed : data.seeds) {
            for (float coordinate : seed.point)
                out << coordinate << ' ';
            for (auto channel : seed.rgb)
                out << int(channel) << ' ';
            out << seed.time << ' ' << seed.duration;
            if (args.size() == 3)
                for (float component : seed.velocity)
                    out << ' ' << component;
            out << '\n';
        }
        return out ? 0 : 1;
    }
    if (args[0] == "train" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        blitz::TrainingOptions options;
        std::filesystem::path mask_edits, knn_correction;
        bool auto_color = false;
        bool explicit_rate_schedule = false;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--steps") options.steps = integer(args[i+1]);
            else if (args[i] == "--cap") options.cap = integer(args[i+1]);
            else if (args[i] == "--report") options.report = integer(args[i+1]);
            else if (args[i] == "--resolution-divisor") {
                options.resolution_divisor = integer(args[i+1]);
                if (options.resolution_divisor < 1)
                    throw std::invalid_argument("Resolution divisor must be positive");
            } else if (args[i] == "--spectral-resolution-ramp") {
                const auto enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Spectral resolution ramp must be 0 or 1");
                options.spectral_resolution_ramp = enabled != 0;
            } else if (args[i] == "--resolution-stages") options.resolution_stages = integer(args[i+1]);
            else if (args[i] == "--ramp-start-divisor") {
                options.ramp_start_divisor = integer(args[i+1]);
                if (options.ramp_start_divisor != 0 && (options.ramp_start_divisor < 2 || options.ramp_start_divisor > 64))
                    throw std::invalid_argument("Ramp start divisor must be 0 (auto) or in [2, 64]");
            }
            else if (args[i] == "--mask-edits") mask_edits = args[i+1];
            else if (args[i] == "--knn-correction") knn_correction = args[i+1];
            else if (args[i] == "--initial-model") options.initial_model = args[i+1];
            else if (args[i] == "--resume-checkpoint") options.resume_checkpoint = args[i+1];
            else if (args[i] == "--write-checkpoint") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Checkpoint option must be 0 or 1");
                options.write_checkpoint = enabled != 0;
            }
            else if (args[i] == "--checkpoint-interval") options.checkpoint_interval = numeric(args[i+1]);
            else if (args[i] == "--learning-rates") options.learning_rates = args[i+1];
            else if (args[i] == "--rate-schedule") {
                if (args[i+1] != "extent-scaled" && args[i+1] != "legacy")
                    throw std::invalid_argument("Expected --rate-schedule extent-scaled or legacy");
                explicit_rate_schedule = true;
                options.extent_scaled_rates = args[i+1] == "extent-scaled";
            }
            else if (args[i] == "--normal-thickness") options.normal_thickness = float(numeric(args[i+1]));
            else if (args[i] == "--sh-degree") {
                options.sh_degree = integer(args[i+1]);
                options.dc_only = options.sh_degree == 0;
                if (options.sh_degree < 0 || options.sh_degree > blitz::max_sh_degree)
                    throw std::invalid_argument("SH degree must be 0, 1, 2, or 3");
            }
            else if (args[i] == "--sh-start") options.sh_start = integer(args[i+1]);
            else if (args[i] == "--sh-schedule") {
                if (args[i+1] != "legacy" && args[i+1] != "resolution-ramp")
                    throw std::invalid_argument("Choose --sh-schedule legacy or resolution-ramp");
                options.ramped_sh = args[i+1] == "resolution-ramp";
            }
            else if (args[i] == "--densify-from") options.densify_from = integer(args[i+1]);
            else if (args[i] == "--densify-until") options.densify_until = integer(args[i+1]);
            else if (args[i] == "--densify-fraction") {
                options.densify_fraction = float(numeric(args[i+1]));
                if (!(options.densify_fraction > 0.f && options.densify_fraction <= 1.f))
                    throw std::invalid_argument("Densify fraction must be in (0, 1]");
            }
            else if (args[i] == "--spawning-fraction") {
                options.spawning_fraction = float(numeric(args[i+1]));
                if (!(options.spawning_fraction > 0.f && options.spawning_fraction <= 1.f))
                    throw std::invalid_argument("Spawning fraction must be in (0, 1]");
            }
            else if (args[i] == "--ramp-fraction") {
                options.ramp_fraction = float(numeric(args[i+1]));
                if (!(options.ramp_fraction > 0.f && options.ramp_fraction <= 1.f))
                    throw std::invalid_argument("Resolution ramp fraction must be in (0, 1]");
            }
            else if (args[i] == "--densify-schedule") {
                if (args[i+1] != "fixed" && args[i+1] != "quadratic")
                    throw std::invalid_argument("Expected --densify-schedule fixed or quadratic");
                options.quadratic_growth = args[i+1] == "quadratic";
            }
            else if (args[i] == "--densify-growth") options.densify_growth = float(numeric(args[i+1]));
            else if (args[i] == "--prune-opacity") options.prune_opacity = float(numeric(args[i+1]));
            else if (args[i] == "--near-camera-pruning") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Near-camera pruning option must be 0 or 1");
                options.near_camera_pruning = enabled != 0;
            }
            else if (args[i] == "--adam-cache-mib") options.adam_cache_mib = integer(args[i+1]);
            else if (args[i] == "--gaussian-cache-mib") options.gaussian_cache_mib = integer(args[i+1]);
            else if (args[i] == "--temporal-window") options.temporal_window = integer(args[i+1]);
            else if (args[i] == "--window-grouping") {
                const auto& value = args[i+1];
                if (value != "exposure" && value != "timestamp")
                    throw std::invalid_argument("Choose exposure or timestamp window grouping");
                options.temporal_capture_groups = value == "exposure";
            }
            else if (args[i] == "--offload-adam") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Adam offload must be 0 or 1");
                options.offload_adam = enabled != 0;
            }
            else if (args[i] == "--offload-gaussians") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Gaussian offload must be 0 or 1");
                options.offload_gaussians = enabled != 0;
            }
            else if (args[i] == "--velocity-constraints") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Velocity constraints must be 0 or 1");
                options.velocity_constraints = enabled != 0;
            }
            else if (args[i] == "--temporal-nyquist") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Temporal Nyquist option must be 0 or 1");
                options.temporal_nyquist = enabled != 0;
            }
            else if (args[i] == "--temporal-nyquist-mode") {
                if (args[i+1] == "max-gap")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::max_gap;
                else if (args[i+1] == "min-gap")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::min_gap;
                else if (args[i+1] == "median-interval")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::median_interval;
                else if (args[i+1] == "1-frame")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::one_frame;
                else
                    throw std::invalid_argument("Temporal Nyquist mode must be max-gap, min-gap, median-interval, or 1-frame");
            }
            else if (args[i] == "--temporal-nyquist-scale") {
                const float scale = float(numeric(args[i+1]));
                if (!(scale > 0.f))
                    throw std::invalid_argument("Temporal Nyquist scale must be positive");
                options.temporal_nyquist_scale = scale;
            }
            else if (args[i] == "--bf16-sh") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("BF16 appearance must be 0 or 1");
                options.bf16_sh = enabled != 0;
            }
            else if (args[i] == "--quantize-sh") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("SH quantization must be 0 or 1");
                options.quantize_sh = enabled != 0;
            }
            else if (args[i] == "--compress-scene") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Scene compression must be 0 or 1");
                options.compress_scene = enabled != 0;
            }
            else if (args[i] == "--spatial-antialiasing") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Spatial anti-aliasing option must be 0 or 1");
                options.spatial_antialiasing = enabled != 0;
            }
            else if (args[i] == "--spatial-nyquist") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Spatial Nyquist option must be 0 or 1");
                options.spatial_nyquist = enabled != 0;
            }
            else if (args[i] == "--spatial-nyquist-scale") {
                const float scale = float(numeric(args[i+1]));
                if (!(scale > 0.f))
                    throw std::invalid_argument("Spatial Nyquist scale must be positive");
                options.spatial_nyquist_scale = scale;
            }
            else if (args[i] == "--color-correction") {
                if (args[i+1] == "auto") {
                    auto_color = true;
                    options.color_correction = false;
                }
                else {
                    const int enabled = integer(args[i+1]);
                    if (enabled != 0 && enabled != 1)
                        throw std::invalid_argument("Color correction option must be 0, 1, or auto");
                    options.color_correction = enabled != 0;
                    auto_color = false;
                }
            }
            else if (args[i] == "--aggressive-export-pruning") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Aggressive export pruning must be 0 or 1");
                options.aggressive_export_pruning = enabled != 0;
            }
            else if (args[i] == "--depth-geometry-pruning") {
                const auto enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Depth geometry pruning must be 0 or 1");
                options.depth_geometry_pruning = enabled != 0;
            }
            else if (args[i] == "--opacity-prune-period") options.opacity_prune_period = integer(args[i+1]);
            else if (args[i] == "--validated-prune-interval")
                options.validated_prune_interval = integer(args[i+1]);
            else if (args[i] == "--post-growth-pruning") {
                const auto& mode = args[i+1];
                using Pruning = blitz::TrainingOptions::PostGrowthPruning;
                if (mode == "sweep" || mode == "1")
                    options.post_growth_pruning = Pruning::sweep;
                else if (mode == "online")
                    options.post_growth_pruning = Pruning::online;
                else if (mode == "off" || mode == "0")
                    options.post_growth_pruning = Pruning::disabled;
                else
                    throw std::invalid_argument("Post-growth pruning must be off, sweep, or online");
            }
            else if (args[i] == "--renderer")
                options.renderer = render_mode(args[i+1]);
            else if (args[i] == "--core-size")
                options.ray_core_size = integer(args[i+1]);
            else if (args[i] == "--core-size-ramp") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Core size ramp must be 0 or 1");
                options.ray_core_ramp = enabled != 0;
            }
            else if (args[i] == "--gaussian-dropout")
                options.gaussian_dropout = float(numeric(args[i+1]));
            else if (args[i] == "--sh-dropout")
                options.sh_dropout = float(numeric(args[i+1]));
            else if (args[i] == "--dropout-steps")
                options.dropout_steps = integer(args[i+1]);
            else if (args[i] == "--projection")
                {
                if (args[i+1] != "clamped" && args[i+1] != "legacy")
                    throw std::invalid_argument("Projection must be legacy or clamped");
                options.clamped_projection = args[i+1] == "clamped";
            }
            else if (args[i] == "--sensitivity-export-pruning")
                options.sensitivity_export_pruning = float(numeric(args[i+1]));
            else if (args[i] == "--validated-export-pruning") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Source-validated export pruning must be 0 or 1");
                options.validated_export_pruning = enabled != 0;
            }
            else if (args[i] == "--gpu-split-selection") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("GPU split selection must be 0 or 1");
                options.gpu_split_selection = enabled != 0;
            }
            else if (args[i] == "--population-recycling") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Population recycling expects 0 or 1");
                options.population_recycling = enabled != 0;
            }
            else if (args[i] == "--screen-densification") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Screen-space densification must be 0 or 1");
                options.screen_densification = enabled != 0;
            }
            else if (args[i] == "--observation-clock") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Observation clock must be 0 or 1");
                options.observation_clock = enabled != 0;
            }
            else if (args[i] == "--depth-supervision")
                options.depth_supervision = float(numeric(args[i+1]));
            else if (args[i] == "--visibility-supervision")
                options.visibility_supervision = float(numeric(args[i+1]));
            else if (args[i] == "--normal-supervision")
                options.normal_supervision = float(numeric(args[i+1]));
            else if (args[i] == "--normal-mode") {
                if (args[i+1] != "depth" && args[i+1] != "gaussian")
                    throw std::invalid_argument("Normal mode must be depth or gaussian");
                options.gaussian_normal_supervision = args[i+1] == "gaussian";
            }
            else if (args[i] == "--depth-distortion-reg")
                options.depth_distortion = numeric(args[i+1]);
            else if (args[i] == "--rgb-distortion-reg")
                options.rgb_distortion = numeric(args[i+1]);
            else if (args[i] == "--core-distortion-reg")
                options.core_distortion = numeric(args[i+1]);
            else if (args[i] == "--core-color-variance-reg")
                options.core_color_variance = numeric(args[i+1]);
            else if (args[i] == "--core-reg-interval")
                options.core_reg_interval = integer(args[i+1]);
            else if (args[i] == "--ellipsoid-opacity-reg")
                options.ellipsoid_opacity_regularizer = numeric(args[i+1]);
            else if (args[i] == "--ellipsoid-scale-reg")
                options.ellipsoid_scale_regularizer = numeric(args[i+1]);
            else if (args[i] == "--normal-consistency-weight" || args[i] == "--normal-distortion-reg")
                options.normal_distortion = numeric(args[i+1]);
            else if (args[i] == "--distortion-reg-warmup")
                options.distortion_warmup = integer(args[i+1]);
            else if (args[i] == "--anisotropy-weight")
                options.anisotropy_weight = numeric(args[i+1]);
            else if (args[i] == "--erank-weight")
                options.effective_rank_weight = numeric(args[i+1]);
            else if (args[i] == "--shape-warmup")
                options.shape_warmup = integer(args[i+1]);
            else if (args[i] == "--ppisp-train") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("PPISP training must be 0 or 1");
                options.ppisp = enabled != 0;
            }
            else if (args[i] == "--adaptive-init") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Adaptive initialization must be 0 or 1");
                options.adaptive_init = enabled != 0;
            }
            else if (args[i] == "--motion-spawning") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Motion-error spawning option must be 0 or 1");
                options.motion_spawning = enabled != 0;
            }
            else if (args[i] == "--neighbor-motion-score") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Neighbor-frame motion scoring option must be 0 or 1");
                options.neighbor_motion_score = enabled != 0;
            }
            else if (args[i] == "--timed-seed-catalogue") options.timed_seed_catalogue = args[i+1];
            else if (args[i] == "--spawning-reserve") {
                const int count = integer(args[i+1]);
                if (count < 0)
                    throw std::invalid_argument("Spawning reserve must be nonnegative");
                options.spawning_reserve = std::size_t(count);
            }
            else if (args[i] == "--sensitivity-pruning") {
                const int enabled = integer(args[i+1]);
                if (enabled != 0 && enabled != 1)
                    throw std::invalid_argument("Sensitivity pruning must be 0 or 1");
                options.sensitivity_pruning = enabled != 0;
            }
            else if (args[i] == "--spawning-rounds") options.spawning_rounds = integer(args[i+1]);
            else if (args[i] == "--spawning-budget") {
                if (args[i+1] == "divided")
                    options.spawning_budget_mode = blitz::TrainingOptions::SpawningBudgetMode::divided;
                else if (args[i+1] == "per-timestamp")
                    options.spawning_budget_mode = blitz::TrainingOptions::SpawningBudgetMode::per_timestamp;
                else
                    throw std::invalid_argument("Spawning budget must be divided or per-timestamp");
            }
            else if (args[i] == "--spawning-timestamp-fraction") {
                const float frac = float(numeric(args[i+1]));
                if (!(frac > 0.f && frac <= 1.f))
                    throw std::invalid_argument("Spawning timestamp fraction must be in (0, 1]");
                options.spawning_timestamp_fraction = frac;
            }
            else if (args[i] == "--ssim") options.ssim_weight = float(numeric(args[i+1]));
            else if (args[i] == "--control") options.control = args[i+1];
            else if (args[i] == "--preview-interval") options.preview_interval = numeric(args[i+1]);
            else throw std::invalid_argument("Unknown option: "+args[i].string());
        }
        const auto started = std::chrono::steady_clock::now();
        if (!explicit_rate_schedule && (!options.learning_rates.empty() || !options.resume_checkpoint.empty()))
            options.extent_scaled_rates = false;
        if (options.extent_scaled_rates && !options.learning_rates.empty())
            throw std::invalid_argument("Choose either Extent-scaled learning rates or a custom profile");
        if (!options.resume_checkpoint.empty() && !options.initial_model.empty())
            throw std::invalid_argument("Choose either an initial scene or a checkpoint");
        if (options.temporal_capture_groups && !options.temporal_window)
            options.temporal_window = 8;
        if (options.adam_cache_mib > 0) {
            options.offload_adam = true;
            if (!options.temporal_window)
                options.temporal_window = 8;
        }
        if (options.offload_gaussians && !options.temporal_window)
            options.temporal_window = 8;
        if (auto_color && !options.resume_checkpoint.empty())
            throw std::invalid_argument("Automatic color selection cannot resume one optimizer checkpoint into two variants");
        auto data = blitz::load_dataset(args[1], options.initial_model.empty() && options.resume_checkpoint.empty(),
                                              options.color_correction, options.motion_spawning, false, mask_edits);
        if (!knn_correction.empty()) {
            const auto applied = blitz::apply_knn_velocity_correction(knn_correction, data.seeds);
            std::cout << "Applied KNN-after velocity correction to " << applied << " trajectories" << std::endl;
        }
        if (auto_color && data.saved_camera_colors)
            throw std::invalid_argument("Automatic color selection needs a manifest without baked camera gains");
        std::vector<float> held_out_times;
        if (auto_color) {
            for (const auto& view : data.views)
                if (view.held_out) held_out_times.push_back(view.time);
            std::sort(held_out_times.begin(),held_out_times.end());
            held_out_times.erase(std::unique(held_out_times.begin(),held_out_times.end()),held_out_times.end());
            if (held_out_times.size() < 20)
                throw std::invalid_argument("Automatic color selection needs at least twenty held-out timestamps");
        }
        options.preparation_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now()-started).count();
        if (!std::filesystem::create_directories(args[2]))
            throw std::runtime_error("Output directory already exists");
        if (!options.control.empty()) {
            auto ownership = options.control;
            ownership += L".output";
            std::ofstream marker(ownership);
            marker << "created\n";
        }
        try {
            if (!auto_color) blitz::train(data, args[2], options);
            else {
                const auto raw_folder = args[2]/"raw";
                const auto gain_folder = args[2]/"gain";
                std::filesystem::create_directory(raw_folder);
                std::cout << "Automatic color selection: training raw variant" << std::endl;
                const auto raw = blitz::train(data,raw_folder,options);
                std::optional<blitz::TrainingResult> gain;
                std::string reason = raw.completed < options.steps ? "stopped" : "no_accepted_gains";
                if (raw.completed == options.steps) {
                    const auto color_started = std::chrono::steady_clock::now();
                    auto corrected = blitz::load_dataset(args[1],options.initial_model.empty(),true,
                                                         options.motion_spawning,false,mask_edits);
                    if (!knn_correction.empty())
                        blitz::apply_knn_velocity_correction(knn_correction, corrected.seeds);
                    const bool fitted = std::any_of(corrected.color_fit.gains.begin(),
                        corrected.color_fit.gains.end(),[](const auto& channels) {
                            return std::any_of(channels.begin(),channels.end(),[](float value) {
                                return std::abs(value-1.f) > 1e-6f;
                            });
                        });
                    if (fitted) {
                        auto gain_options = options;
                        gain_options.color_correction = true;
                        gain_options.preparation_seconds = std::chrono::duration<double>(
                            std::chrono::steady_clock::now()-color_started).count();
                        std::filesystem::create_directory(gain_folder);
                        std::cout << "Automatic color selection: training gain variant" << std::endl;
                        gain = blitz::train(corrected,gain_folder,gain_options);
                        reason = gain->completed < options.steps ? "stopped" : "validated";
                    }
                }
                const auto validation = [&held_out_times](const std::vector<blitz::HeldOutScore>& scores) {
                    double weighted = 0;
                    std::size_t pixels = 0;
                    for (const auto& score : scores) {
                        const auto group = std::lower_bound(held_out_times.begin(),held_out_times.end(),score.time);
                        if (group == held_out_times.end() || *group != score.time)
                            throw std::runtime_error("Automatic color selection found an unknown held-out timestamp");
                        if ((group-held_out_times.begin())%4) continue;
                        weighted += score.valid_pixels*std::pow(10.,-score.psnr/10.);
                        pixels += score.valid_pixels;
                    }
                    if (!pixels) throw std::runtime_error("Automatic color selection has no valid held-out pixels");
                    return -10*std::log10(weighted/pixels);
                };
                const double raw_psnr = validation(raw.held_out);
                double gain_psnr = std::numeric_limits<double>::quiet_NaN();
                if (gain && gain->completed == options.steps) {
                    if (gain->held_out.size() != raw.held_out.size())
                        throw std::runtime_error("Color variants have different held-out view counts");
                    for (std::size_t i=0;i<raw.held_out.size();++i)
                        if (raw.held_out[i].index != gain->held_out[i].index ||
                            raw.held_out[i].valid_pixels != gain->held_out[i].valid_pixels)
                            throw std::runtime_error("Color variants have different held-out views");
                    gain_psnr = validation(gain->held_out);
                }
                constexpr double margin = .05;
                const bool choose_gain = std::isfinite(gain_psnr) && gain_psnr-raw_psnr >= margin;
                const auto selected = choose_gain ? gain_folder : raw_folder;
                for (const auto* name : {"scene.ply","cameras.json","preview.ppm","metrics.json"})
                    std::filesystem::copy_file(selected/name,args[2]/name);
                if (std::filesystem::is_regular_file(selected/"training.ckpt"))
                    std::filesystem::copy_file(selected/"training.ckpt",args[2]/"training.ckpt");
                std::ofstream report(args[2]/"color_selection.json");
                report.exceptions(std::ios::failbit | std::ios::badbit);
                report << std::setprecision(17)
                       << "{\n  \"method\": \"every fourth held-out timestamp group, pixel-weighted MSE\",\n"
                       << "  \"validation_stride\": 4,\n  \"min_delta_db\": " << margin
                       << ",\n  \"raw_validation_psnr\": " << raw_psnr
                       << ",\n  \"gain_validation_psnr\": ";
                if (std::isfinite(gain_psnr)) report << gain_psnr;
                else report << "null";
                report << ",\n  \"selected\": \"" << (choose_gain ? "gain" : "raw")
                       << "\",\n  \"reason\": \"" << reason << "\"\n}\n";
                std::cout << "Automatic color selection: " << (choose_gain ? "gain" : "raw")
                          << " scene published (" << reason << ")" << std::endl;
            }
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(args[2],ignored);
            throw;
        }
        return 0;
    }
    if (args[0] == "render-interactive" && args.size() == 3) {
        std::vector<blitz::CameraSample> cameras;
        if (blitz::is_camera_file(args[1])) cameras = blitz::load_cameras(args[1]);
        else {
            const auto data = blitz::load_dataset(args[1],false);
            for (const auto& view : data.views) cameras.push_back({view.camera,view.time});
        }
        bool spatial_antialiasing{}, clamped{};
        int sh_degree{};
        const auto model = blitz::load_scene(args[2],&spatial_antialiasing,nullptr,nullptr,&clamped,&sh_degree);
#ifdef _WIN32
        if (_setmode(_fileno(stdout),_O_BINARY) == -1 || _setmode(_fileno(stdin),_O_BINARY) == -1)
            throw std::runtime_error("Cannot set interactive render pipes to binary mode");
#endif
        blitz::render_interactive(model,cameras,spatial_antialiasing,clamped,sh_degree,std::cin,std::cout);
        return 0;
    }
    if (args[0] == "render" && args.size() >= 4 && (args.size()-4)%2 == 0) {
        int selected = 0;
        std::optional<double> time;
        std::optional<blitz::RayRenderMode> renderer;
        double fov = 0, yaw = 0, pitch = 0, roll = 0, distance = 1, pan_x = 0, pan_y = 0, dolly = 0;
        for (size_t i = 4; i < args.size(); i += 2) {
            if (args[i] == "--view") selected = integer(args[i+1]);
            else if (args[i] == "--time") time = numeric(args[i+1]);
            else if (args[i] == "--yaw") yaw = numeric(args[i+1]);
            else if (args[i] == "--pitch") pitch = numeric(args[i+1]);
            else if (args[i] == "--fov") fov = numeric(args[i+1]);
            else if (args[i] == "--roll") roll = numeric(args[i+1]);
            else if (args[i] == "--orbit-distance") distance = numeric(args[i+1]);
            else if (args[i] == "--pan-x") pan_x = numeric(args[i+1]);
            else if (args[i] == "--pan-y") pan_y = numeric(args[i+1]);
            else if (args[i] == "--dolly") dolly = numeric(args[i+1]);
            else if (args[i] == "--renderer") renderer = render_mode(args[i+1]);
            else throw std::invalid_argument("Unknown render option: " + args[i].string());
        }
        if (time && (!std::isfinite(*time) || *time < 0 || *time > 1))
            throw std::invalid_argument("Scene time must be between 0 and 1");
        std::vector<blitz::CameraSample> cameras;
        if (blitz::is_camera_file(args[1])) {
            cameras = blitz::load_cameras(args[1]);
        } else {
            const auto data = blitz::load_dataset(args[1], false);
            for (const auto& view : data.views)
                cameras.push_back({view.camera, view.time});
        }
        if (selected < 0 || size_t(selected) >= cameras.size())
            throw std::out_of_range("Camera index outside dataset");
        blitz::View view{};
        view.camera = blitz::move_camera(
            blitz::roll_camera(blitz::orbit_camera(cameras[selected].camera, yaw, pitch, distance,
                                                   blitz::rig_down_axis(cameras)), roll),
            pan_x, pan_y, dolly);
        view.time = time ? static_cast<float>(*time) : cameras[selected].time;
        bool spatial_antialiasing{}, clamped{}, epanechnikov{};
        int sh_degree{};
        const auto model = blitz::load_scene(args[2],&spatial_antialiasing,nullptr,nullptr,&clamped,&sh_degree,&epanechnikov);
        blitz::set_vertical_fov(view.camera,fov);
        const auto rgb = blitz::render_view(model,view,spatial_antialiasing,clamped,sh_degree,
            renderer.value_or(epanechnikov ? blitz::RayRenderMode::ellipsoid : blitz::RayRenderMode::splat));
        auto ext = args[3].extension().wstring();
        std::transform(ext.begin(),ext.end(),ext.begin(),::towlower);
        if (ext == L".png" || ext == L".jpg" || ext == L".jpeg") {
            std::vector<unsigned char> bgr(rgb.size());
            for (size_t i = 0; i < rgb.size(); i += 3)
                for (int c = 0; c < 3; ++c) {
                    const float sample = rgb[i+2-c];
                    bgr[i+c] = std::isfinite(sample) ? static_cast<unsigned char>(std::lround(255*std::clamp(sample,0.f,1.f))) : 0;
                }
            blitz::write_rectified_frame(args[3],view.camera.width,view.camera.height,bgr,
                ext == L".png" ? blitz::FrameFormat::png : blitz::FrameFormat::jpeg);
        } else blitz::write_ppm(args[3],view.camera.width,view.camera.height,rgb);
        return 0;
    }
    if (args[0] == "preview-initial" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        const auto data = blitz::load_dataset(args[1]);
        blitz::TrainingOptions options;
        int view = 0;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--view") view = integer(args[i+1]);
            else if (args[i] == "--cap") options.cap = integer(args[i+1]);
            else if (args[i] == "--normal-thickness") options.normal_thickness = float(numeric(args[i+1]));
            else if (args[i] == "--projection") {
                if (args[i+1] != "clamped" && args[i+1] != "legacy")
                    throw std::invalid_argument("Projection must be legacy or clamped");
                options.clamped_projection = args[i+1] == "clamped";
            }
            else if (args[i] == "--temporal-nyquist-mode") {
                if (args[i+1] == "max-gap")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::max_gap;
                else if (args[i+1] == "min-gap")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::min_gap;
                else if (args[i+1] == "median-interval")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::median_interval;
                else if (args[i+1] == "1-frame")
                    options.temporal_nyquist_mode = blitz::TrainingOptions::TemporalNyquistMode::one_frame;
                else
                    throw std::invalid_argument("Temporal Nyquist mode must be max-gap, min-gap, median-interval, or 1-frame");
            }
            else if (args[i] == "--temporal-nyquist-scale") {
                const float scale = float(numeric(args[i+1]));
                if (!(scale > 0.f))
                    throw std::invalid_argument("Temporal Nyquist scale must be positive");
                options.temporal_nyquist_scale = scale;
            }
            else if (args[i] == "--spatial-nyquist-scale") {
                const float scale = float(numeric(args[i+1]));
                if (!(scale > 0.f))
                    throw std::invalid_argument("Spatial Nyquist scale must be positive");
                options.spatial_nyquist_scale = scale;
            }
            else {
                const int value = integer(args[i+1]);
                if (value != 0 && value != 1)
                    throw std::invalid_argument("Preview toggles must be 0 or 1");
                if (args[i] == "--adaptive-init") options.adaptive_init = value != 0;
                else if (args[i] == "--temporal-nyquist") options.temporal_nyquist = value != 0;
                else if (args[i] == "--spatial-nyquist") options.spatial_nyquist = value != 0;
                else if (args[i] == "--spatial-antialiasing") options.spatial_antialiasing = value != 0;
                else if (args[i] == "--velocity-constraints") options.velocity_constraints = value != 0;
                else throw std::invalid_argument("Unknown initialization preview option: " + args[i].string());
            }
        }
        if (view < 0 || size_t(view) >= data.views.size())
            throw std::out_of_range("Camera index outside dataset");
        blitz::preview_initial(data,data.views[view],args[2],options);
        return 0;
    }
    if (args[0] == "preview-seeds" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        const auto data = blitz::load_dataset(args[1]);
        int view = 0;
        bool overlay = false;
        double yaw = 0, pitch = 0, pan_x = 0, pan_y = 0, dolly = 0;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--view") view = integer(args[i+1]);
            else if (args[i] == "--overlay") {
                const int value = integer(args[i+1]);
                if (value != 0 && value != 1) throw std::invalid_argument("Overlay must be 0 or 1");
                overlay = value != 0;
            } else if (args[i] == "--yaw") yaw = numeric(args[i+1]);
            else if (args[i] == "--pitch") pitch = numeric(args[i+1]);
            else if (args[i] == "--pan-x") pan_x = numeric(args[i+1]);
            else if (args[i] == "--pan-y") pan_y = numeric(args[i+1]);
            else if (args[i] == "--dolly") dolly = numeric(args[i+1]);
            else throw std::invalid_argument("Unknown preview option: " + args[i].string());
        }
        if (view < 0 || size_t(view) >= data.views.size())
            throw std::out_of_range("Camera index outside dataset");
        if (!std::isfinite(yaw) || !std::isfinite(pitch) || !std::isfinite(pan_x) ||
            !std::isfinite(pan_y) || !std::isfinite(dolly))
            throw std::invalid_argument("Invalid preview camera movement");
        if (overlay && (yaw != 0 || pitch != 0 || pan_x != 0 || pan_y != 0 || dolly != 0))
            throw std::invalid_argument("Image overlay requires the original camera view");
        const auto& original = data.views[view].camera;
        std::vector<float> depths;
        if (yaw != 0 || pitch != 0 || pan_x != 0 || pan_y != 0 || dolly != 0) {
            depths.reserve(data.seeds.size());
            for (const auto& seed : data.seeds) {
                const auto& p = seed.point;
                const auto* r = original.world_to_camera;
                const float z = r[8]*p[0] + r[9]*p[1] + r[10]*p[2] + r[11];
                if (std::isfinite(z) && z > .001f)
                    depths.push_back(z);
            }
        }
        double distance = 1.;
        if (!depths.empty()) {
            auto middle = depths.begin() + depths.size()/2;
            std::nth_element(depths.begin(), middle, depths.end());
            distance = *middle;
        }
        const auto camera = blitz::move_camera(blitz::orbit_camera(original, yaw, pitch, distance,
                                                                    blitz::rig_down_axis(data.views)),
                                               pan_x * distance, pan_y * distance, dolly * distance);
        const auto pixels = overlay ? blitz::read_rgb(data.views[view]) : std::vector<std::uint8_t>{};
        const auto image = blitz::render_seed_preview(data.seeds,camera,data.views[view].time,
                                                      overlay ? &pixels : nullptr);
        blitz::write_ppm(args[2], image.width, image.height, image.rgb);
        return 0;
    }
    if (args[0] == "camera-path" && args.size() == 5 && args[3] == "--frames") {
        const auto keys = blitz::load_cameras(args[1]);
        blitz::save_cameras(args[2], blitz::sample_camera_path(keys, integer(args[4])));
        return 0;
    }
    if (args[0] == "render-sequence" && args.size() >= 4) {
        bool float_output = false;
        std::optional<blitz::RayRenderMode> renderer;
        for (size_t i = 4; i < args.size(); ++i) {
            if (args[i] == "--float" && !float_output)
                float_output = true;
            else if (args[i] == "--renderer" && i+1 < args.size())
                renderer = render_mode(args[++i]);
            else
                throw std::invalid_argument("Unknown sequence render option: " + args[i].string());
        }
        const auto cameras = blitz::load_cameras(args[1]);
        bool spatial_antialiasing{}, clamped{}, epanechnikov{};
        int sh_degree{};
        const auto model = blitz::load_scene(args[2],&spatial_antialiasing,nullptr,nullptr,&clamped,&sh_degree,&epanechnikov);
        const auto mode = renderer.value_or(epanechnikov ? blitz::RayRenderMode::ellipsoid : blitz::RayRenderMode::splat);
        if (args[3] == "--float-stdout") {
            if (float_output)
                throw std::invalid_argument("--float-stdout already selects float output");
#ifdef _WIN32
            if (_setmode(_fileno(stdout),_O_BINARY) == -1)
                throw std::runtime_error("Cannot set stdout to binary mode");
#endif
            blitz::render_sequence(model,cameras,{},spatial_antialiasing,true,clamped,&std::cout,sh_degree,mode);
            std::cout.flush();
            if (!std::cout)
                throw std::runtime_error("Cannot flush float render stream");
        } else {
            if (!std::filesystem::create_directories(args[3]))
                throw std::runtime_error("Output directory already exists");
            blitz::render_sequence(model,cameras,args[3],spatial_antialiasing,float_output,clamped,nullptr,sh_degree,mode);
        }
        return 0;
    }
    if (args[0] == "export-ply" && (args.size() == 3 || (args.size() == 5 && args[3] == "--time"))) {
        float time = 0;
        if (args.size() == 5) {
            size_t end{};
            const auto token = args[4].string();
            time = std::stof(token, &end);
            if (end != token.size())
                throw std::invalid_argument("Expected a normalized timestamp");
        }
        int sh_degree{};
        const auto model = blitz::load_scene(args[1],nullptr,nullptr,nullptr,nullptr,&sh_degree);
        blitz::export_ply(args[2],model,time,sh_degree);
        return 0;
    }
    if (args[0] == "encode" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        double fps = 30;
        blitz::VideoEffects effects;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--audio-source") { effects.audio_source = args[i+1]; continue; }
            const auto value = numeric(args[i+1]);
            if (args[i] == "--fps") fps = value;
            else if (args[i] == "--audio-start") effects.audio_start = value;
            else throw std::invalid_argument("Unknown video encode option");
        }
        blitz::encode_video(args[1], args[2], fps, {}, effects);
        return 0;
    }
    if (args[0] == "repack-scene" && args.size() >= 3 && (args.size()-3)%2 == 0) {
        std::optional<bool> quantized, compressed, clamped;
        if (args.size() == 3)
            quantized = true;
        for (size_t i = 3; i < args.size(); i += 2) {
            if (args[i] == "--sh") {
                if (args[i+1] == "preserve")
                    quantized.reset();
                else if (args[i+1] == "int8" || args[i+1] == "fp16")
                    quantized = args[i+1] == "int8";
                else
                    throw std::invalid_argument("Choose --sh preserve, int8, or fp16");
            } else if (args[i] == "--compression" && (args[i+1] == "lossless" || args[i+1] == "none")) {
                compressed = args[i+1] == "lossless";
            } else if (args[i] == "--projection") {
                if (args[i+1] == "preserve")
                    clamped.reset();
                else
                    clamped = clamped_projection(args[i+1]);
            } else {
                throw std::invalid_argument("Invalid repack option or compression mode");
            }
        }
        if (std::filesystem::exists(args[2]))
            throw std::invalid_argument("Choose a new scene output path");
        blitz::repack_scene(args[1],args[2],quantized,compressed,clamped);
        return 0;
    }
    if (args[0] == "edit" && args.size() >= 11 && args[3] == "--bounds") {
        std::array<double, 6> bounds;
        for (int i = 0; i < 6; ++i) {
            bounds[i] = numeric(args[4+i]);
            if (!std::isfinite(bounds[i]) || (i >= 3 && bounds[i] < bounds[i-3]))
                throw std::invalid_argument("Invalid bounding box");
        }
        bool spatial_antialiasing{};
        bool compact{}, compressed{}, clamped{}, epanechnikov{};
        int sh_degree{};
        auto rows = blitz::load_scene(args[1],&spatial_antialiasing,&compact,&compressed,&clamped,&sh_degree,&epanechnikov);
        auto selected = [&](const auto& row) {
            for (int i = 0; i < 3; ++i)
                if (row.values[blitz::x+i] < bounds[i] || row.values[blitz::x+i] > bounds[3+i])
                    return false;
            return true;
        };
        if (args.size() == 11 && args[10] == "--delete") {
            rows.erase(std::remove_if(rows.begin(), rows.end(), selected), rows.end());
        } else if (args.size() == 14 && args[10] == "--translate") {
            std::array<float, 3> offset;
            for (int i = 0; i < 3; ++i) {
                offset[i] = float(numeric(args[11+i]));
                if (!std::isfinite(offset[i]))
                    throw std::invalid_argument("Invalid translation");
            }
            for (auto& row : rows)
                if (selected(row))
                    for (int i = 0; i < 3; ++i)
                        row.values[blitz::x+i] += offset[i];
        } else if (args.size() == 19 && args[10] == "--transform") {
            std::array<double,3> offset, axis, center;
            for (int i = 0; i < 3; ++i) {
                offset[i] = numeric(args[11+i]);
                axis[i] = numeric(args[14+i]);
                center[i] = .5*bounds[i]+.5*bounds[3+i];
                if (!std::isfinite(offset[i]) || !std::isfinite(axis[i]))
                    throw std::invalid_argument("Choose finite transform coordinates");
            }
            if (std::filesystem::exists(args[2]))
                throw std::invalid_argument("Choose a new scene output path");
            const blitz::SplatTransform transform(axis,numeric(args[17]),numeric(args[18]),offset,center,sh_degree);
            for (auto& row : rows)
                if (selected(row))
                    transform.apply(row);
        } else {
            throw std::invalid_argument("Expected a scene edit operation");
        }
        blitz::save_scene(args[2],rows,spatial_antialiasing,compact,compressed,clamped,sh_degree,epanechnikov);
        return 0;
    }
    if (args[0] == "merge" && args.size() >= 4) {
        std::vector<blitz::Gaussian> combined;
        bool spatial_antialiasing{}, clamped{}, epanechnikov{};
        bool compact = true, compressed = true;
        int sh_degree = 0;
        for (size_t i = 2; i < args.size(); ++i) {
            bool filtered{}, quantized{}, lossless{}, projection{}, ellipsoid{};
            int input_degree{};
            const auto model = blitz::load_scene(args[i],&filtered,&quantized,&lossless,&projection,&input_degree,&ellipsoid);
            sh_degree = std::max(sh_degree,input_degree);
            compact &= quantized;
            compressed &= lossless;
            if (i > 2 && (filtered != spatial_antialiasing || projection != clamped || ellipsoid != epanechnikov))
                throw std::runtime_error("Merged scenes must use the same primitive, projection and anti-aliasing modes");
            spatial_antialiasing = filtered;
            clamped = projection;
            epanechnikov = ellipsoid;
            combined.insert(combined.end(), model.begin(), model.end());
        }
        blitz::save_scene(args[1],combined,spatial_antialiasing,compact,compressed,clamped,sh_degree,epanechnikov);
        return 0;
    }
    if (args[0] == "setup") {
        bool check_only = false;
        blitz::bootstrap::BootstrapOptions opts;
        for (size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--check") check_only = true;
            else if (args[i] == "--with-python") { opts.install_python = true; opts.install_trt = true; }
            else if (args[i] == "--no-python") opts.install_python = false;
            else if (args[i] == "--no-trt") opts.install_trt = false;
            else if (args[i] == "--no-colmap") opts.install_colmap = false;
            else if (args[i] == "--no-models") opts.download_models = false;
            else if (args[i] == "--torch-index" && i + 1 < args.size()) opts.torch_index = args[++i].string();
            else throw std::invalid_argument("Unknown setup option: " + args[i].string());
        }
        const auto engine_dir = std::filesystem::absolute(binary).parent_path();
        if (check_only) {
            const auto st = blitz::bootstrap::inspect_environment(engine_dir);
            std::cout << "Video I/O (Media Foundation): " << (st.mf_native ? "OK" : "missing") << '\n'
                      << "CUDA 12 cuDNN 9 runtime: " << (st.cudnn_ready ? "OK" : "missing (run blitz-cli setup)") << '\n'
                      << "COLMAP: " << (st.colmap_ready ? st.colmap_path.string() : "missing (run blitz-cli setup)") << '\n'
                      << "Native models: roma=" << (st.roma_weights ? "OK" : "missing")
                      << " loma=" << (st.loma_weights ? "OK" : "missing")
                      << " sam=" << (st.sam_weights ? "OK" : "missing") << '\n';
            return 0;
        }
        blitz::bootstrap::run_bootstrap(engine_dir, opts, [](int pct, const std::string& msg) {
            std::cout << '[' << pct << "%] " << msg << std::endl;
        });
        return 0;
    }
    usage(std::cerr);
    return 2;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    return run({argv+1, argv+argc}, argv[0]);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
