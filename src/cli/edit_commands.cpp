#include "cli/edit_commands.hpp"
#include "capture/dataset.hpp"
#include "core/json.hpp"
#include "effects/edit_spec.hpp"
#include "effects/optics_catalog.hpp"
#include "effects/renderer.hpp"
#include "effects/timeline.hpp"
#include "render/cameras.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

namespace blitz::cli {
namespace {

using Path = std::filesystem::path;

int parse_int(const Path& token) {
    const auto s = token.string();
    std::size_t end = 0;
    const int val = std::stoi(s, &end);
    if (end != s.size())
        throw std::invalid_argument("Expected an integer: " + s);
    return val;
}

double parse_double(const Path& token) {
    const auto s = token.string();
    std::size_t end = 0;
    const double val = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(val))
        throw std::invalid_argument("Expected a finite number: " + s);
    return val;
}

bool parse_bool01(const Path& token) {
    const int v = parse_int(token);
    if (v != 0 && v != 1)
        throw std::invalid_argument("Expected 0 or 1");
    return v != 0;
}

std::pair<std::string, std::string> split_key_value(const std::string& s) {
    const auto eq = s.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= s.size())
        throw std::invalid_argument("Expected KEY=VALUE pair: " + s);
    return {s.substr(0, eq), s.substr(eq + 1)};
}

std::optional<Path> discover_blitz_camera_audio(const Path& project_file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(project_file, ec))
        return std::nullopt;
    try {
        std::ifstream in(project_file, std::ios::binary);
        const auto doc = json::parse_stream(in);
        if (!doc.is_object() || !doc.find("format") || doc.at("format").as_string_or() != "blitz_project")
            return std::nullopt;
        std::string prep_raw;
        if (const auto* rec = doc.find("recovery"); rec && rec->is_object() && rec->find("prepared_dataset"))
            prep_raw = rec->at("prepared_dataset").as_string_or();
        if (prep_raw.empty() && doc.find("capture") && doc.at("capture").is_object() && doc.at("capture").find("output"))
            prep_raw = doc.at("capture").at("output").as_string_or();
        if (prep_raw.empty())
            return std::nullopt;
        Path prep = std::filesystem::u8path(prep_raw);
        if (!prep.is_absolute())
            prep = (project_file.parent_path() / prep).lexically_normal();
        const auto audio = prep.parent_path() / (prep.stem().wstring() + L".frames") / L"source_audio.m4a";
        if (std::filesystem::is_regular_file(audio, ec))
            return audio;
    } catch (...) {}
    return std::nullopt;
}

} // namespace

void print_edit_usage(std::ostream& stream) {
    stream << "blitz-cli edit-capabilities\n"
           << "blitz-cli edit-catalog [--json]\n"
           << "blitz-cli edit-validate PROJECT.blitz|EDIT.json\n"
           << "blitz-cli edit-preview PROJECT.blitz|EDIT.json [--output FILE.mp4] [--width W] [--first F] [--frames N] [--synth-root DIR] [--python EXE]\n"
           << "blitz-cli edit-render PROJECT.blitz|EDIT.json [--output FILE.mp4] [--width W] [--first F] [--frames N] [--synth-root DIR] [--python EXE]\n"
           << "blitz-cli edit-frame PROJECT.blitz|EDIT.json OUTPUT.png|OUTPUT.jpg|OUTPUT.ppm [--frame N | --time SEC] [--preview 0|1] [--preview-optics 0|1] [--width W] [--synth-root DIR] [--python EXE]\n"
           << "blitz-cli edit-set-shot PROJECT.blitz|EDIT.json --shot N [--duration SEC] [--start T] [--end T] [--freeze] [--reverse] [--snap-capture 0|1] [--edge-speed S] [--edge-frames K] [--optics 0|1] [--profile ID] [--samples N] [--preview-samples N] [--auto-focus 0|1] [--autofocus-mode 0..3] [--autofocus-target U,V] [--autofocus-smoothing S] [--focus-m D] [--focal-mm F] [--f-number F] [--metres-per-unit S] [--param KEY=VAL] [--finishing 0|1] [--finish KEY=VAL] [--shutter F] [--edge-shutter F] [--shutter-samples N] [--wave 0|1] [--wave-start SEC] [--wave-duration SEC] [--wave-particles F] [--wave-drift F] [--transition KIND] [--transition-frames N] [--transition-duration SEC] [--wipe-dir DIR] [--mask-file FILE] [--landmark OX OY IX IY]\n"
           << "blitz-cli edit-motion PROJECT.blitz|EDIT.json dolly|truck|boom|pan|tilt|roll|orbit|zoom --amount X [--shot N]\n"
           << "blitz-cli edit-import-camera PROJECT.blitz|EDIT.json CAMERA_PATH.json [--shot N]\n"
           << "blitz-cli edit-interactive CAMERAS.json|DATASET.json SCENE [--backend MODE] [--synth-root DIR] [--python EXE]\n";
}

bool is_edit_command(const Path& cmd) {
    const auto s = cmd.string();
    return s == "edit-capabilities" ||
           s == "edit-catalog" ||
           s == "edit-validate" ||
           s == "edit-preview" ||
           s == "edit-render" ||
           s == "edit-frame" ||
           s == "edit-set-shot" ||
           s == "edit-motion" ||
           s == "edit-import-camera" ||
           s == "edit-interactive";
}

int run_edit_command(const std::vector<Path>& args, const Path& binary) {
    using namespace blitz::effects;
    const auto cmd = args[0].string();
    const auto engine_dir = std::filesystem::absolute(binary).parent_path();

    if (cmd == "edit-capabilities") {
        json::Value cap;
        cap["version"] = 1;
        cap["module"] = "blitz_effects";
        json::Array backends;
        for (const char* b : {"splat", "ray-global", "ray-sorted", "ellipsoid"})
            backends.emplace_back(b);
        cap["backends"] = std::move(backends);
        json::Array motions;
        for (const char* m : {"dolly", "truck", "boom", "pan", "tilt", "roll", "orbit", "zoom"})
            motions.emplace_back(m);
        cap["camera_movements"] = std::move(motions);
        json::Array aspects;
        for (const char* a : {"landscape", "portrait", "square", "4:5", "cinema", "custom"})
            aspects.emplace_back(a);
        cap["aspects"] = std::move(aspects);
        json::Array transitions;
        for (const char* t : {"cut", "crossfade", "wipe", "iris", "mask", "zoom", "warp", "morph"})
            transitions.emplace_back(t);
        cap["transitions"] = std::move(transitions);
        cap["optical_profiles"] = optical_profile_count;
        cap["optical_parameters"] = optical_parameter_count;
        cap["finishing_controls"] = finishing_control_count;
        cap["prism_modes"] = 14;
        cap["preview"] = "Reduced-resolution pinhole camera review with aperture and motion blur bypassed; separate preview/final sample counts";
        json::Array limits;
        limits.emplace_back("Landmark-guided morph transitions operate in 2D image space.");
        limits.emplace_back("Optical and finishing controls are native GPU approximations.");
        limits.emplace_back("Shared-export verification covers one primary 4D scene per render rather than a multi-scene NLE suite.");
        limits.emplace_back("Automatic music editing and cut-aligned sound effects are not built-in features.");
        cap["limits"] = std::move(limits);
        json::dump(std::cout, cap, 2);
        std::cout << '\n';
        return 0;
    }

    if (cmd == "edit-catalog") {
        bool as_json = false;
        if (args.size() == 2 && args[1] == "--json")
            as_json = true;
        else if (args.size() != 1)
            throw std::invalid_argument("Usage: blitz-cli edit-catalog [--json]");
        if (as_json) {
            json::dump(std::cout, optics_catalog_to_json(), 2);
            std::cout << '\n';
        } else {
            for (const auto& p : optical_profiles)
                std::cout << p.id << ": " << p.name << " (" << p.family << ") - " << p.tagline << '\n';
        }
        return 0;
    }

    if (cmd == "edit-validate") {
        bool as_json = false;
        if (args.size() == 3 && args[2] == "--json") as_json = true;
        else if (args.size() != 2)
            throw std::invalid_argument("Usage: blitz-cli edit-validate PROJECT.blitz|EDIT.json [--json]");
        const auto file = std::filesystem::absolute(args[1]);
        const auto proj = load_edit_project_file(file);
        validate_edit_project(proj, file.parent_path(), true);
        const auto plan = build_timeline_plan(proj);
        if (as_json) {
            json::Value info;
            info["valid"] = true;
            info["shots"] = static_cast<int>(proj.shots.size());
            info["frames"] = static_cast<int>(plan.size());
            info["width"] = proj.output.width;
            info["height"] = proj.output.height;
            info["fps"] = proj.output.fps;
            json::dump(std::cout, info, 2);
            std::cout << '\n';
        } else {
            std::cout << "Valid Blitz edit project (" << proj.shots.size() << " shot(s), "
                      << plan.size() << " frames at " << proj.output.width << "x" << proj.output.height
                      << " @ " << proj.output.fps << " fps)\n";
        }
        return 0;
    }

    if (cmd == "edit-preview" || cmd == "edit-render") {
        if (args.size() < 2 || (args.size() - 2) % 2 != 0)
            throw std::invalid_argument("Usage: blitz-cli " + cmd + " PROJECT [--output FILE] [--width W] [--first F] [--frames N] [--python EXE]");
        const auto file = std::filesystem::absolute(args[1]);
        auto proj = load_edit_project_file(file);
        EditRenderOptions opts{};
        opts.preview = (cmd == "edit-preview");
        opts.use_preview_samples = opts.preview;
        if (auto cam_aud = discover_blitz_camera_audio(file))
            opts.prepared_camera_audio = *cam_aud;

        for (std::size_t i = 2; i < args.size(); i += 2) {
            const auto key = args[i].string();
            const auto& val = args[i + 1];
            if (key == "--output") opts.output_override = val;
            else if (key == "--width") opts.width_override = parse_int(val);
            else if (key == "--first") opts.first_frame = parse_int(val);
            else if (key == "--frames") opts.frame_limit = parse_int(val);
            else if (key == "--python") proj.runtime.python = std::filesystem::absolute(val).generic_u8string();
            else throw std::invalid_argument("Unknown option for " + cmd + ": " + key);
        }
        const auto receipt = render_edit_video(proj, file.parent_path(), engine_dir, opts, &std::cerr);
        json::Value summary;
        summary["output"] = receipt.video_path.generic_u8string();
        summary["camera_path"] = receipt.camera_path_json.generic_u8string();
        summary["receipt"] = receipt.receipt_json.generic_u8string();
        summary["preview"] = receipt.preview;
        summary["width"] = receipt.width;
        summary["height"] = receipt.height;
        summary["fps"] = receipt.fps;
        summary["rendered_frames"] = receipt.rendered_frames;
        summary["elapsed_seconds"] = receipt.elapsed_seconds;
        json::dump(std::cout, summary, 2);
        std::cout << '\n';
        return 0;
    }

    if (cmd == "edit-frame") {
        if (args.size() < 3)
            throw std::invalid_argument("Usage: blitz-cli edit-frame PROJECT OUTPUT.png|jpg|ppm [--shot S] [--frame N | --time SEC] [--preview [0|1]] [--preview-optics 0|1] [--width W]");
        const auto file = std::filesystem::absolute(args[1]);
        const auto out_img = std::filesystem::absolute(args[2]);
        auto proj = load_edit_project_file(file);
        std::optional<int> explicit_frame;
        std::optional<int> shot_idx;
        std::optional<double> time_sec;
        bool preview = false;
        bool preview_optics = false;
        int width_override = 0;
        for (std::size_t i = 3; i < args.size(); ) {
            const auto key = args[i].string();
            if (key == "--preview" && (i + 1 >= args.size() || args[i + 1].string().rfind("--", 0) == 0)) {
                preview = true;
                ++i;
                continue;
            }
            if (i + 1 >= args.size())
                throw std::invalid_argument("Missing value for edit-frame option: " + key);
            const auto& val = args[i + 1];
            i += 2;
            if (key == "--frame") explicit_frame = parse_int(val);
            else if (key == "--shot") shot_idx = parse_int(val);
            else if (key == "--time") time_sec = parse_double(val);
            else if (key == "--preview") preview = parse_bool01(val);
            else if (key == "--preview-optics") preview_optics = parse_bool01(val);
            else if (key == "--width") width_override = parse_int(val);
            else if (key == "--python") proj.runtime.python = std::filesystem::absolute(val).generic_u8string();
            else throw std::invalid_argument("Unknown edit-frame option: " + key);
        }
        int frame_idx = 0;
        if (explicit_frame) {
            frame_idx = *explicit_frame;
        } else {
            const auto plan = build_timeline_plan(proj);
            int base_global = 0;
            if (shot_idx) {
                bool found_shot = false;
                for (const auto& step : plan) {
                    if (step.shot_index == *shot_idx) {
                        base_global = step.global_frame - step.shot_frame;
                        found_shot = true;
                        break;
                    }
                }
                if (!found_shot)
                    throw std::invalid_argument("Shot index out of range in edit-frame");
            }
            const int local_f = time_sec ? static_cast<int>(std::llround(*time_sec * proj.output.fps)) : 0;
            frame_idx = std::clamp(base_global + local_f, 0, std::max(0, static_cast<int>(plan.size()) - 1));
        }
        const auto rendered = render_edit_single_frame(proj, file.parent_path(), engine_dir,
                                                       frame_idx, preview, preview_optics, width_override);
        write_single_frame_image(out_img, rendered);
        return 0;
    }

    if (cmd == "edit-motion") {
        if (args.size() < 4)
            throw std::invalid_argument("Usage: blitz-cli edit-motion PROJECT [KIND | --kind KIND] --amount X [--shot N] [--pos X Y Z] [--target X Y Z] [--duration SEC]");
        const auto file = std::filesystem::absolute(args[1]);
        std::optional<MotionKind> mkind;
        std::size_t i = 2;
        if (args[2].string().rfind("--", 0) != 0) {
            mkind = parse_motion(args[2].string());
            i = 3;
        }
        int shot_idx = 0;
        std::optional<double> amount;
        std::optional<double> duration_override;
        std::optional<std::array<double, 3>> pos_override, target_override;
        while (i < args.size()) {
            const auto key = args[i].string();
            if (key == "--pos" || key == "--target") {
                if (i + 3 >= args.size())
                    throw std::invalid_argument(key + " expects 3 coordinates: X Y Z");
                std::array<double, 3> v{parse_double(args[i + 1]), parse_double(args[i + 2]), parse_double(args[i + 3])};
                if (key == "--pos") pos_override = v;
                else target_override = v;
                i += 4;
                continue;
            }
            if (i + 1 >= args.size())
                throw std::invalid_argument("Missing option value in edit-motion: " + key);
            if (key == "--kind") mkind = parse_motion(args[i + 1].string());
            else if (key == "--amount") amount = parse_double(args[i + 1]);
            else if (key == "--shot") shot_idx = parse_int(args[i + 1]);
            else if (key == "--duration") duration_override = parse_double(args[i + 1]);
            else throw std::invalid_argument("Unknown edit-motion option: " + key);
            i += 2;
        }
        if (!mkind || !amount)
            throw std::invalid_argument("edit-motion requires a motion kind and --amount");
        auto proj = load_edit_project_file(file);
        if (shot_idx < 0 || shot_idx >= static_cast<int>(proj.shots.size()))
            throw std::invalid_argument("Shot index out of range");
        auto& shot = proj.shots[std::size_t(shot_idx)];
        if (duration_override && *duration_override > 0.0)
            shot.duration = *duration_override;
        if (shot.keyframes.empty() && (!pos_override || !target_override))
            throw std::invalid_argument("Shot has no starting keyframe; supply --pos and --target");
        const auto start = pos_override ? *pos_override : shot.keyframes.front().position;
        const auto target = target_override ? *target_override : shot.keyframes.front().target;
        const double base_focal = shot.keyframes.empty() ? 35.0 : shot.keyframes.front().focal_mm;
        shot.imported_poses.clear();
        shot.keyframes = generate_motion_keys(*mkind, start, target, shot.duration, *amount, shot.up, base_focal);
        save_edit_project_file(file, proj);
        return 0;
    }

    if (cmd == "edit-import-camera") {
        if (args.size() != 3 && !(args.size() == 5 && args[3] == "--shot"))
            throw std::invalid_argument("Usage: blitz-cli edit-import-camera PROJECT CAMERA_PATH.json [--shot N]");
        const auto file = std::filesystem::absolute(args[1]);
        const auto cam_file = std::filesystem::absolute(args[2]);
        const int shot_idx = (args.size() == 5) ? parse_int(args[4]) : 0;
        auto proj = load_edit_project_file(file);
        if (is_camera_file(cam_file)) {
            import_camera_samples(proj, load_cameras(cam_file), shot_idx);
        } else {
            std::ifstream in(cam_file, std::ios::binary);
            if (!in)
                throw std::runtime_error("Cannot open camera path file: " + cam_file.generic_u8string());
            import_camera_path(proj, json::parse_stream(in), shot_idx);
        }
        save_edit_project_file(file, proj);
        return 0;
    }

    if (cmd == "edit-set-shot") {
        if (args.size() < 4)
            throw std::invalid_argument("Usage: blitz-cli edit-set-shot PROJECT --shot N [options...]");
        const auto file = std::filesystem::absolute(args[1]);
        auto proj = load_edit_project_file(file);

        int shot_idx = -1;
        for (std::size_t i = 2; i + 1 < args.size(); ++i) {
            if (args[i] == "--shot") {
                shot_idx = parse_int(args[i + 1]);
                break;
            }
        }
        if (shot_idx < 0 || shot_idx >= static_cast<int>(proj.shots.size()))
            throw std::invalid_argument("Valid --shot index is required");
        auto& shot = proj.shots[std::size_t(shot_idx)];

        bool do_freeze = false;
        bool do_reverse = false;
        for (std::size_t i = 2; i < args.size(); ) {
            const auto key = args[i].string();
            if (key == "--freeze") { do_freeze = true; ++i; continue; }
            if (key == "--reverse") { do_reverse = true; ++i; continue; }
            if (key == "--landmark") {
                if (i + 4 >= args.size())
                    throw std::invalid_argument("--landmark expects 4 normalized coordinates: OUT_X OUT_Y IN_X IN_Y");
                MorphLandmarkPair pair{};
                pair.from = {parse_double(args[i + 1]), parse_double(args[i + 2])};
                pair.to = {parse_double(args[i + 3]), parse_double(args[i + 4])};
                shot.transition.landmarks.push_back(pair);
                i += 5;
                continue;
            }
            if (i + 1 >= args.size())
                throw std::invalid_argument("Missing value for option: " + key);
            const auto& val = args[i + 1];
            i += 2;

            if (key == "--shot") continue;
            else if (key == "--duration") {
                const double new_dur = parse_double(val);
                if (new_dur <= 0.0) throw std::invalid_argument("Duration must be positive");
                if (!shot.keyframes.empty() && shot.duration > 0.0) {
                    const double scale = new_dur / shot.duration;
                    for (auto& kf : shot.keyframes) kf.at *= scale;
                    shot.keyframes.front().at = 0.0;
                    shot.keyframes.back().at = new_dur;
                    for (auto& ip : shot.imported_poses) ip.at *= scale;
                }
                shot.duration = new_dur;
            } else if (key == "--start") {
                shot.source.remap = true;
                shot.source.has_freeze = false;
                shot.source.start = parse_double(val);
            } else if (key == "--end") {
                shot.source.remap = true;
                shot.source.has_freeze = false;
                shot.source.end = parse_double(val);
            } else if (key == "--snap-capture") {
                shot.source.snap_capture = parse_bool01(val);
            } else if (key == "--edge-speed") {
                shot.ramp.edge_speed = parse_double(val);
            } else if (key == "--edge-frames") {
                shot.ramp.frames = parse_int(val);
                shot.ramp.has_seconds = false;
            } else if (key == "--optics") {
                shot.optics.enabled = parse_bool01(val);
            } else if (key == "--profile") {
                const int pidx = find_optical_profile(val.string());
                if (pidx < 0) throw std::invalid_argument("Unknown optical profile: " + val.string());
                shot.optics.apply_profile(pidx, false);
                shot.optics.enabled = true;
            } else if (key == "--samples") {
                shot.optics.samples = parse_int(val);
            } else if (key == "--preview-samples") {
                shot.optics.preview_samples = parse_int(val);
            } else if (key == "--auto-focus") {
                shot.optics.auto_focus = parse_bool01(val);
            } else if (key == "--autofocus-mode") {
                shot.optics.autofocus_mode = parse_int(val);
                shot.optics.auto_focus = true;
            } else if (key == "--autofocus-target") {
                const std::string raw = val.string();
                const auto comma = raw.find(',');
                if (comma == std::string::npos)
                    throw std::invalid_argument("--autofocus-target expects U,V in [0,1]");
                shot.optics.autofocus_target = {
                    float(parse_double(Path(raw.substr(0, comma)))),
                    float(parse_double(Path(raw.substr(comma + 1))))
                };
                shot.optics.auto_focus = true;
            } else if (key == "--autofocus-smoothing") {
                shot.optics.autofocus_smoothing = float(parse_double(val));
            } else if (key == "--focus-m") {
                shot.optics.auto_focus = false;
                shot.optics.set_parameter(find_optical_parameter("focus_m"), float(parse_double(val)), true);
            } else if (key == "--focal-mm") {
                const double fmm = std::clamp(parse_double(val), 4.0, 600.0);
                shot.optics.set_parameter(find_optical_parameter("focal_mm"), float(fmm), true);
                for (auto& kf : shot.keyframes)
                    kf.focal_mm = fmm;
            } else if (key == "--metres-per-unit" || key == "--scene-scale") {
                const double mpu = parse_double(val);
                if (!(mpu > 1e-9 && mpu < 1e9))
                    throw std::invalid_argument("--metres-per-unit must be positive");
                if (auto* sc = proj.find_scene(shot.scene_id))
                    sc->metres_per_unit = mpu;
            } else if (key == "--f-number" || key == "--f-stop") {
                shot.optics.set_parameter(find_optical_parameter("f_number"), float(parse_double(val)), true);
            } else if (key == "--param") {
                const auto [pk, pv] = split_key_value(val.string());
                const int idx = find_optical_parameter(pk);
                if (idx < 0) throw std::invalid_argument("Unknown optical parameter: " + pk);
                shot.optics.set_parameter(idx, float(parse_double(Path(pv))), true);
            } else if (key == "--finishing") {
                shot.optics.finishing_enabled = parse_bool01(val);
            } else if (key == "--finish" || key == "--post") {
                const auto [fk, fv] = split_key_value(val.string());
                if (fk == "exposure") {
                    shot.optics.exposure = float(parse_double(Path(fv)));
                    shot.optics.finishing_enabled = true;
                } else {
                    const int idx = find_finishing_control(fk);
                    if (idx < 0) throw std::invalid_argument("Unknown finishing control: " + fk);
                    const auto& spec = finishing_fields[idx];
                    if (spec.kind == FieldKind::choice) {
                        int found = -1;
                        for (int c = 0; c < spec.choice_count; ++c)
                            if (fv == spec.choices[c]) found = c;
                        if (found < 0) throw std::invalid_argument("Unknown choice for " + fk + ": " + fv);
                        shot.optics.set_finishing(idx, float(found), true);
                    } else if (spec.kind == FieldKind::boolean) {
                        shot.optics.set_finishing(idx, (fv == "1" || fv == "true") ? 1.0f : 0.0f, true);
                    } else {
                        shot.optics.set_finishing(idx, float(parse_double(Path(fv))), true);
                    }
                    shot.optics.finishing_enabled = true;
                }
            } else if (key == "--shutter") {
                shot.motion_blur.shutter = parse_double(val);
            } else if (key == "--edge-shutter") {
                shot.motion_blur.has_edge_shutter = true;
                shot.motion_blur.edge_shutter = parse_double(val);
            } else if (key == "--shutter-samples") {
                shot.motion_blur.samples = parse_int(val);
            } else if (key == "--dynamic-shutter") {
                shot.motion_blur.dynamic = parse_bool01(val);
            } else if (key == "--wave") {
                shot.wave.enabled = parse_bool01(val);
            } else if (key == "--wave-start") {
                shot.wave.start = parse_double(val);
            } else if (key == "--wave-duration") {
                shot.wave.duration = parse_double(val);
            } else if (key == "--wave-reverse") {
                shot.wave.reverse = parse_bool01(val);
            } else if (key == "--wave-radius") {
                shot.wave.radius = parse_double(val);
            } else if (key == "--wave-overshoot") {
                shot.wave.overshoot = parse_double(val);
            } else if (key == "--wave-particles") {
                shot.wave.particles = parse_double(val);
            } else if (key == "--wave-drift") {
                shot.wave.particle_drift = parse_double(val);
            } else if (key == "--transition") {
                shot.transition.kind = parse_transition(val.string());
            } else if (key == "--transition-frames") {
                shot.transition.frames = parse_int(val);
            } else if (key == "--transition-duration") {
                shot.transition.duration_seconds = parse_double(val);
                shot.transition.frames = std::max(2, static_cast<int>(std::llround(shot.transition.duration_seconds * proj.output.fps)));
            } else if (key == "--wipe-dir" || key == "--wipe-direction") {
                shot.transition.direction = parse_wipe_direction(val.string());
            } else if (key == "--mask-file" || key == "--transition-mask") {
                shot.transition.mask_file = std::filesystem::absolute(val).generic_u8string();
            } else {
                throw std::invalid_argument("Unknown edit-set-shot option: " + key);
            }
        }
        if (do_freeze && do_reverse)
            throw std::invalid_argument("Choose either --freeze or --reverse");
        if (do_freeze) {
            shot.source.remap = true;
            shot.source.end = shot.source.start;
            shot.source.has_freeze = true;
            shot.source.freeze_at = shot.source.start;
        }
        if (do_reverse) {
            shot.source.remap = true;
            shot.source.has_freeze = false;
            std::swap(shot.source.start, shot.source.end);
        }
        validate_edit_project(proj, file.parent_path(), false);
        save_edit_project_file(file, proj);
        return 0;
    }

    if (cmd == "edit-interactive") {
        if (args.size() < 3 || (args.size() - 3) % 2 != 0)
            throw std::invalid_argument("Usage: blitz-cli edit-interactive CAMERAS|DATASET SCENE [--backend MODE] [--python EXE]");
        std::vector<CameraSample> cameras;
        if (args[1].string() == "-") {
            Camera cam{};
            cam.width = 1280;
            cam.height = 720;
            cam.fx = 1244.4f;
            cam.fy = 1244.4f;
            cam.cx = 640.f;
            cam.cy = 360.f;
            cam.world_to_camera[0] = 1.f;
            cam.world_to_camera[5] = 1.f;
            cam.world_to_camera[10] = 1.f;
            cam.world_to_camera[11] = 2.5f;
            cameras.push_back({cam, 0.f});
        } else if (is_camera_file(args[1])) {
            cameras = load_cameras(args[1]);
        } else {
            try {
                const auto ds = load_dataset(args[1], false);
                for (const auto& v : ds.views)
                    cameras.push_back({v.camera, v.time});
            } catch (...) {
                std::ifstream in(args[1], std::ios::binary);
                if (!in) throw;
                EditProject tmp;
                tmp.shots.resize(1);
                tmp.shots[0].duration = 1.0;
                import_camera_path(tmp, json::parse_stream(in), 0);
                for (const auto& ip : tmp.shots[0].imported_poses) {
                    const double fx = ip.has_intrinsics ? ip.fx : 1244.4;
                    const double fy = ip.has_intrinsics ? ip.fy : 1244.4;
                    const double cx = ip.has_intrinsics ? ip.cx : tmp.output.width * 0.5;
                    const double cy = ip.has_intrinsics ? ip.cy : tmp.output.height * 0.5;
                    cameras.push_back({camera_from_c2w(ip.c2w, fx, fy, cx, cy, tmp.output.width, tmp.output.height),
                                       static_cast<float>(ip.at)});
                }
            }
        }
        SceneSource scene;
        scene.id = "primary";
        scene.path = std::filesystem::absolute(args[2]).generic_u8string();
        EditRuntime runtime;
        for (std::size_t i = 3; i < args.size(); i += 2) {
            const auto key = args[i].string();
            if (key == "--backend") scene.backend = parse_backend(args[i + 1].string());
            else if (key == "--python") runtime.python = std::filesystem::absolute(args[i + 1]).generic_u8string();
            else throw std::invalid_argument("Unknown edit-interactive option: " + key);
        }
#ifdef _WIN32
        if (_setmode(_fileno(stdout), _O_BINARY) == -1 || _setmode(_fileno(stdin), _O_BINARY) == -1)
            throw std::runtime_error("Cannot set interactive render pipes to binary mode");
#endif
        render_edit_interactive(scene, runtime, cameras, std::filesystem::current_path(),
                                engine_dir, std::cin, std::cout);
        return 0;
    }

    throw std::invalid_argument("Unknown edit command: " + cmd);
}

} // namespace blitz::cli
