#include "capture/colmap.hpp"
#include "core/json.hpp"
#include "capture/colmap_binary.hpp"
#include "capture/point_cloud.hpp"
#include "capture/media.hpp"
#include "capture/dataset.hpp"
#include "capture/lens_validity.hpp"
#include <cmath>
#include <algorithm>
#include <cwctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <map>
#include <unordered_map>

namespace blitz {
namespace {
namespace fs = std::filesystem;

struct ImportFiles {
    fs::path folder;
    std::vector<fs::path> generated;
    bool keep = false;
    ~ImportFiles() {
        if (keep)
            return;
        std::error_code ignored;
        for (const auto& file : generated)
            fs::remove(file, ignored);
        fs::remove(folder, ignored);
    }
};

std::string record(std::istream& stream) {
    std::string line;
    while (std::getline(stream, line)) {
        const auto start = line.find_first_not_of(" \t\r");
        if (start != std::string::npos && line[start] != '#')
            return line.substr(start);
    }
    return {};
}

std::unordered_map<int,Lens> read_lenses(std::istream& file, bool original) {
    std::unordered_map<int,Lens> lenses;
    for (auto line = record(file); !line.empty(); line = record(file)) {
        std::istringstream row(line);
        int id{};
        std::string kind;
        Lens lens;
        if (!(row >> id >> kind >> lens.width >> lens.height >> lens.fx))
            throw std::runtime_error("Invalid COLMAP camera");
        int coefficients = 0;
        if (kind == "SIMPLE_PINHOLE" || (original && (kind == "SIMPLE_RADIAL" || kind == "RADIAL"))) {
            lens.fy = lens.fx;
            coefficients = kind == "SIMPLE_RADIAL" ? 1 : (kind == "RADIAL" ? 2 : 0);
        } else if (kind == "PINHOLE" ||
                   (original && (kind == "OPENCV" || kind == "OPENCV_FISHEYE" || kind == "FULL_OPENCV"))) {
            row >> lens.fy;
            coefficients = kind == "FULL_OPENCV" ? 8 : (kind == "PINHOLE" ? 0 : 4);
            lens.fisheye = kind == "OPENCV_FISHEYE";
        } else {
            throw std::runtime_error(original ? "Unsupported original COLMAP camera model: "+kind
                                              : "Use COLMAP image_undistorter to export a PINHOLE model");
        }
        row >> lens.cx >> lens.cy;
        for (int i = 0; i < coefficients; ++i)
            row >> lens.distortion[i];
        if (!row || !valid_lens(lens))
            throw std::runtime_error("Invalid COLMAP intrinsics");
        lenses.emplace(id,lens);
    }
    return lenses;
}

struct OriginalCameras {
    std::unordered_map<int,Lens> lenses;
    std::unordered_map<std::string,int> images;
};

OriginalCameras original_cameras(fs::path model, const fs::path& folder) {
    model = registered_colmap_model(model);
    if (model.empty()) throw std::runtime_error("Missing original COLMAP model");
    ImportFiles decoded;
    if (!fs::is_regular_file(model/"cameras.txt")) {
        if (!fs::create_directory(folder))
            throw std::runtime_error("Cannot stage original COLMAP calibration");
        decoded.folder = folder;
        decoded.generated = {folder/"cameras.txt",folder/"images.txt"};
        decode_colmap_cameras_and_views(model,folder);
        model = folder;
    }
    std::ifstream camera_file(model/"cameras.txt"), image_file(model/"images.txt");
    if (!camera_file || !image_file)
        throw std::runtime_error("Original COLMAP model requires cameras and images");
    OriginalCameras result{read_lenses(camera_file,true),{}};
    for (auto line = record(image_file); !line.empty(); line = record(image_file)) {
        std::istringstream row(line);
        int id{},camera{};
        double unused{};
        row >> id;
        for (int i = 0; i < 7; ++i)
            row >> unused;
        if (!(row >> camera))
            throw std::runtime_error("Invalid original COLMAP view");
        std::string name;
        std::getline(row>>std::ws,name);
        if (!name.empty() && name.back() == '\r')
            name.pop_back();
        if (name.empty() || !result.images.emplace(name,camera).second)
            throw std::runtime_error("Invalid or duplicate original COLMAP image name");
        std::getline(image_file,line);
    }
    return result;
}

}

fs::path registered_colmap_model(const fs::path& folder) {
    if (fs::is_regular_file(folder/"cameras.txt") || fs::is_regular_file(folder/"cameras.bin"))
        return folder;
    fs::path best;
    uint64_t largest = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(folder, ec)) {
        if (!entry.is_directory()) continue;
        const auto path = entry.path();
        uint64_t count = 0;
        if (fs::is_regular_file(path/"cameras.bin")) {
            std::ifstream in(path/"images.bin", std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) continue;
        } else if (fs::is_regular_file(path/"cameras.txt")) {
            std::ifstream in(path/"images.txt");
            for (std::string observations; !record(in).empty(); ++count)
                std::getline(in, observations);
        }
        if (count && (count > largest || (count == largest && path < best))) {
            largest = count;
            best = path;
        }
    }
    return best;
}

std::vector<Lens> original_colmap_lenses(const fs::path& model, const fs::path& staging,
                                        const std::vector<std::string>& names) {
    const auto original = original_cameras(model,staging);
    std::vector<Lens> lenses;
    for (const auto& name : names) {
        const auto image = original.images.find(name);
        if (image == original.images.end())
            throw std::runtime_error("Missing image in original COLMAP model: "+name);
        lenses.push_back(original.lenses.at(image->second));
    }
    return lenses;
}

Dataset read_colmap_calibration(const fs::path& model_dir, const fs::path& staging,
                                std::vector<std::string>& names) {
    auto model = fs::absolute(model_dir);
    if (fs::is_directory(model/"sparse"))
        model /= "sparse";
    if (fs::is_directory(model/"0"))
        model /= "0";
    ImportFiles decoded;
    if (!fs::is_regular_file(model/"cameras.txt")) {
        if (!fs::is_regular_file(model/"cameras.bin"))
            throw std::runtime_error("No COLMAP model found in " + model_dir.string());
        if (!fs::create_directories(staging))
            throw std::runtime_error("Calibration staging directory already exists");
        decoded.folder = staging;
        for (const char* file : {"cameras.txt", "images.txt", "points3D.txt", "rigs.txt", "frames.txt"})
            decoded.generated.push_back(staging/file);
        decode_colmap_model(model, staging);
        model = staging;
    }
    std::ifstream camera_file(model/"cameras.txt");
    std::ifstream image_file(model/"images.txt");
    std::ifstream point_file(model/"points3D.txt");
    if (!camera_file || !image_file || !point_file)
        throw std::runtime_error("COLMAP model requires cameras, images and points3D");
    const auto lenses = read_lenses(camera_file, false);
    Dataset dataset;
    names.clear();
    for (auto line = record(image_file); !line.empty(); line = record(image_file)) {
        std::istringstream row(line);
        int id, camera;
        double w, x, y, z, tx, ty, tz;
        if (!(row >> id >> w >> x >> y >> z >> tx >> ty >> tz >> camera))
            throw std::runtime_error("Invalid COLMAP image");
        std::string name;
        std::getline(row >> std::ws, name);
        if (!name.empty() && name.back() == '\r')
            name.pop_back();
        const auto lens = lenses.at(camera);
        const auto norm = std::sqrt(w*w + x*x + y*y + z*z);
        if (!std::isfinite(norm) || norm < 1e-10)
            throw std::runtime_error("Invalid COLMAP camera rotation");
        w /= norm; x /= norm; y /= norm; z /= norm;
        View view;
        view.camera.width = lens.width;
        view.camera.height = lens.height;
        view.camera.fx = float(lens.fx);
        view.camera.fy = float(lens.fy);
        view.camera.cx = float(lens.cx);
        view.camera.cy = float(lens.cy);
        const float pose[12] = {
            float(1 - 2*(y*y + z*z)), float(2*(x*y - z*w)), float(2*(x*z + y*w)), float(tx),
            float(2*(x*y + z*w)), float(1 - 2*(x*x + z*z)), float(2*(y*z - x*w)), float(ty),
            float(2*(x*z - y*w)), float(2*(y*z + x*w)), float(1 - 2*(x*x + y*y)), float(tz)
        };
        std::copy(std::begin(pose), std::end(pose), view.camera.world_to_camera);
        dataset.views.push_back(std::move(view));
        names.push_back(std::move(name));
        std::getline(image_file, line); // COLMAP lists feature observations on the next line.
    }
    for (auto line = record(point_file); !line.empty(); line = record(point_file)) {
        std::istringstream row(line);
        unsigned long long id;
        double x, y, z;
        int r, g, b;
        if (!(row >> id >> x >> y >> z >> r >> g >> b))
            throw std::runtime_error("Invalid COLMAP point");
        Seed seed;
        seed.point = {float(x), float(y), float(z)};
        seed.rgb = {static_cast<std::uint8_t>(std::clamp(r, 0, 255)),
                    static_cast<std::uint8_t>(std::clamp(g, 0, 255)),
                    static_cast<std::uint8_t>(std::clamp(b, 0, 255))};
        dataset.seeds.push_back(seed);
    }
    return dataset;
}

void import_colmap(const fs::path& dataset, const fs::path& output, int holdout_stride,
                   const fs::path& converter, const fs::path& images, const fs::path& dense_points,
                   const fs::path& source_model) {
    if (holdout_stride < 0 || holdout_stride == 1)
        throw std::invalid_argument("Holdout stride must be zero or at least two");
    if (fs::exists(output))
        throw std::runtime_error("Choose a new dataset output file");
    auto model = registered_colmap_model(fs::is_directory(dataset/"sparse") ? dataset/"sparse" : dataset);
    if (model.empty()) throw std::runtime_error("Missing registered COLMAP model");
    const auto photos = fs::absolute(images.empty() ? dataset/"images" : images);
    if (!fs::is_directory(photos))
        throw std::runtime_error("Could not find an images folder. Choose the undistorted images folder.");
    const auto staging = fs::absolute(output.parent_path()/(output.stem().wstring()+L".frames"));
    if (!fs::create_directories(staging))
        throw std::runtime_error("Import directory already exists");
    const auto pending = staging/"manifest.pending";
    ImportFiles files{staging, {pending}};

    if (!fs::is_regular_file(model/"cameras.txt")) {
        if (!fs::is_regular_file(model/"cameras.bin"))
            throw std::runtime_error("No COLMAP model found in sparse/0, sparse, or the selected folder");
        for (const char* name : {"cameras.txt", "images.txt", "points3D.txt", "rigs.txt", "frames.txt"})
            files.generated.push_back(staging/name);
        if (converter.empty())
            decode_colmap_model(model, staging);
        else
            convert_colmap_model(model, staging, converter);
        model = staging;
    }
    std::ifstream camera_file(model/"cameras.txt");
    std::ifstream image_file(model/"images.txt");
    std::ifstream point_file(model/"points3D.txt");
    if (!camera_file || !image_file || !point_file)
        throw std::runtime_error("COLMAP model requires cameras, images and points3D");
    const auto lenses = read_lenses(camera_file,false);
    const auto original = source_model.empty() ? OriginalCameras{} :
        original_cameras(source_model,staging/"source-calibration");
    std::map<std::pair<int,int>,fs::path> masks;
    json::Value doc;
    doc["format"] = "dataset";
    doc["version"] = 1;
    json::Array view_list;
    int views = 0;
    std::vector<Lens> expected;
    for (auto line = record(image_file); !line.empty(); line = record(image_file)) {
        std::istringstream row(line);
        int id, camera;
        double w,x,y,z,tx,ty,tz;
        if (!(row >> id >> w >> x >> y >> z >> tx >> ty >> tz >> camera))
            throw std::runtime_error("Invalid COLMAP image");
        std::string name;
        std::getline(row >> std::ws, name);
        if (!name.empty() && name.back() == '\r')
            name.pop_back();
        const auto input = fs::u8path(name);
        if (input.empty() || input.has_root_path())
            throw std::runtime_error("COLMAP image names must be relative");
        for (const auto& part : input)
            if (part == "..")
                throw std::runtime_error("COLMAP image name escapes its folder");
        const auto lens = lenses.at(camera);
        const auto norm = std::sqrt(w*w+x*x+y*y+z*z);
        if (!std::isfinite(norm) || norm < 1e-10)
            throw std::runtime_error("Invalid COLMAP camera rotation");
        w/=norm; x/=norm; y/=norm; z/=norm;
        auto extension = input.extension().wstring();
        std::transform(extension.begin(), extension.end(), extension.begin(), std::towlower);
        const bool encoded = extension == L".png" || extension == L".jpg" || extension == L".jpeg";
        const auto frame = staging/(L"view-"+std::to_wstring(views)+(encoded ? extension : L".ppm"));
        files.generated.push_back(frame);
        if (encoded) {
            // Undistorted frames are immutable inputs; link them instead of copying large images.
            std::error_code link_error;
            fs::create_hard_link(photos/input, frame, link_error);
            if (link_error)
                fs::copy_file(photos/input, frame, fs::copy_options::none);
        } else
            decode_photo(photos/input, frame);
        expected.push_back(lens);
        json::Value v_obj;
        v_obj["image"] = frame.lexically_relative(fs::absolute(output).parent_path()).generic_u8string();
        v_obj["time"] = 0.0;
        v_obj["held_out"] = bool(holdout_stride && views%holdout_stride == 0);
        v_obj["intrinsics"] = json::Array{lens.fx, lens.fy, lens.cx, lens.cy};
        v_obj["world_to_camera"] = json::Array{
            1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), tx,
            2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), ty,
            2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), tz
        };
        if (!source_model.empty()) {
            const auto source = original.images.find(name);
            if (source == original.images.end())
                throw std::runtime_error("Rectified photo is missing from original COLMAP model: "+name);
            const auto key = std::pair{source->second,camera};
            auto [mask,new_lens] = masks.try_emplace(key);
            if (new_lens) {
                const auto pixels = lens_validity(original.lenses.at(source->second),lens);
                if (!pixels.empty()) {
                    mask->second = staging/(L"lens-validity-"+std::to_wstring(masks.size())+L".png");
                    files.generated.push_back(mask->second);
                    write_validity_png(mask->second,lens.width,lens.height,pixels);
                }
            }
            if (!mask->second.empty())
                v_obj["mask"] = mask->second.lexically_relative(fs::absolute(output).parent_path()).generic_u8string();
        }
        view_list.push_back(std::move(v_obj));
        std::getline(image_file, line); // COLMAP lists feature observations on the next line.
        ++views;
        std::cout << "Imported view " << views << std::endl;
    }
    doc["views"] = std::move(view_list);
    json::Array seed_records;
    int seeds = 0;
    if (!dense_points.empty()) {
        seeds = int(read_point_cloud(dense_points, [&](const CloudPoint& point) {
            std::ostringstream rec;
            rec << std::setprecision(12)
                << "seed " << point.position[0] << ' ' << point.position[1] << ' ' << point.position[2]
                << ' ' << int(point.rgb[0]) << ' ' << int(point.rgb[1]) << ' ' << int(point.rgb[2]) << " 0 1";
            seed_records.emplace_back(rec.str());
        }));
    } else {
        for (auto line = record(point_file); !line.empty(); line = record(point_file)) {
            std::istringstream row(line);
            unsigned long long id;
            double x,y,z;
            int r,g,b;
            if (!(row >> id >> x >> y >> z >> r >> g >> b))
                throw std::runtime_error("Invalid COLMAP point");
            std::ostringstream rec;
            rec << std::setprecision(12)
                << "seed " << x << ' ' << y << ' ' << z << ' ' << r << ' ' << g << ' ' << b << " 0 1";
            seed_records.emplace_back(rec.str());
            ++seeds;
        }
    }
    doc["records"] = std::move(seed_records);
    {
        std::ofstream manifest(pending, std::ios::binary | std::ios::trunc);
        manifest.exceptions(std::ios::failbit | std::ios::badbit);
        json::dump(manifest, doc, 2);
        manifest.put('\n');
    }
    // Validate relative generated paths against the final manifest location.
    auto check = output;
    check += ".pending";
    if (fs::exists(check))
        throw std::runtime_error("Import validation file already exists");
    fs::rename(pending, check);
    files.generated.push_back(check);
    const auto validated = load_dataset(check);
    for (size_t i = 0; i < validated.views.size(); ++i) {
        const auto& camera = validated.views[i].camera;
        if (camera.width != expected[i].width || camera.height != expected[i].height)
            throw std::runtime_error("Image size differs from COLMAP camera calibration");
        // Header validation alone cannot catch truncated compressed images.
        read_rgb(validated.views[i]);
    }
    fs::rename(check, output);
    files.keep = true;
    std::cout << views << " calibrated views and " << seeds << " seed points" << std::endl;
}
}
