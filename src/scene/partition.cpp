#include "scene/partition.hpp"

#include "core/json.hpp"
#include "capture/dataset.hpp"
#include "capture/lens_validity.hpp"
#include "scene/model_io.hpp"
#include "scene/partition/graph_cut.hpp"
#include "scene/partition/label_field.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace blitz {
namespace {

namespace fs = std::filesystem;
namespace graph = blitz::graph;
using Point = std::array<float,3>;

constexpr int max_parts = 64;
constexpr std::size_t max_field_points = 1'000'000;

struct CameraGroup {
    const View* view;
    Point center;
    unsigned count = 0;
};

struct Record {
    std::vector<std::string> tokens;
    std::vector<std::size_t> indices;
    explicit Record(const std::string& line) {
        std::istringstream stream(line);
        std::string token;
        while (stream >> token && token.front() != '#')
            tokens.push_back(std::move(token));
        const auto& kind = tokens.front();
        if (kind == "match" || kind == "track" || kind == "depth_seed") {
            indices = {1,2};
            if (kind == "track" || (kind == "depth_seed" && tokens.size() > 12 && tokens[12] != "normal")) {
                const std::size_t start = kind == "track" ? 8 : 12;
                indices.insert(indices.end(), {start,start+1});
            }
        } else if (kind == "fuse") {
            for (std::size_t i = 4; i < tokens.size(); i += 3)
                indices.push_back(i);
        }
    }
    std::size_t view(std::size_t token) const { return std::stoull(tokens[token]); }
        std::string format(const std::vector<int>& remap) const {
            std::ostringstream out;
            std::size_t next = 0;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                if (i)
                    out << ' ';
                if (next < indices.size() && indices[next] == i) {
                    out << remap[view(i)];
                    ++next;
                } else {
                    out << tokens[i];
                }
            }
            return out.str();
        }
};

Point camera_center(const Camera& camera) {
    const auto* m = camera.world_to_camera;
    Point center{};
    for (int k = 0; k < 3; ++k)
        center[k] = -(m[k]*m[3]+m[k+4]*m[7]+m[k+8]*m[11]);
    return center;
}

Point at_time(const Seed& seed, float time) {
    Point p{};
    for (int k = 0; k < 3; ++k)
        p[k] = seed.point[k]+seed.velocity[k]*(time-seed.time);
    return p;
}

bool visible(const Camera& camera, const Point& point) {
    const auto* m = camera.world_to_camera;
    const auto axis = [&](int i) { return m[i]*point[0]+m[i+1]*point[1]+m[i+2]*point[2]+m[i+3]; };
    const float depth = axis(8);
    if (depth < gaussian_near_depth)
        return false;
    const float u = axis(0)/depth*camera.fx+camera.cx;
    const float v = axis(4)/depth*camera.fy+camera.cy;
    return u >= 0 && u < camera.width && v >= 0 && v < camera.height;
}

float distance(const Point& a, const Point& b) {
    return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}

void add_covisibility(graph::EdgeAccumulator& edges, const std::vector<unsigned>& cameras) {
    for (std::size_t i = 0; i < cameras.size(); ++i)
        for (std::size_t j = i+1; j < cameras.size(); ++j)
            edges.add(cameras[i],cameras[j],1.0/cameras.size());
}

std::vector<unsigned> projected(const Seed& seed, const std::vector<CameraGroup>& cameras,
                                const std::vector<unsigned>& candidates) {
    std::vector<unsigned> seen;
    for (const auto id : candidates)
        if (visible(cameras[id].view->camera,seed.point))
            seen.push_back(id);
    return seen;
}

json::Value view_json(const View& view) {
    const auto& c = view.camera;
    json::Value v;
    v["image"] = fs::absolute(view.image_path).generic_u8string();
    v["time"] = double(view.time);
    v["held_out"] = view.held_out;
    v["intrinsics"] = json::Array{double(c.fx), double(c.fy), double(c.cx), double(c.cy)};
    json::Array pose;
    pose.reserve(12);
    for (const auto x : c.world_to_camera)
        pose.emplace_back(double(x));
    v["world_to_camera"] = std::move(pose);
    return v;
}

std::string part_name(int part) {
    return "part-" + std::to_string(part+1);
}

// Only remove files this split created. Completed plans remain reusable.
struct PendingPartition {
    const fs::path& folder;
    int parts;
    bool committed = false;
    std::vector<fs::path> masks;
    ~PendingPartition() {
        if (committed)
            return;
        std::error_code error;
        fs::remove(folder/"partition.pending",error);
        for (const auto& mask : masks)
            fs::remove(mask,error);
        for (int i = 0; i < parts; ++i)
            fs::remove(folder/(part_name(i)+".json"),error);
        fs::remove(folder,error);
    }
};

// Adapted from Studio's write_region_masks. Project at the actual exposure time
// and keep its nearest-surface classification and seam margin.
std::vector<std::uint8_t> region_mask(const View& view, const Dataset& dataset,
                                      const std::vector<int>& owners, int part) {
    constexpr int scale = 4;
    const auto& camera = view.camera;
    const int width = camera.width, height = camera.height;
    const int w = (width+scale-1)/scale, h = (height+scale-1)/scale;
    const auto grid_size = std::size_t(w)*h;
    std::vector<float> depths(grid_size,std::numeric_limits<float>::infinity());
    std::vector<std::int8_t> cells(grid_size,-1);
    const auto stride = std::max<std::size_t>(1,(dataset.seeds.size()+24999)/25000);
    for (std::size_t i = 0; i < dataset.seeds.size(); i += stride) {
        const auto& seed = dataset.seeds[i];
        if (std::abs(view.time-seed.time) > 3.f*seed.duration)
            continue;
        const auto point = at_time(seed,view.time);
        const auto* m = camera.world_to_camera;
        const auto axis = [&](int k) { return m[k]*point[0]+m[k+1]*point[1]+m[k+2]*point[2]+m[k+3]; };
        const float z = axis(8);
        if (z <= gaussian_near_depth)
            continue;
        const float x = (camera.fx*axis(0)/z+camera.cx)/scale;
        const float y = (camera.fy*axis(4)/z+camera.cy)/scale;
        if (!(x >= 0 && x < w && y >= 0 && y < h))
            continue;
        const int radius = int(std::clamp(2.f*seed.depth_scale*camera.fx/(z*scale),1.f,16.f));
        for (int yy = std::max(0,int(y)-radius); yy <= std::min(h-1,int(y)+radius); ++yy)
            for (int xx = std::max(0,int(x)-radius); xx <= std::min(w-1,int(x)+radius); ++xx) {
                const auto cell = std::size_t(yy)*w+xx;
                if (z < depths[cell]) {
                    depths[cell] = z;
                    cells[cell] = owners[i] == part;
                }
            }
    }
    if (std::find(cells.begin(),cells.end(),0) == cells.end() ||
        std::find(cells.begin(),cells.end(),1) == cells.end())
        return {};
    for (int pass = 0; pass < 6; ++pass) {
        auto next = cells;
        bool changed = false;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const auto i = std::size_t(y)*w+x;
                if (cells[i] >= 0)
                    continue;
                for (int k = 0; k < 4; ++k) {
                    const int xx = x+(k == 0)-(k == 1), yy = y+(k == 2)-(k == 3);
                    if (xx < 0 || xx >= w || yy < 0 || yy >= h)
                        continue;
                    const auto nearby = cells[std::size_t(yy)*w+xx];
                    if (nearby >= 0) {
                        next[i] = nearby;
                        changed = true;
                        break;
                    }
                }
            }
        cells.swap(next);
        if (!changed)
            break;
    }
    const int margin = std::max(2,w/40);
    std::vector<int> extended(grid_size);
    for (int y = 0; y < h; ++y) {
        const auto start = std::size_t(y)*w;
        int last = -w;
        for (int x = 0; x < w; ++x) {
            if (cells[start+x] != 0)
                last = x;
            extended[start+x] = x-last;
        }
        last = 2*w;
        for (int x = w-1; x >= 0; --x) {
            if (cells[start+x] != 0)
                last = x;
            extended[start+x] = std::min(extended[start+x],last-x);
        }
    }
    std::vector<std::uint8_t> keep(grid_size);
    for (int x = 0; x < w; ++x) {
        int last = -h;
        for (int y = 0; y < h; ++y) {
            const auto i = std::size_t(y)*w+x;
            if (extended[i] <= margin)
                last = y;
            keep[i] = y-last <= margin;
        }
        last = 2*h;
        for (int y = h-1; y >= 0; --y) {
            const auto i = std::size_t(y)*w+x;
            if (extended[i] <= margin)
                last = y;
            keep[i] |= last-y <= margin;
        }
    }
    if (std::find(keep.begin(),keep.end(),0) == keep.end())
        return {};
    auto mask = read_rgb_validity(view);
    if (mask.empty())
        mask.assign(std::size_t(width)*height,1);
    bool removed = false, retained = false;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            auto& pixel = mask[std::size_t(y)*width+x];
            if (keep[std::size_t(y/scale)*w+x/scale]) {
                retained |= pixel != 0;
                pixel *= 255;
            } else {
                removed |= pixel != 0;
                pixel = 0;
            }
        }
    return removed && retained ? std::move(mask) : std::vector<std::uint8_t>{};
}

struct FieldPoint {
    Point point, direction;
    std::int32_t label;
};

void write_field(std::ostream& out, const std::vector<FieldPoint>& field) {
    for (const auto& p : field) {
        out << p.label;
        for (auto v : p.point)
            out << ' ' << v;
        for (auto v : p.direction)
            out << ' ' << v;
        out << '\n';
    }
}

blitz::LabelField read_field(std::istream& in, std::size_t count, int parts) {
    std::vector<float> xyz(count*3), directions(count*3);
    std::vector<std::int32_t> labels(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!(in >> labels[i]) || labels[i] < 0 || labels[i] >= parts)
            throw std::runtime_error("Invalid partition field label");
        for (auto* values : {&xyz,&directions})
            for (std::size_t k = 0; k < 3; ++k)
                if (!(in >> (*values)[3*i+k]) || !std::isfinite((*values)[3*i+k]))
                    throw std::runtime_error("Invalid partition field coordinate");
    }
    return blitz::LabelField::build(xyz.data(),labels.data(),directions.data(),count);
}

} // namespace

void partition_scene(const fs::path& manifest, const fs::path& folder, PartitionOptions options) {
    const int parts = options.parts;
    if (parts < 2 || parts > max_parts || !(options.ring_fraction >= 0 && options.ring_fraction <= 1) ||
        !(options.outside_fraction >= 0 && options.outside_fraction <= 1))
        throw std::invalid_argument("Partition requires 2 to 64 parts and ring and outside fractions in [0, 1]");
    if (fs::exists(folder))
        throw std::runtime_error("Choose a new partition folder");

    const auto dataset = load_dataset(manifest,true,false,false,true,options.mask_edits);
    std::map<std::array<float,12>,unsigned> poses;
    std::vector<CameraGroup> cameras;
    std::vector<unsigned> group(dataset.views.size());
    for (std::size_t i = 0; i < dataset.views.size(); ++i) {
        const auto& view = dataset.views[i];
        if (view.held_out)
            continue;
        std::array<float,12> pose;
        std::copy_n(view.camera.world_to_camera,pose.size(),pose.begin());
        const auto [entry,inserted] = poses.try_emplace(pose,unsigned(cameras.size()));
        if (inserted)
            cameras.push_back({&view,camera_center(view.camera)});
        group[i] = entry->second;
        ++cameras[group[i]].count;
    }
    if (cameras.size() < std::size_t(parts))
        throw std::runtime_error("Requested parts exceed distinct training camera poses");

    graph::EdgeAccumulator edges;
    std::vector<std::vector<unsigned>> observations(dataset.seeds.size());
    for (std::size_t i = 0; i < dataset.seed_records.size(); ++i) {
        const Record evidence(dataset.seed_records[i]);
        auto& seen = observations[i];
        for (const auto token : evidence.indices) {
            const auto id = group[evidence.view(token)];
            if (std::find(seen.begin(),seen.end(),id) == seen.end())
                seen.push_back(id);
        }
        add_covisibility(edges,seen);
    }
    std::vector<unsigned> candidates(cameras.size());
    std::iota(candidates.begin(),candidates.end(),0u);
    // Tiny links keep disconnected capture groups available to the requested cut.
    std::sort(candidates.begin(),candidates.end(),[&](unsigned a,unsigned b) {
        return cameras[a].center != cameras[b].center ? cameras[a].center < cameras[b].center : a < b;
    });
    for (std::size_t i = 1; i < candidates.size(); ++i)
        edges.add(candidates[i-1],candidates[i],1e-3);

    if (edges.size() < cameras.size()*2 && cameras.size() <= 128) {
        const auto stride = std::max<std::size_t>(1,(dataset.seeds.size()+4095)/4096);
        for (std::size_t i = 0; i < dataset.seeds.size(); i += stride)
            if (observations[i].empty())
                add_covisibility(edges,projected(dataset.seeds[i],cameras,candidates));
    }
    std::vector<double> costs;
    for (const auto& camera : cameras)
        costs.push_back(camera.count);
    graph::LabelCutOptions cut;
    cut.parts = parts;
    cut.min_part = cut.min_final = 1;
    cut.refine_passes = 0;
    cut.cost = costs.data();
    const auto labels = graph::cut_labels(edges.build(cameras.size()),cut);
    if (*std::max_element(labels.begin(),labels.end())+1 != parts)
        throw std::runtime_error("The camera graph could not be cut into the requested number of parts");

    std::vector<unsigned> reps(parts);
    for (std::size_t i = 0; i < cameras.size(); ++i)
        reps[labels[i]] = unsigned(i);
    const auto& projection_cameras = cameras.size() <= 64 ? candidates : reps;
    std::vector<std::vector<unsigned>> owner_seen(cameras.size(),std::vector<unsigned>(parts));
    std::vector<std::vector<std::size_t>> seeds(parts);
    std::vector<FieldPoint> field;
    const auto field_stride = std::max<std::size_t>(1,(dataset.seeds.size()+max_field_points-1)/max_field_points);
    std::vector<int> owners(dataset.seeds.size());
    std::vector<bool> label_saved(parts);
    for (std::size_t i = 0; i < dataset.seeds.size(); ++i) {
        const auto& seed = dataset.seeds[i];
        auto& seen = observations[i];
        if (seen.empty())
            seen = projected(seed,cameras,projection_cameras);
        std::array<int,max_parts> votes{};
        for (const auto id : seen)
            ++votes[labels[id]];
        unsigned closest = seen.empty() ? reps.front() : seen.front();
        float best = std::numeric_limits<float>::infinity();
        for (const auto id : seen.empty() ? reps : seen) {
            const auto d = distance(seed.point,cameras[id].center);
            if (votes[labels[id]] > votes[labels[closest]] || (votes[labels[id]] == votes[labels[closest]] && d < best)) {
                closest = id;
                best = d;
            }
        }
        const int owner = labels[closest];
        owners[i] = owner;
        seeds[owner].push_back(i);
        for (const auto id : seen)
            ++owner_seen[id][owner];

        if (i%field_stride == 0 || !label_saved[owner]) {
            Point direction{};
            const auto center = cameras[closest].center;
            const auto length = distance(seed.point,center);
            if (length > 1e-6f && std::isfinite(length))
                for (int k = 0; k < 3; ++k)
                    direction[k] = (center[k]-seed.point[k])/length;
            field.push_back({at_time(seed,.5f),direction,owner});
            label_saved[owner] = true;
        }
    }
    if (std::any_of(label_saved.begin(),label_saved.end(),[](bool saved) { return !saved; }))
        throw std::runtime_error("A camera part sees no seeds it can own. Try fewer parts.");

    if (!fs::create_directory(folder))
        throw std::runtime_error("Could not create partition folder");
    PendingPartition pending{folder,parts};
    const auto pending_plan = folder/"partition.pending";
    json::Value plan_root;
    plan_root["format"] = "partitions";
    plan_root["version"] = 1;
    plan_root["source"] = fs::absolute(manifest).generic_u8string();
    json::Array plan_parts;
    plan_parts.reserve(parts);

    for (int part = 0; part < parts; ++part) {
        std::vector<bool> enabled(cameras.size());
        unsigned core = 0, ring = 0;
        for (std::size_t c = 0; c < cameras.size(); ++c) {
            const auto total = std::accumulate(owner_seen[c].begin(),owner_seen[c].end(),0u);
            const bool borrowed = labels[c] != part && owner_seen[c][part] && owner_seen[c][part] >= options.ring_fraction*total;
            enabled[c] = labels[c] == part || borrowed;
            core += labels[c] == part;
            ring += borrowed;
        }
        auto selected = seeds[part];
        double budget = 0;
        if (options.outside_fraction > 0)
            for (std::size_t i = 0; i < dataset.seeds.size(); ++i) {
                if (owners[i] == part || std::none_of(observations[i].begin(),observations[i].end(),
                    [&](unsigned c) { return labels[c] == part; }))
                    continue;
                budget += options.outside_fraction;
                if (budget >= 1-1e-7) {
                    selected.push_back(i);
                    budget -= 1;
                }
            }
        std::sort(selected.begin(),selected.end());
        std::vector<bool> needed(dataset.views.size());
        for (const auto i : selected) {
            const Record record(dataset.seed_records[i]);
            for (const auto token : record.indices)
                needed[record.view(token)] = true;
        }

        std::vector<int> remap(dataset.views.size(),-1);
        json::Value part_doc;
        part_doc["format"] = "dataset";
        part_doc["version"] = 1;
        if (dataset.frame_interval)
            part_doc["frame_interval"] = double(dataset.frame_interval);
        int views = 0;
        std::set<const ColorLut*> saved_colors;
        json::Array view_list;
        json::Array gain_list;
        json::Array depth_block_list;
        for (std::size_t i = 0; i < dataset.views.size(); ++i) {
            const auto& view = dataset.views[i];
            if (!view.held_out && !enabled[group[i]] && !needed[i])
                continue;
            remap[i] = views++;
            auto v_json = view_json(view);
            if (view.saved_color_gain != Color{1.f,1.f,1.f} && saved_colors.insert(view.training_colors.get()).second) {
                gain_list.push_back(json::Array{
                    remap[i],
                    double(view.saved_color_gain[0]),
                    double(view.saved_color_gain[1]),
                    double(view.saved_color_gain[2])
                });
            }
            auto mask_path = view.validity_mask.empty() ? fs::path{} : fs::absolute(view.validity_mask);
            if (options.region_masks && !view.held_out) {
                const auto pixels = region_mask(view,dataset,owners,part);
                if (!pixels.empty()) {
                    mask_path = part_name(part)+"-mask-"+std::to_string(remap[i])+".png";
                    pending.masks.push_back(folder/mask_path);
                    write_validity_png(folder/mask_path,view.camera.width,view.camera.height,pixels);
                }
            }
            if (!mask_path.empty())
                v_json["mask"] = mask_path.generic_u8string();
            if (!view.depth_path.empty()) {
                if (view.depth_slice.size > 0) {
                    depth_block_list.push_back(json::Array{
                        remap[i],
                        fs::absolute(view.depth_path).generic_u8string(),
                        std::to_string(view.depth_slice.offset),
                        std::to_string(view.depth_slice.size),
                        view.depth_slice.width,
                        view.depth_slice.height
                    });
                } else {
                    v_json["depth"] = fs::absolute(view.depth_path).generic_u8string();
                }
            }
            view_list.push_back(std::move(v_json));
        }
        part_doc["views"] = std::move(view_list);
        if (!gain_list.empty())
            part_doc["camera_gains"] = std::move(gain_list);
        if (!depth_block_list.empty())
            part_doc["depth_blocks"] = std::move(depth_block_list);
        json::Array rec_list;
        rec_list.reserve(selected.size());
        for (const auto i : selected)
            rec_list.emplace_back(Record(dataset.seed_records[i]).format(remap));
        part_doc["records"] = std::move(rec_list);

        std::ofstream out(folder/(part_name(part)+".json"), std::ios::binary | std::ios::trunc);
        json::dump(out, part_doc, 2);
        out.put('\n');
        out.close();
        if (!out)
            throw std::runtime_error("Could not write partition dataset");

        json::Value p_info;
        p_info["core"] = core;
        p_info["ring"] = ring;
        p_info["owned"] = seeds[part].size();
        p_info["seeds"] = selected.size();
        p_info["views"] = views;
        plan_parts.push_back(std::move(p_info));
    }
    plan_root["parts"] = std::move(plan_parts);
    json::Array field_arr;
    field_arr.reserve(field.size());
    for (const auto& p : field) {
        field_arr.push_back(json::Array{
            int(p.label),
            double(p.point[0]), double(p.point[1]), double(p.point[2]),
            double(p.direction[0]), double(p.direction[1]), double(p.direction[2])
        });
    }
    plan_root["field"] = std::move(field_arr);
    std::ofstream plan(pending_plan, std::ios::binary | std::ios::trunc);
    json::dump(plan, plan_root, 2);
    plan.put('\n');
    plan.close();
    if (!plan)
        throw std::runtime_error("Could not write partition plan");
    fs::rename(pending_plan,folder/"partitions.json");
    pending.committed = true;
}

void merge_partitions(const fs::path& plan, const fs::path& output, const std::vector<fs::path>& models) {
    std::ifstream in(plan, std::ios::binary);
    if (!in)
        throw std::runtime_error("Invalid partition plan");
    int parts = 0;
    blitz::LabelField field = [&]() -> blitz::LabelField {
        if (json::starts_with_json(in)) {
            const auto root = json::parse_stream(in);
            if (!root.is_object() ||
                (root.find("format") && root.at("format").as_string_or() != "partitions") ||
                root.at("version").as_int_or(0) != 1)
                throw std::runtime_error("Invalid partition plan");
            const auto source = root.at("source").as_string_or();
            if (source.empty())
                throw std::runtime_error("Invalid partition source");
            const auto& p_arr = root.at("parts").as_array();
            parts = static_cast<int>(p_arr.size());
            const auto& f_arr = root.at("field").as_array();
            const std::size_t points = f_arr.size();
            if (parts < 2 || parts > max_parts || points == 0 || points > max_field_points + max_parts)
                throw std::runtime_error("Invalid partition plan");
            if (std::size_t(parts) != models.size())
                throw std::runtime_error("Provide one scene for each part in numbered order");
            for (const auto& item : p_arr) {
                const auto core = item.at("core").as_u64();
                const auto owned = item.at("owned").as_u64();
                const auto seeds = item.at("seeds").as_u64();
                const auto views = item.at("views").as_u64();
                (void)item.at("ring").as_u64();
                if (!core || !owned || seeds < owned || views < core)
                    throw std::runtime_error("Invalid partition plan counts");
            }
            std::vector<float> xyz(points * 3), directions(points * 3);
            std::vector<std::int32_t> labels(points);
            for (std::size_t i = 0; i < points; ++i) {
                const auto& row = f_arr[i].as_array();
                if (row.size() != 7)
                    throw std::runtime_error("Invalid partition field row");
                labels[i] = row[0].as_int();
                if (labels[i] < 0 || labels[i] >= parts)
                    throw std::runtime_error("Invalid partition field label");
                for (std::size_t k = 0; k < 3; ++k) {
                    xyz[3 * i + k] = static_cast<float>(row[1 + k].as_number());
                    directions[3 * i + k] = static_cast<float>(row[4 + k].as_number());
                    if (!std::isfinite(xyz[3 * i + k]) || !std::isfinite(directions[3 * i + k]))
                        throw std::runtime_error("Invalid partition field coordinate");
                }
            }
            return blitz::LabelField::build(xyz.data(), labels.data(), directions.data(), points);
        }
        std::string magic;
        int version{};
        std::size_t points{};
        if (!(in >> magic >> version >> parts >> points) || magic != "BLITZ_PARTITIONS" || version != 1 ||
            parts < 2 || parts > max_parts || points == 0 || points > max_field_points+max_parts)
            throw std::runtime_error("Invalid partition plan");
        if (std::size_t(parts) != models.size())
            throw std::runtime_error("Provide one scene for each part in numbered order");
        std::string source;
        if (!(in >> std::quoted(source)) || source.empty())
            throw std::runtime_error("Invalid partition source");
        for (int part = 0; part < parts; ++part) {
            std::size_t core, ring, owned, seeds, views;
            if (!(in >> core >> ring >> owned >> seeds >> views) || !core || !owned || seeds < owned || views < core)
                throw std::runtime_error("Invalid partition plan counts");
        }
        return read_field(in, points, parts);
    }();
    if (std::any_of(models.begin(),models.end(),[&](const auto& path) {
            std::error_code error;
            return path.lexically_normal() == output.lexically_normal() || fs::equivalent(path,output,error);
        }))
        throw std::runtime_error("Choose an output separate from the partition scenes");

    std::vector<Gaussian> merged;
    bool antialiasing = false, quantized = true, compressed = false, studio = false, epanechnikov = false;
    int sh_degree = 0;
    for (int part = 0; part < parts; ++part) {
        bool aa{}, sh{}, compression{}, projection{}, ellipsoid{};
        int part_degree{};
        const auto rows = load_scene(models[part],&aa,&sh,&compression,&projection,&part_degree,&ellipsoid);
        sh_degree = std::max(sh_degree,part_degree);
        if (part && (antialiasing != aa || studio != projection || epanechnikov != ellipsoid))
            throw std::runtime_error("Partition scenes must agree on primitive, projection and spatial antialiasing");
        antialiasing = aa;
        studio = projection;
        epanechnikov = ellipsoid;
        quantized &= sh;
        compressed |= compression;
        const auto before = merged.size();
        for (const auto& row : rows) {
            const auto& v = row.values;
            const float delta = .5f-v[time];
            if (field.label(v[x]+delta*v[vx],v[y]+delta*v[vy],v[z]+delta*v[vz]) == part)
                merged.push_back(row);
        }
        if (merged.size() == before)
            throw std::runtime_error(part_name(part)+" has no Gaussians in its partition");
    }
    save_scene(output,merged,antialiasing,quantized,compressed,studio,sh_degree,epanechnikov);
}

} // namespace blitz
