#include "capture/dataset.hpp"
#include "core/json.hpp"
#include "capture/binary_archive.hpp"
#include "capture/frame_masks.hpp"
#include "reconstruction/initialize.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cwctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace blitz {
namespace {

std::string ppm_token(std::istream& file) {
    std::string token;
    while (file >> token) {
        if (token.front() != '#')
            return token;
        std::string ignored;
        std::getline(file, ignored);
    }
    throw std::runtime_error("Truncated PPM header");
}

int ppm_dimension(std::istream& file) {
    const auto token = ppm_token(file);
    std::size_t used = 0;
    const int value = std::stoi(token, &used);
    if (used != token.size() || value <= 0 || value > 16384)
        throw std::runtime_error("Invalid PPM dimension");
    return value;
}

std::size_t rgb_size(const View& view) {
    return std::size_t(view.camera.width)*view.camera.height*3;
}

void read_ppm_header(View& view, const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open frame " + path.string());
    if (ppm_token(file) != "P6")
        throw std::runtime_error("Expected a binary P6 PPM frame");
    view.camera.width = ppm_dimension(file);
    view.camera.height = ppm_dimension(file);
    if (ppm_token(file) != "255")
        throw std::runtime_error("Expected 8-bit RGB");
    const int separator = file.get();
    if (separator == std::char_traits<char>::eof() || !std::isspace(separator))
        throw std::runtime_error("Missing PPM header separator");
    if (separator == '\r' && file.peek() == '\n')
        file.get();
    view.rgb_offset = file.tellg();
    file.seekg(0, std::ios::end);
    if (!file || file.tellg() - view.rgb_offset < std::streamoff(rgb_size(view)))
        throw std::runtime_error("Truncated frame " + path.string());
    view.image_path = path;
}

const GUID* encoded_format(const std::filesystem::path& path) {
    auto extension = path.extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(), std::towlower);
    if (extension == L".png")
        return &GUID_ContainerFormatPng;
    if (extension == L".jpg" || extension == L".jpeg")
        return &GUID_ContainerFormatJpeg;
    return nullptr;
}

IWICImagingFactory* thread_wic_factory() {
    struct ThreadWic {
        bool release = false;
        Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
        ThreadWic() {
            const auto initialized = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            if (FAILED(initialized) && initialized != RPC_E_CHANGED_MODE)
                throw std::runtime_error("Cannot initialize image decoder");
            release = SUCCEEDED(initialized);
            if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                        IID_PPV_ARGS(&factory)))) {
                if (release)
                    CoUninitialize();
                release = false;
                throw std::runtime_error("Cannot initialize WIC imaging factory");
            }
        }
        ~ThreadWic() {
            factory.Reset();
            if (release)
                CoUninitialize();
        }
    };
    thread_local ThreadWic wic;
    return wic.factory.Get();
}

void read_encoded_frame(View& view, const std::filesystem::path& path, const GUID& expected,
                        std::vector<std::uint8_t>* pixels) {
    auto* factory = thread_wic_factory();
    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)))
        throw std::runtime_error("Cannot open image frame " + path.string());
    GUID container{};
    UINT width{}, height{};
    if (FAILED(decoder->GetContainerFormat(&container)) || !IsEqualGUID(container, expected) ||
        FAILED(frame->GetSize(&width, &height)) || width < 1 || height < 1 ||
        width > 16384 || height > 16384)
        throw std::runtime_error("Invalid image frame " + path.string());
    if (!pixels) {
        view.camera.width = int(width);
        view.camera.height = int(height);
        view.image_path = path;
        return;
    }
    if (int(width) != view.camera.width || int(height) != view.camera.height)
        throw std::runtime_error("Image dimensions changed: " + path.string());
    Microsoft::WRL::ComPtr<IWICFormatConverter> converted;
    if (FAILED(factory->CreateFormatConverter(&converted)) ||
        FAILED(converted->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,
                                     WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)))
        throw std::runtime_error("Cannot convert image frame " + path.string());
    pixels->resize(std::size_t(width)*height*3);
    if (FAILED(converted->CopyPixels(nullptr, width*3, UINT(pixels->size()), pixels->data())))
        throw std::runtime_error("Cannot decode image frame " + path.string());
}

bool valid_camera(const Camera& camera) {
    const auto& pose = camera.world_to_camera;
    if (!std::all_of(std::begin(pose), std::end(pose),
                     [](float value) { return std::isfinite(value); }) ||
        !std::isfinite(camera.fx) || !std::isfinite(camera.fy) ||
        !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
        camera.fx <= 0 || camera.fy <= 0)
        return false;
    for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b) {
            const float dot = pose[a*4]*pose[b*4] + pose[a*4+1]*pose[b*4+1] +
                              pose[a*4+2]*pose[b*4+2];
            if (std::abs(dot-(a == b ? 1.f : 0.f)) > .002f)
                return false;
        }
    const float determinant = pose[0]*(pose[5]*pose[10]-pose[6]*pose[9]) -
                              pose[1]*(pose[4]*pose[10]-pose[6]*pose[8]) +
                              pose[2]*(pose[4]*pose[9]-pose[5]*pose[8]);
    return determinant > 0;
}

bool clip_time(float time) {
    return std::isfinite(time) && time >= 0.f && time <= 1.f;
}

void read_view(Dataset& dataset, std::istream& row, const std::filesystem::path& directory,
               bool view_list, const std::filesystem::path& mask_edits) {
    std::string path;
    View view;
    int held_out;
    auto& camera = view.camera;
    row >> std::quoted(path) >> view.time >> held_out
        >> camera.fx >> camera.fy >> camera.cx >> camera.cy;
    for (float& value : camera.world_to_camera)
        row >> value;
    if (!row || path.empty() || (held_out != 0 && held_out != 1) ||
        !clip_time(view.time) || !valid_camera(camera))
        throw std::runtime_error("Invalid view calibration");
    view.held_out = held_out == 1;
    view.image_path = directory / std::filesystem::u8path(path);
    if (!view_list)
        probe_view_image(view);
    if (!view.held_out && !mask_edits.empty()) {
        const auto edit = frame_mask_path(mask_edits,view.image_path);
        if (std::filesystem::is_regular_file(edit))
            view.edit_mask = edit;
    }
    dataset.views.push_back(std::move(view));
}

void read_seed(Dataset& dataset, std::istream& row, bool trajectory) {
    Seed seed;
    int r, g, b;
    row >> seed.point[0] >> seed.point[1] >> seed.point[2] >> r >> g >> b
        >> seed.time >> seed.duration;
    if (!row || !std::all_of(seed.point.begin(), seed.point.end(),
                            [](float value) { return std::isfinite(value); }) ||
        std::min({r,g,b}) < 0 || std::max({r,g,b}) > 255 ||
        !clip_time(seed.time) || !std::isfinite(seed.duration) || seed.duration <= 0)
        throw std::runtime_error("Invalid Gaussian seed");
    seed.reconstructed_trajectory = trajectory;
    if (trajectory) {
        if (!(row >> seed.velocity[0] >> seed.velocity[1] >> seed.velocity[2]) ||
            !std::all_of(seed.velocity.begin(),seed.velocity.end(),[](float v) { return std::abs(v) <= 65504.f; }))
            throw std::runtime_error("Invalid Gaussian trajectory velocity");
        float spatial_scale = 0.f;
        if (row >> spatial_scale) {
            if (!std::isfinite(spatial_scale) || spatial_scale <= 0.f)
                throw std::runtime_error("Invalid Gaussian trajectory spatial scale");
            seed.depth_scale = spatial_scale;
        } else if (!row.eof()) {
            throw std::runtime_error("Invalid Gaussian trajectory spatial scale");
        }
    }
    seed.rgb = {std::uint8_t(r), std::uint8_t(g), std::uint8_t(b)};
    dataset.seeds.push_back(seed);
}

bool valid_pixel(const View& view, float x, float y) {
    return x >= 0 && y >= 0 && x < view.camera.width && y < view.camera.height;
}

class EditMaskSamples {
public:
    bool keeps(const View& view, float x, float y) {
        if (view.edit_mask.empty())
            return true;
        auto entry = std::find_if(cache_.begin(),cache_.end(),[&](const Entry& value) {
            return value.path == view.edit_mask;
        });
        if (entry == cache_.end()) {
            auto pixels = read_frame_mask(view,view.edit_mask);
            constexpr std::size_t budget = 64u*1024*1024;
            while (!cache_.empty() && (cache_.size() >= 24 || bytes_+pixels.size() > budget)) {
                bytes_ -= cache_.back().pixels.size();
                cache_.pop_back();
            }
            bytes_ += pixels.size();
            cache_.push_front({view.edit_mask,std::move(pixels)});
        } else {
            cache_.splice(cache_.begin(),cache_,entry);
        }
        return cache_.front().pixels[std::size_t(y)*view.camera.width+std::size_t(x)] != 0;
    }
private:
    struct Entry { std::filesystem::path path; std::vector<std::uint8_t> pixels; };
    std::list<Entry> cache_;
    std::size_t bytes_{};
};

struct MatchImage {
    std::size_t index = std::size_t(-1);
    std::vector<std::uint8_t> rgb;
};

struct ColorMatches {
    bool fit_samples = false;
    std::list<MatchImage> second_cache;
    std::vector<ColorObservation> samples;
    std::vector<std::pair<std::size_t,unsigned>> seed_sources;
    std::vector<std::pair<std::size_t,Color>> saved_gains;

    const MatchImage& second_image(std::size_t index, const View& view) {
        for (auto found = second_cache.begin(); found != second_cache.end(); ++found) {
            if (found->index == index) {
                second_cache.splice(second_cache.begin(),second_cache,found);
                return second_cache.front();
            }
        }
        second_cache.push_front({index,read_rgb(view)});
        if (second_cache.size() > 8)
            second_cache.pop_back();
        return second_cache.front();
    }
};

bool sample_match_color(const View& view, const MatchImage& image, float x, float y, Color& result) {
    x -= .5f;
    y -= .5f;
    if (x < 0.f || y < 0.f || x >= view.camera.width-1 || y >= view.camera.height-1)
        return false;
    const int i = int(x), j = int(y);
    const float fx = x-i, fy = y-j;
    const auto offset = 3*(std::size_t(j)*view.camera.width+i);
    for (int c = 0; c < 3; ++c) {
        const auto a = offset+c, b = a+3*view.camera.width;
        const float rgb = ((1-fy)*((1-fx)*image.rgb[a]+fx*image.rgb[a+3])+
                               fy*((1-fx)*image.rgb[b]+fx*image.rgb[b+3]))/255.f;
        if (rgb <= .03f || rgb >= .97f)
            return false;
        result[c] = linear_rgb(rgb);
    }
    return true;
}

bool same_camera(const Camera& a, const Camera& b) {
    return a.width == b.width && a.height == b.height && a.fx == b.fx && a.fy == b.fy &&
           a.cx == b.cx && a.cy == b.cy &&
           std::equal(std::begin(a.world_to_camera),std::end(a.world_to_camera),std::begin(b.world_to_camera));
}

struct TrackEnd {
    const View* first{};
    const View* second{};
    float x1{}, y1{}, x2{}, y2{};
};

TrackEnd read_track_end(const Dataset& dataset, std::istream& row, const View& first, const View& second, float tolerance) {
    std::size_t a, b;
    TrackEnd end;
    if (!(row >> a >> b >> end.x1 >> end.y1 >> end.x2 >> end.y2) ||
        a == b || a >= dataset.views.size() || b >= dataset.views.size())
        throw std::runtime_error("Invalid motion track endpoint");
    end.first = &dataset.views[a];
    end.second = &dataset.views[b];
    if (end.first->held_out || end.second->held_out || !same_camera(first.camera,end.first->camera) ||
        !same_camera(second.camera,end.second->camera) || std::abs(end.first->time-end.second->time) > tolerance ||
        !(std::max(first.time,second.time)+1e-5f <= std::min(end.first->time,end.second->time) ||
          std::max(end.first->time,end.second->time)+1e-5f <= std::min(first.time,second.time)) ||
        !valid_pixel(*end.first,end.x1,end.y1) || !valid_pixel(*end.second,end.x2,end.y2))
        throw std::runtime_error("Motion track needs the same synchronized training cameras at a different time");
    return end;
}

std::optional<std::array<float,3>> verify_motion(const TrackEnd& end, const std::array<float,3>& start, float at) {
    const auto point = triangulate(end.first->camera,end.x1,end.y1,end.second->camera,end.x2,end.y2);
    constexpr float maximum_error = .8f;
    if (!point || reprojection_error(end.first->camera,*point,end.x1,end.y1) > maximum_error ||
                  reprojection_error(end.second->camera,*point,end.x2,end.y2) > maximum_error)
        return {};
    const float interval = end.first->time-at;
    std::array<float,3> velocity;
    for (int axis = 0; axis < 3; ++axis) {
        velocity[axis] = ((*point)[axis]-start[axis])/interval;
        if (!std::isfinite(velocity[axis]) || std::abs(velocity[axis]) > 65504.f)
            return {};
    }
    return velocity;
}

void append_match_seed(Dataset& dataset, MatchImage& image, ColorMatches* colors, bool collect_seed_matches,
                       std::size_t a, std::size_t b, float x1, float y1, float x2, float y2,
                       const std::array<float,3>& point, const std::array<float,3>& velocity, float at, float duration, float depth_scale = 0.f) {
    const auto& first = dataset.views[a];
    const auto& second = dataset.views[b];
    auto position_at = [&](float timestamp) {
        auto value = point;
        for (int k = 0; k < 3; ++k)
            value[k] += velocity[k]*(timestamp-at);
        return value;
    };
    const float first_error = collect_seed_matches || (colors && colors->fit_samples)
        ? reprojection_error(first.camera,position_at(first.time),x1,y1) : 0.f;
    const float second_error = collect_seed_matches || (colors && colors->fit_samples)
        ? reprojection_error(second.camera,position_at(second.time),x2,y2) : 0.f;
    const auto i = (std::size_t(y1)*first.camera.width + std::size_t(x1))*3;
    if (image.index != a) {
        image.rgb = read_rgb(first);
        image.index = a;
    }
    if (collect_seed_matches && duration < .5f &&
        first_error <= 1.f && second_error <= 1.f)
        dataset.seed_matches.push_back({dataset.seeds.size(),unsigned(a),unsigned(b),x1,y1,x2,y2});
    if (colors) {
        colors->seed_sources.emplace_back(dataset.seeds.size(),unsigned(a));
        if (colors->fit_samples) {
            ColorObservation sample{unsigned(a),unsigned(b),{},{},false};
            if (first_error <= .4f && second_error <= .4f &&
                sample_match_color(first,image,x1,y1,sample.first_rgb)) {
                const auto& other = colors->second_image(b,second);
                if (sample_match_color(second,other,x2,y2,sample.second_rgb))
                    colors->samples.push_back(sample);
            }
        }
    }
    dataset.seeds.push_back({point, {image.rgb[i], image.rgb[i+1], image.rgb[i+2]},
                             at,duration,velocity,depth_scale});
}

void read_depth_seed(Dataset& dataset, std::istream& row, MatchImage& image, ColorMatches* colors,
                     bool collect_seed_matches, EditMaskSamples& masks) {
    std::size_t a{}, b{};
    float x1{}, y1{}, x2{}, y2{}, scale{}, duration{};
    std::array<float,3> point{};
    row >> a >> b >> x1 >> y1 >> x2 >> y2 >> point[0] >> point[1] >> point[2] >> scale >> duration;
    if (!row || a == b || a >= dataset.views.size() || b >= dataset.views.size() ||
        !std::isfinite(scale) || scale <= 0 || !std::isfinite(duration) || duration <= 0 ||
        !std::all_of(point.begin(),point.end(),[](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Invalid measured-depth seed");
    const auto& first = dataset.views[a];
    const auto& second = dataset.views[b];
    if (first.held_out || second.held_out ||
        std::abs(first.time-second.time) > std::max(1e-5f,dataset.frame_interval+1e-6f) ||
        !valid_pixel(first,x1,y1) || !valid_pixel(second,x2,y2))
        throw std::runtime_error("Depth seed requires simultaneous training observations");
    if (!(reprojection_error(first.camera,point,x1,y1) <= 1.f &&
          reprojection_error(second.camera,point,x2,y2) <= 1.f))
        throw std::runtime_error("Depth seed disagrees with training calibration");
    const bool kept = masks.keeps(first,x1,y1) && masks.keeps(second,x2,y2);
    const float reference = (first.time+second.time)*.5f;
    std::array<float,3> velocity{};
    row >> std::ws;
    if (row.peek() != std::char_traits<char>::eof() && row.peek() != '#' && row.peek() != 'n') {
        const auto end = read_track_end(dataset,row,first,second,std::max(1e-5f,dataset.frame_interval+1e-6f));
        const bool subframe = first.time != second.time || end.first->time != end.second->time;
        std::optional<LinearTrack> motion;
        if (subframe) {
            const auto fitted = triangulate_motion({{{&first.camera,first.time,x1,y1},
                                                     {&second.camera,second.time,x2,y2},
                                                     {&end.first->camera,end.first->time,end.x1,end.y1},
                                                     {&end.second->camera,end.second->time,end.x2,end.y2}}},reference);
            if (fitted && std::hypot(fitted->point[0]-point[0],fitted->point[1]-point[1],
                                     fitted->point[2]-point[2]) <= 2.f*scale)
                motion = fitted;
        } else if (const auto movement = verify_motion(end,point,reference)) {
            motion = LinearTrack{point,*movement};
        }
        if (motion && kept && masks.keeps(*end.first,end.x1,end.y1) && masks.keeps(*end.second,end.x2,end.y2)) {
            point = motion->point;
            velocity = motion->velocity;
            ++dataset.verified_motion_tracks;
            dataset.subframe_motion_tracks += subframe;
        }
    }
    std::array<float,3> normal{};
    row >> std::ws;
    if (row.peek() == 'n') {
        std::string kind;
        row >> kind >> normal[0] >> normal[1] >> normal[2];
        const auto length = std::hypot(normal[0],normal[1],normal[2]);
        if (!row || kind != "normal" || !(length > 1e-6f && std::isfinite(length)))
            throw std::runtime_error("Invalid measured-depth normal");
        for (auto& value : normal)
            value /= length;
        dataset.verified_depth_normals += kept;
    }
    if (!kept)
        return;
    append_match_seed(dataset,image,colors,collect_seed_matches,a,b,x1,y1,x2,y2,point,velocity,
                      reference,duration,scale);
    dataset.seeds.back().surface_normal = normal;
    ++dataset.verified_depth_seeds;
}

void read_match(Dataset& dataset, std::istream& row, MatchImage& image, ColorMatches* colors,
                bool collect_seed_matches, bool track, EditMaskSamples& masks) {
    std::size_t a, b;
    float x1, y1, x2, y2, duration;
    row >> a >> b >> x1 >> y1 >> x2 >> y2 >> duration;
    if (!row || a == b || a >= dataset.views.size() || b >= dataset.views.size() ||
        !std::isfinite(duration) || duration <= 0)
        throw std::runtime_error("Invalid match or undeclared view index");
    float tolerance = track ? std::max(1e-5f,dataset.frame_interval+1e-6f) : 1e-5f;
    row >> std::ws;
    const bool capture_clock = !track && row.peek() != std::char_traits<char>::eof() && row.peek() != '#';
    if (capture_clock && (!(row >> tolerance) || !(tolerance >= 0 && tolerance <= 1)))
        throw std::runtime_error("Invalid match time tolerance");
    const auto& first = dataset.views[a];
    const auto& second = dataset.views[b];
    if (first.held_out || second.held_out || std::abs(first.time-second.time) > tolerance ||
        !valid_pixel(first, x1, y1) || !valid_pixel(second, x2, y2))
        throw std::runtime_error("Seed match requires simultaneous training observations");
    const auto end = track ? read_track_end(dataset,row,first,second,tolerance) : TrackEnd{};
    if (!masks.keeps(first,x1,y1) || !masks.keeps(second,x2,y2))
        return;
    const bool motion_kept = track && masks.keeps(*end.first,end.x1,end.y1) && masks.keeps(*end.second,end.x2,end.y2);
    const auto at = track || capture_clock ? (first.time+second.time)*.5f : first.time;
    const bool subframe = motion_kept && (first.time != second.time || end.first->time != end.second->time);
    std::optional<LinearTrack> motion;
    if (subframe)
        motion = triangulate_motion({{{&first.camera,first.time,x1,y1},
                                      {&second.camera,second.time,x2,y2},
                                      {&end.first->camera,end.first->time,end.x1,end.y1},
                                      {&end.second->camera,end.second->time,end.x2,end.y2}}},at);
    const auto point = motion ? std::optional{motion->point} :
                                triangulate(first.camera,x1,y1,second.camera,x2,y2);
    if (point) {
        if (motion_kept && !subframe && reprojection_error(first.camera,*point,x1,y1) <= .8f &&
                                 reprojection_error(second.camera,*point,x2,y2) <= .8f)
            if (const auto velocity = verify_motion(end,*point,at))
                motion = LinearTrack{*point,*velocity};
        const auto velocity = motion ? motion->velocity : std::array<float,3>{};
        if (motion) {
            ++dataset.verified_motion_tracks;
            dataset.subframe_motion_tracks += subframe;
        }
        append_match_seed(dataset,image,colors,collect_seed_matches,a,b,x1,y1,x2,y2,*point,velocity,at,duration);
    }
}

void read_fusion(Dataset& dataset, std::istream& row, MatchImage& image, ColorMatches* colors,
                 bool collect_seed_matches, EditMaskSamples& masks) {
    float duration;
    int primary, secondary;
    if (!(row >> duration >> primary >> secondary) || !std::isfinite(duration) || duration <= 0 ||
        primary < 3 || primary > 64 || secondary < 0 || secondary > primary || secondary == 1)
        throw std::runtime_error("Invalid multi-view seed counts");
    bool kept = true;
    std::vector<FusionObservation> observations;
    std::vector<std::size_t> indices;
    observations.reserve(primary);
    indices.reserve(primary);
    float first_time = 1.f, last_time = 0.f, next_first = 1.f, next_last = 0.f;
    for (int i = 0; i < primary+secondary; ++i) {
        std::size_t index;
        float x, y;
        if (!(row >> index >> x >> y) || index >= dataset.views.size())
            throw std::runtime_error("Invalid multi-view seed observation");
        const auto& view = dataset.views[index];
        if (view.held_out || !valid_pixel(view,x,y))
            throw std::runtime_error("Multi-view seeds require valid training observations");
        kept = kept && masks.keeps(view,x,y);
        const TimedPixel pixel{&view.camera,view.time,x,y};
        const auto camera = std::find_if(observations.begin(),observations.end(),[&](const FusionObservation& o) {
            return same_camera(*o.primary.camera,view.camera);
        });
        if (i < primary) {
            if (camera != observations.end())
                throw std::runtime_error("A multi-view seed repeats a primary camera");
            observations.push_back({pixel,{}});
            indices.push_back(index);
            first_time = std::min(first_time,view.time);
            last_time = std::max(last_time,view.time);
        } else {
            if (camera == observations.end() || camera->secondary)
                throw std::runtime_error("A multi-view seed repeats or changes a temporal camera");
            camera->secondary = pixel;
            next_first = std::min(next_first,view.time);
            next_last = std::max(next_last,view.time);
        }
    }
    const float tolerance = std::max(1e-5f,dataset.frame_interval+1e-6f);
    if (last_time-first_time > tolerance ||
        (secondary && (next_last-next_first > tolerance ||
         !(last_time+1e-5f <= next_first || next_last+1e-5f <= first_time))))
        throw std::runtime_error("Multi-view seed exposures need distinct synchronized groups");
    if (!kept)
        return;
    const float time = (first_time+last_time)*.5f;
    if (const auto fused = fuse_observations(observations,time)) {
        size_t partner = 1;
        while (!(fused->inliers & (std::uint64_t(1)<<partner)))
            ++partner;
        const auto& a = observations.front().primary;
        const auto& b = observations[partner].primary;
        append_match_seed(dataset,image,colors,collect_seed_matches,indices.front(),indices[partner],
                          a.x,a.y,b.x,b.y,fused->model.point,fused->model.velocity,time,duration);
        if (fused->support >= 3) {
            ++dataset.fused_seeds;
            dataset.fused_observations += fused->support;
        }
        if (fused->moving) {
            ++dataset.verified_motion_tracks;
            dataset.subframe_motion_tracks += last_time != first_time || next_last != next_first;
        }
    }
}

void apply_saved_training_colors(Dataset& dataset, const ColorMatches& matches) {
    std::map<std::array<float,12>,std::pair<Color,std::shared_ptr<const ColorLut>>> tables;
    dataset.saved_camera_colors = true;
    for (const auto& [index,gain] : matches.saved_gains) {
        std::array<float,12> pose;
        std::copy_n(dataset.views[index].camera.world_to_camera,pose.size(),pose.begin());
        if (!tables.emplace(pose,std::make_pair(gain,std::make_shared<ColorLut>(color_lookup(gain)))).second)
            throw std::runtime_error("Expected one saved color gain per training camera");
        dataset.color_fit.gains.push_back(gain);
    }
    for (auto& view : dataset.views) {
        if (view.held_out)
            continue;
        std::array<float,12> pose;
        std::copy_n(view.camera.world_to_camera,pose.size(),pose.begin());
        if (const auto table = tables.find(pose); table != tables.end()) {
            view.saved_color_gain = table->second.first;
            view.training_colors = table->second.second;
        }
    }
    for (const auto& [seed,view] : matches.seed_sources)
        if (const auto& table = dataset.views[view].training_colors)
            for (int channel = 0; channel < 3; ++channel)
                dataset.seeds[seed].rgb[channel] = (*table)[channel][dataset.seeds[seed].rgb[channel]];
}

void calibrate_training_colors(Dataset& dataset, ColorMatches& matches) {
    if (matches.samples.empty())
        return;
    std::map<std::array<float,12>,unsigned> cameras;
    std::vector<unsigned> camera_ids(dataset.views.size());
    float first_time = 1.f;
    for (std::size_t i = 0; i < dataset.views.size(); ++i) {
        const auto& view = dataset.views[i];
        if (view.held_out)
            continue;
        std::array<float,12> pose;
        std::copy_n(view.camera.world_to_camera,pose.size(),pose.begin());
        camera_ids[i] = cameras.try_emplace(pose,unsigned(cameras.size())).first->second;
        first_time = std::min(first_time,view.time);
    }
    const float interval = training_frame_interval(dataset);
    std::size_t held = 0;
    for (auto& sample : matches.samples) {
        const float time = (dataset.views[sample.first].time+dataset.views[sample.second].time)*.5f;
        if (interval > 0.f)
            sample.validation = std::fmod(std::round((double(time)-first_time)/interval),5.) == 0.;
        sample.first = camera_ids[sample.first];
        sample.second = camera_ids[sample.second];
        held += sample.validation;
    }
    // A single synchronized still, or sparse matches at one time, can
    // be validated with disjoint surface samples from those same images.
    if (held == 0 || matches.samples.size()-held < 10)
        for (std::size_t i = 0; i < matches.samples.size(); ++i)
            matches.samples[i].validation = i%5 == 0;
    dataset.color_fit = fit_color_gains(unsigned(cameras.size()),matches.samples);
    std::vector<std::shared_ptr<const ColorLut>> tables;
    tables.reserve(cameras.size());
    for (const auto& gain : dataset.color_fit.gains)
        tables.push_back(gain == Color{1,1,1} ? nullptr : std::make_shared<ColorLut>(color_lookup(gain)));
    for (std::size_t i = 0; i < dataset.views.size(); ++i)
        if (!dataset.views[i].held_out)
            dataset.views[i].training_colors = tables[camera_ids[i]];
    for (const auto& [seed, view] : matches.seed_sources)
        if (const auto& table = dataset.views[view].training_colors)
            for (int c = 0; c < 3; ++c)
                dataset.seeds[seed].rgb[c] = (*table)[c][dataset.seeds[seed].rgb[c]];
}

} // namespace

std::vector<std::uint8_t> read_rgb(const View& view) {
    if (!view.rgb.empty())
        return view.rgb;
    if (const auto* format = encoded_format(view.image_path)) {
        auto metadata = view;
        std::vector<std::uint8_t> rgb;
        read_encoded_frame(metadata, view.image_path, *format, &rgb);
        return rgb;
    }
    std::ifstream file(view.image_path, std::ios::binary);
    std::vector<std::uint8_t> rgb(rgb_size(view));
    if (!file.seekg(view.rgb_offset) ||
        !file.read(reinterpret_cast<char*>(rgb.data()), std::streamsize(rgb.size())))
        throw std::runtime_error("Cannot read frame " + view.image_path.string());
    return rgb;
}

std::vector<std::uint8_t> read_training_rgb(const View& view) {
    auto pixels = read_rgb(view);
    if (const auto& table = view.training_colors) {
        const auto& r = (*table)[0];
        const auto& g = (*table)[1];
        const auto& b = (*table)[2];
        auto* data = pixels.data();
        const auto n = pixels.size();
        for (std::size_t i = 0; i + 2 < n; i += 3) {
            data[i] = r[data[i]];
            data[i + 1] = g[data[i + 1]];
            data[i + 2] = b[data[i + 2]];
        }
    }
    return pixels;
}

void probe_view_image(View& view) {
    const auto path = view.image_path;
    if (const auto* format = encoded_format(path))
        read_encoded_frame(view,path,*format,nullptr);
    else
        read_ppm_header(view,path);
}

std::vector<std::uint8_t> read_frame_mask(const View& view, const std::filesystem::path& path) {
    if (path.empty())
        return {};
    View mask;
    mask.image_path = path;
    probe_view_image(mask);
    if (mask.camera.width != view.camera.width || mask.camera.height != view.camera.height)
        throw std::runtime_error("Validity mask dimensions differ from the training image");
    const auto rgb = read_rgb(mask);
    std::vector<std::uint8_t> valid(rgb.size()/3);
    for (std::size_t i = 0; i < valid.size(); ++i)
        valid[i] = rgb[3*i] == 255 && rgb[3*i+1] == 255 && rgb[3*i+2] == 255;
    return valid;
}

std::vector<std::uint8_t> read_rgb_validity(const View& view) {
    auto valid = read_frame_mask(view,view.validity_mask);
    if (!view.edit_mask.empty()) {
        auto edits = read_frame_mask(view,view.edit_mask);
        if (valid.empty())
            valid = std::move(edits);
        else
            for (std::size_t i = 0; i < valid.size(); ++i)
                valid[i] &= edits[i];
    }
    if (!valid.empty() && std::none_of(valid.begin(),valid.end(),[](auto pixel) { return pixel != 0; }))
        throw std::runtime_error("RGB validity mask has no valid pixels for " + view.image_path.u8string());
    return valid;
}

std::filesystem::path::string_type captured_frame_label(const View& view) {
    auto label = view.image_path.stem().native();
    const auto prefix = label.find_last_not_of(L"0123456789");
    if (label.empty() || (prefix != label.npos && (label[prefix] != L'_' || prefix+1 == label.size())))
        return {};
    if (prefix != label.npos)
        label.erase(0,prefix+1);
    return label;
}

float training_frame_interval(const Dataset& dataset) {
    if (dataset.frame_interval > 0)
        return dataset.frame_interval;
    std::map<std::array<float, 12>, std::vector<float>> times_by_pose;
    std::vector<float> all_times;
    for (const auto& view : dataset.views) {
        if (view.held_out)
            continue;
        std::array<float, 12> pose;
        std::copy_n(view.camera.world_to_camera, pose.size(), pose.begin());
        times_by_pose[pose].push_back(view.time);
        all_times.push_back(view.time);
    }
    const auto append_intervals = [](std::vector<float>& times, std::vector<float>& intervals) {
        std::sort(times.begin(), times.end());
        for (size_t i = 1; i < times.size(); ++i)
            if (times[i] > times[i-1])
                intervals.push_back(times[i]-times[i-1]);
    };
    // Older manifests can carry subframe offsets without explicit cadence.
    // Prefer intervals within a fixed pose so offsets do not masquerade as frames.
    std::vector<float> intervals;
    for (auto& [pose, times] : times_by_pose)
        append_intervals(times, intervals);
    if (intervals.empty())
        append_intervals(all_times, intervals);
    if (intervals.empty())
        return 0.f;
    const auto middle = intervals.begin()+intervals.size()/2;
    std::nth_element(intervals.begin(), middle, intervals.end());
    return *middle;
}

static Dataset read_json_dataset(std::istream& file, const std::filesystem::path& manifest,
                                 bool require_seeds, bool color_correction, bool collect_seed_matches,
                                 bool collect_seed_records, bool view_list,
                                 const std::filesystem::path& mask_edits) {
    bool has_payload = false;
    const auto root = json::parse_stream(file, &has_payload);
    const std::uint64_t payload_base = has_payload ? static_cast<std::uint64_t>(file.tellg()) : 0ull;
    if (!root.is_object() ||
        (root.find("format") && root.at("format").as_string_or() != "dataset") ||
        root.at("version").as_int_or(0) != 1)
        throw std::runtime_error("Expected dataset JSON version 1");

    Dataset dataset;
    if (const auto* fi = root.find("frame_interval"); fi && !fi->is_null()) {
        dataset.frame_interval = static_cast<float>(fi->as_number());
        if (!(dataset.frame_interval > 0.f && dataset.frame_interval <= 1.f))
            throw std::runtime_error("Expected one frame_interval in (0, 1]");
    }

    MatchImage image;
    ColorMatches matches;
    const auto parent = manifest.parent_path();

    bool saved_color_gains = false;
    if (const auto* cg = root.find("camera_gains"); cg && cg->is_array() && !cg->as_array().empty())
        saved_color_gains = true;
    if (const auto* views_val = root.find("views"); views_val && views_val->is_array()) {
        for (const auto& v_obj : views_val->as_array()) {
            if (!v_obj.is_object())
                throw std::runtime_error("Invalid view calibration");
            if (!saved_color_gains && v_obj.find("camera_gain") && v_obj.at("camera_gain").is_array())
                saved_color_gains = true;
            const auto path = v_obj.at("image").as_string();
            View view;
            view.time = static_cast<float>(v_obj.at("time").as_number());
            const auto& ho = v_obj.at("held_out");
            if (ho.is_bool()) view.held_out = ho.as_bool();
            else {
                const int flag = ho.as_int();
                if (flag != 0 && flag != 1) throw std::runtime_error("Invalid view calibration");
                view.held_out = (flag == 1);
            }
            const auto& intr = v_obj.at("intrinsics").as_array();
            const auto& pose = v_obj.at("world_to_camera").as_array();
            if (path.empty() || intr.size() != 4 || pose.size() != 12)
                throw std::runtime_error("Invalid view calibration");
            view.camera.fx = static_cast<float>(intr[0].as_number());
            view.camera.fy = static_cast<float>(intr[1].as_number());
            view.camera.cx = static_cast<float>(intr[2].as_number());
            view.camera.cy = static_cast<float>(intr[3].as_number());
            for (std::size_t i = 0; i < 12; ++i)
                view.camera.world_to_camera[i] = static_cast<float>(pose[i].as_number());
            if (!clip_time(view.time) || !valid_camera(view.camera))
                throw std::runtime_error("Invalid view calibration");
            view.image_path = parent / std::filesystem::u8path(path);
            if (!view_list)
                probe_view_image(view);
            if (!view.held_out && !mask_edits.empty()) {
                const auto edit = frame_mask_path(mask_edits, view.image_path);
                if (std::filesystem::is_regular_file(edit))
                    view.edit_mask = edit;
            }
            if (const auto* m = v_obj.find("mask"); m && m->is_string() && !m->as_string().empty())
                view.validity_mask = parent / std::filesystem::u8path(m->as_string());
            if (const auto* d = v_obj.find("depth"); d && d->is_string() && !d->as_string().empty()) {
                if (view.held_out)
                    throw std::runtime_error("Expected one depth map per declared training view");
                view.depth_path = parent / std::filesystem::u8path(d->as_string());
            }
            const std::size_t view_idx = dataset.views.size();
            dataset.views.push_back(std::move(view));
            if (const auto* g = v_obj.find("camera_gain"); g && g->is_array()) {
                const auto& ga = g->as_array();
                if (ga.size() != 3 || dataset.views[view_idx].held_out)
                    throw std::runtime_error("Expected a training view with color gains in [0.7, 1.4]");
                Color gain{
                    static_cast<float>(ga[0].as_number()),
                    static_cast<float>(ga[1].as_number()),
                    static_cast<float>(ga[2].as_number())
                };
                if (!std::all_of(gain.begin(), gain.end(), [](float x) { return x >= .7f && x <= 1.4f; }))
                    throw std::runtime_error("Expected a training view with color gains in [0.7, 1.4]");
                matches.saved_gains.emplace_back(view_idx, gain);
            }
        }
    }

    if (const auto* cg = root.find("camera_gains"); cg && cg->is_array()) {
        for (const auto& entry : cg->as_array()) {
            const auto& arr = entry.as_array();
            if (arr.size() != 4)
                throw std::runtime_error("Expected a training view with color gains in [0.7, 1.4]");
            const std::size_t v_idx = static_cast<std::size_t>(arr[0].as_u64());
            Color gain{
                static_cast<float>(arr[1].as_number()),
                static_cast<float>(arr[2].as_number()),
                static_cast<float>(arr[3].as_number())
            };
            if (v_idx >= dataset.views.size() || dataset.views[v_idx].held_out ||
                !std::all_of(gain.begin(), gain.end(), [](float x) { return x >= .7f && x <= 1.4f; }))
                throw std::runtime_error("Expected a training view with color gains in [0.7, 1.4]");
            matches.saved_gains.emplace_back(v_idx, gain);
        }
    }

    if (const auto* masks_val = root.find("masks"); masks_val && masks_val->is_array()) {
        for (const auto& entry : masks_val->as_array()) {
            const auto& arr = entry.as_array();
            if (arr.size() != 2)
                throw std::runtime_error("Expected one validity mask per declared view");
            const std::size_t v_idx = static_cast<std::size_t>(arr[0].as_u64());
            const auto mpath = arr[1].as_string();
            if (v_idx >= dataset.views.size() || mpath.empty() || !dataset.views[v_idx].validity_mask.empty())
                throw std::runtime_error("Expected one validity mask per declared view");
            dataset.views[v_idx].validity_mask = parent / std::filesystem::u8path(mpath);
        }
    }

    if (const auto* db_val = root.find("depth_blocks"); db_val && db_val->is_array()) {
        struct ExternalDepthIndex {
            bool loaded = false;
            bool has_json_blocks = false;
            std::unordered_map<std::size_t, DepthSlice> by_view;
        };
        std::map<std::filesystem::path, ExternalDepthIndex> external_indices;
        bool warned_remapped_depth = false;

        auto load_external_index = [&](const std::filesystem::path& ext_path) -> const ExternalDepthIndex& {
            auto& cached = external_indices[ext_path];
            if (cached.loaded)
                return cached;
            cached.loaded = true;
            std::ifstream ext_file(ext_path, std::ios::binary);
            if (!ext_file || !json::starts_with_json(ext_file))
                return cached;
            bool ext_has_payload = false;
            const auto ext_root = json::parse_stream(ext_file, &ext_has_payload);
            if (!ext_root.is_object())
                return cached;
            const std::uint64_t ext_base = ext_has_payload ? static_cast<std::uint64_t>(ext_file.tellg()) : 0ull;
            if (const auto* ext_views = ext_root.find("views"); ext_views && ext_views->is_array()) {
                if (ext_views->as_array().size() != dataset.views.size()) {
                    throw std::runtime_error("External depth archive " + ext_path.u8string() +
                                             " has a different view count than " + manifest.u8string() +
                                             "; re-run Init to rebuild init.bin");
                }
            }
            const auto* ext_db = ext_root.find("depth_blocks");
            if (!ext_db || !ext_db->is_array() || !ext_has_payload)
                return cached;
            cached.has_json_blocks = true;
            cached.by_view.reserve(ext_db->as_array().size());
            for (const auto& ext_entry : ext_db->as_array()) {
                if (!ext_entry.is_array() || ext_entry.as_array().size() != 6)
                    continue;
                const auto& ea = ext_entry.as_array();
                if (!ea[1].as_string_or().empty())
                    continue;
                const std::size_t ev_idx = static_cast<std::size_t>(ea[0].as_u64());
                const std::uint64_t eraw = ea[2].as_u64();
                const std::uint64_t esize = ea[3].as_u64();
                const int ew = ea[4].as_int();
                const int eh = ea[5].as_int();
                if (esize > 0 && ew > 0 && eh > 0)
                    cached.by_view[ev_idx] = {ext_base + eraw, esize, ew, eh};
            }
            return cached;
        };

        for (const auto& entry : db_val->as_array()) {
            const auto& arr = entry.as_array();
            if (arr.size() != 6)
                throw std::runtime_error("Expected one valid depth_block per declared training view");
            const std::size_t v_idx = static_cast<std::size_t>(arr[0].as_u64());
            const auto dfile = arr[1].as_string();
            const std::uint64_t raw_offset = arr[2].as_u64();
            const std::uint64_t size = arr[3].as_u64();
            const int width = arr[4].as_int();
            const int height = arr[5].as_int();
            if (v_idx >= dataset.views.size() || !size || width < 1 || height < 1 ||
                dataset.views[v_idx].held_out || !dataset.views[v_idx].depth_path.empty())
                throw std::runtime_error("Expected one valid depth_block per declared training view");
            if (dfile.empty()) {
                if (!has_payload)
                    throw std::runtime_error("Self-contained depth_block requires binary payload");
                dataset.views[v_idx].depth_path = manifest;
                dataset.views[v_idx].depth_slice = {payload_base + raw_offset, size, width, height};
            } else {
                const auto ext_path = parent / std::filesystem::u8path(dfile);
                dataset.views[v_idx].depth_path = ext_path;
                DepthSlice resolved{raw_offset, size, width, height};
                const auto& ext_idx = load_external_index(ext_path);
                if (ext_idx.has_json_blocks) {
                    const auto it = ext_idx.by_view.find(v_idx);
                    if (it == ext_idx.by_view.end())
                        throw std::runtime_error("External depth archive " + ext_path.u8string() +
                                                 " is missing depth_block for view " + std::to_string(v_idx) +
                                                 "; re-run Init to rebuild init.bin");
                    if (!warned_remapped_depth &&
                        (it->second.offset != raw_offset || it->second.size != size ||
                         it->second.width != width || it->second.height != height)) {
                        warned_remapped_depth = true;
                        std::cerr << "Warning: " << manifest.filename().u8string()
                                  << " references older depth_block offsets in " << ext_path.filename().u8string()
                                  << "; resolved updated depth slices from " << ext_path.filename().u8string()
                                  << " (re-run Init to use updated trajectories).\n";
                    }
                    resolved = it->second;
                }
                dataset.views[v_idx].depth_slice = resolved;
            }
        }
    }

    matches.fit_samples = !view_list && color_correction && !saved_color_gains;
    const bool collect_color_seeds = !view_list && (matches.fit_samples || saved_color_gains);
    EditMaskSamples masks;

    if (!view_list) {
        if (const auto* tb_val = root.find("trajectory_blocks"); tb_val && tb_val->is_array()) {
            for (const auto& entry : tb_val->as_array()) {
                const auto& arr = entry.as_array();
                if (arr.size() != 4 || !has_payload)
                    throw std::runtime_error("Invalid trajectory_block record");
                const std::size_t static_count = static_cast<std::size_t>(arr[0].as_u64());
                const std::size_t moving_count = static_cast<std::size_t>(arr[1].as_u64());
                const std::uint64_t rel_offset = arr[2].as_u64();
                const std::uint64_t size = arr[3].as_u64();
                if (!size)
                    throw std::runtime_error("Invalid trajectory_block record");
                const auto before = dataset.seeds.size();
                read_packed_trajectory_block(manifest, payload_base + rel_offset, size,
                                             static_count, moving_count, dataset.seeds);
                if (collect_seed_records) {
                    for (std::size_t si = before; si < dataset.seeds.size(); ++si) {
                        const auto& s = dataset.seeds[si];
                        std::ostringstream rec;
                        rec << std::setprecision(9) << "trajectory "
                            << s.point[0] << ' ' << s.point[1] << ' ' << s.point[2] << ' '
                            << int(s.rgb[0]) << ' ' << int(s.rgb[1]) << ' ' << int(s.rgb[2]) << ' '
                            << s.time << ' ' << s.duration << ' '
                            << s.velocity[0] << ' ' << s.velocity[1] << ' ' << s.velocity[2];
                        if (s.depth_scale > 0.f)
                            rec << ' ' << s.depth_scale;
                        dataset.seed_records.push_back(rec.str());
                    }
                }
            }
        }

        if (const auto* recs = root.find("records"); recs && recs->is_array()) {
            unsigned rec_idx = 0;
            for (const auto& r_val : recs->as_array()) {
                ++rec_idx;
                const auto& line = r_val.as_string();
                std::istringstream row(line);
                std::string kind;
                if (!(row >> kind) || kind.front() == '#')
                    continue;
                try {
                    const auto before = dataset.seeds.size();
                    if (kind == "seed" || kind == "trajectory")
                        read_seed(dataset, row, kind == "trajectory");
                    else if (kind == "match" || kind == "track")
                        read_match(dataset, row, image, collect_color_seeds ? &matches : nullptr,
                                   collect_seed_matches, kind == "track", masks);
                    else if (kind == "depth_seed")
                        read_depth_seed(dataset, row, image, collect_color_seeds ? &matches : nullptr,
                                        collect_seed_matches, masks);
                    else if (kind == "fuse")
                        read_fusion(dataset, row, image, collect_color_seeds ? &matches : nullptr,
                                    collect_seed_matches, masks);
                    else
                        throw std::runtime_error("Unsupported JSON dataset record kind: " + kind);
                    std::string extra;
                    if (row >> extra && extra.front() != '#')
                        throw std::runtime_error("Unexpected trailing value");
                    if (collect_seed_records && dataset.seeds.size() != before)
                        dataset.seed_records.push_back(line);
                } catch (const std::exception& error) {
                    throw std::runtime_error(manifest.string() + ":record[" + std::to_string(rec_idx) + "]: " + error.what());
                }
            }
        }
    }

    if (std::none_of(dataset.views.begin(), dataset.views.end(), [](const View& view) { return !view.held_out; }))
        throw std::runtime_error("Dataset needs at least one training view");
    if (require_seeds && dataset.seeds.empty())
        throw std::runtime_error("Dataset needs one or more valid seeds");
    if (color_correction) {
        if (!matches.saved_gains.empty())
            apply_saved_training_colors(dataset, matches);
        else
            calibrate_training_colors(dataset, matches);
    } else if (collect_seed_records && !matches.saved_gains.empty()) {
        apply_saved_training_colors(dataset, matches);
    }
    return dataset;
}

static Dataset read_dataset(const std::filesystem::path& manifest, bool require_seeds, bool color_correction,
                            bool collect_seed_matches, bool collect_seed_records, bool view_list,
                            const std::filesystem::path& mask_edits) {
    std::ifstream file(manifest, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open dataset " + manifest.string());
    if (json::starts_with_json(file))
        return read_json_dataset(file, manifest, require_seeds, color_correction,
                                 collect_seed_matches, collect_seed_records, view_list, mask_edits);
    std::string magic;
    int version = 0;
    if (!(file >> magic >> version) || magic != "BLITZ_DATASET" || version != 1)
        throw std::runtime_error("Expected BLITZ_DATASET 1");
    Dataset dataset;
    MatchImage image;
    ColorMatches matches;
    bool saved_color_gains = false;
    auto trim_cr = [](std::string& s) {
        if (!s.empty() && s.back() == '\r')
            s.pop_back();
    };
    if (!view_list) {
        std::string probe_line;
        while (std::getline(file,probe_line)) {
            trim_cr(probe_line);
            if (probe_line == "# binary_payload")
                break;
            std::istringstream probe(probe_line);
            std::string kind;
            if (probe >> kind && kind == "camera_gain") { saved_color_gains = true; break; }
        }
        file.clear();
        file.seekg(0);
        file >> magic >> version;
    }
    matches.fit_samples = color_correction && !saved_color_gains;
    const bool collect_color_seeds = matches.fit_samples || saved_color_gains;
    EditMaskSamples masks;
    std::string line;
    std::getline(file, line);
    unsigned number = 1;
    while (std::getline(file, line)) {
        ++number;
        trim_cr(line);
        if (line == "# binary_payload")
            break;
        std::istringstream row(line);
        std::string kind;
        if (!(row >> kind) || kind.front() == '#')
            continue;
        try {
            const auto before = dataset.seeds.size();
            bool synthesized_records = false;
            if (kind == "view")
                read_view(dataset,row,manifest.parent_path(),view_list,mask_edits);
            else if (view_list && (kind == "seed" || kind == "trajectory" || kind == "trajectory_block" ||
                                   kind == "dense_frame" || kind == "raw_frame" || kind == "match" ||
                                   kind == "track" || kind == "depth_seed" || kind == "fuse"))
                continue;
            else if (kind == "seed" || kind == "trajectory")
                read_seed(dataset,row,kind == "trajectory");
            else if (kind == "trajectory_block") {
                std::size_t static_count{}, moving_count{};
                std::uint64_t offset{}, size{};
                if (!(row >> static_count >> moving_count >> offset >> size) || !size)
                    throw std::runtime_error("Invalid trajectory_block record");
                read_packed_trajectory_block(manifest, offset, size, static_count, moving_count, dataset.seeds);
                if (collect_seed_records) {
                    synthesized_records = true;
                    for (std::size_t si = before; si < dataset.seeds.size(); ++si) {
                        const auto& s = dataset.seeds[si];
                        std::ostringstream rec;
                        rec << std::setprecision(9) << "trajectory "
                            << s.point[0] << ' ' << s.point[1] << ' ' << s.point[2] << ' '
                            << int(s.rgb[0]) << ' ' << int(s.rgb[1]) << ' ' << int(s.rgb[2]) << ' '
                            << s.time << ' ' << s.duration << ' '
                            << s.velocity[0] << ' ' << s.velocity[1] << ' ' << s.velocity[2];
                        if (s.depth_scale > 0.f)
                            rec << ' ' << s.depth_scale;
                        dataset.seed_records.push_back(rec.str());
                    }
                }
            }
            else if (kind == "match" || kind == "track")
                read_match(dataset,row,image,collect_color_seeds ? &matches : nullptr,collect_seed_matches,kind == "track",masks);
            else if (kind == "depth_seed")
                read_depth_seed(dataset,row,image,collect_color_seeds ? &matches : nullptr,collect_seed_matches,masks);
            else if (kind == "fuse")
                read_fusion(dataset,row,image,collect_color_seeds ? &matches : nullptr,collect_seed_matches,masks);
            else if (kind == "camera_gain") {
                std::size_t view{};
                Color gain{};
                if (!(row >> view >> gain[0] >> gain[1] >> gain[2]) || view >= dataset.views.size() ||
                    dataset.views[view].held_out ||
                    !std::all_of(gain.begin(),gain.end(),[](float x) { return x >= .7f && x <= 1.4f; }))
                    throw std::runtime_error("Expected a training view with color gains in [0.7, 1.4]");
                matches.saved_gains.emplace_back(view,gain);
            } else if (kind == "mask") {
                std::size_t view{};
                std::string path;
                if (!(row >> view >> std::quoted(path)) || view >= dataset.views.size() || path.empty() ||
                    !dataset.views[view].validity_mask.empty())
                    throw std::runtime_error("Expected one validity mask per declared view");
                dataset.views[view].validity_mask = manifest.parent_path()/std::filesystem::u8path(path);
            } else if (kind == "depth") {
                std::size_t view{};
                std::string path;
                if (!(row >> view >> std::quoted(path)) || view >= dataset.views.size() || path.empty() ||
                    dataset.views[view].held_out || !dataset.views[view].depth_path.empty())
                    throw std::runtime_error("Expected one depth map per declared training view");
                dataset.views[view].depth_path = manifest.parent_path()/std::filesystem::u8path(path);
            } else if (kind == "depth_block") {
                std::size_t view{};
                std::string path;
                std::uint64_t offset{}, size{};
                int width{}, height{};
                if (!(row >> view >> std::quoted(path) >> offset >> size >> width >> height) ||
                    view >= dataset.views.size() || path.empty() || !size || width < 1 || height < 1 ||
                    dataset.views[view].held_out || !dataset.views[view].depth_path.empty())
                    throw std::runtime_error("Expected one valid depth_block per declared training view");
                dataset.views[view].depth_path = manifest.parent_path()/std::filesystem::u8path(path);
                dataset.views[view].depth_slice = {offset, size, width, height};
            } else if (kind == "frame_interval") {
                if (dataset.frame_interval || !(row >> dataset.frame_interval) ||
                    !(dataset.frame_interval > 0 && dataset.frame_interval <= 1))
                    throw std::runtime_error("Expected one frame_interval in (0, 1]");
            } else
                throw std::runtime_error("Expected view, seed, trajectory, trajectory_block, match, track, fuse, depth_seed, mask, depth, depth_block, camera_gain, or frame_interval");
            std::string extra;
            if (row >> extra && extra.front() != '#')
                throw std::runtime_error("Unexpected trailing value");
            if (collect_seed_records && !synthesized_records && dataset.seeds.size() != before)
                dataset.seed_records.push_back(line);
        } catch (const std::exception& error) {
            throw std::runtime_error(manifest.string() + ":" + std::to_string(number) + ": " + error.what());
        }
    }
    if (std::none_of(dataset.views.begin(), dataset.views.end(), [](const View& view) { return !view.held_out; }))
        throw std::runtime_error("Dataset needs at least one training view");
    if (require_seeds && dataset.seeds.empty())
        throw std::runtime_error("Dataset needs one or more valid seeds");
    if (color_correction) {
        if (!matches.saved_gains.empty())
            apply_saved_training_colors(dataset,matches);
        else
            calibrate_training_colors(dataset,matches);
    } else if (collect_seed_records && !matches.saved_gains.empty()) {
        apply_saved_training_colors(dataset,matches);
    }
    return dataset;
}

Dataset load_capture_views(const std::filesystem::path& manifest) {
    return read_dataset(manifest,false,false,false,false,true,{});
}

Dataset load_dataset(const std::filesystem::path& manifest, bool require_seeds, bool color_correction,
                     bool collect_seed_matches, bool collect_seed_records, const std::filesystem::path& mask_edits) {
    return read_dataset(manifest,require_seeds,color_correction,collect_seed_matches,collect_seed_records,false,mask_edits);
}

} // namespace blitz
