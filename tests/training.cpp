#include "training/schedule.hpp"
#include "training/session.hpp"
#include "training/checkpoint_sh.hpp"
#include "training/temporal_windows.hpp"
#include "core/temporal.hpp"
#include "core/velocity_constraints.hpp"
#include "capture/timeline.hpp"
#include "capture/dataset.hpp"
#include "capture/frame_masks.hpp"
#include "capture/livewire/livewire.hpp"
#include "reconstruction/seed_initialization.hpp"
#include "render/path.hpp"
#include "render/cameras.hpp"
#include "scene/transform.hpp"
#include "scene/model_io.hpp"
#include "reconstruction/color.hpp"
#include "core/spherical_harmonics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    static_assert(blitz::checkpoint_sh_degree(blitz::progressive_sh_flag | 4u | (1u << 7)) == 2);
    static_assert(blitz::checkpoint_sh_degree(blitz::progressive_sh_flag | 4u | (2u << 7)) == 3);
    static_assert(blitz::checkpoint_sh_degree(blitz::progressive_sh_flag | 4u) < 0);
    {
        std::vector<blitz::ColorObservation> weak;
        for (int i = 0; i < 75; ++i)
            weak.push_back({0,1,{.5f,.5f,.5f},{.49f,.49f,.49f},i%5 == 0});
        const auto fit = blitz::fit_color_gains(2,weak);
        if (fit.gains[1] != blitz::Color{1,1,1} || fit.validated != 15)
            return 83;
    }
    blitz::Gaussian directional;
    directional.values[blitz::qw] = 1.f;
    for (auto i = blitz::sh_dc+12; i < blitz::max_parameter_count; ++i)
        directional.values[i] = .01f*(i-38);
    {
        const auto folder = std::filesystem::temp_directory_path() /
            ("blitz-primitive-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(folder);
        const auto scene = folder / "epanechnikov.blitz";
        const auto packed = folder / "packed.blitz";
        blitz::save_scene(scene,{directional},false,false,false,false,3,true);
        bool primitive = false;
        const auto loaded = blitz::load_scene(scene,nullptr,nullptr,nullptr,nullptr,nullptr,&primitive);
        if (!primitive || loaded.size() != 1)
            return 84;
        blitz::repack_scene(scene,packed,std::nullopt,true);
        primitive = false;
        if (blitz::load_scene(packed,nullptr,nullptr,nullptr,nullptr,nullptr,&primitive).size() != 1 || !primitive)
            return 85;
        const auto dc = folder / "dc.blitz";
        const auto repacked = folder / "dc-packed.blitz";
        blitz::save_scene(dc,{directional},false,true,false,false,0);
        blitz::repack_scene(dc,repacked,std::nullopt,true);
        int degree = -1;
        const auto rows = blitz::load_scene(repacked,nullptr,nullptr,nullptr,nullptr,&degree);
        if (rows.size() != 1 || degree != 0 || rows[0].values[blitz::sh_dc+12] != 0.f)
            return 86;
        std::filesystem::remove_all(folder);
    }
    const auto higher_color = [](const blitz::Gaussian& row, float x, float y, float z) {
        float result = 0.f;
        blitz::higher_sh(3,x,y,z,[&](int i, float value, float, float, float) {
            result += value*row.values[blitz::sh_dc+3*i];
        });
        return result;
    };
    const auto before_rotation = higher_color(directional,.6f,.8f,0.f);
    blitz::SplatTransform({0.,0.,1.},90.,1.,{},{},3).apply(directional);
    if (std::abs(higher_color(directional,-.8f,.6f,0.f)-before_rotation) > 1e-6f)
        return 81;
    float derivative = 0.f;
    blitz::higher_sh(3,.3f,.4f,.7f,[&](int i, float, float dx, float, float) {
        derivative += dx*directional.values[blitz::sh_dc+3*i];
    });
    const float numerical = (higher_color(directional,.301f,.4f,.7f)
                            -higher_color(directional,.299f,.4f,.7f))/.002f;
    if (std::abs(derivative-numerical) > 3e-5f)
        return 82;

    using blitz::MaskShape;
    blitz::FrameMask edit;
    edit.open(64,32);
    const auto pixel = [&](int x,int y) { return edit.pixels()[y*64+x]; };
    edit.paint(MaskShape::rectangle,{{15,4},{22,10}},0.f,false);
    edit.mark_saved();
    edit.paint(MaskShape::brush,{{5.5f,6.5f},{41.5f,6.5f}},1.5f,false);
    if (pixel(35,6) || pixel(19,5) || !pixel(35,13) || !edit.dirty())
        return 51;
    edit.undo();
    if (!pixel(35,6) || pixel(19,5) || edit.dirty())
        return 52;
    edit.redo();
    edit.paint(MaskShape::ellipse,{{31,2},{42,11}},0.f,true);
    if (pixel(35,6) != 255 || pixel(20,6))
        return 53;
    edit.paint(MaskShape::polygon,{{50,16},{62,16},{50,27}},0.f,false);
    if (pixel(52,19) || !pixel(60,26))
        return 54;
    edit.undo();
    auto replacement = edit.pixels();
    replacement[0] = 0;
    edit.replace(replacement);
    if (pixel(0,0) || edit.can_redo() || !pixel(52,19))
        return 55;
    blitz::Livewire wire;
    std::vector<std::uint8_t> edge_rgb(64*32*3);
    for (int y = 0; y < 32; ++y)
        std::fill_n(edge_rgb.begin()+(y*64+32)*3,32*3,255);
    wire.build(edge_rgb.data(),64,32);
    wire.set_anchor(31,4);
    std::vector<int> edge_path;
    if (!wire.path_to(31,27,edge_path) || edge_path.size() < 48 ||
        edge_path[0] != 31 || edge_path[1] != 4 ||
        edge_path[edge_path.size()-2] != 31 || edge_path.back() != 27)
        return 56;
    for (std::size_t i = 0; i < edge_path.size(); i += 2)
        if (edge_path[i] < 29 || edge_path[i] > 34)
            return 57;
    blitz::Gaussian edited;
    auto* row = edited.values;
    row[blitz::x] = 3.f;
    row[blitz::y] = 4.f;
    row[blitz::vx] = 1.f;
    row[blitz::qw] = 2.f;
    row[blitz::time] = .4f;
    row[blitz::sh_dc] = .37f;
    row[blitz::sh_dc+9] = 1.f;
    blitz::SplatTransform({0,0,1},90,2,{10,20,0},{2,4,0}).apply(edited);
    if (std::abs(row[blitz::x]-12.f) > 1.e-6f || std::abs(row[blitz::y]-26.f) > 1.e-6f ||
        std::abs(row[blitz::vx]) > 1.e-6f || std::abs(row[blitz::vy]-2.f) > 1.e-6f ||
        std::abs(row[blitz::qw]-std::sqrt(2.f)) > 1.e-6f || std::abs(row[blitz::qz]-std::sqrt(2.f)) > 1.e-6f ||
        std::abs(row[blitz::log_scale_x]-std::log(2.f)) > 1.e-6f || row[blitz::time] != .4f ||
        row[blitz::sh_dc] != .37f || std::abs(row[blitz::sh_dc+3]-1.f) > 1.e-6f ||
        std::abs(row[blitz::sh_dc+9]) > 1.e-6f)
        return 58;
    const auto span = blitz::aligned_span({0., .1}, {1., .8}, blitz::ClipSpan{.2, .7});
    if (std::abs(blitz::timecode_seconds("00:10:00;00", 30000, 1001)-599.9994) > .001 ||
        span.start != .2 || span.end != .7)
        return 6;
    constexpr int audio_rate = 8000, shift = 257;
    std::vector<float> reference(audio_rate);
    std::uint32_t audio_rng = 1;
    for (auto& value : reference) {
        audio_rng = audio_rng*1664525u+1013904223u;
        value = float(audio_rng>>8)/8388608.f-1.f;
    }
    std::vector<float> inverted(reference.size()-shift);
    for (std::size_t i = 0; i < inverted.size(); ++i)
        inverted[i] = .2f-.4f*reference[i+shift];
    const double lag = double(shift)/audio_rate;
    const auto forward_audio = blitz::audio_offset(reference,inverted,audio_rate,.1);
    const auto reverse_audio = blitz::audio_offset(inverted,reference,audio_rate,.1);
    if (!forward_audio || !reverse_audio || std::abs(*forward_audio-lag) > 1e-8 ||
        std::abs(*reverse_audio+lag) > 1e-8 ||
        blitz::audio_offset(reference,std::vector<float>(audio_rate),audio_rate,.1)) {
        std::cerr << "FFT audio synchronization failed the offset, polarity, or silence check\n";
        return 30;
    }
    std::vector<float> motion_signal(500), delayed(500);
    for (auto& value : motion_signal) {
        audio_rng = audio_rng*1664525u+1013904223u;
        value = float(audio_rng>>16)/65535.f;
    }
    for (std::size_t i = 20; i < delayed.size(); ++i)
        delayed[i] = motion_signal[i-20];
    const auto visual = blitz::motion_offset(motion_signal,delayed,50,2.);
    if (!visual || std::abs(visual->first+.4) > .02 || visual->second < .8 ||
        blitz::motion_offset(motion_signal,std::vector<float>(500),50,2.)) {
        std::cerr << "Visual motion synchronization failed the lag or silence check: "
                  << (visual ? visual->first : 999.) << " "
                  << (visual ? visual->second : 0.) << '\n';
        return 84;
    }
    std::vector<float> wide_reference(160000), wide_candidate(160000);
    for (auto& value : wide_reference) {
        audio_rng = audio_rng*1664525u+1013904223u;
        value = float(audio_rng>>8)/8388608.f-1.f;
    }
    for (std::size_t i = 80000; i < wide_candidate.size(); ++i)
        wide_candidate[i] = wide_reference[i-80000];
    const auto wide = blitz::wide_audio_offset(wide_reference,wide_candidate,2000);
    if (!wide || std::abs(*wide+40.) > .001) {
        std::cerr << "Full-clip audio synchronization failed a 40-second offset\n";
        return 85;
    }
    blitz::Camera camera{{1,0,0,0, 0,1,0,0, 0,0,1,0}, 50,50,30,20,60,40};
    blitz::Dataset cadence;
    for (float t : {0.f,.2f,.4f})
        cadence.views.push_back({camera,t});
    auto offset_camera = camera;
    offset_camera.world_to_camera[3] = 1.f;
    for (float t : {.01f,.21f,.41f})
        cadence.views.push_back({offset_camera,t});
    cadence.views.push_back({camera,.05f,true});
    if (std::abs(blitz::training_frame_interval(cadence)-.2f) > 1e-6f)
        return 11;
    for (int i = 0; i < 3; ++i) {
        const auto filename = std::to_wstring(i)+L".png";
        cadence.views[i].image_path = std::filesystem::path(L"left")/filename;
        cadence.views[i+3].image_path = std::filesystem::path(L"right")/filename;
    }
    const blitz::TemporalWindows clock_windows(cadence,1);
    const blitz::TemporalWindows exposure_windows(cadence,1,true);
    if (clock_windows.count() != 6 || exposure_windows.count() != 3 || !exposure_windows.by_capture() ||
        exposure_windows.for_view(cadence.views[0]) != exposure_windows.for_view(cadence.views[3]) ||
        exposure_windows.for_view(cadence.views[6]) != -1 ||
        exposure_windows.at(1).start() != .2f || exposure_windows.at(1).end() != .21f)
        return 59;
    cadence.views[3].image_path = L"unnumbered.png";
    const blitz::TemporalWindows fallback_windows(cadence,1,true);
    if (fallback_windows.by_capture() || fallback_windows.count() != 6)
        return 60;
    for (auto& view : cadence.views)
        view.image_path.clear();
    cadence.frame_interval = .125f;
    if (blitz::training_frame_interval(cadence) != .125f)
        return 12;
    const float smallest_offset = blitz::minimum_training_sigma(cadence,.125f);
    cadence.views[0].image_path = L"cam0_000001.png";
    cadence.views[3].image_path = L"cam1_000001.png";
    cadence.views[4].time = .22f;
    cadence.views[1].image_path = L"cam0/000002.png";
    cadence.views[4].image_path = L"cam1/000002.png";
    cadence.views[6].image_path = L"heldout/000002.png";
    const float widest_offset = blitz::minimum_training_sigma(cadence,.125f);
    const blitz::VelocityConstraints motion{.15f,2.f,.007f,false};
    if (std::abs(smallest_offset-.01f) > 1.e-6f ||
        std::abs(widest_offset-.02f/std::sqrt(2.f*std::log(2.f))) > 1.e-6f ||
        std::abs(blitz::velocity_constraints_factor(motion,1.f/12.f,.15f)-2.f) > 1.e-6f ||
        std::abs(blitz::velocity_constraints_factor(motion,1.f/12.f,.30f)-1.f) > 1.e-6f)
        return 31;
    blitz::Dataset seeds;
    seeds.frame_interval = .02f;
    seeds.seeds = {
        {{0,0,2},{10,20,30},0,.02f},
        {{1,0,2},{10,20,30},0,.02f},
        {{0,2,2},{10,20,30},0,.02f},
        {{0,0,5},{10,20,30},0,.02f},
        {{.001f,0,2},{10,20,30},1,.02f},
    };
    const blitz::SeedInitializer initializer(seeds,true);
    const auto seed = initializer.make(0);
    const auto isolated = initializer.make(4);
    const auto fixed = blitz::SeedInitializer(seeds,false).make(0);
    const auto clamped = initializer.make(0,.06f);
    const float clamped_alpha = 1.f/(1.f+std::exp(-clamped.values[blitz::opacity_logit]));
    if (std::abs(std::exp(clamped.values[blitz::log_width])-.06f) > 1.e-6f ||
        std::abs(clamped_alpha-1.f/(3.f*2.35482005f)) > 1.e-6f ||
        clamped.values[blitz::log_scale_x] != seed.values[blitz::log_scale_x])
        return 61;
    if (std::abs(std::exp(seed.values[blitz::log_scale_x])-std::sqrt(14./3.)) > 1e-6 ||
        std::abs(1./(1.+std::exp(-seed.values[blitz::opacity_logit]))-1./2.35482005) > 1e-6 ||
        std::abs(std::exp(isolated.values[blitz::log_scale_x])-.025f) > 1e-6 ||
        fixed.values[blitz::opacity_logit] != -2.2f)
        return 14;
    // Preserve verified distant-background scales above exp(4).
    auto distant_seeds = seeds;
    distant_seeds.seeds[0].depth_scale = 100.f;
    const blitz::SeedInitializer distant_initializer(distant_seeds,true);
    if (std::abs(distant_initializer.make(0).values[blitz::log_scale_x]-std::log(100.f)) > 1.e-6f ||
        std::abs(distant_initializer.make(distant_seeds.seeds[0]).values[blitz::log_scale_x]-std::log(100.f)) > 1.e-6f)
        return 62;
    blitz::Dataset moving_seeds;
    moving_seeds.frame_interval = .1f;
    moving_seeds.seeds = {
        {{0,0,2},{10,20,30},.5f,.5f},
        {{-10,0,2},{10,20,30},0,.5f,{20,0,0}},
        {{-9.9f,0,2},{10,20,30},0,.5f,{20,0,0}},
        {{-10.1f,0,2},{10,20,30},0,.5f,{20,0,0}},
        {{1,0,2},{10,20,30},.5f,.5f},
        {{2,0,2},{10,20,30},.5f,.5f},
        {{3,0,2},{10,20,30},.5f,.5f},
    };
    const auto aligned = blitz::SeedInitializer(moving_seeds,true).make(0);
    const float aligned_scale = std::exp(aligned.values[blitz::log_scale_x]);
    if (std::abs(aligned_scale-std::sqrt(.02f/3.f)) > 1.e-4f)
        return 62;

    blitz::Dataset varied_seeds;
    varied_seeds.frame_interval = .1f;
    for (int i = 0; i < 64; ++i) {
        blitz::Seed item;
        item.point = {std::sin(float(i)*1.7f)*4.f,std::cos(float(i)*.6f)*3.f,
                      2.f+std::sin(float(i)*.3f)};
        item.time = float(i%4)*.25f;
        item.duration = .5f;
        item.velocity = {std::cos(float(i)*.4f)*3.f,std::sin(float(i)*.8f)*2.f,0.f};
        varied_seeds.seeds.push_back(item);
    }
    const blitz::SeedInitializer varied_initializer(varied_seeds,true);
    for (size_t i = 0; i < varied_seeds.seeds.size(); ++i) {
        const auto& source = varied_seeds.seeds[i];
        std::vector<double> distances;
        for (size_t j = 0; j < varied_seeds.seeds.size(); ++j) {
            if (i == j) continue;
            const auto& candidate = varied_seeds.seeds[j];
            double squared = 0.;
            for (int k = 0; k < 3; ++k) {
                const double position = double(candidate.point[k]) +
                    double(candidate.velocity[k])*(source.time-candidate.time);
                const double delta = source.point[k]-position;
                squared += delta*delta;
            }
            distances.push_back(squared);
        }
        std::sort(distances.begin(),distances.end());
        const double expected = std::sqrt((distances[0]+distances[1]+distances[2])/3.);
        const double actual = std::exp(varied_initializer.make(i).values[blitz::log_scale_x]);
        if (std::abs(actual-expected) > 2.e-5) return 63;
    }

    seeds.seeds[0].surface_normal = {1.f,0.f,0.f};
    const auto oriented = blitz::SeedInitializer(seeds,false,.25f).make(0);
    const auto& shape = oriented.values;
    const float expected = std::sqrt(.5f);
    if (std::abs(shape[blitz::qw]-expected) > 1e-6f ||
        std::abs(shape[blitz::qy]-expected) > 1e-6f ||
        std::abs(std::exp(shape[blitz::log_scale_z]-shape[blitz::log_scale_x])-.25f) > 1e-6f)
        return 28;
    blitz::View color_view;
    color_view.rgb = {0, 130, 255};
    color_view.training_colors = std::make_shared<blitz::ColorLut>(blitz::color_lookup({1.2f,.8f,1.2f}));
    const auto corrected = blitz::read_training_rgb(color_view);
    if (corrected[0] != 0 || corrected[1] >= 130 || corrected[2] != 255 ||
        blitz::read_rgb(color_view) != color_view.rgb)
        return 13;
    const auto orbit = blitz::orbit_camera(camera, 90, 0, 2);
    const auto& pose = orbit.world_to_camera;
    if (std::abs(pose[0]) > 1e-5 || std::abs(pose[2] + 1) > 1e-5 ||
        std::abs(pose[8] - 1) > 1e-5 || std::abs(pose[10]) > 1e-5 ||
        std::abs(pose[3] - 2) > 1e-5 || std::abs(pose[11] - 2) > 1e-5)
        return 8;
    const auto look = blitz::orbit_camera(camera,90,0,0);
    if (std::abs(look.world_to_camera[3]) > 1e-5 || std::abs(look.world_to_camera[11]) > 1e-5 ||
        std::abs(look.world_to_camera[8]-1) > 1e-5) return 9;
    try {
        blitz::orbit_camera(camera, 0, 0, -1);
        return 9;
    } catch (const std::invalid_argument&) {}
    const auto shifted = blitz::move_camera(orbit, .5, -.25, 1);
    if (std::abs(shifted.world_to_camera[3] - 1.5f) > 1e-5 ||
        std::abs(shifted.world_to_camera[7] - .25f) > 1e-5 ||
        std::abs(shifted.world_to_camera[11] - 1.f) > 1e-5)
        return 10;
    const std::vector<float> camera_times{0.f,.2f,.9f};
    if (blitz::camera_view_at_time(1,.01f,2,6,camera_times) != 1 ||
        blitz::camera_view_at_time(1,.3f,2,6,camera_times) != 3 ||
        blitz::camera_view_at_time(1,.82f,2,6,camera_times) != 5 ||
        blitz::camera_view_at_time(1,.82f,2,5,camera_times) != 1)
        return 130;
    std::vector<blitz::CameraSample> repeated_rig;
    for (int frame = 0; frame < 13; ++frame) {
        for (int slot = 0; slot < 32; ++slot) {
            auto rig_camera = camera;
            rig_camera.world_to_camera[3] = float(slot);
            repeated_rig.push_back({rig_camera, 0.f});
        }
    }
    if (blitz::camera_rig_size(repeated_rig) != 32)
        return 131;
    std::vector<blitz::CameraSample> moving_path;
    for (int frame = 0; frame < 400; ++frame) {
        auto path_camera = camera;
        path_camera.world_to_camera[3] = float(frame);
        moving_path.push_back({path_camera, float(frame)});
    }
    if (blitz::camera_rig_size(moving_path) != 1)
        return 132;
    const auto average_down = blitz::rig_down_axis(std::vector<blitz::Camera>{
        camera,
        blitz::roll_camera(camera, 45.0),
        blitz::roll_camera(camera, -45.0)
    });
    if (std::abs(average_down[0]) > 1e-5f ||
        std::abs(average_down[1] - 1.f) > 1e-5f ||
        std::abs(average_down[2]) > 1e-5f)
        return 133;
    auto moved = camera;
    moved.fx = 80;
    moved.world_to_camera[3] = -2;
    const auto path = blitz::sample_camera_path({{camera, 0}, {moved, 1}}, 3);
    if (path.size() != 3 || path[1].time != .5f || path[1].camera.fx != 65 ||
        path[1].camera.world_to_camera[3] != -1)
        return 7;
    blitz::Gaussian sample;
    for (int i = 0; i < blitz::parameter_count; ++i)
        sample.values[i] = .05f*(i-4);
    const blitz::Slice weights{{.4f, -.5f, .2f}, .8f};
    auto objective = [&](const blitz::Gaussian& g) {
        auto slice = blitz::slice(g, .65f);
        return slice.center[0]*weights.center[0] + slice.center[1]*weights.center[1] +
               slice.center[2]*weights.center[2] + slice.opacity*weights.opacity;
    };
    const auto gradient = blitz::slice_backward(sample, .65f, weights);
    for (int i = 0; i < blitz::parameter_count; ++i) {
        auto plus = sample;
        auto minus = sample;
        plus.values[i] += .001f;
        minus.values[i] -= .001f;
        const auto finite = (objective(plus)-objective(minus))/.002f;
        if (std::abs(finite-gradient.values[i]) > .0002f)
            return 5;
    }
    std::vector<double> spectrum(128);
    for (int i = 0; i < 128; ++i)
        spectrum[i] = i + 1;
    const blitz::Schedule schedule(30000, {spectrum});
    if (schedule.cutoff() != 22500 || schedule.at(1).divisor < 2 ||
        schedule.at(22500).divisor != 1 || !schedule.at(22500).densify ||
        schedule.at(22501).densify || !schedule.at(22501).spawn ||
        schedule.at(22502).spawn || schedule.at(22502).decay_step != 1)
        return 1;
    int previous = schedule.at(1).divisor;
    double previous_width = schedule.at(1).width;
    for (int step = 2; step <= 30000; ++step) {
        const int divisor = schedule.at(step).divisor;
        const auto width = schedule.at(step).width;
        if (divisor > previous || width < previous_width || width > 1.)
            return 2;
        previous = divisor;
        previous_width = width;
    }
    // In a 25-image set the 24-sample Studio shuffle omits image 21.
    std::vector<blitz::View> ramp_views(25);
    std::vector<const blitz::View*> ramp_inputs;
    for (auto& view : ramp_views) {
        view.camera = camera;
        view.rgb.assign(std::size_t(camera.width)*camera.height*3,100);
        ramp_inputs.push_back(&view);
    }
    auto& impulse = ramp_views[21].rgb;
    std::fill(impulse.begin(),impulse.end(),0);
    impulse[0] = 255;
    const auto spectral_ramp = blitz::Schedule::spectral(5000,ramp_inputs,false);
    const auto old_ramp = blitz::Schedule::spectral(5000,ramp_inputs,true);
    const int studio_full = spectral_ramp.first_divisor_at_most(1);
    const int old_full = old_ramp.first_divisor_at_most(1);
    if (studio_full == 1 || old_full != 1) {
        std::cerr << "Expected only the unshuffled sample to start at full resolution, got "
                  << studio_full << " and " << old_full << '\n';
        return 29;
    }
    const std::size_t expected_targets[]{100000, 493750, 775000, 943750, 1000000};
    for (int quarter = 0; quarter <= 4; ++quarter) {
        if (blitz::quadratic_population_target(100000, 1000000, quarter / 4.) != expected_targets[quarter]) {
            std::cerr << "Incorrect quadratic densification target at quarter " << quarter << '\n';
            return 1;
        }
    }
    const blitz::Schedule flat(10, {{0, 0}});
    if (schedule.at(22000).width >= 1. || schedule.at(22500).width != 1.)
        return 7;
    if (flat.at(1).divisor != 1)
        return 3;
    try {
        schedule.at(0);
        return 4;
    } catch (const std::out_of_range&) {
        std::cout << "Training schedule verified\n";
    }

    // End-to-end depth-backed motion+error spawning test (timed dataset with zero seed_matches).
    {
        const auto root = std::filesystem::temp_directory_path() / "blitz-depth-spawning-test";
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root / "depth");
        auto write_ppm = [](const std::filesystem::path& p, int w, int h,
                            std::array<std::uint8_t, 3> bg, int rx0, int ry0, int rx1, int ry1,
                            std::array<std::uint8_t, 3> fg) {
            std::ofstream out(p, std::ios::binary);
            out << "P6\n" << w << ' ' << h << "\n255\n";
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const auto& c = (x >= rx0 && x < rx1 && y >= ry0 && y < ry1) ? fg : bg;
                    out.write(reinterpret_cast<const char*>(c.data()), 3);
                }
        };
        auto write_pfm = [](const std::filesystem::path& p, int w, int h, float z) {
            std::ofstream out(p, std::ios::binary);
            out << "Pf\n" << w << ' ' << h << "\n-1.0\n";
            std::vector<float> row(w, z);
            for (int y = 0; y < h; ++y)
                out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(w * sizeof(float)));
        };
        const int w = 64, h = 64;
        for (int idx = 0; idx < 4; ++idx) {
            const bool moved = idx >= 2;
            const int cx = moved ? 32 : 16;
            write_ppm(root / ("v" + std::to_string(idx) + ".ppm"), w, h,
                      {20, 20, 20}, cx - 8, 24, cx + 8, 40, {240, 220, 60});
            write_pfm(root / "depth" / ("d" + std::to_string(idx) + ".pfm"), w, h, 2.0f);
        }
        blitz::Dataset ds;
        ds.frame_interval = 0.1f;
        const float pose0[12]{1,0,0,0, 0,1,0,0, 0,0,1,0};
        const float pose1[12]{0.98f,0,-0.199f,0.4f, 0,1,0,0, 0.199f,0,0.98f,0.04f};
        for (int idx = 0; idx < 4; ++idx) {
            blitz::View v;
            std::copy_n((idx % 2 == 0) ? pose0 : pose1, 12, v.camera.world_to_camera);
            v.camera.fx = 60.f; v.camera.fy = 60.f;
            v.camera.cx = 32.f; v.camera.cy = 32.f;
            v.camera.width = w; v.camera.height = h;
            v.time = (idx >= 2) ? 0.1f : 0.0f;
            v.image_path = root / ("v" + std::to_string(idx) + ".ppm");
            v.depth_path = root / "depth" / ("d" + std::to_string(idx) + ".pfm");
            blitz::probe_view_image(v);
            ds.views.push_back(std::move(v));
        }
        // Only seed at t=0.0, nothing at t=0.1.
        blitz::Seed s0;
        s0.point = {-0.53f, 0.f, 2.0f};
        s0.rgb = {240, 220, 60};
        s0.time = 0.0f;
        s0.duration = 0.05f;
        s0.depth_scale = 0.03f;
        s0.reconstructed_trajectory = true;
        ds.seeds.push_back(s0);

        blitz::TrainingOptions opts;
        opts.steps = 10;
        opts.cap = 16;
        opts.resolution_divisor = 1;
        opts.motion_spawning = true;
        opts.spawning_fraction = 0.8f;
        opts.sh_degree = 1;
        opts.ssim_weight = 0.f;
        opts.densify_until = 1;
        const auto out_dir = root / "out";
        std::filesystem::create_directories(out_dir);
        try {
            blitz::train(ds, out_dir, opts);
        } catch (const std::exception& e) {
            std::cerr << "Depth-backed spawning threw: " << e.what() << '\n';
            return 72;
        }
        std::ifstream min(out_dir / "metrics.json");
        const std::string mtext((std::istreambuf_iterator<char>(min)), std::istreambuf_iterator<char>());
        min.close();
        if (mtext.find("\"spawned_rows\": 0") != std::string::npos ||
            mtext.find("\"observed_endpoints\": 0") != std::string::npos ||
            mtext.find("\"qualified_pairs\": 0") != std::string::npos ||
            mtext.find("\"spawning_motion\": \"neighbor-frames\"") == std::string::npos) {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
            std::cerr << "Expected depth-backed neighbor-frame spawning to insert >0 Gaussians, got metrics:\n" << mtext << '\n';
            return 71;
        }
        // Verify strict 2% cross-view depth and mandatory support >= 2:
        // 1) Missing peer depth (z=0 in peer camera) must NOT pass as single-view depth.
        // 2) 3.5% peer depth mismatch (z=2.07 vs 2.00) must be rejected by the 2% relative-depth check.
        for (const float bad_peer_z : {0.0f, 2.11f}) {
            write_pfm(root / "depth" / "d1.pfm", w, h, bad_peer_z);
            write_pfm(root / "depth" / "d3.pfm", w, h, bad_peer_z);
            const auto bad_dir = root / (bad_peer_z == 0.0f ? "out_missing_peer" : "out_3pct_mismatch");
            std::filesystem::create_directories(bad_dir);
            blitz::train(ds, bad_dir, opts);
            std::ifstream bmin(bad_dir / "metrics.json");
            const std::string btext((std::istreambuf_iterator<char>(bmin)), std::istreambuf_iterator<char>());
            bmin.close();
            if (btext.find("\"spawned_rows\": 0") == std::string::npos) {
                std::error_code ec;
                std::filesystem::remove_all(root, ec);
                std::cerr << "Expected strict 2% multi-view verification to reject peer z=" << bad_peer_z
                          << ", got metrics:\n" << btext << '\n';
                return 73;
            }
        }
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        std::cout << "Depth-backed spawning verified\n";
    }
}
