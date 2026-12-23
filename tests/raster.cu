#include <numeric>
#include "core/gaussians.hpp"
#include "cuda/raster.hpp"
#include "cuda/ray_raster.hpp"
#include "cuda/tile_culling.cuh"
#include "cuda/pruning.hpp"
#include "cuda/footprint.hpp"
#include "cuda/growth.hpp"
#include "cuda/target.hpp"
#include "cuda/buffer.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <limits>
#include <random>
#include <utility>
using namespace blitz;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        std::exit(2);
    }
}

double similarity_loss(const std::vector<float>& rgb, int width, int height,
                       const std::vector<unsigned char>* validity = nullptr) {
    const double window[] = {.26601172,.21300554,.10936069,.03599435,.00759876,.00102838};
    double score = 0;
    int centers = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (validity && !((*validity)[y*width+x]&valid_ssim))
                continue;
            ++centers;
            for (int color = 0; color < 3; ++color) {
                double mean = 0, square_mean = 0;
                for (int dy = -5; dy <= 5; ++dy) {
                    for (int dx = -5; dx <= 5; ++dx) {
                        if (x+dx < 0 || x+dx >= width || y+dy < 0 || y+dy >= height)
                            continue;
                        const auto pixel = (std::size_t(y+dy)*width+x+dx)*3+color;
                        const double weight = window[std::abs(dx)]*window[std::abs(dy)];
                        mean += weight*rgb[pixel];
                        square_mean += weight*rgb[pixel]*rgb[pixel];
                    }
                }
                // The target is black, so target moments and cross moments are all zero.
                const double denominator = (mean*mean+.0001)*(square_mean-mean*mean+.0009);
                score += .0001*.0009/denominator;
            }
        }
    }
    return centers ? 1-score/(centers*3) : 0;
}

bool check_ppisp() {
    constexpr int width = 5, height = 4, pixels = width*height*3;
    constexpr int fields = 2*ppisp_frame_parameters+ppisp_camera_parameters;
    DeviceBuffer<float> parameters(fields), parameter_gradients(fields);
    DeviceBuffer<float> rgb(pixels), corrected(pixels), upstream(pixels), rgb_gradient(pixels);
    float settings[fields]{}, colors[pixels], weights[pixels];
    settings[17] = .12f;
    for (int channel = 0; channel < 3; ++channel) {
        settings[20+5*channel] = -.18f;
        settings[33+channel*4] = std::log(std::expm1(.7f));
        settings[34+channel*4] = std::log(std::expm1(.7f));
        settings[35+channel*4] = std::log(std::expm1(.9f));
    }
    for (int i = 0; i < pixels; ++i) {
        colors[i] = .1f+.012f*i;
        weights[i] = .1f+.002f*i;
    }
    upstream.upload(weights,pixels);
    const PpispStep state{parameters.get(),parameter_gradients.get(),1,2,0,1};
    const auto objective = [&] {
        parameters.upload(settings,fields);
        rgb.upload(colors,pixels);
        check(ppisp_apply(state,rgb.get(),corrected.get(),width,height,nullptr));
        const auto result = corrected.download();
        double sum = 0.;
        for (int i = 0; i < pixels; ++i)
            sum += double(result[i])*weights[i];
        return sum;
    };
    objective();
    parameter_gradients.clear();
    check(ppisp_adjoint(state,rgb.get(),upstream.get(),rgb_gradient.get(),width,height,nullptr));
    const auto param = parameter_gradients.download();
    const auto image = rgb_gradient.download();
    const auto finite_difference = [&](float& value, float gradient) {
        const float previous = value;
        value = previous+.0002f;
        const double upper = objective();
        value = previous-.0002f;
        const double lower = objective();
        value = previous;
        const auto numeric = (upper-lower)/.0004;
        return std::isfinite(gradient) && std::abs(numeric-gradient) <= .005+.025*std::abs(numeric);
    };
    for (int i = 0; i < fields; ++i)
        if (!finite_difference(settings[i],param[i])) {
            std::fprintf(stderr,"PPISP finite difference failed at parameter %d\n",i);
            return false;
        }
    for (int i = 0; i < pixels; i += 7)
        if (!finite_difference(colors[i],image[i])) {
            std::fprintf(stderr,"PPISP finite difference failed at pixel channel %d\n",i);
            return false;
        }
    return true;
}

__global__ void compare_macro_spans(const raster_detail::Projection* projections, int count, int* failures) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count)
        return;
    const auto p = projections[i];
    const raster_detail::TileSlopes slopes(p);
    int reference = 0, visited = 0;
    bool outside = false;
    for (int y = p.ymin; y < p.ymax; ++y)
        for (int x = p.xmin; x < p.xmax; ++x)
            reference += raster_detail::tile_overlaps(p,slopes,x,y);
    raster_detail::visit_macro_spans(p,false,[&](int y,int first,int last) {
        for (int x = first; x < last; ++x) {
            outside |= !raster_detail::tile_overlaps(p,slopes,x,y);
            ++visited;
        }
    });
    if (outside || visited != reference)
        atomicAdd(failures,1);
}

bool check_macro_spans() {
    constexpr int count = 8192;
    std::mt19937 random(42);
    std::uniform_real_distribution<float> random_unit(0.f,1.f);
    std::vector<raster_detail::Projection> cases(count);
    for (auto& p : cases) {
        const float angle = 6.28f*random_unit(random);
        const float c = std::cos(angle), s = std::sin(angle);
        const float a = std::exp(-12.f+12.f*random_unit(random));
        const float b = std::exp(-12.f+12.f*random_unit(random));
        p.center_and_conic = {-120.f+660.f*random_unit(random),-120.f+660.f*random_unit(random),
                             a*c*c+b*s*s,(a-b)*c*s};
        p.inverse_yy = a*s*s+b*c*c;
        p.color_and_opacity.w = -7.98f+7.98f*random_unit(random);
        p.xmin = 0;
        p.xmax = 30;
        p.ymin = 0;
        p.ymax = 30;
    }
    DeviceBuffer<raster_detail::Projection> gpu(count);
    DeviceBuffer<int> failures(1);
    gpu.upload(cases.data(),cases.size());
    failures.clear();
    compare_macro_spans<<<(count+127)/128,128>>>(gpu.get(),count,failures.get());
    check(cudaPeekAtLastError());
    const auto mismatches = failures.download()[0];
    if (mismatches)
        std::fprintf(stderr,"Macro-tile span coverage disagreed for %d ellipses\n",mismatches);
    return mismatches == 0;
}

bool check_surface_distortion() {
    constexpr int rows = 2, size = rows*parameter_count, width = 33, height = 21;
    constexpr int channels = 3*width*height;
    constexpr float colors[] = {.25f,.75f}, angle = .48f;
    float parameters[size]{};
    for (int i = 0; i < rows; ++i) {
        parameters[rows*x+i] = i == 0 ? -.19534f : -.04293f;
        parameters[rows*y+i] = i == 0 ? -.03262f : .16916f;
        parameters[rows*z+i] = 2.f+.6f*i;
        parameters[rows*qw+i] = i ? std::cos(angle*.5f) : 1.f;
        parameters[rows*qy+i] = i ? std::sin(angle*.5f) : 0.f;
        parameters[rows*log_scale_x+i] = -1.22f;
        parameters[rows*log_scale_y+i] = -1.14f;
        parameters[rows*log_scale_z+i] = -1.3f;
        for (int color = 0; color < 3; ++color)
            parameters[rows*(sh_dc+color)+i] = (colors[i]-.5f)/.2820947918f;
    }
    const Camera camera{{1,0,0,0,0,1,0,0,0,0,1,0},24.f,25.f,16.3f,10.9f,width,height};
    DeviceBuffer<float> scene(size), target(channels), image(channels), gradient(size), loss(1);
    DeviceBuffer<unsigned char> visibility(rows);
    target.clear();
    std::vector<float> isolated[rows];
    for (int i = 0; i < rows; ++i) {
        auto& hidden = parameters[rows*opacity_logit+1-i];
        hidden = -20.f;
        scene.upload(parameters,size);
        check(raster_forward(scene.get(),rows,camera,0,image.get()));
        isolated[i] = image.download();
        hidden = 0.f;
    }
    for (const auto weights : {DistortionWeights{.8f,0},DistortionWeights{0,.8f},
                               DistortionWeights{0,0,.8f},DistortionWeights{.8f,.8f,.8f}}) {
        const auto objective = [&] {
            scene.upload(parameters,size);
            check(raster_loss_backward(scene.get(),rows,camera,0,target.get(),image.get(),gradient.get(),
                                       visibility.get(),loss.get(),nullptr,0,false,weights));
            return loss.download()[0];
        };
        const double depth_gap = std::log(2.6/2.0), rgb_gap = colors[1]-colors[0];
        const double normal_gap = 2*(1-std::cos(angle))/3;
        double expected = 0;
        for (int pixel = 0; pixel < width*height; ++pixel) {
            const double front = isolated[0][3*pixel]/colors[0], back = isolated[1][3*pixel]/colors[1]*(1-front);
            expected += front*colors[0]+back*colors[1]+
                front*back*(weights.depth*depth_gap*depth_gap+weights.rgb*rgb_gap*rgb_gap+weights.normal*normal_gap);
        }
        const auto actual = objective();
        if (std::abs(actual-expected/(width*height)) > 1.e-6) {
            std::fprintf(stderr,"Distortion forward variance mismatch: %g vs %g\n",actual,expected/(width*height));
            return false;
        }
        const auto analytical = gradient.download();
        for (const int k : {int(x),int(z),int(log_scale_x),int(opacity_logit),int(sh_dc),int(qw),int(qy)}) {
            for (int i = 0; i < rows; ++i) {
                const int index = rows*k+i;
                auto& value = parameters[index];
                const float center = value, h = .0005f;
                value = center+h;
                const double high = objective();
                value = center-h;
                const double low = objective();
                value = center;
                const double numeric = (high-low)/(2*h);
                if (std::abs(numeric-analytical[index]) > 2.e-5+.03*std::abs(numeric)) {
                    std::fprintf(stderr,"Distortion (%g,%g,%g) row %d field %d: %g vs %g\n",
                                 weights.depth,weights.rgb,weights.normal,i,k,numeric,analytical[index]);
                    return false;
                }
            }
        }
    }
    // A tied shortest axis contributes no normal vote, leaving a single valid normal.
    parameters[rows*log_scale_z+1] = parameters[rows*log_scale_x+1];
    scene.upload(parameters,size);
    float scores[2]{};
    for (int i = 0; i < 2; ++i) {
        check(raster_loss_backward(scene.get(),rows,camera,0,target.get(),image.get(),gradient.get(),
                                   visibility.get(),loss.get(),nullptr,0,false,{0,0,float(i)}));
        scores[i] = loss.download()[0];
    }
    if (std::abs(scores[0]-scores[1]) > 1.e-6f) {
        std::fprintf(stderr,"An ambiguous normal affected the loss\n");
        return false;
    }

    std::vector<float> measured(width*height,0.f);
    std::vector<unsigned char> included(width*height,valid_rgb);
    for (const int pixel : {0, 9*width+15, 10*width+16, 12*width+13})
        measured[pixel] = 3.1f;
    measured[8*width+12] = std::numeric_limits<float>::quiet_NaN();
    included[12*width+13] = 0;
    DeviceBuffer<float> depth(measured.size());
    DeviceBuffer<unsigned char> mask(included.size());
    depth.upload(measured.data(),measured.size());
    mask.upload(included.data(),included.size());
    const RgbValidity validity{mask.get(),1.f/(3*(width*height-1)),0.f};
    const auto objective = [&](DepthSupervision geometry) {
        scene.upload(parameters,size);
        check(raster_loss_backward(scene.get(),rows,camera,0,target.get(),image.get(),gradient.get(),
                                   visibility.get(),loss.get(),nullptr,0,false,{},validity,{},geometry));
        return loss.download()[0];
    };
    const float base = objective({});
    const auto rgb_gradient = gradient.download();
    double absolute_error = 0., visibility_error = 0.;
    int predicted = 0, observed = 0;
    for (int pixel = 0; pixel < width*height; ++pixel) {
        if (!(measured[pixel] > 0) || !included[pixel])
            continue;
        const double front = isolated[0][3*pixel]/colors[0], back = isolated[1][3*pixel]/colors[1]*(1-front);
        const double alpha = front+back;
        ++observed;
        visibility_error -= std::log(std::max(1.e-6,alpha));
        if (alpha > 0) {
            absolute_error += std::abs(std::log((2.*front+2.6*back)/std::max(1.e-6,alpha))-
                                       std::log(measured[pixel]));
            ++predicted;
        }
    }
    for (const auto loss_weights : {DepthSupervision{depth.get(),.4f,0.f},
                                   DepthSupervision{depth.get(),0.f,.2f},
                                   DepthSupervision{depth.get(),.4f,.2f}}) {
        const auto actual = objective(loss_weights)-base;
        const double expected = loss_weights.depth_weight*absolute_error/predicted+
                                loss_weights.visibility_weight*visibility_error/observed;
        if (std::abs(actual-expected) > 6.e-5) {
            std::fprintf(stderr,"Measured depth objective: %g vs %g\n",actual,expected);
            return false;
        }
        const auto analytical = gradient.download();
        for (const int field : {int(x),int(z),int(opacity_logit)}) {
            for (int i = 0; i < rows; ++i) {
                const int index = rows*field+i;
                auto& value = parameters[index];
                const float center = value, step = .001f;
                // Isolate the geometry adjoint from RGB's discrete alpha cutoff.
                value = center+step;
                const float high = objective(loss_weights)-objective({});
                value = center-step;
                const float low = objective(loss_weights)-objective({});
                value = center;
                const float numeric = (high-low)/(2*step);
                const float measured_adjoint = analytical[index]-rgb_gradient[index];
                if (std::abs(numeric-measured_adjoint) > .0002f+.02f*std::abs(numeric)) {
                    std::fprintf(stderr,"Measured depth (%g,%g) row %d field %d: %g vs %g\n",
                                 loss_weights.depth_weight,loss_weights.visibility_weight,i,field,numeric,measured_adjoint);
                    return false;
                }
            }
        }
    }

    // Compare to a tilted measured plane on a small patch of overlapping
    // splats. Measure the adjoint with both RGB and depth-only objectives.
    std::fill(measured.begin(),measured.end(),0.f);
    for (const int pixel : {10*width+15, 10*width+14, 10*width+16, 9*width+15, 11*width+15})
        measured[pixel] = 2.5f/(1.f+.2f*(pixel%width+.5f-camera.cx)/camera.fx);
    depth.upload(measured.data(),measured.size());
    for (int i = 0; i < rows; ++i)
        parameters[rows*opacity_logit+i] = 2.3f;
    parameters[rows*z+1] = 2.15f;
    const float normals_base = objective({});
    const auto rgb_normals_gradient = gradient.download();
    for (const bool gaussian : {false,true}) {
        const DepthSupervision normals{depth.get(),0.f,0.f,.4f,gaussian};
        const float normals_loss = objective(normals)-normals_base;
        if (!(normals_loss > 1.e-4f && std::isfinite(normals_loss))) {
            std::fprintf(stderr,"Measured normal objective produced %g on a tilted plane\n",normals_loss);
            return false;
        }
        const auto analytical_normals = gradient.download();
        float maximum_delta = 0.f;
        for (const int field : {int(x),int(z),int(opacity_logit),int(qy)}) {
            for (int i = 0; i < rows; ++i) {
                const int index = rows*field+i;
                auto& value = parameters[index];
                const float center = value, step = .0005f;
                value = center+step;
                const float high = objective(normals)-objective({});
                value = center-step;
                const float low = objective(normals)-objective({});
                value = center;
                const auto numeric = (high-low)/(2*step);
                const auto derivative = analytical_normals[index]-rgb_normals_gradient[index];
                maximum_delta = std::max(maximum_delta,std::abs(derivative));
                if (std::abs(numeric-derivative) > .002f+.03f*std::abs(numeric)) {
                    std::fprintf(stderr,"Measured normal mode %d row %d field %d: %g vs %g\n",gaussian,i,field,numeric,derivative);
                    return false;
                }
            }
        }
        if (maximum_delta < 1.e-4f)
            return false;
    }

    return true;
}

bool check_clamped_projection() {
    constexpr int width = 31, height = 37, channels = width*height*3;
    const Camera camera{{1,0,0,0,0,1,0,0,0,0,1,0},26,23,16,16,width,height,true};
    float model[parameter_count]{};
    model[x] = 2.1f;
    model[z] = 2.f;
    model[qw] = 1.f;
    for (int axis = log_scale_x; axis <= log_scale_z; ++axis)
        model[axis] = -.15f;
    DeviceBuffer<float> parameters(parameter_count), rgb(channels), target(channels);
    DeviceBuffer<float> gradient(parameter_count), loss(1);
    DeviceBuffer<unsigned char> visible(1), mask(width*height);
    // Sample pixels well inside the splat, away from its discrete alpha cutoff.
    std::vector<unsigned char> valid(width*height);
    int valid_channels = 0;
    for (int y = 13; y < 21; ++y)
        for (int x = 24; x < 30; ++x) {
            valid[y*width+x] = valid_rgb;
            valid_channels += 3;
        }
    mask.upload(valid.data(),valid.size());
    target.clear();
    parameters.upload(model,parameter_count);
    check(raster_loss_backward(parameters.get(),1,camera,0.f,target.get(),rgb.get(),gradient.get(),
                               visible.get(),loss.get(),nullptr,0.f,false,{},
                               {mask.get(),1.f/valid_channels,0.f}));
    const auto grad = gradient.download();
    const auto objective = [&] {
        parameters.upload(model,parameter_count);
        check(raster_forward(parameters.get(),1,camera,0.f,rgb.get()));
        double sum = 0;
        const auto rendered = rgb.download();
        for (int i = 0; i < channels; ++i)
            if (valid[i/3])
                sum += rendered[i];
        return sum/valid_channels;
    };
    if (!(objective() > .001))
        return false;
    for (const auto field : {x,z,log_scale_x}) {
        const float original = model[field];
        constexpr float delta = .001f;
        model[field] = original+delta;
        const double upper = objective();
        model[field] = original-delta;
        const double lower = objective();
        model[field] = original;
        const auto finite_difference = (upper-lower)/(2*delta);
        if (std::abs(grad[field]-finite_difference) > .0001+.03*std::abs(finite_difference)) {
            std::fprintf(stderr,"Clamped projection derivative %d: %.6f vs %.6f\n",
                         int(field),grad[field],finite_difference);
            return false;
        }
    }
    model[x] = 0.f;
    model[z] = .12f;
    return objective() == 0.;
}

bool check_antialiased_target() {
    Camera input{}, output{};
    input.width = 7;
    input.height = 5;
    output.width = 3;
    output.height = 2;
    unsigned char pixels[35*3];
    for (int pixel = 0; pixel < 35; ++pixel) {
        pixels[pixel*3] = static_cast<unsigned char>(pixel*7);
        pixels[pixel*3+1] = static_cast<unsigned char>((pixel*43)%256);
        pixels[pixel*3+2] = static_cast<unsigned char>((pixel%2)*255);
    }
    // torch.nn.functional.interpolate: bilinear, align_corners=False, antialias=True
    constexpr float expected[] = {
        .215686277f, .321008414f, .493506491f, .274509817f, .558876097f, .502673864f,
        .333333373f, .333129704f, .493506521f, .600000024f, .605500340f, .493506432f,
        .658823550f, .374960661f, .502673805f, .717647016f, .402495503f, .493506461f
    };
    DeviceBuffer<unsigned char> bytes(sizeof(pixels));
    DeviceBuffer<float> target(18);
    bytes.upload(pixels,sizeof(pixels));
    check(rgb_target(bytes.get(),input,target.get(),output,nullptr,true));
    const auto actual = target.download();
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i]-expected[i]) < 1.e-6f)) {
            std::fprintf(stderr,"Antialiased target channel %zu: expected %.8f, got %.8f\n",
                         i,expected[i],actual[i]);
            return false;
        }
    }
    return true;
}

bool check_gaussian_rays() {
    constexpr int count = 18, width = 3, height = 3;
    constexpr float dc = .2820947917738781f;
    std::vector<float> values(count*parameter_count);
    const auto field = [&](int parameter,int row) -> float& { return values[parameter*count+row]; };
    for (int i = 0; i < count; ++i) {
        field(z,i) = float(count+1-i); // Reverse order to exercise tile depth sorting.
        field(qw,i) = 1.f;
        field(opacity_logit,i) = std::log(1.f/3.f);
        const int color = i == 0 ? 2 : (i == 1 ? 0 : 1);
        for (int channel = 0; channel < 3; ++channel)
            field(sh_dc+channel,i) = (channel == color ? .5f : -.5f)/dc;
    }
    const Camera camera{{1,0,0,0,0,1,0,0,0,0,1,0},4,4,1.5f,1.5f,width,height};
    DeviceBuffer<float> parameters(values.size()), rgb(width*height*3);
    parameters.upload(values.data(),values.size());
    for (const auto mode : {RayRenderMode::global,RayRenderMode::hybrid}) {
        render_gaussian_rays(parameters.get(),count,camera,0.f,1,mode,rgb.get());
        const auto pixels = rgb.download();
        const auto center = (width+1)*3;
        const float remaining = std::pow(.75f,16.f);
        const float expected[]{remaining*.25f,1.f-remaining,remaining*.75f*.25f};
        for (int channel = 0; channel < 3; ++channel)
            if (!std::isfinite(pixels[center+channel]) ||
                std::abs(pixels[center+channel]-expected[channel]) > 1e-6f) {
                std::fprintf(stderr,"Ray mode %d channel %d: expected %.8f, got %.8f\n",
                             int(mode),channel,expected[channel],pixels[center+channel]);
                return false;
            }
    }
    std::vector<float> pair(2*parameter_count);
    const auto assign = [&](int p, int i, float v) { pair[p*2+i] = v; };
    for (int i = 0; i < 2; ++i) {
        assign(z,i,8.f);
        assign(qw,i,1.f);
        for (int c = 0; c < 3; ++c)
            assign(sh_dc+c,i,(c == i ? .5f : -.5f)/dc);
    }
    parameters.upload(pair.data(),pair.size());
    render_gaussian_rays(parameters.get(),2,camera,0.f,1,RayRenderMode::ellipsoid,rgb.get());
    const auto pixels = rgb.download();
    const auto center = (width+1)*3;
    return std::abs(pixels[center]-.375f) < 2e-6f &&
           std::abs(pixels[center+1]-.375f) < 2e-6f && std::abs(pixels[center+2]) < 2e-6f;
}


bool check_gaussian_ray_gradients() {
    constexpr int count = 20, width = 11, height = 9, degree = 3;
    constexpr float at = .63f;
    const Camera camera{{1,0,0,-.03f,0,1,0,.02f,0,0,1,0},12,11,5.1f,4.2f,width,height};
    std::vector<float> values(count*parameters_for_sh(degree));
    const auto set = [&](int field,int row,float value) { values[field*count+row] = value; };
    for (int row = 0; row < count; ++row) {
        set(x,row,.015f*row-.1f);
        set(y,row,.025f*(row%3)-.05f);
        set(z,row,1.7f+.11f*row);
        set(vx,row,.13f);
        set(vy,row,-.06f);
        set(vz,row,.045f);
        set(blitz::time,row,.27f);
        set(log_width,row,-.22f);
        set(log_scale_x,row,-1.55f);
        set(log_scale_y,row,-1.27f);
        set(log_scale_z,row,-1.73f);
        set(qw,row,.91f);
        set(qx,row,.18f);
        set(qy,row,-.24f);
        set(qz,row,.11f);
        set(opacity_logit,row,-1.85f+.03f*row);
        for (int field = sh_dc; field < parameters_for_sh(degree); ++field)
            set(field,row,.027f*((field+row)%11-5));
    }
    std::vector<float> upstream(width*height*3);
    const auto sample = (4*width+5)*3;
    upstream[sample] = .2f;
    upstream[sample+1] = -.3f;
    upstream[sample+2] = .5f;
    DeviceBuffer<float> parameters(values.size()), gradients(values.size()), rgb(upstream.size()),
                        image_gradient(upstream.size());
    image_gradient.upload(upstream.data(),upstream.size());
    for (const auto mode : {RayRenderMode::global,RayRenderMode::hybrid,
                            RayRenderMode::ellipsoid}) {
        const float epsilon = mode == RayRenderMode::ellipsoid ? .02f : .001f;
        for (bool aa : {false,true}) {
            const auto render = [&] {
                parameters.upload(values.data(),values.size());
                render_gaussian_rays(parameters.get(),count,camera,at,degree,mode,rgb.get(),aa);
                const auto output = rgb.download();
                return std::inner_product(output.begin(),output.end(),upstream.begin(),0.);
            };
            render();
            backward_gaussian_rays(parameters.get(),count,camera,at,degree,mode,rgb.get(),
                                   image_gradient.get(),gradients.get(),aa);
            const auto analytic = gradients.download();
            for (int row : {1,17}) {
                for (auto parameter : {int(x),int(y),int(z),int(vx),int(vy),int(vz),int(blitz::time),int(log_width),
                                       int(log_scale_x),int(log_scale_y),int(log_scale_z),int(qw),int(qx),int(qy),
                                       int(qz),int(opacity_logit),int(sh_dc),int(sh_dc)+7,int(sh_dc)+42}) {
                    const auto index = parameter*count+row;
                    const auto original = values[index];
                    values[index] = original+epsilon;
                    const auto plus = render();
                    values[index] = original-epsilon;
                    const auto minus = render();
                    values[index] = original;
                    const auto numeric = (plus-minus)/(2.*epsilon);
                    if (!std::isfinite(analytic[index]) || std::abs(numeric-analytic[index]) > 2e-5+.04*std::abs(numeric)) {
                        std::fprintf(stderr,"Ray adjoint mode %d AA %d row %d field %d: numeric %.8f, CUDA %.8f\n",
                                     int(mode),aa,row,parameter,numeric,analytic[index]);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool check_ellipsoid_core_gradients() {
    constexpr int rows = 2, degree = 1;
    const Camera camera{{1,0,0,0,0,1,0,0,0,0,1,0},4,4,1.5f,1.5f,3,3};
    std::vector<float> values(rows*parameters_for_sh(degree));
    const auto set = [&](int field,int row,float value) { values[field*rows+row] = value; };
    for (int row = 0; row < rows; ++row) {
        set(x,row,.12f*row);
        set(z,row,7.7f+.4f*row);
        set(log_scale_x,row,.08f);
        set(log_scale_y,row,-.06f);
        set(log_scale_z,row,.12f);
        set(qw,row,1.f);
        set(opacity_logit,row,-.3f);
        set(sh_dc+row,row,1.8f);
    }
    DeviceBuffer<float> parameters(values.size()), gradients(values.size()), rgb(27), upstream(27), loss(1);
    upstream.upload(std::vector<float>(27).data(),27);
    const auto evaluate = [&](float distortion,float variance) {
        parameters.upload(values.data(),values.size());
        render_gaussian_rays(parameters.get(),rows,camera,0.f,degree,RayRenderMode::ellipsoid,rgb.get());
        backward_gaussian_rays(parameters.get(),rows,camera,0.f,degree,RayRenderMode::ellipsoid,
                               rgb.get(),upstream.get(),gradients.get(),false,distortion,variance,loss.get());
        return loss.download()[0];
    };
    const std::pair<float,float> cases[]{{.1f,0.f},{0.f,.1f}};
    const std::pair<int,int> fields[]{{z,0},{log_scale_x,1},{opacity_logit,0},{sh_dc,1}};
    for (const auto weights : cases) {
        const float baseline = evaluate(weights.first,weights.second);
        if (!(baseline > 0.f && std::isfinite(baseline))) return false;
        const auto analytic = gradients.download();
        for (const auto field_row : fields) {
            const int index = field_row.first*rows+field_row.second;
            const float original = values[index], epsilon = .002f;
            values[index] = original+epsilon;
            const float plus = evaluate(weights.first,weights.second);
            values[index] = original-epsilon;
            const float minus = evaluate(weights.first,weights.second);
            values[index] = original;
            const float numeric = (plus-minus)/(2.f*epsilon);
            if (!std::isfinite(analytic[index]) ||
                std::abs(analytic[index]-numeric) > 2e-5f+.08f*std::abs(numeric)) {
                std::fprintf(stderr,"Ellipsoid core gradient field %d row %d: numeric %.8f, CUDA %.8f\n",
                             field_row.first,field_row.second,numeric,analytic[index]);
                return false;
            }
        }
    }
    return true;
}

bool check_ray_distortion_gradients() {
    const Camera camera{{1,0,0,0,0,1,0,0,0,0,1,0},18.f,18.f,1.5f,1.5f,3,3};
    constexpr int rows = 5, degree = 0;
    std::vector<float> values(rows*parameters_for_sh(degree));
    const auto set = [&](int field,int row,float value) { values[field*rows+row] = value; };
    for (int row = 0; row < rows; ++row) {
        set(x,row,.04f*(row-2));
        set(y,row,.03f*((row&1) ? 1 : -1));
        set(z,row,5.5f+.6f*row);
        set(log_scale_x,row,-.45f);
        set(log_scale_y,row,-.55f);
        set(log_scale_z,row,-.40f);
        set(qw,row,1.f);
        set(opacity_logit,row,-.2f-.1f*row);
        set(sh_dc+(row%3),row,1.4f+.2f*row);
    }
    DeviceBuffer<float> parameters(values.size()), gradients(values.size()), rgb(27), upstream(27), loss(1);
    upstream.upload(std::vector<float>(27).data(),27);
    const RayRenderMode modes[]{RayRenderMode::global,RayRenderMode::hybrid,RayRenderMode::ellipsoid};
    const std::pair<float,float> cases[]{{.5f,0.f},{0.f,.5f},{.3f,.4f}};
    const std::pair<int,int> fields[]{{z,0},{z,3},{log_scale_x,1},{opacity_logit,0},{opacity_logit,4},{sh_dc,0},{sh_dc+1,4}};
    bool failed = false;
    try {
    for (const auto mode : modes) {
        const int core_k = mode == RayRenderMode::global ? 0 : 2;
        const auto evaluate = [&](DistortionWeights dist) {
            parameters.upload(values.data(),values.size());
            render_gaussian_rays(parameters.get(),rows,camera,0.f,degree,mode,rgb.get(),false,nullptr,true,core_k);
            backward_gaussian_rays(parameters.get(),rows,camera,0.f,degree,mode,
                                   rgb.get(),upstream.get(),gradients.get(),false,0.f,0.f,loss.get(),core_k,dist);
            return loss.download()[0];
        };
        for (const auto w : cases) {
            const DistortionWeights dist{w.first,w.second,0.f};
            const float baseline = evaluate(dist);
            if (!(baseline > 0.f && std::isfinite(baseline))) {
                std::fprintf(stderr,"Ray distortion baseline failed for mode %d (%.6f)\n",int(mode),baseline);
                return false;
            }
            const auto analytic = gradients.download();
            for (const auto field_row : fields) {
                const int index = field_row.first*rows+field_row.second;
                const float original = values[index], epsilon = .004f;
                values[index] = original+epsilon;
                const float plus = evaluate(dist);
                values[index] = original-epsilon;
                const float minus = evaluate(dist);
                values[index] = original;
                const float numeric = (plus-minus)/(2.f*epsilon);
                if (!std::isfinite(analytic[index]) ||
                    std::abs(analytic[index]-numeric) > 2e-5f+.08f*std::abs(numeric)) {
                    std::fprintf(stderr,"Ray distortion mode %d (%.1f,%.1f) field %d row %d: numeric %.8f, CUDA %.8f (base=%.6f)\n",
                                 int(mode),w.first,w.second,field_row.first,field_row.second,numeric,analytic[index],baseline);
                    failed = true;
                }
            }
        }
    }
    } catch (const std::exception& e) {
        std::fprintf(stderr,"Ray distortion exception: %s\n",e.what());
        return false;
    }
    return !failed;
}

int main() {
    if (!check_gaussian_ray_gradients())
        return 31;
    if (!check_ellipsoid_core_gradients())
        return 32;
    if (!check_ray_distortion_gradients())
        return 33;
    if (!check_gaussian_rays()) {
        std::fprintf(stderr,"Gaussian ray compositing failed\n");
        return 18;
    }
    if (!check_antialiased_target())
        return 30;
    if (!check_clamped_projection())
        return 29;
    if (!check_surface_distortion())
        return 26;
    if (!check_macro_spans())
        return 25;
    if (!check_ppisp())
        return 24;
    constexpr int count = 2, n = count*parameter_count, width = 31, height = 37, pixels = width*height*3;
    float p[n]{};
    auto set = [&](int id,int k,float v) { p[k*count+id] = v; };
    for (int i=0; i<count; ++i) {
        set(i,x,.15f+.1f*i); set(i,y,.12f-.1f*i); set(i,z,2.1f+.35f*i);
        set(i,vx,.22f); set(i,vy,-.16f); set(i,vz,.06f);
        set(i,blitz::time,.25f); set(i,log_width,-.2f); set(i,opacity_logit,.3f);
        set(i,log_scale_x,-1.89f); set(i,log_scale_y,-1.42f); set(i,log_scale_z,-1.7f);
        set(i,qw,.8f); set(i,qx,.25f); set(i,qy,.11f); set(i,qz,-.17f);
        for(int j=0; j<12; ++j) set(i,sh_dc+j,float(j-4)*.04f);
    }
    Camera c{{1,0,0,0,0,1,0,0,0,0,1,0},26,23,16,16,width,height};
    float *device_p,*device_image,*device_target,*device_gradient,*device_loss;
    unsigned char* device_visibility;
    check(cudaMalloc(&device_p,sizeof(p)));
    check(cudaMalloc(&device_image,pixels*sizeof(float)));
    check(cudaMalloc(&device_target,pixels*sizeof(float)));
    check(cudaMalloc(&device_gradient,sizeof(p)));
    check(cudaMalloc(&device_loss,sizeof(float)));
    check(cudaMalloc(&device_visibility,count));
    check(cudaMemset(device_target,0,pixels*sizeof(float)));
    auto upload = [&] { check(cudaMemcpy(device_p,p,sizeof(p),cudaMemcpyHostToDevice)); };
    std::vector<float> host(pixels);
    auto render = [&](bool filter = false) {
        upload();
        check(raster_forward(device_p,count,c,.55f,device_image,nullptr,filter));
        check(cudaMemcpy(host.data(),device_image,pixels*sizeof(float),cudaMemcpyDeviceToHost));
        double sum = 0;
        for (float channel : host)
            sum += channel;
        return sum/pixels;
    };
    {
        upload();
        check(raster_loss_backward(device_p,count,c,.55f,device_target,device_image,
                                   device_gradient,device_visibility,device_loss));
        float gradients[n];
        check(cudaMemcpy(gradients,device_gradient,sizeof(gradients),cudaMemcpyDeviceToHost));
        DeviceBuffer<PruningSensitivity> scores(count);
        scores.clear();
        check(raster_pruning_sensitivity(device_p,count,c,.55f,device_image,scores.get(),{},false));
        const auto result = scores.download();
        for (int i = 0; i < count; ++i) {
            float peak = 0, squared = 0;
            for (const int field : {int(sh_dc),int(sh_dc)+1,int(sh_dc)+2,int(opacity_logit)}) {
                const float factor = field == opacity_logit ? 1.f : 1.f/.2820947918f;
                const float value = gradients[field*count+i]*pixels*factor;
                peak = std::max(peak,std::abs(value));
                squared += value*value;
            }
            if (result[i].views != 1 || std::abs(result[i].contribution-peak) > .002f*peak ||
                std::abs(result[i].squared-squared) > .002f*squared) {
                std::fprintf(stderr,"Sensitivity sweep differs from the full backward pass\n");
                return 27;
            }
        }
        DeviceBuffer<unsigned char> masked(width*height);
        masked.clear();
        check(raster_pruning_sensitivity(device_p,count,c,.55f,device_image,scores.get(),{masked.get()},false));
        const auto masked_result = scores.download();
        for (int i = 0; i < count; ++i)
            if (masked_result[i].views != result[i].views ||
                masked_result[i].contribution != result[i].contribution ||
                masked_result[i].squared != result[i].squared)
                return 28;
    }
    {
        constexpr unsigned all = std::numeric_limits<unsigned>::max();
        const auto with_dropout = [&](SparseDropout dropout) {
            upload();
            check(raster_loss_backward(device_p,count,c,.55f,device_target,device_image,
                                       device_gradient,device_visibility,device_loss,nullptr,.2f,false,{}, {},dropout));
            check(cudaMemcpy(host.data(),device_image,pixels*sizeof(float),cudaMemcpyDeviceToHost));
            std::vector<float> gradient(n);
            check(cudaMemcpy(gradient.data(),device_gradient,sizeof(p),cudaMemcpyDeviceToHost));
            return gradient;
        };
        const auto directional = with_dropout({});
        const auto full_image = host;
        const auto dc_gradient = with_dropout({0,all,7,1.f});
        const auto dc_image = host;
        const auto original_sh = std::vector<float>(p+(sh_dc+3)*count,p+n);
        std::fill(p+(sh_dc+3)*count,p+n,0.f);
        const auto reference = with_dropout({});
        std::copy(original_sh.begin(),original_sh.end(),p+(sh_dc+3)*count);
        if (full_image == dc_image || host != dc_image)
            return 27;
        for (int i = 0; i < n; ++i) {
            const float expected = i < (sh_dc+3)*count ? reference[i] : 0.f;
            if (std::abs(dc_gradient[i]-expected) > 1e-5f)
                return 28;
        }
        if (std::all_of(directional.begin()+(sh_dc+3)*count,directional.end(),[](float g) { return g == 0.f; }))
            return 29;
        const auto hidden = with_dropout({all,0,7,2.f});
        if (std::any_of(host.begin(),host.end(),[](float x) { return x != 0.f; }) ||
            std::any_of(hidden.begin(),hidden.end(),[](float g) { return g != 0.f; }))
            return 30;
        with_dropout({0,0,7,1.25f});
        const auto compensated = host;
        std::array<float,count> saved{};
        for (int i = 0; i < count; ++i) {
            saved[i] = p[opacity_logit*count+i];
            const float alpha = 1.25f/(1.f+std::exp(-saved[i]));
            set(i,opacity_logit,std::log(alpha/(1.f-alpha)));
        }
        with_dropout({});
        for (int i = 0; i < count; ++i)
            set(i,opacity_logit,saved[i]);
        for (int i = 0; i < pixels; ++i)
            if (std::abs(host[i]-compensated[i]) > 2e-6f)
                return 31;
    }
    struct LossCase { float weight; bool filtered; };
    for (const auto loss_case : {LossCase{0.f,false}, LossCase{.2f,false},
                                       LossCase{0.f,true}, LossCase{.2f,true}}) {
        const float weight = loss_case.weight;
        const bool filtered = loss_case.filtered;
        const auto render_l1 = render(filtered);
        auto objective = [&] {
            upload();
            check(raster_loss_backward(device_p,count,c,.55f,device_target,device_image,
                                       device_gradient,device_visibility,device_loss,nullptr,weight,filtered));
            float score;
            check(cudaMemcpy(&score,device_loss,sizeof(float),cudaMemcpyDeviceToHost));
            return score;
        };
        const auto reference = objective();
        const auto expected = (1-weight)*render_l1 + weight*similarity_loss(host,c.width,c.height);
        if (!std::isfinite(reference) || std::abs(expected-reference)>1e-6)
            return 3;
        float gradient[n];
        check(cudaMemcpy(gradient,device_gradient,sizeof(gradient),cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            const float old = p[i];
            p[i] = old+.0001f;
            const double positive_l1 = render(filtered);
            const double a = (1-weight)*positive_l1 + weight*similarity_loss(host,c.width,c.height);
            p[i] = old-.0001f;
            const double negative_l1 = render(filtered);
            const double b = (1-weight)*negative_l1 + weight*similarity_loss(host,c.width,c.height);
            p[i] = old;
            const double numeric = (a-b)/.0002;
            if (!std::isfinite(gradient[i]) || std::abs(numeric-gradient[i]) > 1e-5+.03*std::abs(numeric)) {
                std::fprintf(stderr,"weight %g filtered %d grad %d numerical %g analytical %g\n",
                             weight,filtered,i,numeric,gradient[i]);
                return 4;
            }
        }
    }
    {
        std::vector<unsigned char> flags(width*height);
        std::vector<float> target(pixels);
        constexpr int valid_width = 19;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto id = y*width+x;
                if (x < valid_width)
                    flags[id] |= valid_rgb;
                else
                    target[3*id] = target[3*id+1] = target[3*id+2] = .9f;
                if (x >= 5 && x < valid_width-5 && y >= 5 && y < height-5)
                    flags[id] |= valid_ssim;
            }
        }
        check(cudaMemcpy(device_target,target.data(),pixels*sizeof(float),cudaMemcpyHostToDevice));
        DeviceBuffer<unsigned char> validity_pixels(flags.size());
        validity_pixels.upload(flags.data(),flags.size());
        const RgbValidity validity{validity_pixels.get(),1.f/(3*valid_width*height),
                                  1.f/(3*(valid_width-10)*(height-10))};
        for (float mix : {0.f,.2f}) {
            auto expected = [&] {
                render();
                double l1 = 0.;
                for (int y = 0; y < height; ++y)
                    for (int x = 0; x < 3*valid_width; ++x)
                        l1 += std::abs(host[y*width*3+x]);
                return (1-mix)*l1*validity.inverse_rgb + mix*similarity_loss(host,width,height,&flags);
            };
            const auto cpu = expected();
            check(raster_loss_backward(device_p,count,c,.55f,device_target,device_image,device_gradient,
                                       device_visibility,device_loss,nullptr,mix,false,{},validity));
            float gpu, derivative;
            check(cudaMemcpy(&gpu,device_loss,sizeof(gpu),cudaMemcpyDeviceToHost));
            constexpr int parameter = x*count;
            check(cudaMemcpy(&derivative,device_gradient+parameter,sizeof(derivative),cudaMemcpyDeviceToHost));
            const auto old = p[parameter];
            p[parameter] = old+.0001f;
            const auto upper = expected();
            p[parameter] = old-.0001f;
            const auto lower = expected();
            p[parameter] = old;
            const auto numerical = (upper-lower)/.0002;
            if (std::abs(cpu-gpu) > 2e-6 || std::abs(numerical-derivative) > 2e-5+.03*std::abs(numerical)) {
                std::fprintf(stderr,"Masked loss or gradient mismatch: weight %g loss %g/%g gradient %g/%g\n",
                             mix,gpu,cpu,derivative,numerical);
                return 27;
            }
        }
    }
    // Exact reconstruction should have zero loss.
    render();
    check(cudaMemcpy(device_target,device_image,pixels*sizeof(float),cudaMemcpyDeviceToDevice));
    check(raster_loss_backward(device_p,count,c,.55f,device_target,device_image,
                               device_gradient,device_visibility,device_loss,nullptr,.2f));
    float exact_loss;
    check(cudaMemcpy(&exact_loss,device_loss,sizeof(float),cudaMemcpyDeviceToHost));
    if (std::abs(exact_loss)>1e-6)
        return 5;
    std::vector<unsigned char> bytes(pixels);
    std::vector<float> values(pixels);
    for (int i = 0; i < pixels; ++i) {
        bytes[i] = static_cast<unsigned char>((i*19)%251);
        values[i] = float(bytes[i])*(1.f/255.f);
    }
    DeviceBuffer<unsigned char> byte_target(pixels);
    byte_target.upload(bytes.data(),bytes.size());
    check(cudaMemcpy(device_target,values.data(),pixels*sizeof(float),cudaMemcpyHostToDevice));
    DeviceBuffer<float> fused(n), first(n), second(n), fused_first(n), fused_second(n);
    DeviceBuffer<float> rates(parameter_count);
    DeviceBuffer<unsigned> seen(count), fused_seen(count);
    const std::vector<float> rate(parameter_count, .001f);
    rates.upload(rate.data(), rate.size());
    fused.upload(p,n);
    upload();
    first.clear(); second.clear(); fused_first.clear(); fused_second.clear();
    seen.clear(); fused_seen.clear();
    const AdamState separate{device_p, device_gradient, first.get(), second.get(), seen.get()};
    const AdamState integrated{fused.get(), nullptr, fused_first.get(), fused_second.get(), fused_seen.get()};
    for (float timestamp : {.55f, .25f, .75f}) {
        check(raster_loss_backward(device_p,count,c,timestamp,device_target,device_image,
                                   device_gradient,device_visibility,device_loss,nullptr,.2f));
        check(adam_step(separate,device_visibility,rates.get(),count,nullptr));
        check(raster_train(integrated,rates.get(),count,c,timestamp,nullptr,device_image,
                           nullptr,timestamp == .75f ? nullptr : device_loss,nullptr,.2f,false,
                           GradientOutput::full,nullptr,TrainingSubmit::synchronous,{}, {},byte_target.get()));
        float updated[n];
        check(cudaMemcpy(updated,device_p,sizeof(updated),cudaMemcpyDeviceToHost));
        const auto actual = fused.download();
        for (int i = 0; i < n; ++i)
            if (!std::isfinite(actual[i]) || std::abs(updated[i]-actual[i]) > 2e-6f) {
                std::fprintf(stderr,"Fused Adam mismatch at parameter %d\n",i);
                return 6;
            }
        if (seen.download() != fused_seen.download())
            return 7;
    }
    check(cudaMemset(device_target,0,pixels*sizeof(float)));
    {
        DeviceBuffer<unsigned> directional_steps(count);
        directional_steps.clear();
        fused.upload(p,n);
        fused_first.clear();
        fused_second.clear();
        fused_seen.clear();
        auto delayed = integrated;
        delayed.sh_observations = directional_steps.get();
        delayed.directional_sh = false;
        for (int iteration = 0; iteration < 3; ++iteration)
            check(raster_train(delayed,rates.get(),count,c,.55f,device_target,device_image,
                               nullptr,nullptr,nullptr,.2f));
        auto values = fused.download();
        if (!std::equal(values.begin()+(sh_dc+3)*count,values.end(),p+(sh_dc+3)*count) ||
            directional_steps.download() != std::vector<unsigned>{0,0} ||
            fused_seen.download() != std::vector<unsigned>{3,3})
            return 30;
        delayed.directional_sh = true;
        check(raster_train(delayed,rates.get(),count,c,.55f,device_target,device_image,
                           nullptr,nullptr,nullptr,.2f));
        values = fused.download();
        if (directional_steps.download() != std::vector<unsigned>{1,1} ||
            fused_seen.download() != std::vector<unsigned>{4,4} ||
            std::abs(std::abs(values[(sh_dc+3)*count]-p[(sh_dc+3)*count])-.001f) > 2.e-6f)
            return 31;
    }
    {
        constexpr int geometry_fields = sh_dc*count;
        constexpr int appearance_fields = n-geometry_fields;
        std::vector<unsigned short> half(appearance_fields);
        std::vector<float> rounded(p,p+n);
        for (int i = geometry_fields; i < n; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits,&rounded[i],sizeof(bits));
            half[i-geometry_fields] = static_cast<unsigned short>(bits>>16);
            bits &= 0xffff0000u;
            std::memcpy(&rounded[i],&bits,sizeof(bits));
        }
        DeviceBuffer<float> geometry(geometry_fields), image(pixels), gradient(n);
        DeviceBuffer<unsigned short> appearance(appearance_fields);
        geometry.upload(rounded.data(),geometry_fields);
        appearance.upload(half.data(),appearance_fields);
        fused.upload(rounded.data(),n);
        check(raster_forward(fused.get(),count,c,.55f,device_image,nullptr,true));
        check(raster_forward(geometry.get(),count,c,.55f,image.get(),nullptr,true,appearance.get()));
        check(cudaMemcpy(host.data(),device_image,pixels*sizeof(float),cudaMemcpyDeviceToHost));
        if (image.download() != host) {
            std::fprintf(stderr,"BF16 projection differs from the same coefficients in FP32 storage\n");
            return 22;
        }
        auto compact = separate;
        compact.value = geometry.get();
        compact.bf16_sh = appearance.get();
        first.clear(); second.clear(); seen.clear();
        fused_first.clear(); fused_second.clear(); fused_seen.clear();
        check(raster_train(integrated,rates.get(),count,c,.55f,device_target,device_image,
                           device_gradient,nullptr,nullptr,.2f,true));
        check(raster_train(compact,rates.get(),count,c,.55f,device_target,image.get(),
                           gradient.get(),nullptr,nullptr,.2f,true));
        float baseline[n];
        check(cudaMemcpy(baseline,device_gradient,sizeof(baseline),cudaMemcpyDeviceToHost));
        const auto actual = gradient.download();
        for (int i = 0; i < n; ++i)
            if (!std::isfinite(actual[i]) || std::abs(actual[i]-baseline[i]) > 2e-6f) {
                std::fprintf(stderr,"BF16 pullback differs at parameter %d\n",i);
                return 23;
            }
    }
    {
        auto bounded = integrated;
        bounded.minimum_log_width = -.2f;
        fused.upload(p,n);
        fused_first.clear(); fused_second.clear(); fused_seen.clear();
        check(raster_train(bounded,rates.get(),count,c,.55f,device_target,device_image,
                           nullptr,nullptr,nullptr,.2f));
        const auto widths = fused.download();
        if (widths[log_width*count] != -.2f || widths[log_width*count+1] != -.2f ||
            fused_seen.download() != std::vector<unsigned>(count,1))
            return 12;
    }
    {
        // Put the blue splat first in memory but behind the red one. The
        // broad-depth case exceeds a 32-bit combined depth-and-tile key.
        const Camera wide{{1,0,0,0,0,1,0,0,0,0,1,0},120,120,960.5f,540.5f,1920,1080};
        DeviceBuffer<float> scene(n), image(size_t(wide.width)*wide.height*3);
        std::vector<float> rows(n);
        constexpr float sh = .5f/.2820947918f;
        rows[qw*count] = rows[qw*count+1] = 1;
        rows[sh_dc*count] = -sh;
        rows[sh_dc*count+1] = sh;
        rows[(sh_dc+1)*count] = rows[(sh_dc+1)*count+1] = -sh;
        rows[(sh_dc+2)*count] = sh;
        rows[(sh_dc+2)*count+1] = -sh;
        rows[z*count+1] = 2.f;
        for (const float farther : {std::nextafter(2.f,3.f),200.f,1e12f}) {
            rows[z*count] = farther;
            scene.upload(rows.data(),rows.size());
            check(raster_forward(scene.get(),count,wide,0.f,image.get()));
            float center[3]{};
            const auto index = (size_t(540)*wide.width+960)*3;
            check(cudaMemcpy(center,image.get()+index,sizeof(center),cudaMemcpyDeviceToHost));
            if (std::abs(center[0]-.5f) > 1e-5f || std::abs(center[1]) > 1e-5f ||
                std::abs(center[2]-.25f) > 1e-5f)
                return 8;
        }
        // A far point widens the depth key. The close-depth run uses the heap
        // refinement path, including an equal-depth pair in the second draw.
        constexpr int layers = 18;
        std::vector<float> stack(parameter_count*layers);
        for (int layer = 0; layer < layers; ++layer) {
            stack[z*layers+layer] = std::nextafter(2.f,3.f);
            stack[qw*layers+layer] = 1.f;
            stack[sh_dc*layers+layer] = -sh;
            stack[(sh_dc+1)*layers+layer] = -sh;
            stack[(sh_dc+2)*layers+layer] = sh;
        }
        stack[z*layers+layers-1] = 200.f;
        stack[z*layers+layers-2] = 2.f;
        stack[sh_dc*layers+layers-2] = sh;
        stack[(sh_dc+2)*layers+layers-2] = -sh;
        DeviceBuffer<float> grouped(stack.size());
        for (float expected : {.5f, .25f}) {
            grouped.upload(stack.data(),stack.size());
            check(raster_forward(grouped.get(),layers,wide,0.f,image.get()));
            float red{};
            const auto index = (size_t(540)*wide.width+960)*3;
            check(cudaMemcpy(&red,image.get()+index,sizeof(red),cudaMemcpyDeviceToHost));
            if (std::abs(red-expected) > 1e-5f) {
                std::fprintf(stderr,"Packed depth refinement changed compositing order\n");
                return 9;
            }
            stack[z*layers] = 2.f;
        }
    }
    {
        constexpr size_t before = 3, after = 5;
        const unsigned reset = 1;
        const std::vector<unsigned> counters{3,4,5};
        DeviceBuffer<unsigned> old_count(before), new_count(after), recycled(1);
        old_count.upload(counters.data(),counters.size());
        recycled.upload(&reset,1);
        for (bool packed : {false,true}) {
            DeviceBuffer<float> old_first(packed ? 0 : before*parameter_count);
            DeviceBuffer<float> old_second(packed ? 0 : before*parameter_count);
            DeviceBuffer<float> new_first(packed ? 0 : after*parameter_count);
            DeviceBuffer<float> new_second(packed ? 0 : after*parameter_count);
            DeviceBuffer<unsigned> old_packed(packed ? before*parameter_count : 0);
            DeviceBuffer<unsigned> new_packed(packed ? after*parameter_count : 0);
            const AdamState old_state{nullptr,nullptr,old_first.get(),old_second.get(),old_count.get(),old_packed.get()};
            const AdamState new_state{nullptr,nullptr,new_first.get(),new_second.get(),new_count.get(),new_packed.get()};
            auto upload = [&](auto& buffer, auto base) {
                std::vector<decltype(base)> values(before*parameter_count);
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = base+decltype(base)(i);
                buffer.upload(values.data(),values.size());
            };
            auto retained = [&](const auto& buffer, auto base) {
                const auto values = buffer.download();
                for (size_t field = 0; field < parameter_count; ++field) {
                    for (size_t row = 0; row < after; ++row) {
                        const auto expected = row >= before || row == reset
                            ? decltype(base)(0) : base+decltype(base)(field*before+row);
                        if (values[field*after+row] != expected)
                            return false;
                    }
                }
                return true;
            };
            new_count.clear();
            if (packed) {
                upload(old_packed,1u);
                new_packed.clear();
            } else {
                upload(old_first,1.f);
                upload(old_second,2.f);
                new_first.clear();
                new_second.clear();
            }
            check(grow_adam_state(old_state,before,new_state,after,recycled.get(),1));
            if (new_count.download() != std::vector<unsigned>{3,0,5,0,0} ||
                (packed ? !retained(new_packed,1u) : !retained(new_first,1.f) || !retained(new_second,2.f))) {
                std::fprintf(stderr,"Population growth lost or reused optimizer state\n");
                return 10;
            }
        }
    }
    {
        constexpr size_t count = 2;
        std::vector<float> gradients(count*parameter_count, 1.f);
        DeviceBuffer<float> values(gradients.size()), gradient(gradients.size());
        DeviceBuffer<float> first(gradients.size()), second(gradients.size()), rates(parameter_count);
        DeviceBuffer<unsigned> observations(count);
        DeviceBuffer<ObservationActivity> activity(count);
        DeviceBuffer<unsigned char> visible(count);
        const unsigned char selection[] = {1,0};
        std::array<float,parameter_count> rate;
        rate.fill(.01f);
        gradient.upload(gradients.data(),gradients.size());
        visible.upload(selection,count);
        rates.upload(rate.data(),rate.size());
        values.clear();
        first.clear();
        second.clear();
        observations.clear();
        activity.clear();
        AdamState state{values.get(),gradient.get(),first.get(),second.get(),observations.get()};
        state.activity = activity.get();
        state.iteration = 1;
        state.activity_bias = .01f;
        check(adam_step(state,visible.get(),rates.get(),count,nullptr));
        const auto initial = values.download();
        state.iteration = 10;
        state.activity_bias = float(1-std::pow(.99,10));
        check(adam_step(state,visible.get(),rates.get(),count,nullptr));
        const auto updated = values.download();
        const auto clocks = activity.download();
        const auto expected_rate = float(.01*(1+std::pow(.99,9)));
        const auto expected_step = .01f*std::sqrt(state.activity_bias/expected_rate);
        if (observations.download() != std::vector<unsigned>{2,0} ||
            clocks[0].last_iteration != 10 || std::abs(clocks[0].rate-expected_rate) > 1e-6f ||
            clocks[1].last_iteration != 0 || clocks[1].rate != 0.f ||
            std::abs(initial[x*count]-updated[x*count]-expected_step) > 1e-6f ||
            std::abs(initial[sh_dc*count]-updated[sh_dc*count]-expected_step) > 1e-6f ||
            std::abs(initial[(sh_dc+3)*count]-updated[(sh_dc+3)*count]-.01f) > 1e-6f) {
            std::fprintf(stderr,"Observation-rate scaling differed from the dense EMA reference\n");
            return 10;
        }
    }
    {
        constexpr size_t count = 6;
        std::vector<float> fields(count*parameter_count, 0.f);
        auto field = [&](Parameter parameter, size_t row) -> float& { return fields[parameter*count+row]; };
        for (size_t row = 0; row < count; ++row) {
            field(z,row) = 2.f;
            field(log_width,row) = std::log(.05f);
            for (auto axis : {log_scale_x,log_scale_y,log_scale_z})
                field(axis,row) = std::log(.05f);
            field(qw,row) = 1.f;
        }
        field(z,1) = .1f;                         // Support covers a training camera.
        field(z,2) = .1f;
        field(blitz::time,2) = .8f;                      // Camera was absent during its support.
        field(vz,3) = -10.f; field(blitz::time,3) = .05f;
        field(z,3) = 1.f;                         // Near the camera during its motion.
        field(qw,4) = 0.f;                         // Degenerate rotation.
        field(opacity_logit,5) = -20.f;            // Faint.
        const TrainingCameraPosition camera_position{0,0,0,0,.15f};
        DeviceBuffer<TrainingCameraPosition> cameras(1);
        DeviceBuffer<float> parameters(fields.size());
        DeviceBuffer<unsigned char> reasons(count);
        cameras.upload(&camera_position,1);
        parameters.upload(fields.data(),fields.size());
        check(classify_pruning(parameters.get(),count,-5.3f,cameras.get(),1,reasons.get()));
        if (reasons.download() != std::vector<unsigned char>{
                keep_row,near_camera,keep_row,near_camera,faint_or_degenerate,faint_or_degenerate}) {
            std::fprintf(stderr,"Pruning classified the wrong spatial or temporal support\n");
            return 11;
        }
        DeviceBuffer<unsigned> retired(2);
        check(retire_after_growth(parameters.get(),count,-5.3f,retired.get()));
        const auto result = parameters.download();
        if (retired.download() != std::vector<unsigned>{2,2} ||
            result[opacity_logit*count+4] != retired_opacity_logit ||
            result[opacity_logit*count+5] != retired_opacity_logit ||
            result[opacity_logit*count+1] != 0.f || result[opacity_logit*count+3] != 0.f)
            return 36;
        check(retire_after_growth(parameters.get(),count,-5.3f,retired.get()));
        if (retired.download() != std::vector<unsigned>{0,2})
            return 37;
    }
    {
        constexpr size_t rows = 4;
        std::vector<float> fields(rows*parameter_count,0.f);
        auto field = [&](Parameter parameter, size_t row) -> float& { return fields[parameter*rows+row]; };
        for (size_t row = 0; row < rows; ++row) {
            field(z,row) = 2.f;
            field(vz,row) = -1.f;
            for (auto axis : {log_scale_x,log_scale_y,log_scale_z})
                field(axis,row) = -10.f;
        }
        field(x,1) = -3.f;
        field(vx,1) = 6.f;                       // Inside only between actual captures.
        field(z,2) = .001f;                      // Never reaches the near plane.
        field(log_width,3) = std::log(.01f);      // The second capture is outside temporal support.
        const FootprintCamera group{{{1,0,0,0,0,1,0,0,0,0,1,0},20,20,8,8,16,16},0,2};
        const float frames[] = {0.f,1.f};
        DeviceBuffer<FootprintCamera> cameras(1);
        DeviceBuffer<float> timestamps(2), parameters(fields.size()), floors(rows);
        cameras.upload(&group,1);
        timestamps.upload(frames,2);
        parameters.upload(fields.data(),fields.size());
        check(refresh_spatial_floor(parameters.get(),rows,cameras.get(),1,timestamps.get(),floors.get()));
        const auto minimum = floors.download();
        const auto actual = parameters.download();
        const float expected = std::log(.05f/std::sqrt(2.f*std::log(255.f)));
        if (minimum[0] < expected || minimum[0] > expected+.005f ||
            std::isfinite(minimum[1]) || std::isfinite(minimum[2]) ||
            std::abs(minimum[3]-minimum[0]-std::log(2.f)) > .005f)
            return 13;
        for (auto axis : {log_scale_x,log_scale_y,log_scale_z})
            if (actual[axis*rows] != minimum[0] || actual[axis*rows+1] != -10.f)
                return 14;
    }
    {
        const ScreenGradient gradients[] = {
            {1.e35f,1}, {1.e30f,4}, {0.f,1}, {1.e-20f,7}, {-2.f,0},
            {std::numeric_limits<float>::quiet_NaN(),1}, {std::numeric_limits<float>::infinity(),1},
        };
        const std::vector<unsigned char> reasons{
            near_camera,keep_row,keep_row,keep_row,keep_row,keep_row,keep_row};
        DeviceBuffer<ScreenGradient> device_gradients(reasons.size());
        device_gradients.upload(gradients,reasons.size());
        GpuSplitSampler sampler;
        if (sampler.select(device_gradients.get(),reasons,reasons.size(),200) != std::vector<unsigned>{1,3} ||
            sampler.select(device_gradients.get(),reasons,1,200) != std::vector<unsigned>{1} ||
            !sampler.select(device_gradients.get(),reasons,0,200).empty()) {
            std::fprintf(stderr,"Studio GPU sampling selected an invalid row or mismatched the weighted order\n");
            return 15;
        }
    }
    std::printf("Verified L1 and L1 plus SSIM losses and all %d parameter gradients\n",n);
    check(cudaFree(device_visibility));
    check(cudaFree(device_loss));
    check(cudaFree(device_gradient));
    check(cudaFree(device_target));
    check(cudaFree(device_image));
    check(cudaFree(device_p));
}

