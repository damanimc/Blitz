#include "cuda/buffer.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <algorithm>
#include <climits>
#include <cstdint>

#ifdef _WIN32
#define BLITZ_EXPORT extern "C" __declspec(dllexport)
#else
#define BLITZ_EXPORT extern "C"
#endif

namespace {
using blitz::DeviceBuffer;
using blitz::cuda_check;

struct Pixel { float x, y; };

struct Camera {
    float pose[12];
    Pixel focal, center, scale, offset;
    int index;
};

struct Partner {
    Pixel pixel;
    int camera;
};

struct Seed {
    float3 position;
    Pixel source_pixel, partner_pixel;
    float scale;
    int source, partner;
};

static_assert(sizeof(Camera) == 84 && sizeof(Seed) == 40);

struct Grid {
    int width, height, columns, rows, stride, cameras;
    __host__ __device__ int area() const { return width * height; }
    __device__ int camera(int index) const { return index / (columns * rows); }
    __device__ int2 pixel(int index) const {
        const int camera_pixel = index % (columns * rows);
        return {camera_pixel % columns * stride + stride/2, camera_pixel / columns * stride + stride/2};
    }
};

struct Scratch {
    DeviceBuffer<float> depth{0};
    DeviceBuffer<unsigned char> valid{0}, flags{0}, temporary{0};
    DeviceBuffer<Camera> cameras{0};
    DeviceBuffer<Partner> partners{0};
    DeviceBuffer<int> selected{0}, count{1};
    DeviceBuffer<Seed> output{0};
    DeviceBuffer<float3> normals{0};
    int normal_capacity{};
    int depth_capacity{}, camera_capacity{}, lattice_capacity{}, output_capacity{};
    size_t temporary_capacity{};
};

__device__ float3 project(const Camera& c, float3 world) {
    const float* p = c.pose;
    const float z = p[8]*world.x+p[9]*world.y+p[10]*world.z+p[11];
    const float rx = p[0]*world.x+p[1]*world.y+p[2]*world.z+p[3];
    const float ry = p[4]*world.x+p[5]*world.y+p[6]*world.z+p[7];
    const float inverse = 1.f / fmaxf(z,1e-8f);
    return {rx*inverse*c.focal.x+c.center.x, ry*inverse*c.focal.y+c.center.y, z};
}

__device__ float3 transpose_rotation(const Camera& c, float3 v) {
    const auto* p = c.pose;
    return {p[0]*v.x+p[4]*v.y+p[8]*v.z, p[1]*v.x+p[5]*v.y+p[9]*v.z, p[2]*v.x+p[6]*v.y+p[10]*v.z};
}

__device__ float3 unproject(const Camera& c, int2 pixel, float z) {
    return transpose_rotation(c,{(pixel.x-c.center.x)/c.focal.x*z-c.pose[3],
                                 (pixel.y-c.center.y)/c.focal.y*z-c.pose[7], z-c.pose[11]});
}

__device__ float3 ray(const Camera& c, float3 world) {
    const auto t = transpose_rotation(c,{c.pose[3],c.pose[7],c.pose[11]});
    return {world.x+t.x,world.y+t.y,world.z+t.z};
}

__device__ float dot(float3 a, float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }

__device__ Pixel image_pixel(const Camera& c, float x, float y) {
    return {x*c.scale.x+c.offset.x,y*c.scale.y+c.offset.y};
}

__device__ bool inside(Grid grid, const Camera& c, Pixel px) {
    return px.x >= 0 && px.y >= 0 && px.x < grid.width*c.scale.x && px.y < grid.height*c.scale.y;
}

__global__ void verify(Grid grid, const Camera* cameras, const float* depth, const unsigned char* valid,
                       int count, Partner* partners, unsigned char* flags) {
    const auto site = blockIdx.x*blockDim.x+threadIdx.x;
    if (site >= unsigned(count))
        return;
    const int id = int(site);
    flags[id] = 0;
    const int source = grid.camera(id);
    const int2 px = grid.pixel(id);
    const Camera& a = cameras[source];
    const int source_pixel = source*grid.area()+px.y*grid.width+px.x;
    if (!valid[source_pixel] || !inside(grid,a,image_pixel(a,float(px.x),float(px.y))))
        return;
    const float3 world = unproject(a,px,depth[source_pixel]);
    const float3 first_ray = ray(a,world);
    const float first_length = dot(first_ray,first_ray);
    float best = CUDART_INF_F;
    Partner selected{{},-1};
    for (int t = 0; t < grid.cameras; ++t) {
        if (t == source)
            continue;
        const Camera& b = cameras[t];
        const auto xy = project(b,world);
        const auto sample = image_pixel(b,xy.x,xy.y);
        if (!(xy.z > .001f && xy.x >= 0 && xy.x < grid.width-.5f &&
              xy.y >= 0 && xy.y < grid.height-.5f && inside(grid,b,sample)))
            continue;
        const int2 nearest{__float2int_rn(xy.x),__float2int_rn(xy.y)};
        const int pixel = t*grid.area() + nearest.y*grid.width+nearest.x;
        const float measured = depth[pixel];
        const float error = fabsf(measured-xy.z);
        if (!valid[pixel] || error > .02f*fmaxf(measured,xy.z))
            continue;
        const auto back = project(a,unproject(b,nearest,measured));
        const float dx = back.x-px.x, dy = back.y-px.y;
        const auto second_ray = ray(b,world);
        const float directions = dot(first_ray,second_ray);
        if (!(back.z > 0 && dx*dx+dy*dy <= 2.25f &&
              directions*directions <= .9996954135f*first_length*dot(second_ray,second_ray)))
            continue;
        // A supported, earlier camera sampled this same depth-grid neighborhood.
        if (b.index < a.index && nearest.x%grid.stride == grid.stride/2 && nearest.y%grid.stride == grid.stride/2)
            return;
        const float relative = error / fmaxf(measured,xy.z);
        if (relative < best) {
            best = relative;
            selected = {sample,b.index};
        }
    }
    if (selected.camera >= 0) {
        partners[id] = selected;
        flags[id] = 1;
    }
}

__global__ void gather(Grid grid, const Camera* cameras, const float* depth, const Partner* partners,
                       const int* selected, const int* count, Seed* output, int capacity) {
    const auto row = blockIdx.x*blockDim.x+threadIdx.x;
    const int retained = min(*count,capacity);
    if (row >= unsigned(retained))
        return;
    const int id = selected[std::int64_t(row)*(*count)/retained];
    const int source = grid.camera(id);
    const int2 px = grid.pixel(id);
    const Camera& a = cameras[source];
    const float z = depth[source*grid.area()+px.y*grid.width+px.x];
    const auto& partner = partners[id];
    output[row] = {unproject(a,px,z),image_pixel(a,float(px.x),float(px.y)),partner.pixel,
                   z/sqrtf(a.focal.x*a.focal.y),a.index,partner.camera};
}

__device__ float3 unit(float3 v, float length) {
    const float inverse = 1.f/fmaxf(length,1e-8f);
    return {v.x*inverse,v.y*inverse,v.z*inverse};
}

__device__ float3 tensor_vector(const float* tensor, float3 v) {
    return {tensor[0]*v.x+tensor[1]*v.y+tensor[2]*v.z,
            tensor[1]*v.x+tensor[3]*v.y+tensor[4]*v.z,
            tensor[2]*v.x+tensor[4]*v.y+tensor[5]*v.z};
}

// Studio's sign-independent depth-normal vote, evaluated only for selected seeds.
__global__ void gather_normals(Grid grid, const Camera* cameras, const float* depth,
                               const unsigned char* valid, const int* count, const Seed* seeds,
                               int capacity, float3* normals) {
    const auto row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= unsigned(min(*count,capacity)))
        return;
    const auto seed = seeds[row];
    float3 direction{};
    float strongest = 0.f, weight_sum = 0.f;
    float tensor[6]{};
    for (int camera = 0; camera < grid.cameras; ++camera) {
        const auto& c = cameras[camera];
        const auto uv = project(c,seed.position);
        if (!(uv.z > .001f && uv.x >= 0 && uv.x < grid.width &&
              uv.y >= 0 && uv.y < grid.height))
            continue;
        const float half_x = floorf(uv.x)+.5f, half_y = floorf(uv.y)+.5f;
        // Route ambiguous pixel rounding to the reference CPU stencil.
        const float margin = 1e-6f*fmaxf(16.f,fmaxf(uv.x,uv.y));
        if (fabsf(uv.x-half_x) <= margin || fabsf(uv.y-half_y) <= margin) {
            normals[row] = {CUDART_NAN_F,0.f,0.f};
            return;
        }
        const int x = __float2int_rn(uv.x), y = __float2int_rn(uv.y);
        if (x < 1 || x >= grid.width-1 || y < 1 || y >= grid.height-1)
            continue;
        const int i = camera*grid.area()+y*grid.width+x;
        const int w = grid.width;
        if (!(valid[i] && valid[i-1] && valid[i+1] && valid[i-w] && valid[i+w]))
            continue;
        const float center = depth[i], left = depth[i-1], right = depth[i+1];
        const float top = depth[i-w], bottom = depth[i+w];
        const float low = fminf(center,fminf(fminf(left,right),fminf(top,bottom)));
        const float high = fmaxf(center,fmaxf(fmaxf(left,right),fmaxf(top,bottom)));
        const float tolerance = fmaxf(.03f*uv.z,2.f*seed.scale);
        const float residual = fabsf(center-uv.z);
        if (!(residual <= tolerance && high-low <= .05f*center))
            continue;
        const float dx = right-left, dy = bottom-top;
        const float xx = float(x)-c.center.x, yy = float(y)-c.center.y;
        const float3 u{(xx*dx+right+left)/c.focal.x,yy*dx/c.focal.y,dx};
        const float3 v{xx*dy/c.focal.x,(yy*dy+bottom+top)/c.focal.y,dy};
        const auto raw = transpose_rotation(c,{u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x});
        const float length2 = dot(raw,raw);
        if (!(length2 > 1e-16f && isfinite(length2)))
            continue;
        const auto n = unit(raw,sqrtf(length2));
        const auto camera_ray = ray(c,seed.position);
        const float cosine = dot(n,unit(camera_ray,sqrtf(dot(camera_ray,camera_ray))));
        const float weight = cosine*cosine*expf(-residual/tolerance);
        const float wx = weight*n.x, wy = weight*n.y, wz = weight*n.z;
        tensor[0] += wx*n.x; tensor[1] += wx*n.y; tensor[2] += wx*n.z;
        tensor[3] += wy*n.y; tensor[4] += wy*n.z; tensor[5] += wz*n.z;
        weight_sum += weight;
        if (weight > strongest) {
            direction = n;
            strongest = weight;
        }
    }
    normals[row] = {};
    if (weight_sum > 1e-6f) {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const auto next = tensor_vector(tensor,direction);
            direction = unit(next,sqrtf(dot(next,next)));
        }
        if (dot(direction,tensor_vector(tensor,direction)) >= .7f*weight_sum)
            normals[row] = direction;
    }
}
}

BLITZ_EXPORT Scratch* blitz_depth_create() noexcept {
    try { return new Scratch; }
    catch (...) { return nullptr; }
}

BLITZ_EXPORT void blitz_depth_destroy(Scratch* scratch) noexcept { delete scratch; }

static int verify_depth(Scratch* scratch, const Camera* cameras, const float* depth,
                        const unsigned char* valid, int width, int height, int camera_count,
                        int stride, Seed* output, int capacity, int* retained, float3* normals) noexcept {
    if (!scratch || !cameras || !depth || !valid || !output || !retained ||
        width <= 0 || height <= 0 || camera_count < 2 || stride < 1 || capacity < 1 ||
        std::int64_t(width)*height > INT_MAX/camera_count)
        return cudaErrorInvalidValue;
    const Grid grid{width,height,(width-1-stride/2)/stride+1,(height-1-stride/2)/stride+1,stride,camera_count};
    if (stride/2 >= std::min(width,height)) {
        *retained = 0;
        return cudaSuccess;
    }
    const int pixels = grid.area()*camera_count;
    const int sites = grid.columns*grid.rows*camera_count;
    capacity = std::min(capacity,sites);
    try {
        if (pixels > scratch->depth_capacity) {
            scratch->depth = DeviceBuffer<float>(pixels);
            scratch->valid = DeviceBuffer<unsigned char>(pixels);
            scratch->depth_capacity = pixels;
        }
        if (camera_count > scratch->camera_capacity) {
            scratch->cameras = DeviceBuffer<Camera>(camera_count);
            scratch->camera_capacity = camera_count;
        }
        if (sites > scratch->lattice_capacity) {
            scratch->flags = DeviceBuffer<unsigned char>(sites);
            scratch->partners = DeviceBuffer<Partner>(sites);
            scratch->selected = DeviceBuffer<int>(sites);
            scratch->lattice_capacity = sites;
        }
        if (capacity > scratch->output_capacity) {
            scratch->output = DeviceBuffer<Seed>(capacity);
            scratch->output_capacity = capacity;
        }
        scratch->cameras.upload(cameras,camera_count);
        scratch->depth.upload(depth,pixels);
        scratch->valid.upload(valid,pixels);
        constexpr int block = 256;
        verify<<<(sites-1)/block+1,block>>>(grid,scratch->cameras.get(),scratch->depth.get(),scratch->valid.get(),
                                           sites,scratch->partners.get(),scratch->flags.get());
        cuda_check(cudaGetLastError());
        const auto select = [&](void* storage, size_t& bytes) {
            return cub::DeviceSelect::Flagged(storage,bytes,cub::CountingInputIterator<int>(0),scratch->flags.get(),
                                             scratch->selected.get(),scratch->count.get(),sites);
        };
        size_t bytes = 0;
        cuda_check(select(nullptr,bytes));
        if (bytes > scratch->temporary_capacity) {
            scratch->temporary = DeviceBuffer<unsigned char>(bytes);
            scratch->temporary_capacity = bytes;
        }
        cuda_check(select(scratch->temporary.get(),bytes));
        gather<<<(capacity-1)/block+1,block>>>(grid,scratch->cameras.get(),scratch->depth.get(),scratch->partners.get(),
                                              scratch->selected.get(),scratch->count.get(),scratch->output.get(),capacity);
        cuda_check(cudaGetLastError());
        if (normals) {
            if (capacity > scratch->normal_capacity) {
                scratch->normals = DeviceBuffer<float3>(capacity);
                scratch->normal_capacity = capacity;
            }
            constexpr int threads = 128;
            gather_normals<<<(capacity-1)/threads+1,threads>>>(grid,scratch->cameras.get(),scratch->depth.get(),
                scratch->valid.get(),scratch->count.get(),scratch->output.get(),capacity,scratch->normals.get());
            cuda_check(cudaGetLastError());
        }
        cuda_check(cudaMemcpy(retained,scratch->count.get(),sizeof(*retained),cudaMemcpyDeviceToHost));
        *retained = std::min(*retained,capacity);
        cuda_check(cudaMemcpy(output,scratch->output.get(),sizeof(Seed)*size_t(*retained),cudaMemcpyDeviceToHost));
        if (normals)
            cuda_check(cudaMemcpy(normals,scratch->normals.get(),sizeof(float3)*size_t(*retained),cudaMemcpyDeviceToHost));
        return cudaSuccess;
    } catch (...) {
        return cudaErrorUnknown;
    }
}

BLITZ_EXPORT int blitz_depth_verify(Scratch* scratch, const Camera* cameras, const float* depth,
                                   const unsigned char* valid, int width, int height, int camera_count,
                                   int stride, Seed* output, int capacity, int* retained) noexcept {
    return verify_depth(scratch,cameras,depth,valid,width,height,camera_count,stride,output,capacity,retained,nullptr);
}

BLITZ_EXPORT int blitz_depth_verify_normals(Scratch* scratch, const Camera* cameras, const float* depth,
                                           const unsigned char* valid, int width, int height, int camera_count,
                                           int stride, Seed* output, int capacity, int* retained,
                                           float3* normals) noexcept {
    return verify_depth(scratch,cameras,depth,valid,width,height,camera_count,stride,output,capacity,retained,normals);
}
