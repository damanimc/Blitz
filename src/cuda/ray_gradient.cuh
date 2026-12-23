// Ray-peak adjoint and warp-level gradient reduction.

namespace ray_warp {

constexpr unsigned full = 0xffffffffu;

template<int N, int Offset>
__device__ __forceinline__ float warp_scatter_sum(float* values, int lane) {
    if constexpr (N == 1) {
        return values[0] + __shfl_xor_sync(full, values[0], 1);
    } else {
        const bool upper = (lane & Offset) != 0;
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const float send = upper ? values[j] : values[j + N / 2];
            const float keep = upper ? values[j + N / 2] : values[j];
            values[j] = keep + __shfl_xor_sync(full, send, Offset);
        }
        return warp_scatter_sum<N / 2, Offset / 2>(values, lane);
    }
}

__device__ __forceinline__ void add_from_peer(unsigned peers, int source, bool leader, float& value) {
    const float other = __shfl_sync(peers, value, source);
    if (leader) value += other;
}

template<typename... Components>
__device__ __forceinline__ void sum_peers(unsigned peers, int leader, int lane, Components&... values) {
    unsigned remaining = peers & ~(1u << leader);
    while (remaining) {
        const int source = __ffs(remaining) - 1;
        remaining &= remaining - 1;
        (add_from_peer(peers, source, lane == leader, values), ...);
    }
}

struct AdjacentPair {
    unsigned peers;
    int lane;

    __device__ __forceinline__ static AdjacentPair find(unsigned active, int id, int lane) {
        const int neighbor_id = __shfl_xor_sync(active, id, 1);
        const bool matches = (active & (1u << (lane ^ 1))) && id == neighbor_id;
        const unsigned pairs = __ballot_sync(active, matches);
        return {matches ? pairs : 0u, lane};
    }

    __device__ __forceinline__ bool leader() const { return !(lane & 1); }

    template<typename T>
    __device__ __forceinline__ T neighbor(T value) const {
        return __shfl_xor_sync(peers, value, 1);
    }
};

} // namespace ray_warp

// 16 contiguous floats per primitive (64 bytes, float4-aligned):
// [0..2]=color, [3]=opacity, [4..6]=origin, [7..9]=axes[0], [10..12]=axes[1], [13..15]=axes[2].
struct alignas(16) RayGradient {
    Vec color;
    float opacity;
    Vec origin;
    Vec axes[3];

    __device__ __forceinline__ float* data() { return &color.x; }
    __device__ __forceinline__ const float* data() const { return &color.x; }

    __device__ __forceinline__ void add_color(Vec value) {
        add(color, value);
    }

    __device__ __forceinline__ void accumulate_direct(Vec dc, float dop, Vec dorig, Vec da0, Vec da1, Vec da2,
                                                      bool geometry) {
        add(color, dc);
        if (geometry) {
            if (dop != 0.f) atomicAdd(&opacity, dop);
            add(origin, dorig);
            add(axes[0], da0);
            add(axes[1], da1);
            add(axes[2], da2);
        }
    }

    __device__ __forceinline__ void accumulate_warp(Vec dc, float dop, Vec dorig, Vec da0, Vec da1, Vec da2,
                                                    unsigned hits, bool geometry) {
        const int lane = threadIdx.x & 31;
        if (__popc(hits) == 1) {
            if (hits & (1u << lane))
                accumulate_direct(dc, dop, dorig, da0, da1, da2, geometry);
            return;
        }
        if (!__any_sync(ray_warp::full, geometry)) {
            Vec sum = dc;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum.x += __shfl_xor_sync(ray_warp::full, sum.x, offset);
                sum.y += __shfl_xor_sync(ray_warp::full, sum.y, offset);
                sum.z += __shfl_xor_sync(ray_warp::full, sum.z, offset);
            }
            if (lane == 0) add(color, sum);
            return;
        }
        float values[16] = {
            dc.x, dc.y, dc.z, dop,
            dorig.x, dorig.y, dorig.z,
            da0.x, da0.y, da0.z,
            da1.x, da1.y, da1.z,
            da2.x, da2.y, da2.z
        };
        const float total = ray_warp::warp_scatter_sum<16, 16>(values, lane);
        if (!(lane & 1) && total != 0.f)
            atomicAdd(data() + (lane >> 1), total);
    }

    __device__ __forceinline__ void accumulate_pair(Vec dc, float dop, Vec dorig, Vec da0, Vec da1, Vec da2,
                                                    ray_warp::AdjacentPair pair, bool geometry) {
        if (!pair.peers) {
            accumulate_direct(dc, dop, dorig, da0, da1, da2, geometry);
            return;
        }
        const bool neighbor_geometry = pair.neighbor(int(geometry)) != 0;
        const bool pair_geometry = geometry || neighbor_geometry;
        float values[16] = {
            dc.x, dc.y, dc.z, dop,
            dorig.x, dorig.y, dorig.z,
            da0.x, da0.y, da0.z,
            da1.x, da1.y, da1.z,
            da2.x, da2.y, da2.z
        };
        float* dst = data();
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float total = values[i] + pair.neighbor(values[i]);
            if (pair.leader() && total != 0.f) atomicAdd(dst + i, total);
        }
        const unsigned geometry_peers = __ballot_sync(pair.peers, pair_geometry);
        if (pair_geometry) {
#pragma unroll
            for (int i = 3; i < 16; ++i) {
                const float total = values[i] + __shfl_xor_sync(geometry_peers, values[i], 1);
                if (pair.leader() && total != 0.f) atomicAdd(dst + i, total);
            }
        }
    }

    __device__ __forceinline__ static void accumulate_slot_warp(
        RayGradient* __restrict__ gradients, int fid, unsigned active_mask,
        Vec dc, float dop, Vec dorig, Vec da0, Vec da1, Vec da2, bool geometry
    ) {
        const int lane = threadIdx.x & 31;
        const bool active = (active_mask & (1u << lane)) != 0u;
        const int first_lane = __ffs(active_mask) - 1;
        const int first_id = __shfl_sync(ray_warp::full, fid, first_lane);
        if (__all_sync(ray_warp::full, !active || fid == first_id)) {
            gradients[first_id].accumulate_warp(dc, dop, dorig, da0, da1, da2, active_mask, geometry);
            return;
        }
        if (active) {
            const unsigned peer_mask = __match_any_sync(active_mask, fid);
            const int leader = __ffs(peer_mask) - 1;
            const bool any_geom = __any_sync(peer_mask, geometry);
            if (!any_geom) {
                ray_warp::sum_peers(peer_mask, leader, lane, dc.x, dc.y, dc.z);
                if (lane == leader) gradients[fid].add_color(dc);
            } else {
                ray_warp::sum_peers(peer_mask, leader, lane,
                                    dc.x, dc.y, dc.z, dop,
                                    dorig.x, dorig.y, dorig.z,
                                    da0.x, da0.y, da0.z,
                                    da1.x, da1.y, da1.z,
                                    da2.x, da2.y, da2.z);
                if (lane == leader)
                    gradients[fid].accumulate_direct(dc, dop, dorig, da0, da1, da2, true);
            }
        }
    }

    __device__ __forceinline__ void accumulate(const GaussianRay& ray, Vec direction, Fragment fragment,
                                               float alpha_gradient, Vec color_gradient) {
        add_color(color_gradient);
        if (fragment.alpha >= .99f || alpha_gradient == 0.f)
            return;
        atomicAdd(&opacity, alpha_gradient * fragment.alpha / ray.opacity);
        const Vec slope{ray.axis[0].dot(direction), ray.axis[1].dot(direction), ray.axis[2].dot(direction)};
        const auto cross = ray.origin.cross(slope);
        const float inverse = __frcp_rn(fmaxf(slope.dot(slope), 1e-30f));
        const float peak = -ray.origin.dot(slope) * inverse;
        const auto perpendicular = slope.cross(cross) * inverse + slope * (fragment.depth - peak);
        const auto local = perpendicular * (-alpha_gradient * fragment.alpha);
        add(origin, local);
        const auto displacement = direction * fragment.depth;
        add(axes[0], displacement * local.x);
        add(axes[1], displacement * local.y);
        add(axes[2], displacement * local.z);
    }

private:
    __device__ __forceinline__ static void add(Vec& destination, Vec value) {
        if (value.x != 0.f) atomicAdd(&destination.x, value.x);
        if (value.y != 0.f) atomicAdd(&destination.y, value.y);
        if (value.z != 0.f) atomicAdd(&destination.z, value.z);
    }
};
static_assert(sizeof(RayGradient) == 64, "RayGradient must be 16 contiguous floats");

template<bool ellipsoid = false>
__global__ void ray_parameter_adjoint(const float* parameters, int rows, Camera camera, float timestamp,
                                      int degree, bool antialiasing, const unsigned short* bf16,
                                      const unsigned long long* counts, const PackedRay* projected,
                                      const RayGradient* adjoints, float* gradients, ScreenGradient* screen,
                                      RayAccess access) {
    const int ordinal = blockIdx.x*blockDim.x+threadIdx.x;
    if (ordinal >= rows)
        return;
    const int id = access.row_order ? access.row_order[ordinal] : ordinal;
    if (!counts[id])
        return;
    const auto g = adjoints[id];
    const auto ray = unpack_ray(projected[id]);
    const auto index = [&](int field) { return std::size_t(field)*rows+id; };
    const auto read = [&](int field) { return ray_value(parameters,rows,id,field,access); };
    const auto write = [&](int field, float value) { gradients[index(field)] = value; };
    const auto vector = [&](int field) { return Vec{read(field),read(field+1),read(field+2)}; };
    const auto write_vector = [&](int field, Vec value) {
        write(field,value.x);
        write(field+1,value.y);
        write(field+2,value.z);
    };
    const auto* matrix = camera.world_to_camera;
    const Vec camera_axes[]{{matrix[0],matrix[1],matrix[2]}, {matrix[4],matrix[5],matrix[6]},
                            {matrix[8],matrix[9],matrix[10]}};
    const auto world_to_camera = [&](Vec value) {
        return Vec{camera_axes[0].dot(value),camera_axes[1].dot(value),camera_axes[2].dot(value)};
    };
    const auto camera_to_world = [&](Vec value) {
        return camera_axes[0]*value.x+camera_axes[1]*value.y+camera_axes[2]*value.z;
    };
    const float dt = timestamp-read(time);
    const auto velocity = vector(vx);
    const auto point = world_to_camera(vector(x)+velocity*dt)+Vec{matrix[3],matrix[7],matrix[11]};
    const auto world_ray = camera_to_world(point);
    const float inverse_distance = rsqrtf(fmaxf(1e-16f,world_ray.dot(world_ray)));
    const auto direction = world_ray*inverse_distance;
    const Vec color_gradient{ray.color.x > 0.f ? g.color.x : 0.f,ray.color.y > 0.f ? g.color.y : 0.f,
                             ray.color.z > 0.f ? g.color.z : 0.f};
    Vec direction_gradient{};
    const auto sh = [&](int n, float value, float dx, float dy, float dz) {
        const int field = sh_dc+3*n;
        write_vector(field,color_gradient*value);
        const auto coefficient = [&](int index) { return ray_sh(parameters,bf16,rows,id,index,access); };
        const Vec coefficients{coefficient(field),coefficient(field+1),coefficient(field+2)};
        direction_gradient = direction_gradient+Vec{dx,dy,dz}*color_gradient.dot(coefficients);
    };
    constexpr float linear = .4886025119029199f;
    sh(0,.2820947917738781f,0,0,0);
    if (degree) {
        sh(1,-linear*direction.y,0,-linear,0);
        sh(2,linear*direction.z,0,0,linear);
        sh(3,-linear*direction.x,-linear,0,0);
    }
    if (degree > 1)
        higher_sh(degree,direction.x,direction.y,direction.z,sh);
    const auto direction_adjoint = world_ray.dot(world_ray) >= 1e-16f
        ? (direction_gradient+direction*(-direction.dot(direction_gradient)))*inverse_distance
        : direction_gradient*inverse_distance;
    Vec point_gradient = world_to_camera(direction_adjoint);
    const auto quaternion = vector(qx);
    const float scalar = read(qw);
    const auto quaternion_norm = scalar*scalar+quaternion.dot(quaternion);
    const float inverse_norm = quaternion_norm > 1e-12f ? rsqrtf(quaternion_norm) : 0.f;
    const auto q = quaternion*inverse_norm;
    const auto w = quaternion_norm > 1e-12f ? scalar*inverse_norm : 1.f;
    Vec q_gradient{};
    float w_gradient = 0.f;
    const float focus = fminf(camera.fx,camera.fy);
    const float pixel = antialiasing ? point.z/focus : 0.f;
    const float opacity_chain = g.opacity*ray.opacity;
    const float width = scale(read(log_width));
    const float u = dt/width;
    constexpr float gaussian_radius = 3.33f;
    const float temporal_slice = 1.f-u*u/(gaussian_radius*gaussian_radius);
    const float radius = ellipsoid ? gaussian_radius*sqrtf(fmaxf(temporal_slice,0.f)) : 1.f;
    [[maybe_unused]] int longest = 0;
    if constexpr (ellipsoid)
        for (int axis = 1; axis < 3; ++axis)
            if (read(log_scale_x+axis) > read(log_scale_x+longest)) longest = axis;
    [[maybe_unused]] float radius_gradient = 0.f;
    const float origin_gradient[]{g.origin.x,g.origin.y,g.origin.z};
    if (screen) {
        const auto center_gradient = ray.axis[0]*(-g.origin.x)+ray.axis[1]*(-g.origin.y)+ray.axis[2]*(-g.origin.z);
        const float dx = center_gradient.x*point.z/camera.fx*(.5f*camera.width);
        const float dy = center_gradient.y*point.z/camera.fy*(.5f*camera.height);
        const float magnitude = hypotf(dx,dy);
        if (isfinite(magnitude))
            screen[id].magnitude += magnitude;
        ++screen[id].views;
    }
    for (int axis = 0; axis < 3; ++axis) {
        const Vec e{float(axis==0),float(axis==1),float(axis==2)};
        const auto inner = q.cross(e)+e*w;
        const auto rotation = e+q.cross(inner)*2.f;
        const auto view_axis = world_to_camera(rotation);
        const int field = log_scale_x+axis;
        const float log_sigma = read(field), sigma = scale(log_sigma)*radius;
        const float filtered = antialiasing ? hypotf(sigma,pixel) : sigma;
        const auto axis_gradient = g.axes[axis]+point*(-origin_gradient[axis]);
        point_gradient = point_gradient+ray.axis[axis]*(-origin_gradient[axis]);
        const float overlap = axis_gradient.dot(view_axis);
        const float filtered_gradient = -overlap/(filtered*filtered);
        float scale_gradient = filtered_gradient*sigma;
        if (antialiasing) {
            const float sigma_fraction = sigma/filtered;
            scale_gradient = scale_gradient*sigma_fraction + opacity_chain*(1.f-sigma_fraction*sigma_fraction);
            point_gradient.z += (filtered_gradient-opacity_chain/filtered)*(pixel/filtered)/focus;
        }
        if constexpr (ellipsoid) {
            radius_gradient += scale_gradient;
            if (axis == longest) scale_gradient -= opacity_chain;
        }
        write(field, (log_sigma >= -16.f && log_sigma <= 8.f) ? scale_gradient : 0.f);
        const auto rotation_gradient = camera_to_world(axis_gradient)*(2.f/filtered);
        const auto inner_gradient = rotation_gradient.cross(q);
        q_gradient = q_gradient+inner.cross(rotation_gradient)+e.cross(inner_gradient);
        w_gradient += e.dot(inner_gradient);
    }
    const float radial = w*w_gradient+q.dot(q_gradient);
    write(qw,(w_gradient-w*radial)*inverse_norm);
    write_vector(qx,(q_gradient+q*(-radial))*inverse_norm);
    const auto world_gradient = camera_to_world(point_gradient);
    write_vector(x,world_gradient);
    write_vector(vx,world_gradient*dt);
    if constexpr (ellipsoid) {
        const float slice_chain = opacity_chain+.5f*radius_gradient;
        const float factor = 2.f/(gaussian_radius*gaussian_radius*temporal_slice);
        write(time,slice_chain*factor*u/width-world_gradient.dot(velocity));
        const float lw = read(log_width);
        write(log_width, (lw >= -16.f && lw <= 8.f) ? slice_chain*factor*u*u : 0.f);
        const float logit = read(opacity_logit);
        const float bounded = fminf(logit,4.59511985f);
        const float depth = fmaxf(bounded,0.f)+log1pf(expf(-fabsf(bounded)));
        write(opacity_logit,logit < 4.59511985f ? opacity_chain/(depth*(1.f+expf(-logit))) : 0.f);
    } else {
        write(time,opacity_chain*u/width-world_gradient.dot(velocity));
        const float lw = read(log_width);
        write(log_width, (lw >= -16.f && lw <= 8.f) ? opacity_chain*u*u : 0.f);
        const float opacity = 1.f/(1.f+expf(-read(opacity_logit)));
        write(opacity_logit,opacity_chain*(1.f-opacity));
    }
}

template<bool packed, bool paged>
__global__ void ray_adam(AdamState adam, const float* rates, std::size_t rows, const RayGradient* adjoints,
                         const unsigned long long* tile_counts, const int* visible_count,
                         float opacity_regularizer, float scale_regularizer, float* loss) {
    const auto ordinal = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (ordinal >= rows)
        return;
    const auto row = size_t(adam.gaussian_row_order ? adam.gaussian_row_order[ordinal] : int(ordinal));
    const RayAccess access{adam.cached_values,adam.cached_appearance,adam.value_pages,
                           adam.temporal_metadata,adam.gaussian_row_order,adam.value_stride};
    const auto read = [&](int parameter) { return ray_value(adam.value,int(rows),int(row),parameter,access); };
    const auto motion = adam.velocity_constraints.maximum_scale > 0.f;
    const float scale = motion ? motion_normalized_scale(adam,rows,row) : 0.f;
    const float motion_factor = motion ? velocity_constraints_factor(adam.velocity_constraints,motion_normalized_sigma(read(log_width)),scale) : 1.f;
    const auto g = adjoints[row];
    const auto any = [](Vec value) { return value.x != 0.f || value.y != 0.f || value.z != 0.f; };
    const bool visible = tile_counts && tile_counts[row] > 0;
    const bool penalized = visible && (opacity_regularizer > 0.f || scale_regularizer > 0.f);
    const bool observed = visible && (any(g.origin) || any(g.color) || any(g.axes[0]) || any(g.axes[1]) || any(g.axes[2]) || g.opacity != 0.f || penalized);
    if (visible && adam.online_sensitivity) {
        const float r = g.color.x, gr = g.color.y, b = g.color.z;
        const float a = observed ? adam.gradient[std::size_t(opacity_logit)*rows+row] : 0.f;
        const float sq = a*a + r*r + gr*gr + b*b;
        auto& sensitivity = adam.online_sensitivity[row];
        if (isfinite(sq)) sensitivity.squared += sq;
        ++sensitivity.views;
    }
    const float denominator = visible_count ? fmaxf(1.f,float(*visible_count)) : 1.f;
    const float normalized_opacity = visible ? opacity_regularizer/denominator : 0.f;
    const float normalized_scale = visible ? scale_regularizer/(denominator*3.f*3.33f) : 0.f;
    if (loss && (normalized_opacity || normalized_scale)) {
        const float probability = 1.f/(1.f+expf(-read(opacity_logit)));
        float penalty = normalized_opacity*probability;
        for (int axis = 0; axis < 3; ++axis)
            penalty += normalized_scale*expf(fminf(8.f,fmaxf(-16.f,read(log_scale_x+axis))));
        atomicAdd(loss,penalty);
    }
    float shape[3]{};
    const float scales[]{read(log_scale_x),read(log_scale_y),read(log_scale_z)};
    const bool regularized = (adam.anisotropy > 0.f || adam.effective_rank > 0.f) &&
        ((row >> 10)&7) == adam.shape_phase && shape_gradient(scales,adam.anisotropy,adam.effective_rank,shape);
    if (observed || regularized) {
        const auto correction = observed ? increment_adam_row(adam,row) : AdamCorrection{};
        const float activity_scale = observed ? observation_scale(adam,row) : 1.f;
        auto geometry = correction;
        geometry.step_scale *= activity_scale;
        const auto seed = adam_seed(row,adam.observations[row]);
        auto scale_update = geometry, sh_update = correction;
        auto scale_seed = seed, sh_seed = seed;
        if (adam.scale_observations) {
            const auto step = ++adam.scale_observations[row];
            scale_update = adam_bias(step);
            scale_update.step_scale *= activity_scale;
            scale_seed = adam_seed(row,step);
        }
        if (observed && adam.sh_observations && adam.directional_sh) {
            const auto step = ++adam.sh_observations[row];
            sh_update = adam_bias(step);
            sh_seed = adam_seed(row,step);
        }
        auto* storage = adam.packed_moments;
        int packed_row = int(row), packed_stride = int(rows);
        if constexpr (paged) {
            const int page = adam.moment_pages[row/adam_page_rows];
            if (page >= 0) {
                storage = adam.cached_moments;
                packed_row = page*adam_page_rows+int(row%adam_page_rows);
                packed_stride = adam.moment_stride;
            }
        }
        const auto apply = [&](int field, float derivative, AdamCorrection update, unsigned noise) {
            update_adam_value<packed,paged>(adam,rates,update,rows,row,field,derivative,
                                            noise,storage,packed_row,packed_stride);
        };
        const auto gradient = [&](int field) { return observed ? adam.gradient[std::size_t(field)*rows+row] : 0.f; };
        for (int axis = 0; axis < 3; ++axis) {
            const int field = log_scale_x+axis;
            const float value = read(field);
            const float scale_penalty = value >= -16.f && value <= 8.f ?
                normalized_scale*expf(value) : 0.f;
            apply(field,gradient(field)+shape[axis]+scale_penalty,scale_update,scale_seed);
            if (adam.spatial_log_floor) {
                auto& value = gaussian_parameter(adam,rows,row,field);
                value = fmaxf(value,adam.spatial_log_floor[row]);
            }
        }
        if (observed) {
            auto velocity = geometry;
            velocity.step_scale *= motion_factor;
            const int bands = adam.directional_sh ? adam.sh_degree+1 : 1;
            const int fields = sh_dc+3*bands*bands;
            for (int field = 0; field < fields; ++field) {
                if (field >= log_scale_x && field <= log_scale_z)
                    continue;
                const auto update = field >= sh_dc+3 ? sh_update : (field >= vx && field <= vz ? velocity : geometry);
                float derivative = gradient(field);
                if (field == opacity_logit && normalized_opacity) {
                    const float probability = 1.f/(1.f+expf(-read(field)));
                    derivative += normalized_opacity*probability*(1.f-probability);
                }
                apply(field,derivative,update,field >= sh_dc+3 ? sh_seed : seed);
            }
            auto& width = gaussian_parameter(adam,rows,row,log_width);
            width = fmaxf(width,adam.minimum_log_width);
            if (adam.temporal_metadata)
                adam.temporal_metadata[rows+row] = width;
        }
    }
    if (motion)
        constrain_velocity_constraints(adam,rates,rows,row,scale,motion_factor);
}
