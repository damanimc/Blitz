// Included after PixelMoments in the rasterizer's private namespace.
struct GeometryTotals {
    float depth, visibility, normal;
    unsigned predicted, observed, normals;
};

__global__ void measure_geometry(const PixelMoments* moments, const float* transmission, int count,
                                 DepthSupervision target, RgbValidity validity, float4* adjoints,
                                 GeometryTotals* totals) {
    constexpr float epsilon = 1.e-6f;
    const int pixel = blockIdx.x*blockDim.x+threadIdx.x;
    float depth_loss = 0.f, visibility_loss = 0.f;
    unsigned predicted = 0, observed = 0;
    if (pixel < count) {
        float4 gradient{};
        const float truth = target.pixels[pixel];
        if (truth > 0.f && isfinite(truth) && (!validity.pixels || (validity.pixels[pixel]&valid_rgb))) {
            observed = 1;
            const float alpha = 1.f-transmission[pixel], safe_alpha = fmaxf(alpha,epsilon);
            if (target.visibility_weight) {
                visibility_loss = -logf(safe_alpha);
                gradient.z = alpha >= epsilon ? -1.f/safe_alpha : 0.f;
            }
            const float integrated = moments[pixel].metric_depth;
            const float depth = integrated/safe_alpha;
            if (target.depth_weight && depth > 0.f && isfinite(depth)) {
                predicted = 1;
                const float residual = logf(fmaxf(depth,epsilon))-logf(fmaxf(truth,epsilon));
                depth_loss = fabsf(residual);
                const float sign = float((residual > 0.f)-(residual < 0.f));
                if (depth >= epsilon) {
                    gradient.x = sign/integrated;
                    gradient.y = alpha >= epsilon ? -sign/safe_alpha : 0.f;
                }
            }
        }
        adjoints[pixel] = gradient;
    }
    constexpr unsigned full = 0xffffffffu;
    for (int distance = 16; distance; distance >>= 1) {
        depth_loss += __shfl_down_sync(full,depth_loss,distance);
        visibility_loss += __shfl_down_sync(full,visibility_loss,distance);
        predicted += __shfl_down_sync(full,predicted,distance);
        observed += __shfl_down_sync(full,observed,distance);
    }
    if (!(threadIdx.x&31) && observed) {
        if (predicted) {
            atomicAdd(&totals->depth,depth_loss);
            atomicAdd(&totals->predicted,predicted);
        }
        if (target.visibility_weight) {
            atomicAdd(&totals->visibility,visibility_loss);
            atomicAdd(&totals->observed,observed);
        }
    }
}

template<bool gaussian>
__device__ float measure_normal(const Camera& c, int pixel, const PixelMoments* moments,
                               const float* transmission, const float* measured,
                               RgbValidity validity, float4* adjoints, Vec sum, Vec& normal_adjoint) {
    constexpr float minimum_alpha = .5f, relative_edge = .04f;
    const int x = pixel % c.width, y = pixel / c.width;
    if (!x || x+1 == c.width || !y || y+1 == c.height)
        return -1.f;
    const int offsets[5] = {0,-1,1,-c.width,c.width};
    const Vec center{(x+.5f-c.cx)/c.fx,(y+.5f-c.cy)/c.fy,1.f};
    const Vec rays[5] = {center,center-Vec{1.f/c.fx,0,0},center+Vec{1.f/c.fx,0,0},
                        center-Vec{0,1.f/c.fy,0},center+Vec{0,1.f/c.fy,0}};
    float rendered[5], truth[5];
    for (int k = 0; k < 5; ++k) {
        const int index = pixel+offsets[k];
        const float alpha = 1.f-transmission[index];
        truth[k] = measured[index];
        if (((!gaussian || !k) && alpha < minimum_alpha) ||
            !(truth[k] > 0.f && isfinite(truth[k])) ||
            (validity.pixels && !(validity.pixels[index]&valid_rgb)))
            return -1.f;
        if (fabsf(truth[k]-truth[0]) > relative_edge*truth[0])
            return -1.f;
        if (!gaussian || !k) {
            rendered[k] = moments[index].metric_depth/alpha;
            if (!(rendered[k] > 0.f && isfinite(rendered[k])))
                return -1.f;
        }
    }
    float low = rendered[0], high = rendered[0];
    for (int row = -1; row <= 1; ++row)
        for (int col = -1; col <= 1; ++col) {
            const int index = pixel+row*c.width+col;
            const float depth = moments[index].metric_depth/fmaxf(1.f-transmission[index],1.e-6f);
            low = fminf(low,depth);
            high = fmaxf(high,depth);
        }
    if (high-low > relative_edge*rendered[0])
        return -1.f;

    [[maybe_unused]] Vec dx{}, dy{};
    Vec vector = sum;
    if constexpr (!gaussian) {
        dx = rays[2]*rendered[2]-rays[1]*rendered[1];
        dy = rays[4]*rendered[4]-rays[3]*rendered[3];
        vector = dx.cross(dy);
    }
    const Vec reference = (rays[2]*truth[2]-rays[1]*truth[1]).cross(rays[4]*truth[4]-rays[3]*truth[3]);
    const float length = sqrtf(vector.dot(vector)), reference_length = sqrtf(reference.dot(reference));
    if (!(length >= (gaussian ? minimum_alpha : 1.e-10f) && isfinite(length) &&
          reference_length > 1.e-10f && isfinite(reference_length)))
        return -1.f;
    const float orientation = !gaussian && vector.dot(center) > 0.f ? -1.f : 1.f;
    const Vec n = vector*(orientation/length);
    const Vec target = reference*((reference.dot(center) > 0.f ? -1.f : 1.f)/reference_length);
    const float dot = n.dot(target);
    const float cosine = .5f-.5f*fminf(1.f,fmaxf(-1.f,dot));
    const float root = sqrtf(fmaxf(cosine,1.e-12f));
    if (dot > -1.f && dot < 1.f) {
        const float rate = -.5f-(cosine > 1.e-12f ? .25f/root : 0.f);
        const Vec derivative = (target-n*dot)*(rate*orientation/length);
        if constexpr (gaussian) {
            normal_adjoint = derivative;
        } else {
            const Vec horizontal = dy.cross(derivative), vertical = derivative.cross(dx);
            atomicAdd(&adjoints[pixel-1].w,-horizontal.dot(rays[1]));
            atomicAdd(&adjoints[pixel+1].w,horizontal.dot(rays[2]));
            atomicAdd(&adjoints[pixel-c.width].w,-vertical.dot(rays[3]));
            atomicAdd(&adjoints[pixel+c.width].w,vertical.dot(rays[4]));
        }
    }
    return cosine+root;
}

template<bool gaussian>
__global__ void measure_normals(Camera camera, const PixelMoments* moments, const float* transmission,
                                DepthSupervision target, RgbValidity validity, float4* adjoints,
                                GeometryTotals* totals, const NormalMoments* normals = nullptr,
                                Vec* normal_adjoints = nullptr) {
    const int pixel = blockIdx.x*blockDim.x+threadIdx.x;
    float loss = -1.f;
    if (pixel < camera.width*camera.height) {
        Vec derivative{};
        loss = measure_normal<gaussian>(camera,pixel,moments,transmission,target.pixels,validity,adjoints,
                                        gaussian ? normals[pixel].sum : Vec{},derivative);
        if constexpr (gaussian)
            normal_adjoints[pixel] = derivative;
    }
    unsigned count = loss >= 0.f;
    loss = fmaxf(loss,0.f);
    for (int offset = 16; offset; offset >>= 1) {
        loss += __shfl_down_sync(0xffffffffu,loss,offset);
        count += __shfl_down_sync(0xffffffffu,count,offset);
    }
    if (!(threadIdx.x&31) && count) {
        atomicAdd(&totals->normal,loss);
        atomicAdd(&totals->normals,count);
    }
}

__global__ void sum_geometry_loss(const GeometryTotals* totals, DepthSupervision target, float* loss) {
    *loss += target.depth_weight*(totals->depth/max(1u,totals->predicted))+
             target.visibility_weight*(totals->visibility/max(1u,totals->observed))+
             target.normal_weight*(totals->normal/max(1u,totals->normals));
}
