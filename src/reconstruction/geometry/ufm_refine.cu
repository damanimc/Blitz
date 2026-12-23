// UFM correspondence refinement helpers.
// The CUDA Runtime entry point accepts the caller's tensor buffers and stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

// PyTorch Keys bicubic weights (a = -0.75) matching F.grid_sample(..., mode="bicubic", align_corners=False).
__device__ __forceinline__ void cubic_weights(float t, float& w0, float& w1, float& w2, float& w3) {
    constexpr float a = -0.75f;
    float x0 = 1.0f + t;
    float x3 = 2.0f - t;
    w0 = ((a * x0 - 5.0f * a) * x0 + 8.0f * a) * x0 - 4.0f * a;
    w1 = ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    float u = 1.0f - t;
    w2 = ((a + 2.0f) * u - (a + 3.0f)) * u * u + 1.0f;
    w3 = ((a * x3 - 5.0f * a) * x3 + 8.0f * a) * x3 - 4.0f * a;
}

__device__ __forceinline__ float dot16_fp16_vec(const float q[16], const uint4* __restrict__ ptr2) {
    uint4 v0 = __ldg(ptr2 + 0);
    uint4 v1 = __ldg(ptr2 + 1);
    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 a = __half22float2(h0[i]);
        float2 b = __half22float2(h1[i]);
        acc += q[2 * i + 0] * a.x + q[2 * i + 1] * a.y +
               q[8 + 2 * i + 0] * b.x + q[8 + 2 * i + 1] * b.y;
    }
    return acc;
}

// Fast specialized kernel for UFM-Refine (C = 16, FP16 NHWC [B, H, W, 16], templated odd patch P).
// Exploits linearity: dot(q, bicubic(f2)) == bicubic(dot(q, f2)), cutting bicubic work 16x and
// using single-pass online softmax so zero scores[81] array spills to local memory.
template <int P>
__global__ void __launch_bounds__(256, 4) ufm_classify_refine_c16_nhwc_kernel(
    const uint4* __restrict__ feat1_nhwc,
    const uint4* __restrict__ feat2_nhwc,
    const float* __restrict__ flow_init,
    const float* __restrict__ bias,
    float* __restrict__ flow_out,
    int B, int H, int W,
    float inv_temp) {

    constexpr int R = (P - 1) / 2;
    int64_t hw = static_cast<int64_t>(H) * W;
    int64_t total = static_cast<int64_t>(B) * hw;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = static_cast<int>(idx / hw);
    int rem = static_cast<int>(idx - static_cast<int64_t>(b) * hw);
    int y = rem / W;
    int x = rem - y * W;

    int64_t flow_base0 = (static_cast<int64_t>(b) * 2 + 0) * hw + rem;
    int64_t flow_base1 = flow_base0 + hw;
    float fx_in = __ldg(flow_init + flow_base0);
    float fy_in = __ldg(flow_init + flow_base1);

    float tx = static_cast<float>(x) + fx_in;
    float ty = static_cast<float>(y) + fy_in;
    float ix0_f = floorf(tx);
    float iy0_f = floorf(ty);
    int ix0 = static_cast<int>(ix0_f);
    int iy0 = static_cast<int>(iy0_f);
    float wx0, wx1, wx2, wx3;
    float wy0, wy1, wy2, wy3;
    cubic_weights(tx - ix0_f, wx0, wx1, wx2, wx3);
    cubic_weights(ty - iy0_f, wy0, wy1, wy2, wy3);

    // Load 16 FP16 query channels in two 128-bit vector transactions.
    const uint4* q_vec = feat1_nhwc + idx * 2;
    uint4 qv0 = __ldg(q_vec + 0);
    uint4 qv1 = __ldg(q_vec + 1);
    const __half2* qh0 = reinterpret_cast<const __half2*>(&qv0);
    const __half2* qh1 = reinterpret_cast<const __half2*>(&qv1);
    float q[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 a = __half22float2(qh0[i]);
        float2 b2 = __half22float2(qh1[i]);
        q[2 * i + 0] = a.x * inv_temp;
        q[2 * i + 1] = a.y * inv_temp;
        q[8 + 2 * i + 0] = b2.x * inv_temp;
        q[8 + 2 * i + 1] = b2.y * inv_temp;
    }

    const uint4* f2_batch = feat2_nhwc + static_cast<int64_t>(b) * hw * 2;
    int start_x = ix0 - R - 1;
    int start_y = iy0 - R - 1;

    float hrow[4][P];
    float max_s = -1e30f;
    float sum_w = 0.0f;
    float res_x = 0.0f;
    float res_y = 0.0f;

    #pragma unroll
    for (int ry = 0; ry < P + 3; ++ry) {
        int py = start_y + ry;
        int slot = ry & 3;
        if (py >= 0 && py < H) {
            const uint4* f2_row = f2_batch + static_cast<int64_t>(py) * W * 2;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            {
                int px0 = start_x + 0;
                int px1 = start_x + 1;
                int px2 = start_x + 2;
                if (px0 >= 0 && px0 < W) d0 = dot16_fp16_vec(q, f2_row + px0 * 2);
                if (px1 >= 0 && px1 < W) d1 = dot16_fp16_vec(q, f2_row + px1 * 2);
                if (px2 >= 0 && px2 < W) d2 = dot16_fp16_vec(q, f2_row + px2 * 2);
            }
            #pragma unroll
            for (int dj = 0; dj < P; ++dj) {
                int px3 = start_x + dj + 3;
                float d3 = (px3 >= 0 && px3 < W) ? dot16_fp16_vec(q, f2_row + px3 * 2) : 0.0f;
                hrow[slot][dj] = d0 * wx0 + d1 * wx1 + d2 * wx2 + d3 * wx3;
                d0 = d1;
                d1 = d2;
                d2 = d3;
            }
        } else {
            #pragma unroll
            for (int dj = 0; dj < P; ++dj) {
                hrow[slot][dj] = 0.0f;
            }
        }

        if (ry >= 3) {
            int di = ry - 3;
            float off_y = static_cast<float>(di - R);
            int s0 = (ry - 3) & 3;
            int s1 = (ry - 2) & 3;
            int s2 = (ry - 1) & 3;
            int s3 = ry & 3;
            int base_p = di * P;
            #pragma unroll
            for (int dj = 0; dj < P; ++dj) {
                float score = __ldg(bias + base_p + dj) +
                              hrow[s0][dj] * wy0 + hrow[s1][dj] * wy1 +
                              hrow[s2][dj] * wy2 + hrow[s3][dj] * wy3;
                if (score > max_s) {
                    float scale = expf(max_s - score);
                    sum_w = sum_w * scale + 1.0f;
                    res_x = res_x * scale + static_cast<float>(dj - R);
                    res_y = res_y * scale + off_y;
                    max_s = score;
                } else {
                    float w = expf(score - max_s);
                    sum_w += w;
                    res_x += w * static_cast<float>(dj - R);
                    res_y += w * off_y;
                }
            }
        }
    }

    float inv_sum = 1.0f / fmaxf(sum_w, 1e-12f);
    flow_out[flow_base0] = fx_in + res_x * inv_sum;
    flow_out[flow_base1] = fy_in + res_y * inv_sum;
}


} // namespace

extern "C" __declspec(dllexport) int blitz_ufm_refine(
    const void* first, const void* second, const float* flow, const float* bias, float* output,
    int batch, int height, int width, int patch, float temperature, cudaStream_t stream) {
    if (!first || !second || !flow || !bias || !output || batch <= 0 || height <= 0 || width <= 0 ||
        !(temperature > 0.f && std::isfinite(temperature)) || (patch != 5 && patch != 7 && patch != 9))
        return cudaErrorInvalidValue;
    const auto a = static_cast<const uint4*>(first);
    const auto b = static_cast<const uint4*>(second);
    const auto blocks = (int64_t(batch)*height*width+255)/256;
    const float inv_temp = 1.f/temperature;
    switch (patch) {
    case 5:
        ufm_classify_refine_c16_nhwc_kernel<5><<<blocks,256,0,stream>>>(
            a,b,flow,bias,output,batch,height,width,inv_temp);
        break;
    case 7:
        ufm_classify_refine_c16_nhwc_kernel<7><<<blocks,256,0,stream>>>(
            a,b,flow,bias,output,batch,height,width,inv_temp);
        break;
    case 9:
        ufm_classify_refine_c16_nhwc_kernel<9><<<blocks,256,0,stream>>>(
            a,b,flow,bias,output,batch,height,width,inv_temp);
        break;
    }
    return cudaGetLastError();
}
