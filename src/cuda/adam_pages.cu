#include "training/adam_pages.hpp"
#include "core/gaussians.hpp"
#include <cuda_runtime.h>

namespace blitz {
namespace {
__global__ void page_scores(const float* values, int rows, float start, float stop, unsigned* output,
                            const float* cached_values, const int* mapping, int cached_stride,
                            const float* temporal_metadata, const int* row_indices) {
    __shared__ unsigned scores[adam_page_rows];
    const int lane = threadIdx.x;
    const int row = row_indices ? row_indices[blockIdx.x*adam_page_rows+lane]
                                : blockIdx.x*adam_page_rows+lane;
    unsigned score = 0;
    if (row >= 0 && row < rows) {
        const int slot = mapping ? mapping[blockIdx.x] : -1;
        const int cached_row = slot*adam_page_rows+lane;
        const auto read = [&](int field) {
            if (temporal_metadata) {
                const int metadata_field = field == time ? 0 : field == log_width ? 1 : 2;
                return temporal_metadata[metadata_field*rows+row];
            }
            return slot < 0 ? values[field*rows+row]
                            : cached_values[field*cached_stride+cached_row];
        };
        const float mean = read(time);
        const float width = expf(fminf(8.f, fmaxf(-16.f, read(log_width))));
        const float opacity = 1.f/(1.f+expf(-read(opacity_logit)));
        const float cutoff = 1.f/255.f;
        if (opacity > cutoff) {
            const float radius = sqrtf(2.f*logf(opacity/cutoff))*width + 1e-6f;
            const float overlap = fminf(stop,mean+radius)-fmaxf(start,mean-radius);
            if (overlap >= 0)
                score = stop == start ? 256 : 1+unsigned(255.f*fminf(1.f,overlap/(stop-start)));
        }
    }
    scores[lane] = score;
    __syncthreads();
    for (int offset = adam_page_rows/2; offset; offset /= 2) {
        if (lane < offset)
            scores[lane] += scores[lane+offset];
        __syncthreads();
    }
    if (!lane)
        output[blockIdx.x] = scores[0];
}

template<bool load>
__global__ void transfer_pages(unsigned* host, int rows, unsigned* device, int slots,
                               const AdamPageTransfer* transfers) {
    const auto t = transfers[blockIdx.x];
    const int row = t.page*adam_page_rows+threadIdx.x;
    if (row >= rows)
        return;
    const auto host_index = size_t(blockIdx.y)*rows + row;
    const auto device_index = (size_t(blockIdx.y)*slots+t.slot)*adam_page_rows+threadIdx.x;
    if constexpr (load)
        device[device_index] = host[host_index];
    else
        host[host_index] = device[device_index];
}
}

cudaError_t score_adam_pages(const float* values, int rows, float start, float stop, unsigned* scores,
                             const float* cached_values, const int* mapping, int cached_stride,
                             const float* temporal_metadata, const int* row_indices, cudaStream_t stream) {
    page_scores<<<(rows+adam_page_rows-1)/adam_page_rows,adam_page_rows,0,stream>>>(
        values,rows,start,stop,scores,cached_values,mapping,cached_stride,temporal_metadata,row_indices);
    return cudaPeekAtLastError();
}

cudaError_t transfer_adam_pages(unsigned* host, int rows, unsigned* device, int slots,
                                const AdamPageTransfer* transfers, int count, bool load, int fields,
                                cudaStream_t stream) {
    const dim3 blocks(count,fields);
    if (load)
        transfer_pages<true><<<blocks,adam_page_rows,0,stream>>>(host,rows,device,slots,transfers);
    else
        transfer_pages<false><<<blocks,adam_page_rows,0,stream>>>(host,rows,device,slots,transfers);
    return cudaPeekAtLastError();
}
}
