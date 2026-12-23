#include "training/gaussian_pages.hpp"
#include <cuda_runtime.h>

namespace blitz {
namespace {
__global__ void gather_metadata(const float* values, float* metadata, int rows) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row < rows) {
        metadata[row] = values[time*rows+row];
        metadata[rows+row] = values[log_width*rows+row];
        metadata[2*rows+row] = values[opacity_logit*rows+row];
    }
}
template<class T, bool load>
__global__ void transfer_fields(T* host, int rows, T* device, int slots,
                                const AdamPageTransfer* transfers, const int* row_indices) {
    const auto t = transfers[blockIdx.x];
    const int row = row_indices[t.page*adam_page_rows+threadIdx.x];
    if (row < 0 || row >= rows)
        return;
    const auto host_index = size_t(blockIdx.y)*rows+row;
    const auto device_index = (size_t(blockIdx.y)*slots+t.slot)*adam_page_rows+threadIdx.x;
    if constexpr (load)
        device[device_index] = host[host_index];
    else
        host[host_index] = device[device_index];
}
}

cudaError_t gather_gaussian_temporal_metadata(const float* values, float* metadata, int rows,
                                            cudaStream_t stream) {
    if (!rows)
        return cudaSuccess;
    gather_metadata<<<(rows+255)/256,256,0,stream>>>(values,metadata,rows);
    return cudaPeekAtLastError();
}

cudaError_t transfer_gaussian_pages(float* host_values, unsigned short* host_appearance, int rows,
                                   float* device_values, unsigned short* device_appearance, int slots,
                                   const AdamPageTransfer* transfers, int count, bool load,
                                   int value_fields, int appearance_fields, const int* row_indices,
                                   cudaStream_t stream) {
    if (!count)
        return cudaSuccess;
    if (load) {
        transfer_fields<float,true><<<dim3(count,value_fields),adam_page_rows,0,stream>>>(
            host_values,rows,device_values,slots,transfers,row_indices);
        if (appearance_fields)
            transfer_fields<unsigned short,true><<<dim3(count,appearance_fields),adam_page_rows,0,stream>>>(
                host_appearance,rows,device_appearance,slots,transfers,row_indices);
    } else {
        transfer_fields<float,false><<<dim3(count,value_fields),adam_page_rows,0,stream>>>(
            host_values,rows,device_values,slots,transfers,row_indices);
        if (appearance_fields)
            transfer_fields<unsigned short,false><<<dim3(count,appearance_fields),adam_page_rows,0,stream>>>(
                host_appearance,rows,device_appearance,slots,transfers,row_indices);
    }
    return cudaPeekAtLastError();
}
}
