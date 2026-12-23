#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace blitz {
inline void cuda_check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t size, bool mapped_host = false, bool write_combined = false) : size_(size) {
        if (!size)
            return;
        if (mapped_host) {
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host_), size*sizeof(T),
                                     cudaHostAllocMapped | (write_combined ? cudaHostAllocWriteCombined : 0)));
            const auto status = cudaHostGetDevicePointer(reinterpret_cast<void**>(&data_), host_, 0);
            if (status != cudaSuccess) {
                cudaFreeHost(host_);
                cuda_check(status);
            }
        } else {
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), size*sizeof(T)));
        }
    }
    ~DeviceBuffer() {
        if (host_)
            cudaFreeHost(host_);
        else
            cudaFree(data_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(DeviceBuffer other) noexcept {
        std::swap(data_, other.data_);
        std::swap(host_, other.host_);
        std::swap(size_, other.size_);
        return *this;
    }
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), host_(std::exchange(other.host_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}
    T* get() const { return data_; }
    T* host() const { return host_; }
    size_t size() const { return size_; }
    void clear() {
        if (size_)
            cuda_check(cudaMemset(data_, 0, size_*sizeof(T)));
    }
    void upload(const T* values, size_t count) {
        if (count > size_)
            throw std::out_of_range("Device upload exceeds buffer");
        if (count)
            cuda_check(cudaMemcpy(data_, values, count*sizeof(T), host_ ? cudaMemcpyDefault : cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> result(size_);
        if (size_)
            cuda_check(cudaMemcpy(result.data(), data_, size_*sizeof(T), host_ ? cudaMemcpyDefault : cudaMemcpyDeviceToHost));
        return result;
    }
private:
    T* data_{};
    T* host_{};
    size_t size_{};
};
}
