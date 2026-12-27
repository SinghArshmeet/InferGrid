#pragma once

#include "infergrid/cuda_error.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infergrid {

/**
 * Overflow-safe byte-size computation for typed buffer allocations.
 */
template <typename T>
inline std::size_t checked_buffer_bytes(std::size_t count) {
    if (count > (std::numeric_limits<std::size_t>::max() / sizeof(T))) {
        throw std::overflow_error("CUDA buffer byte size overflows size_t");
    }
    return count * sizeof(T);
}

/**
 * Move-only RAII wrapper owning a typed contiguous CUDA device allocation.
 * Guarantees cudaFree() runs even when exceptions unwind the stack.
 */
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;

    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            const std::size_t num_bytes = checked_buffer_bytes<T>(count_);
            void* raw = nullptr;
            INFERGRID_CUDA_CHECK(cudaMalloc(&raw, num_bytes));
            ptr_ = static_cast<T*>(raw);
        }
    }

    ~DeviceBuffer() noexcept { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            // Destructors must never throw; ignore cleanup errors during unwinding.
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void ensure_capacity(std::size_t count) {
        if (count > count_) {
            DeviceBuffer<T> replacement(count);
            *this = std::move(replacement);
        }
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

/**
 * Move-only RAII wrapper owning a typed page-locked (pinned) host allocation.
 */
template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() noexcept = default;

    explicit PinnedHostBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            const std::size_t num_bytes = checked_buffer_bytes<T>(count_);
            void* raw = nullptr;
            INFERGRID_CUDA_CHECK(cudaMallocHost(&raw, num_bytes));
            ptr_ = static_cast<T*>(raw);
        }
    }

    ~PinnedHostBuffer() noexcept { reset(); }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFreeHost(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

/**
 * Move-only RAII wrapper owning a non-default CUDA stream.
 */
class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) {
        INFERGRID_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    ~CudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr)) {}

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            if (stream_ != nullptr) {
                (void)cudaStreamDestroy(stream_);
            }
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    cudaStream_t get() const noexcept { return stream_; }

    void synchronize() const { INFERGRID_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

private:
    cudaStream_t stream_ = nullptr;
};

/**
 * Move-only RAII wrapper owning a CUDA event used for accurate GPU timing.
 */
class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDefault) {
        INFERGRID_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
    }

    ~CudaEvent() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept
        : event_(std::exchange(other.event_, nullptr)) {}

    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            if (event_ != nullptr) {
                (void)cudaEventDestroy(event_);
            }
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    cudaEvent_t get() const noexcept { return event_; }

    void record(cudaStream_t stream) const {
        INFERGRID_CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void synchronize() const { INFERGRID_CUDA_CHECK(cudaEventSynchronize(event_)); }

    static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
        float ms = 0.0F;
        INFERGRID_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
        return ms;
    }

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace infergrid
