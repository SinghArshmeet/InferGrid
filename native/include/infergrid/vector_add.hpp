#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace infergrid {

/**
 * Per-stage timing breakdown (milliseconds) for a vector_add execution.
 */
struct VectorAddTimings {
    std::size_t n = 0;
    int block_size = 0;
    std::size_t grid_size = 0;
    double alloc_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double free_ms = 0.0;
    double total_ms = 0.0;
};

/**
 * Non-sensitive GPU hardware and CUDA runtime metadata.
 */
struct CudaDeviceInfo {
    int device_index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    std::size_t total_global_mem_bytes = 0;
    int multiprocessor_count = 0;
    int warp_size = 0;
    int max_threads_per_block = 0;
    int runtime_version = 0;
    int driver_version = 0;
};

/**
 * Pure C++17 CPU reference implementation: c[i] = a[i] + b[i].
 */
double vector_add_cpu(const float* a, const float* b, float* c, std::size_t n);

/**
 * One-shot custom CUDA implementation: allocates device buffers, copies inputs,
 * launches vector_add_kernel, copies result back, synchronizes, and frees via RAII.
 */
VectorAddTimings vector_add_cuda(
    const float* a,
    const float* b,
    float* c,
    std::size_t n,
    int block_size = 256,
    int device_index = 0
);

/**
 * Query active CUDA device properties and runtime/driver version numbers.
 */
CudaDeviceInfo get_cuda_device_info(int device_index = 0);

/**
 * Validate vector_add CUDA launch block size against [1, device.maxThreadsPerBlock].
 */
void validate_block_size(int block_size, int device_index = 0);

/**
 * Reusable CUDA workspace holding pre-allocated device buffers, stream, and events
 * so repeated benchmark calls separate transfer/kernel time from cudaMalloc/cudaFree.
 */
class VectorAddWorkspace {
public:
    explicit VectorAddWorkspace(std::size_t max_elements, int device_index = 0);
    ~VectorAddWorkspace() noexcept;

    VectorAddWorkspace(const VectorAddWorkspace&) = delete;
    VectorAddWorkspace& operator=(const VectorAddWorkspace&) = delete;
    VectorAddWorkspace(VectorAddWorkspace&&) noexcept;
    VectorAddWorkspace& operator=(VectorAddWorkspace&&) noexcept;

    std::size_t capacity() const noexcept;
    int device_index() const noexcept;

    /**
     * Execute H2D -> kernel -> D2H using pre-allocated device memory.
     */
    VectorAddTimings run_from_host(
        const float* a, const float* b, float* c, std::size_t n, int block_size = 256
    );

    /**
     * Upload host inputs once into the reusable device buffers (for kernel-only timing).
     */
    void upload_inputs(const float* a, const float* b, std::size_t n);

    /**
     * Execute kernel only on already-resident device buffers and synchronize event timing.
     */
    VectorAddTimings run_kernel_only(std::size_t n, int block_size = 256);

    /**
     * Download device output buffer back to host memory.
     */
    void download_output(float* c, std::size_t n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infergrid
