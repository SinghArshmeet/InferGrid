#include "infergrid/vector_add.hpp"

#include "infergrid/cuda_error.hpp"
#include "infergrid/cuda_raii.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace infergrid {

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms_cpu(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

/**
 * Custom CUDA FP32 vector addition kernel: c[i] = a[i] + b[i].
 *
 * Thread mapping (1D grid of 1D thread blocks):
 *   global_idx = blockIdx.x * blockDim.x + threadIdx.x
 *
 * Each thread processes one FP32 element if global_idx < n. The bounds guard
 * prevents out-of-bounds global memory reads/writes whenever n is not an exact
 * multiple of blockDim.x (the tail block has idle threads).
 */
__global__ void vector_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

std::size_t compute_grid_size(std::size_t n, int block_size, int max_grid_x) {
    if (n == 0) {
        return 0;
    }
    const auto bs = static_cast<std::size_t>(block_size);
    // Overflow-safe ceil(n / bs): avoids n + bs - 1 wrapping past SIZE_MAX.
    const std::size_t grid = ((n - 1U) / bs) + 1U;
    if (grid > static_cast<std::size_t>(max_grid_x)) {
        throw std::overflow_error(
            "Computed CUDA grid size " + std::to_string(grid) + " exceeds maxGridSize[0]=" +
            std::to_string(max_grid_x)
        );
    }
    return grid;
}

int get_max_grid_x(int device_index) {
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    return prop.maxGridSize[0];
}

void ensure_device_selected(int device_index) {
    int count = 0;
    INFERGRID_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU devices discovered");
    }
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument(
            "Invalid CUDA device_index " + std::to_string(device_index) + " (device count=" +
            std::to_string(count) + ")"
        );
    }
    INFERGRID_CUDA_CHECK(cudaSetDevice(device_index));
}

}  // namespace

void validate_block_size(int block_size, int device_index) {
    ensure_device_selected(device_index);
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    if (block_size <= 0 || block_size > prop.maxThreadsPerBlock) {
        throw std::invalid_argument(
            "block_size must be in [1, " + std::to_string(prop.maxThreadsPerBlock) +
            "], got " + std::to_string(block_size)
        );
    }
}

CudaDeviceInfo get_cuda_device_info(int device_index) {
    ensure_device_selected(device_index);
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    int rt_ver = 0;
    int drv_ver = 0;
    INFERGRID_CUDA_CHECK(cudaRuntimeGetVersion(&rt_ver));
    INFERGRID_CUDA_CHECK(cudaDriverGetVersion(&drv_ver));

    CudaDeviceInfo info;
    info.device_index = device_index;
    info.name = prop.name;
    info.compute_major = prop.major;
    info.compute_minor = prop.minor;
    info.total_global_mem_bytes = prop.totalGlobalMem;
    info.multiprocessor_count = prop.multiProcessorCount;
    info.warp_size = prop.warpSize;
    info.max_threads_per_block = prop.maxThreadsPerBlock;
    info.runtime_version = rt_ver;
    info.driver_version = drv_ver;
    return info;
}

VectorAddTimings vector_add_cuda(
    const float* a,
    const float* b,
    float* c,
    std::size_t n,
    int block_size,
    int device_index
) {
    VectorAddTimings timings;
    timings.n = n;
    timings.block_size = block_size;

    validate_block_size(block_size, device_index);
    if (n == 0) {
        return timings;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("vector_add_cuda received null pointer for non-empty input");
    }

    const auto t_total0 = SteadyClock::now();
    const std::size_t bytes = checked_buffer_bytes<float>(n);
    const std::size_t grid_size = compute_grid_size(n, block_size, get_max_grid_x(device_index));
    timings.grid_size = grid_size;

    // 1. Allocate device buffers and stream/events using RAII ownership.
    const auto t_alloc0 = SteadyClock::now();
    DeviceBuffer<float> d_a(n);
    DeviceBuffer<float> d_b(n);
    DeviceBuffer<float> d_c(n);
    CudaStream stream;
    CudaEvent ev_h2d_start;
    CudaEvent ev_h2d_stop;
    CudaEvent ev_k_start;
    CudaEvent ev_k_stop;
    CudaEvent ev_d2h_start;
    CudaEvent ev_d2h_stop;
    const auto t_alloc1 = SteadyClock::now();
    timings.alloc_ms = elapsed_ms_cpu(t_alloc0, t_alloc1);

    // 2. Host-to-device transfers (timed on stream with CUDA events).
    ev_h2d_start.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_a.get(), a, bytes, cudaMemcpyHostToDevice, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_b.get(), b, bytes, cudaMemcpyHostToDevice, stream.get()));
    ev_h2d_stop.record(stream.get());

    // 3. Launch custom kernel and check synchronous launch errors immediately.
    ev_k_start.record(stream.get());
    vector_add_kernel<<<static_cast<unsigned int>(grid_size), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_a.get(), d_b.get(), d_c.get(), n
    );
    INFERGRID_CUDA_CHECK_LAST("vector_add_kernel launch");
    ev_k_stop.record(stream.get());

    // 4. Device-to-host transfer.
    ev_d2h_start.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(c, d_c.get(), bytes, cudaMemcpyDeviceToHost, stream.get()));
    ev_d2h_stop.record(stream.get());

    // 5. Synchronize stream to catch asynchronous execution faults and finalize timings.
    stream.synchronize();
    timings.h2d_ms = static_cast<double>(CudaEvent::elapsed_ms(ev_h2d_start, ev_h2d_stop));
    timings.kernel_ms = static_cast<double>(CudaEvent::elapsed_ms(ev_k_start, ev_k_stop));
    timings.d2h_ms = static_cast<double>(CudaEvent::elapsed_ms(ev_d2h_start, ev_d2h_stop));

    // 6. Explicit release timing (RAII destructors remain safe if any step throws earlier).
    const auto t_free0 = SteadyClock::now();
    d_a.reset();
    d_b.reset();
    d_c.reset();
    const auto t_free1 = SteadyClock::now();
    timings.free_ms = elapsed_ms_cpu(t_free0, t_free1);

    const auto t_total1 = SteadyClock::now();
    timings.total_ms = elapsed_ms_cpu(t_total0, t_total1);
    return timings;
}

struct VectorAddWorkspace::Impl {
    std::size_t max_elements = 0;
    int device_index = 0;
    DeviceBuffer<float> d_a;
    DeviceBuffer<float> d_b;
    DeviceBuffer<float> d_c;
    CudaStream stream;
    CudaEvent ev_h2d_start;
    CudaEvent ev_h2d_stop;
    CudaEvent ev_k_start;
    CudaEvent ev_k_stop;
    CudaEvent ev_d2h_start;
    CudaEvent ev_d2h_stop;

    Impl(std::size_t cap, int dev_idx)
        : max_elements(cap),
          device_index(dev_idx),
          d_a(cap),
          d_b(cap),
          d_c(cap) {}
};

VectorAddWorkspace::VectorAddWorkspace(std::size_t max_elements, int device_index) {
    ensure_device_selected(device_index);
    impl_ = std::make_unique<Impl>(max_elements, device_index);
}

VectorAddWorkspace::~VectorAddWorkspace() noexcept = default;
VectorAddWorkspace::VectorAddWorkspace(VectorAddWorkspace&&) noexcept = default;
VectorAddWorkspace& VectorAddWorkspace::operator=(VectorAddWorkspace&&) noexcept = default;

std::size_t VectorAddWorkspace::capacity() const noexcept {
    return impl_ ? impl_->max_elements : 0;
}

int VectorAddWorkspace::device_index() const noexcept {
    return impl_ ? impl_->device_index : -1;
}

VectorAddTimings VectorAddWorkspace::run_from_host(
    const float* a, const float* b, float* c, std::size_t n, int block_size
) {
    if (!impl_) {
        throw std::runtime_error("VectorAddWorkspace has been moved from");
    }
    if (n > impl_->max_elements) {
        throw std::invalid_argument(
            "Input length " + std::to_string(n) + " exceeds workspace capacity " +
            std::to_string(impl_->max_elements)
        );
    }
    validate_block_size(block_size, impl_->device_index);

    VectorAddTimings timings;
    timings.n = n;
    timings.block_size = block_size;
    if (n == 0) {
        return timings;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("run_from_host received null pointer for non-empty input");
    }

    const auto t_total0 = SteadyClock::now();
    const std::size_t bytes = checked_buffer_bytes<float>(n);
    const std::size_t grid_size =
        compute_grid_size(n, block_size, get_max_grid_x(impl_->device_index));
    timings.grid_size = grid_size;

    impl_->ev_h2d_start.record(impl_->stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(impl_->d_a.get(), a, bytes, cudaMemcpyHostToDevice, impl_->stream.get())
    );
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(impl_->d_b.get(), b, bytes, cudaMemcpyHostToDevice, impl_->stream.get())
    );
    impl_->ev_h2d_stop.record(impl_->stream.get());

    impl_->ev_k_start.record(impl_->stream.get());
    vector_add_kernel<<<static_cast<unsigned int>(grid_size), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_a.get(), impl_->d_b.get(), impl_->d_c.get(), n
    );
    INFERGRID_CUDA_CHECK_LAST("vector_add_kernel launch (workspace)");
    impl_->ev_k_stop.record(impl_->stream.get());

    impl_->ev_d2h_start.record(impl_->stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(c, impl_->d_c.get(), bytes, cudaMemcpyDeviceToHost, impl_->stream.get())
    );
    impl_->ev_d2h_stop.record(impl_->stream.get());

    impl_->stream.synchronize();
    const auto t_total1 = SteadyClock::now();

    timings.h2d_ms = static_cast<double>(
        CudaEvent::elapsed_ms(impl_->ev_h2d_start, impl_->ev_h2d_stop)
    );
    timings.kernel_ms = static_cast<double>(
        CudaEvent::elapsed_ms(impl_->ev_k_start, impl_->ev_k_stop)
    );
    timings.d2h_ms = static_cast<double>(
        CudaEvent::elapsed_ms(impl_->ev_d2h_start, impl_->ev_d2h_stop)
    );
    timings.total_ms = elapsed_ms_cpu(t_total0, t_total1);
    return timings;
}

void VectorAddWorkspace::upload_inputs(const float* a, const float* b, std::size_t n) {
    if (!impl_) {
        throw std::runtime_error("VectorAddWorkspace has been moved from");
    }
    if (n > impl_->max_elements) {
        throw std::invalid_argument("upload_inputs length exceeds workspace capacity");
    }
    if (n == 0) {
        return;
    }
    if (a == nullptr || b == nullptr) {
        throw std::invalid_argument("upload_inputs received null pointer");
    }
    ensure_device_selected(impl_->device_index);
    const std::size_t bytes = checked_buffer_bytes<float>(n);
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(impl_->d_a.get(), a, bytes, cudaMemcpyHostToDevice, impl_->stream.get())
    );
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(impl_->d_b.get(), b, bytes, cudaMemcpyHostToDevice, impl_->stream.get())
    );
    impl_->stream.synchronize();
}

VectorAddTimings VectorAddWorkspace::run_kernel_only(std::size_t n, int block_size) {
    if (!impl_) {
        throw std::runtime_error("VectorAddWorkspace has been moved from");
    }
    if (n > impl_->max_elements) {
        throw std::invalid_argument("run_kernel_only length exceeds workspace capacity");
    }
    validate_block_size(block_size, impl_->device_index);

    VectorAddTimings timings;
    timings.n = n;
    timings.block_size = block_size;
    if (n == 0) {
        return timings;
    }

    const auto t_total0 = SteadyClock::now();
    const std::size_t grid_size =
        compute_grid_size(n, block_size, get_max_grid_x(impl_->device_index));
    timings.grid_size = grid_size;

    impl_->ev_k_start.record(impl_->stream.get());
    vector_add_kernel<<<static_cast<unsigned int>(grid_size), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_a.get(), impl_->d_b.get(), impl_->d_c.get(), n
    );
    INFERGRID_CUDA_CHECK_LAST("vector_add_kernel launch (kernel-only)");
    impl_->ev_k_stop.record(impl_->stream.get());

    impl_->ev_k_stop.synchronize();
    const auto t_total1 = SteadyClock::now();
    timings.kernel_ms = static_cast<double>(
        CudaEvent::elapsed_ms(impl_->ev_k_start, impl_->ev_k_stop)
    );
    timings.total_ms = elapsed_ms_cpu(t_total0, t_total1);
    return timings;
}

void VectorAddWorkspace::download_output(float* c, std::size_t n) {
    if (!impl_) {
        throw std::runtime_error("VectorAddWorkspace has been moved from");
    }
    if (n > impl_->max_elements) {
        throw std::invalid_argument("download_output length exceeds workspace capacity");
    }
    if (n == 0) {
        return;
    }
    if (c == nullptr) {
        throw std::invalid_argument("download_output received null pointer");
    }
    ensure_device_selected(impl_->device_index);
    const std::size_t bytes = checked_buffer_bytes<float>(n);
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(c, impl_->d_c.get(), bytes, cudaMemcpyDeviceToHost, impl_->stream.get())
    );
    impl_->stream.synchronize();
}

}  // namespace infergrid
