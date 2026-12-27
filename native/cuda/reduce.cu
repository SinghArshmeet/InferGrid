#include "infergrid/reduce.hpp"

#include "infergrid/cuda_error.hpp"
#include "infergrid/cuda_raii.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infergrid {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr int kWarpSize = 32;
constexpr unsigned int kFullWarpMask = 0xffffffffU;

double elapsed_ms_cpu(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

const char* variant_name(ReduceVariant v) {
    switch (v) {
        case ReduceVariant::Naive:
            return "naive";
        case ReduceVariant::SharedTree:
            return "shared_tree";
        case ReduceVariant::WarpShuffle:
            return "warp_shuffle";
        case ReduceVariant::Hierarchical:
            return "hierarchical";
    }
    throw std::invalid_argument("Unknown ReduceVariant");
}

void ensure_device(int device_index) {
    int count = 0;
    INFERGRID_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU devices discovered");
    }
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument("Invalid CUDA device_index");
    }
    INFERGRID_CUDA_CHECK(cudaSetDevice(device_index));
}

bool is_power_of_two(int x) { return x > 0 && (x & (x - 1)) == 0; }

void validate_block_size(int block_size, int device_index) {
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    if (block_size < kWarpSize || block_size > prop.maxThreadsPerBlock || !is_power_of_two(block_size)) {
        throw std::invalid_argument(
            "Reduction block_size must be a power of two in [32, " +
            std::to_string(prop.maxThreadsPerBlock) + "], got " + std::to_string(block_size)
        );
    }
}

__device__ __forceinline__ float combine_sum(float a, float b) { return a + b; }

// NaN-propagating max: matches IEEE/PyTorch semantics when NaN is present.
__device__ __forceinline__ float combine_max(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return __int_as_float(0x7fc00000);  // canonical quiet NaN
    }
    return a > b ? a : b;
}

template <bool IsMax>
__device__ __forceinline__ float identity_val() {
    if constexpr (IsMax) {
        return -INFINITY;
    } else {
        return 0.0F;
    }
}

template <bool IsMax>
__device__ __forceinline__ float combine_op(float a, float b) {
    if constexpr (IsMax) {
        return combine_max(a, b);
    } else {
        return combine_sum(a, b);
    }
}

/**
 * Variant A: Straightforward divergent modulo-indexed shared-memory reduction.
 * Intentionally demonstrates warp divergence and bank-conflict hazards vs Variant B.
 */
template <bool IsMax>
__global__ void reduce_naive_kernel(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
    extern __shared__ float smem[];
    const unsigned int tid = threadIdx.x;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + tid;
    smem[tid] = (idx < n) ? in[idx] : identity_val<IsMax>();
    __syncthreads();

    for (unsigned int s = 1U; s < blockDim.x; s *= 2U) {
        if ((tid % (2U * s)) == 0U) {
            smem[tid] = combine_op<IsMax>(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out[blockIdx.x] = smem[0];
    }
}

/**
 * Variant B: Conflict-free sequential-addressing shared-memory tree reduction.
 */
template <bool IsMax>
__global__ void reduce_shared_tree_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t n
) {
    extern __shared__ float smem[];
    const unsigned int tid = threadIdx.x;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + tid;
    smem[tid] = (idx < n) ? in[idx] : identity_val<IsMax>();
    __syncthreads();

    for (unsigned int s = blockDim.x / 2U; s > 0U; s >>= 1U) {
        if (tid < s) {
            smem[tid] = combine_op<IsMax>(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0U) {
        out[blockIdx.x] = smem[0];
    }
}

template <bool IsMax>
__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(kFullWarpMask, val, offset);
        val = combine_op<IsMax>(val, other);
    }
    return val;
}

template <bool IsMax>
__device__ __forceinline__ float block_reduce_warp_shuffle(float val, float* warp_smem) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp_id = threadIdx.x >> 5U;
    const unsigned int num_warps = blockDim.x >> 5U;

    val = warp_reduce<IsMax>(val);
    if (lane == 0U) {
        warp_smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0U) {
        val = (lane < num_warps) ? warp_smem[lane] : identity_val<IsMax>();
        val = warp_reduce<IsMax>(val);
    }
    return val;
}

/**
 * Variant C: Warp-shuffle reduction (one element per thread per block tile).
 */
template <bool IsMax>
__global__ void reduce_warp_shuffle_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t n
) {
    __shared__ float warp_smem[kWarpSize];
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const float val = (idx < n) ? in[idx] : identity_val<IsMax>();
    const float block_val = block_reduce_warp_shuffle<IsMax>(val, warp_smem);
    if (threadIdx.x == 0U) {
        out[blockIdx.x] = block_val;
    }
}

/**
 * Variant D: Grid-stride hierarchical warp-shuffle reduction.
 * Bounded grid maximizes SM occupancy and amortizes block launch/reduction overhead.
 */
template <bool IsMax>
__global__ void reduce_grid_stride_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t n
) {
    __shared__ float warp_smem[kWarpSize];
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    float acc = identity_val<IsMax>();
    for (std::size_t i = tid; i < n; i += stride) {
        acc = combine_op<IsMax>(acc, in[i]);
    }
    const float block_val = block_reduce_warp_shuffle<IsMax>(acc, warp_smem);
    if (threadIdx.x == 0U) {
        out[blockIdx.x] = block_val;
    }
}

std::size_t compute_initial_grid(
    std::size_t n, int block_size, ReduceVariant variant, int device_index
) {
    if (n == 0) {
        return 0;
    }
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    const std::size_t bs = static_cast<std::size_t>(block_size);
    const std::size_t full_grid = ((n - 1U) / bs) + 1U;
    if (variant == ReduceVariant::Hierarchical) {
        // Cap at 8 blocks/SM to saturate memory bandwidth without excess stage-2 traffic.
        const std::size_t cap = std::max<std::size_t>(1U, static_cast<std::size_t>(prop.multiProcessorCount) * 8U);
        return std::min(full_grid, cap);
    }
    if (full_grid > static_cast<std::size_t>(prop.maxGridSize[0])) {
        throw std::overflow_error("Reduction grid size exceeds maxGridSize[0]");
    }
    return full_grid;
}

template <bool IsMax>
void launch_reduce_stage(
    const float* d_in,
    float* d_out,
    std::size_t n,
    std::size_t grid,
    int block_size,
    ReduceVariant variant,
    cudaStream_t stream
) {
    const unsigned int g = static_cast<unsigned int>(grid);
    const unsigned int b = static_cast<unsigned int>(block_size);
    const std::size_t smem_bytes = static_cast<std::size_t>(block_size) * sizeof(float);
    switch (variant) {
        case ReduceVariant::Naive:
            reduce_naive_kernel<IsMax><<<g, b, smem_bytes, stream>>>(d_in, d_out, n);
            break;
        case ReduceVariant::SharedTree:
            reduce_shared_tree_kernel<IsMax><<<g, b, smem_bytes, stream>>>(d_in, d_out, n);
            break;
        case ReduceVariant::WarpShuffle:
            reduce_warp_shuffle_kernel<IsMax><<<g, b, 0, stream>>>(d_in, d_out, n);
            break;
        case ReduceVariant::Hierarchical:
            reduce_grid_stride_kernel<IsMax><<<g, b, 0, stream>>>(d_in, d_out, n);
            break;
    }
    INFERGRID_CUDA_CHECK_LAST("reduce kernel launch");
}

template <bool IsMax>
float launch_reduce_full(
    const float* d_in,
    float* d_tmp_a,
    float* d_tmp_b,
    std::size_t n,
    std::size_t first_grid,
    int block_size,
    ReduceVariant variant,
    cudaStream_t stream,
    float* host_out_ptr
) {
    launch_reduce_stage<IsMax>(d_in, d_tmp_a, n, first_grid, block_size, variant, stream);
    std::size_t cur_n = first_grid;
    float* src = d_tmp_a;
    float* dst = d_tmp_b;
    while (cur_n > 1U) {
        const std::size_t bs = static_cast<std::size_t>(block_size);
        const std::size_t next_grid = ((cur_n - 1U) / bs) + 1U;
        // Stage-2+ always uses warp-shuffle for deterministic minimal overhead.
        launch_reduce_stage<IsMax>(src, dst, cur_n, next_grid, block_size, ReduceVariant::WarpShuffle, stream);
        cur_n = next_grid;
        std::swap(src, dst);
    }
    if (host_out_ptr != nullptr) {
        INFERGRID_CUDA_CHECK(cudaMemcpyAsync(host_out_ptr, src, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    return 0.0F;
}

template <bool IsMax>
ReduceTimings run_reduce_e2e(
    const float* data,
    std::size_t n,
    ReduceVariant variant,
    int block_size,
    int device_index
) {
    ensure_device(device_index);
    validate_block_size(block_size, device_index);
    ReduceTimings t;
    t.n = n;
    t.block_size = block_size;
    t.variant = variant_name(variant);
    if (n == 0) {
        t.value = IsMax ? -std::numeric_limits<float>::infinity() : 0.0F;
        return t;
    }
    if (data == nullptr) {
        throw std::invalid_argument("reduce received null input pointer");
    }

    const auto t0 = SteadyClock::now();
    const std::size_t bytes = checked_buffer_bytes<float>(n);
    const std::size_t first_grid = compute_initial_grid(n, block_size, variant, device_index);
    t.grid_size = first_grid;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_tmp_a(first_grid);
    const std::size_t second_cap = std::max<std::size_t>(1U, ((first_grid - 1U) / static_cast<std::size_t>(block_size)) + 1U);
    DeviceBuffer<float> d_tmp_b(second_cap);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;

    float out_val = 0.0F;
    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), data, bytes, cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_reduce_full<IsMax>(
        d_in.get(), d_tmp_a.get(), d_tmp_b.get(), n, first_grid, block_size, variant, stream.get(), nullptr
    );
    ev2.record(stream.get());
    // Final result sits in d_tmp_a or d_tmp_b depending on reduction depth.
    std::size_t depth = 0;
    std::size_t cn = first_grid;
    while (cn > 1U) {
        cn = ((cn - 1U) / static_cast<std::size_t>(block_size)) + 1U;
        ++depth;
    }
    const float* final_ptr = (depth % 2U == 0U) ? d_tmp_a.get() : d_tmp_b.get();
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(&out_val, final_ptr, sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    t.value = out_val;
    return t;
}

}  // namespace

double reduce_sum_cpu_f64(const float* data, std::size_t n) {
    if (n == 0) {
        return 0.0;
    }
    if (data == nullptr) {
        throw std::invalid_argument("reduce_sum_cpu_f64 received null pointer");
    }
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += static_cast<double>(data[i]);
    }
    return acc;
}

double reduce_max_cpu_f64(const float* data, std::size_t n) {
    if (n == 0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (data == nullptr) {
        throw std::invalid_argument("reduce_max_cpu_f64 received null pointer");
    }
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(data[i]);
        if (std::isnan(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (v > m) {
            m = v;
        }
    }
    return m;
}

ReduceTimings reduce_sum_cuda(
    const float* data, std::size_t n, ReduceVariant variant, int block_size, int device_index
) {
    return run_reduce_e2e<false>(data, n, variant, block_size, device_index);
}

ReduceTimings reduce_max_cuda(
    const float* data, std::size_t n, ReduceVariant variant, int block_size, int device_index
) {
    return run_reduce_e2e<true>(data, n, variant, block_size, device_index);
}

ReduceTimings reduce_benchmark_resident(
    const float* host_data,
    std::size_t n,
    bool is_max,
    ReduceVariant variant,
    int block_size,
    int warmup,
    int repeats,
    int device_index
) {
    ensure_device(device_index);
    validate_block_size(block_size, device_index);
    ReduceTimings t;
    t.n = n;
    t.block_size = block_size;
    t.variant = variant_name(variant);
    if (n == 0) {
        t.value = is_max ? -std::numeric_limits<float>::infinity() : 0.0F;
        return t;
    }
    if (host_data == nullptr || repeats <= 0) {
        throw std::invalid_argument("Invalid arguments to reduce_benchmark_resident");
    }

    const std::size_t bytes = checked_buffer_bytes<float>(n);
    const std::size_t first_grid = compute_initial_grid(n, block_size, variant, device_index);
    const std::size_t second_cap = std::max<std::size_t>(1U, ((first_grid - 1U) / static_cast<std::size_t>(block_size)) + 1U);
    t.grid_size = first_grid;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_tmp_a(first_grid);
    DeviceBuffer<float> d_tmp_b(second_cap);
    CudaStream stream;
    CudaEvent ev0, ev1;

    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), host_data, bytes, cudaMemcpyHostToDevice, stream.get()));
    stream.synchronize();

    auto run_once = [&]() {
        if (is_max) {
            launch_reduce_full<true>(
                d_in.get(), d_tmp_a.get(), d_tmp_b.get(), n, first_grid, block_size, variant, stream.get(), nullptr
            );
        } else {
            launch_reduce_full<false>(
                d_in.get(), d_tmp_a.get(), d_tmp_b.get(), n, first_grid, block_size, variant, stream.get(), nullptr
            );
        }
    };
    for (int i = 0; i < warmup; ++i) {
        run_once();
    }
    stream.synchronize();

    ev0.record(stream.get());
    for (int i = 0; i < repeats; ++i) {
        run_once();
    }
    ev1.record(stream.get());
    ev1.synchronize();

    t.kernel_ms = static_cast<double>(CudaEvent::elapsed_ms(ev0, ev1)) / static_cast<double>(repeats);
    std::size_t depth = 0;
    std::size_t cn = first_grid;
    while (cn > 1U) {
        cn = ((cn - 1U) / static_cast<std::size_t>(block_size)) + 1U;
        ++depth;
    }
    const float* final_ptr = (depth % 2U == 0U) ? d_tmp_a.get() : d_tmp_b.get();
    float out_val = 0.0F;
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(&out_val, final_ptr, sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    stream.synchronize();
    t.value = out_val;
    t.total_ms = t.kernel_ms;
    return t;
}

}  // namespace infergrid
