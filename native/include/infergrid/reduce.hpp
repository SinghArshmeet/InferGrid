#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace infergrid {

/**
 * Progressive parallel reduction variants for FP32 sum and max.
 */
enum class ReduceVariant {
    Naive = 0,         // Divergent shared-memory modulo indexing baseline
    SharedTree = 1,    // Conflict-free sequential-addressing shared-memory tree
    WarpShuffle = 2,   // Intra-warp __shfl_down_sync + minimal shared memory
    Hierarchical = 3,  // Grid-stride multi-block warp-shuffle + deterministic stage-2
};

/**
 * Timing and metadata returned by FP32 parallel reductions.
 */
struct ReduceTimings {
    std::size_t n = 0;
    int block_size = 0;
    std::size_t grid_size = 0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
    float value = 0.0F;
    std::string variant;
};

/**
 * Independent CPU FP64-accumulated reference reductions.
 * Empty semantics: sum([]) = 0.0, max([]) = -infinity.
 */
double reduce_sum_cpu_f64(const float* data, std::size_t n);
double reduce_max_cpu_f64(const float* data, std::size_t n);

/**
 * End-to-end CUDA FP32 sum reduction (alloc -> H2D -> kernel -> D2H -> free).
 */
ReduceTimings reduce_sum_cuda(
    const float* data,
    std::size_t n,
    ReduceVariant variant,
    int block_size = 256,
    int device_index = 0
);

/**
 * End-to-end CUDA FP32 max reduction (alloc -> H2D -> kernel -> D2H -> free).
 */
ReduceTimings reduce_max_cuda(
    const float* data,
    std::size_t n,
    ReduceVariant variant,
    int block_size = 256,
    int device_index = 0
);

/**
 * Resident kernel-only benchmark returning median-ready single-run GPU event timings.
 */
ReduceTimings reduce_benchmark_resident(
    const float* host_data,
    std::size_t n,
    bool is_max,
    ReduceVariant variant,
    int block_size,
    int warmup,
    int repeats,
    int device_index = 0
);

}  // namespace infergrid
