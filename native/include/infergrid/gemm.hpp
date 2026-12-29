#pragma once

#include <cstddef>
#include <string>

namespace infergrid {

/**
 * FP32 matrix multiplication C[M,N] = A[M,K] * B[K,N] variants.
 */
enum class GemmVariant {
    Naive = 0,            // Global-memory thread-per-output baseline
    SharedTiled = 1,      // Shared-memory tiled (TILE = 8, 16, or 32)
    RegisterBlocked = 2,  // 2D register-blocked (BM=64, BN=64, BK=16, TM=4, TN=4)
    CublasPedantic = 3,   // Vendor cuBLAS SGEMM with CUBLAS_PEDANTIC_MATH (strict FP32, TF32 OFF)
};

/**
 * Timing and FLOP metadata returned by FP32 GEMM executions.
 */
struct GemmTimings {
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    int tile_size = 0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
    double gflops = 0.0;
    std::string variant;
    std::string math_mode;
};

/**
 * End-to-end CUDA FP32 GEMM C[M,N] = A[M,K] * B[K,N] (row-major contiguous).
 */
GemmTimings gemm_f32_cuda(
    const float* a,
    const float* b,
    float* c,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmVariant variant,
    int tile_size = 16,
    int device_index = 0
);

/**
 * Resident kernel-only GEMM benchmark (uploads A, B once, times repeats with CUDA events).
 * Writes final C matrix back to host if c_out != nullptr.
 */
GemmTimings gemm_f32_benchmark_resident(
    const float* a,
    const float* b,
    float* c_out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmVariant variant,
    int tile_size,
    int warmup,
    int repeats,
    int device_index = 0
);

}  // namespace infergrid
