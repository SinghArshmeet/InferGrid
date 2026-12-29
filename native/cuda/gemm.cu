#include "infergrid/gemm.hpp"

#include "infergrid/cuda_error.hpp"
#include "infergrid/cuda_raii.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <chrono>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace infergrid {

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms_cpu(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (a > 0 && b > (std::numeric_limits<std::size_t>::max() / a)) {
        throw std::overflow_error(std::string("Integer overflow computing ") + label);
    }
    return a * b;
}

const char* gemm_variant_name(GemmVariant v) {
    switch (v) {
        case GemmVariant::Naive:
            return "naive";
        case GemmVariant::SharedTiled:
            return "shared_tiled";
        case GemmVariant::RegisterBlocked:
            return "register_blocked";
        case GemmVariant::CublasPedantic:
            return "cublas_pedantic_fp32";
    }
    throw std::invalid_argument("Unknown GemmVariant");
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

class CublasHandle {
public:
    explicit CublasHandle(cudaStream_t stream) {
        check_cublas(cublasCreate(&handle_), "cublasCreate");
        check_cublas(cublasSetStream(handle_, stream), "cublasSetStream");
        // Strictly enforce IEEE FP32 (NO TF32 tensor cores!) for apples-to-apples comparisons.
        check_cublas(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
    }
    ~CublasHandle() noexcept {
        if (handle_ != nullptr) {
            (void)cublasDestroy(handle_);
        }
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() const noexcept { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;

    static void check_cublas(cublasStatus_t st, const char* ctx) {
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(
                std::string("cuBLAS error (") + std::to_string(static_cast<int>(st)) + ") in " + ctx
            );
        }
    }
};

/**
 * Variant A: Naive global-memory row-major GEMM.
 */
__global__ void gemm_naive_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    std::size_t M,
    std::size_t N,
    std::size_t K
) {
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t row =
        static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(blockDim.y) + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }
    float acc = 0.0F;
    const std::size_t a_row = row * K;
    for (std::size_t p = 0; p < K; ++p) {
        acc += A[a_row + p] * B[p * N + col];
    }
    C[row * N + col] = acc;
}

/**
 * Variant B: Shared-memory tiled row-major GEMM with +1 padding to reduce bank conflicts.
 * Full bounds checks support arbitrary rectangular and non-multiple dimensions.
 */
template <int TILE>
__global__ void gemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    std::size_t M,
    std::size_t N,
    std::size_t K
) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * TILE + static_cast<std::size_t>(ty);
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * TILE + static_cast<std::size_t>(tx);

    float acc = 0.0F;
    const std::size_t num_tiles = (K + static_cast<std::size_t>(TILE) - 1U) / static_cast<std::size_t>(TILE);
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const std::size_t a_col = t * static_cast<std::size_t>(TILE) + static_cast<std::size_t>(tx);
        const std::size_t b_row = t * static_cast<std::size_t>(TILE) + static_cast<std::size_t>(ty);

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0F;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0F;
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < TILE; ++p) {
            acc = fmaf(As[ty][p], Bs[p][tx], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

/**
 * Variant C: 2D register-blocked tiled GEMM.
 * Block tile: BM=64, BN=64, BK=16; Thread tile: TM=4, TN=4 -> 16x16 = 256 threads/block.
 * Each thread accumulates a 4x4 sub-tile in registers, boosting arithmetic intensity 4x
 * over basic shared-memory tiling.
 */
template <int BM = 64, int BN = 64, int BK = 16, int TM = 4, int TN = 4>
__global__ void gemm_reg_blocked_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    std::size_t M,
    std::size_t N,
    std::size_t K
) {
    // Bank-conflict-reduced shared tiles: As stored transposed [BK][BM + 1] for coalesced reg loads.
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];

    constexpr int threads_x = BN / TN;  // 16
    constexpr int threads_y = BM / TM;  // 16
    constexpr int num_threads = threads_x * threads_y;  // 256

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * threads_x + tx;

    const std::size_t block_row = static_cast<std::size_t>(blockIdx.y) * BM;
    const std::size_t block_col = static_cast<std::size_t>(blockIdx.x) * BN;

    float reg_c[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            reg_c[i][j] = 0.0F;
        }
    }

    const std::size_t num_tiles = (K + static_cast<std::size_t>(BK) - 1U) / static_cast<std::size_t>(BK);
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const std::size_t k_base = t * static_cast<std::size_t>(BK);

        // Cooperatively load BM*BK = 1024 elements of A (4 elements/thread)
        for (int idx = tid; idx < BM * BK; idx += num_threads) {
            const int r = idx / BK;
            const int c = idx % BK;
            const std::size_t gr = block_row + static_cast<std::size_t>(r);
            const std::size_t gc = k_base + static_cast<std::size_t>(c);
            As[c][r] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0F;
        }

        // Cooperatively load BK*BN = 1024 elements of B (4 elements/thread)
        for (int idx = tid; idx < BK * BN; idx += num_threads) {
            const int r = idx / BN;
            const int c = idx % BN;
            const std::size_t gr = k_base + static_cast<std::size_t>(r);
            const std::size_t gc = block_col + static_cast<std::size_t>(c);
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0F;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            float reg_a[TM];
            float reg_b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                reg_a[i] = As[p][ty * TM + i];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_b[j] = Bs[p][tx * TN + j];
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] = fmaf(reg_a[i], reg_b[j], reg_c[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const std::size_t gr = block_row + static_cast<std::size_t>(ty * TM + i);
        if (gr >= M) {
            continue;
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const std::size_t gc = block_col + static_cast<std::size_t>(tx * TN + j);
            if (gc < N) {
                C[gr * N + gc] = reg_c[i][j];
            }
        }
    }
}

void launch_gemm_kernel(
    const float* d_a,
    const float* d_b,
    float* d_c,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmVariant variant,
    int tile_size,
    cudaStream_t stream,
    CublasHandle* cublas
) {
    if (m == 0 || n == 0 || k == 0) {
        return;
    }
    if (variant == GemmVariant::CublasPedantic) {
        if (cublas == nullptr) {
            throw std::runtime_error("CublasHandle missing for CublasPedantic");
        }
        // Row-major C[M,N] = A[M,K] * B[K,N]  <==>  Col-major C^T[N,M] = B^T[N,K] * A^T[K,M].
        const float alpha = 1.0F;
        const float beta = 0.0F;
        const cublasStatus_t st = cublasSgemm(
            cublas->get(),
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(n),
            static_cast<int>(m),
            static_cast<int>(k),
            &alpha,
            d_b,
            static_cast<int>(n),
            d_a,
            static_cast<int>(k),
            &beta,
            d_c,
            static_cast<int>(n)
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasSgemm failed with status " + std::to_string(static_cast<int>(st)));
        }
        return;
    }
    if (variant == GemmVariant::Naive) {
        dim3 block(16, 16);
        dim3 grid(
            static_cast<unsigned int>((n + 15U) / 16U),
            static_cast<unsigned int>((m + 15U) / 16U)
        );
        gemm_naive_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
        INFERGRID_CUDA_CHECK_LAST("gemm_naive_kernel launch");
        return;
    }
    if (variant == GemmVariant::SharedTiled) {
        if (tile_size == 8) {
            dim3 block(8, 8);
            dim3 grid(static_cast<unsigned int>((n + 7U) / 8U), static_cast<unsigned int>((m + 7U) / 8U));
            gemm_tiled_kernel<8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
        } else if (tile_size == 16) {
            dim3 block(16, 16);
            dim3 grid(static_cast<unsigned int>((n + 15U) / 16U), static_cast<unsigned int>((m + 15U) / 16U));
            gemm_tiled_kernel<16><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
        } else if (tile_size == 32) {
            dim3 block(32, 32);
            dim3 grid(static_cast<unsigned int>((n + 31U) / 32U), static_cast<unsigned int>((m + 31U) / 32U));
            gemm_tiled_kernel<32><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
        } else {
            throw std::invalid_argument("SharedTiled tile_size must be 8, 16, or 32");
        }
        INFERGRID_CUDA_CHECK_LAST("gemm_tiled_kernel launch");
        return;
    }
    if (variant == GemmVariant::RegisterBlocked) {
        dim3 block(16, 16);
        dim3 grid(static_cast<unsigned int>((n + 63U) / 64U), static_cast<unsigned int>((m + 63U) / 64U));
        gemm_reg_blocked_kernel<64, 64, 16, 4, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
        INFERGRID_CUDA_CHECK_LAST("gemm_reg_blocked_kernel launch");
        return;
    }
    throw std::invalid_argument("Unsupported GemmVariant");
}

double compute_gflops(std::size_t m, std::size_t n, std::size_t k, double ms) {
    if (ms <= 0.0 || m == 0 || n == 0 || k == 0) {
        return 0.0;
    }
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    return flops / (ms * 1e-3) / 1e9;
}

}  // namespace

GemmTimings gemm_f32_cuda(
    const float* a,
    const float* b,
    float* c,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmVariant variant,
    int tile_size,
    int device_index
) {
    ensure_device(device_index);
    const std::size_t sz_a = checked_mul(m, k, "M*K");
    const std::size_t sz_b = checked_mul(k, n, "K*N");
    const std::size_t sz_c = checked_mul(m, n, "M*N");
    GemmTimings t;
    t.m = m;
    t.n = n;
    t.k = k;
    t.tile_size = (variant == GemmVariant::RegisterBlocked) ? 64 : tile_size;
    t.variant = gemm_variant_name(variant);
    t.math_mode = (variant == GemmVariant::CublasPedantic) ? "CUBLAS_PEDANTIC_MATH (strict FP32, TF32 OFF)" : "IEEE FP32 (CUDA cores)";
    if (sz_c == 0) {
        return t;
    }
    if (sz_a == 0 || sz_b == 0) {
        if (c == nullptr) {
            throw std::invalid_argument("gemm_f32_cuda received null C pointer");
        }
        for (std::size_t i = 0; i < sz_c; ++i) {
            c[i] = 0.0F;
        }
        return t;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("gemm_f32_cuda received null pointer");
    }

    const auto t0 = SteadyClock::now();
    DeviceBuffer<float> d_a(sz_a);
    DeviceBuffer<float> d_b(sz_b);
    DeviceBuffer<float> d_c(sz_c);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    std::unique_ptr<CublasHandle> cublas;
    if (variant == GemmVariant::CublasPedantic) {
        cublas = std::make_unique<CublasHandle>(stream.get());
    }

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_a.get(), a, checked_buffer_bytes<float>(sz_a), cudaMemcpyHostToDevice, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_b.get(), b, checked_buffer_bytes<float>(sz_b), cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_gemm_kernel(d_a.get(), d_b.get(), d_c.get(), m, n, k, variant, tile_size, stream.get(), cublas.get());
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(c, d_c.get(), checked_buffer_bytes<float>(sz_c), cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    t.gflops = compute_gflops(m, n, k, t.kernel_ms);
    return t;
}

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
    int device_index
) {
    ensure_device(device_index);
    const std::size_t sz_a = checked_mul(m, k, "M*K");
    const std::size_t sz_b = checked_mul(k, n, "K*N");
    const std::size_t sz_c = checked_mul(m, n, "M*N");
    GemmTimings t;
    t.m = m;
    t.n = n;
    t.k = k;
    t.tile_size = (variant == GemmVariant::RegisterBlocked) ? 64 : tile_size;
    t.variant = gemm_variant_name(variant);
    t.math_mode = (variant == GemmVariant::CublasPedantic) ? "CUBLAS_PEDANTIC_MATH (strict FP32, TF32 OFF)" : "IEEE FP32 (CUDA cores)";
    if (sz_a == 0 || sz_b == 0 || sz_c == 0) {
        return t;
    }
    if (a == nullptr || b == nullptr || repeats <= 0) {
        throw std::invalid_argument("Invalid arguments to gemm_f32_benchmark_resident");
    }

    DeviceBuffer<float> d_a(sz_a);
    DeviceBuffer<float> d_b(sz_b);
    DeviceBuffer<float> d_c(sz_c);
    CudaStream stream;
    CudaEvent ev0, ev1;
    std::unique_ptr<CublasHandle> cublas;
    if (variant == GemmVariant::CublasPedantic) {
        cublas = std::make_unique<CublasHandle>(stream.get());
    }

    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_a.get(), a, checked_buffer_bytes<float>(sz_a), cudaMemcpyHostToDevice, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_b.get(), b, checked_buffer_bytes<float>(sz_b), cudaMemcpyHostToDevice, stream.get()));
    stream.synchronize();

    for (int i = 0; i < warmup; ++i) {
        launch_gemm_kernel(d_a.get(), d_b.get(), d_c.get(), m, n, k, variant, tile_size, stream.get(), cublas.get());
    }
    stream.synchronize();

    ev0.record(stream.get());
    for (int i = 0; i < repeats; ++i) {
        launch_gemm_kernel(d_a.get(), d_b.get(), d_c.get(), m, n, k, variant, tile_size, stream.get(), cublas.get());
    }
    ev1.record(stream.get());
    ev1.synchronize();

    t.kernel_ms = static_cast<double>(CudaEvent::elapsed_ms(ev0, ev1)) / static_cast<double>(repeats);
    t.total_ms = t.kernel_ms;
    t.gflops = compute_gflops(m, n, k, t.kernel_ms);
    if (c_out != nullptr) {
        INFERGRID_CUDA_CHECK(cudaMemcpyAsync(c_out, d_c.get(), checked_buffer_bytes<float>(sz_c), cudaMemcpyDeviceToHost, stream.get()));
        stream.synchronize();
    }
    return t;
}

}  // namespace infergrid
