#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace infergrid {

/**
 * Per-channel RGB normalization constants passed to preprocessing kernels by value.
 */
struct PreprocessParams {
    float mean[3] = {0.485F, 0.456F, 0.406F};
    float std[3] = {0.229F, 0.224F, 0.225F};
};

/**
 * Stage timing breakdown (milliseconds) for RGB UINT8 NHWC -> FP32 NCHW preprocessing.
 */
struct PreprocessTimings {
    std::size_t batch = 0;
    std::size_t height = 0;
    std::size_t width = 0;
    int block_size = 0;
    std::size_t grid_size = 0;
    double alloc_ms = 0.0;
    double stage_ms = 0.0;    // host memcpy into reusable pinned staging buffer
    double h2d_ms = 0.0;      // CUDA event H2D duration
    double kernel_ms = 0.0;   // CUDA event kernel duration (total for separate kernels)
    double d2h_ms = 0.0;      // CUDA event D2H duration (0 when GPU-resident)
    double free_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t output_generation = 0;  // monotonic workspace output token (0 = standalone)
};

/**
 * Validate NHWC RGB shape (overflow-safe), normalization parameters, and block size.
 */
void validate_preprocess_args(
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    int device_index
);

/**
 * Pure C++17 CPU reference: RGB UINT8 NHWC -> FP32 NCHW normalized.
 */
double preprocess_cpu_ref(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params
);

/**
 * Independently testable one-shot CUDA kernel: UINT8 -> FP32 [0, 1] scaling.
 */
PreprocessTimings uint8_to_fp32_cuda(
    const std::uint8_t* in_u8,
    float* out_f32,
    std::size_t count,
    int block_size = 256,
    int device_index = 0
);

/**
 * Independently testable one-shot CUDA kernel: FP32 NHWC -> FP32 NCHW transpose.
 */
PreprocessTimings hwc_to_chw_cuda(
    const float* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    int block_size = 256,
    int device_index = 0
);

/**
 * Independently testable one-shot CUDA kernel: FP32 NCHW per-channel normalization.
 */
PreprocessTimings normalize_nchw_cuda(
    const float* in_nchw,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size = 256,
    int device_index = 0
);

/**
 * One-shot separate 3-kernel CUDA pipeline (alloc -> H2D -> 3 kernels -> D2H -> free).
 */
PreprocessTimings preprocess_separate_cuda(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size = 256,
    int device_index = 0
);

/**
 * One-shot fused CUDA kernel pipeline (alloc -> H2D -> 1 kernel -> D2H -> free).
 */
PreprocessTimings preprocess_fused_cuda(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size = 256,
    int device_index = 0
);

/**
 * Reusable CUDA preprocessing workspace owning device buffers, optional pinned
 * host staging buffers, a non-blocking CUDA stream, and timing events.
 */
class PreprocessWorkspace {
public:
    explicit PreprocessWorkspace(
        std::size_t max_elements_per_image_x_batch,
        int device_index = 0,
        bool allocate_pinned_host = true
    );
    ~PreprocessWorkspace() noexcept;

    PreprocessWorkspace(const PreprocessWorkspace&) = delete;
    PreprocessWorkspace& operator=(const PreprocessWorkspace&) = delete;
    PreprocessWorkspace(PreprocessWorkspace&&) noexcept;
    PreprocessWorkspace& operator=(PreprocessWorkspace&&) noexcept;

    std::size_t capacity_elements() const noexcept;
    int device_index() const noexcept;
    bool has_pinned_host() const noexcept;
    std::uint64_t output_generation() const;

    /**
     * Separate 3-kernel path on reusable device buffers (pageable or pinned H2D/D2H).
     */
    PreprocessTimings run_separate(
        const std::uint8_t* in_nhwc,
        float* out_nchw,
        std::size_t batch,
        std::size_t height,
        std::size_t width,
        const PreprocessParams& params,
        int block_size = 256,
        bool use_pinned_staging = false,
        bool sync_transfers = false,
        bool copy_to_host = true
    );

    /**
     * Fused 1-kernel path on reusable device buffers (supports pageable vs pinned,
     * sync vs async transfers, and GPU-resident output when copy_to_host=false).
     */
    PreprocessTimings run_fused(
        const std::uint8_t* in_nhwc,
        float* out_nchw,
        std::size_t batch,
        std::size_t height,
        std::size_t width,
        const PreprocessParams& params,
        int block_size = 256,
        bool use_pinned_staging = false,
        bool sync_transfers = false,
        bool copy_to_host = true
    );

    /**
     * Upload raw UINT8 NHWC input once into d_in_u8 for kernel-only benchmarking.
     */
    void upload_uint8(const std::uint8_t* in_nhwc, std::size_t count);

    /**
     * Execute separate 3-kernel sequence strictly on resident device buffers.
     */
    PreprocessTimings run_separate_resident(
        std::size_t batch,
        std::size_t height,
        std::size_t width,
        const PreprocessParams& params,
        int block_size = 256
    );

    /**
     * Execute fused 1-kernel strictly on resident device buffers.
     */
    PreprocessTimings run_fused_resident(
        std::size_t batch,
        std::size_t height,
        std::size_t width,
        const PreprocessParams& params,
        int block_size = 256
    );

    /**
     * Download FP32 NCHW output from d_out_f32 into caller-provided host memory.
     * When expected_generation != 0, fails closed unless it matches the current
     * workspace output generation (preventing cross-thread silent overwrite reads).
     */
    void download_output(
        float* out_nchw,
        std::size_t count,
        std::uint64_t expected_generation = 0
    );

    /**
     * Copy FP32 NCHW output device-to-device straight into another GPU buffer
     * (e.g. PyTorch CUDA tensor.data_ptr()) with zero host round-trip.
     * When expected_generation != 0, fails closed unless it matches the current
     * workspace output generation.
     */
    void copy_output_to_device_ptr(
        std::uintptr_t dst_device_ptr,
        std::size_t count,
        std::uint64_t expected_generation = 0
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infergrid
