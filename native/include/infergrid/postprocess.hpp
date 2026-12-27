#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace infergrid {

constexpr int kMaxTopK = 64;

enum class SoftmaxVariant {
    MultiStage = 0,   // 3 separate kernels + global intermediate buffers
    SharedMem = 1,    // Single block/row using shared-memory tree reductions
    WarpShuffle = 2,  // Single block/row using __shfl_down_sync reductions
    FusedOnline = 3,  // Single-pass online softmax (m, d) + normalize
};

struct PostprocessTimings {
    std::size_t batch = 0;
    std::size_t classes = 0;
    int k = 0;
    int block_size = 0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
    std::size_t host_output_bytes = 0;
    std::size_t intermediate_bytes = 0;
    int kernel_launches = 0;
    std::uint64_t output_generation = 0;
    std::string variant;
};

/**
 * Independent CPU FP64-precision stable row-wise softmax reference.
 */
void softmax_cpu_f64(const float* in, float* out, std::size_t batch, std::size_t classes);

/**
 * Deterministic CPU Top-K reference (lower class index wins equal-value ties;
 * non-NaN always beats NaN; equal NaNs broken by lower index).
 */
void topk_cpu_ref(
    const float* in,
    float* out_vals,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k
);

/**
 * End-to-end CUDA batched row-wise FP32 softmax.
 */
PostprocessTimings softmax_cuda(
    const float* in,
    float* out,
    std::size_t batch,
    std::size_t classes,
    SoftmaxVariant variant,
    int block_size = 256,
    int device_index = 0
);

/**
 * Resident CUDA softmax benchmark (uploads once, measures kernel_ms with CUDA events).
 */
PostprocessTimings softmax_benchmark_resident(
    const float* in,
    float* out_opt,
    std::size_t batch,
    std::size_t classes,
    SoftmaxVariant variant,
    int block_size,
    int warmup,
    int repeats,
    int device_index = 0
);

/**
 * End-to-end CUDA batched deterministic Top-K selection.
 */
PostprocessTimings topk_cuda(
    const float* in,
    float* out_vals,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size = 256,
    int device_index = 0
);

/**
 * Separate custom CUDA softmax + Top-K (allocates full [B, C] probability intermediate).
 */
PostprocessTimings softmax_topk_separate_cuda(
    const float* in,
    float* out_probs,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size = 256,
    int device_index = 0
);

/**
 * Fused CUDA exact full-distribution online softmax + Top-K.
 * Selects Top-K logits BEFORE materializing only K probabilities per row.
 * Zero [B, C] intermediate allocation, only B * K * (4 + 8) bytes D2H!
 */
PostprocessTimings softmax_topk_fused_cuda(
    const float* in,
    float* out_probs,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size = 256,
    int device_index = 0
);

/**
 * Reusable GPU-resident postprocessing workspace with mutex + generation ownership.
 * Supports zero-host-roundtrip testing on resident logits.
 */
class PostprocessWorkspace {
public:
    PostprocessWorkspace(std::size_t max_batch, std::size_t max_classes, int max_k = kMaxTopK, int device_index = 0);
    ~PostprocessWorkspace() noexcept;

    PostprocessWorkspace(const PostprocessWorkspace&) = delete;
    PostprocessWorkspace& operator=(const PostprocessWorkspace&) = delete;
    PostprocessWorkspace(PostprocessWorkspace&&) noexcept;
    PostprocessWorkspace& operator=(PostprocessWorkspace&&) noexcept;

    std::size_t max_batch() const noexcept;
    std::size_t max_classes() const noexcept;
    int max_k() const noexcept;
    int device_index() const noexcept;
    std::uint64_t output_generation() const;

    void upload_logits(const float* host_logits, std::size_t batch, std::size_t classes);
    void copy_logits_from_device_ptr(std::uintptr_t src_device_ptr, std::size_t batch, std::size_t classes);

    PostprocessTimings run_fused_resident(
        std::size_t batch, std::size_t classes, int k, bool compute_probs = true, int block_size = 256
    );
    PostprocessTimings run_separate_resident(
        std::size_t batch, std::size_t classes, int k, int block_size = 256
    );
    void download_topk(
        float* out_vals,
        std::int64_t* out_idx,
        std::size_t batch,
        int k,
        std::uint64_t expected_generation = 0
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace infergrid
