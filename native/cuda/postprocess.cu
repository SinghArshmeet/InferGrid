#include "infergrid/postprocess.hpp"

#include "infergrid/cuda_error.hpp"
#include "infergrid/cuda_raii.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace infergrid {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr int kWarpSize = 32;
constexpr unsigned int kFullMask = 0xffffffffU;
constexpr std::size_t kSmemTopKCap = 4096U;  // classes <= 4096 cached in shared memory (16 KiB)

double elapsed_ms_cpu(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (a > 0 && b > (std::numeric_limits<std::size_t>::max() / a)) {
        throw std::overflow_error(std::string("Integer overflow computing ") + label);
    }
    return a * b;
}

const char* softmax_variant_name(SoftmaxVariant v) {
    switch (v) {
        case SoftmaxVariant::MultiStage:
            return "multi_stage";
        case SoftmaxVariant::SharedMem:
            return "shared_mem";
        case SoftmaxVariant::WarpShuffle:
            return "warp_shuffle";
        case SoftmaxVariant::FusedOnline:
            return "fused_online";
    }
    throw std::invalid_argument("Unknown SoftmaxVariant");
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

bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

void validate_block(int block_size, int device_index) {
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    if (block_size < kWarpSize || block_size > prop.maxThreadsPerBlock || !is_pow2(block_size)) {
        throw std::invalid_argument("block_size must be a power of two in [32, maxThreadsPerBlock]");
    }
}

void validate_topk(int k, std::size_t classes) {
    if (k < 1 || k > kMaxTopK || static_cast<std::size_t>(k) > classes) {
        throw std::invalid_argument(
            "Invalid Top-K value k=" + std::to_string(k) + " for classes=" + std::to_string(classes) +
            " (must satisfy 1 <= k <= min(" + std::to_string(kMaxTopK) + ", classes))"
        );
    }
}

__device__ __forceinline__ float qnan() { return __int_as_float(0x7fc00000); }

__device__ __forceinline__ float max_nan_prop(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return qnan();
    }
    return a > b ? a : b;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = max_nan_prop(v, __shfl_down_sync(kFullMask, v, off));
    }
    return v;
}

struct ValIdx {
    float val;
    int idx;  // -1 represents empty slot
};

// Strict deterministic comparator: non-NaN always beats NaN; equal values won by lower index.
__device__ __forceinline__ bool is_better(ValIdx a, ValIdx b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    const bool na = isnan(a.val);
    const bool nb = isnan(b.val);
    if (na != nb) return !na;
    if (na && nb) return a.idx < b.idx;
    return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
}

__device__ __forceinline__ ValIdx pick_better(ValIdx a, ValIdx b) {
    return is_better(a, b) ? a : b;
}

__device__ __forceinline__ ValIdx warp_reduce_argmax(ValIdx v) {
    for (int off = 16; off > 0; off >>= 1) {
        ValIdx other;
        other.val = __shfl_down_sync(kFullMask, v.val, off);
        other.idx = __shfl_down_sync(kFullMask, v.idx, off);
        v = pick_better(v, other);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max_shfl(float v, float* smem) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int wid = threadIdx.x >> 5U;
    const unsigned int nwarps = blockDim.x >> 5U;
    v = warp_reduce_max(v);
    if (lane == 0U) smem[wid] = v;
    __syncthreads();
    if (wid == 0U) {
        v = (lane < nwarps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0U) smem[0] = v;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_sum_shfl(float v, float* smem) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int wid = threadIdx.x >> 5U;
    const unsigned int nwarps = blockDim.x >> 5U;
    v = warp_reduce_sum(v);
    if (lane == 0U) smem[wid] = v;
    __syncthreads();
    if (wid == 0U) {
        v = (lane < nwarps) ? smem[lane] : 0.0F;
        v = warp_reduce_sum(v);
        if (lane == 0U) smem[0] = v;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ ValIdx block_reduce_argmax_shfl(ValIdx v, float* s_val, int* s_idx) {
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int wid = threadIdx.x >> 5U;
    const unsigned int nwarps = blockDim.x >> 5U;
    v = warp_reduce_argmax(v);
    if (lane == 0U) {
        s_val[wid] = v.val;
        s_idx[wid] = v.idx;
    }
    __syncthreads();
    if (wid == 0U) {
        ValIdx wv = (lane < nwarps) ? ValIdx{s_val[lane], s_idx[lane]} : ValIdx{-INFINITY, -1};
        wv = warp_reduce_argmax(wv);
        if (lane == 0U) {
            s_val[0] = wv.val;
            s_idx[0] = wv.idx;
        }
    }
    __syncthreads();
    const ValIdx out{s_val[0], s_idx[0]};
    __syncthreads();
    return out;
}

// --- Softmax Variant A: Multi-Stage (3 kernels + global row_max/row_sum/exp buffers) ---
__global__ void sm_stage1_max_kernel(
    const float* __restrict__ in, float* __restrict__ row_max, std::size_t classes
) {
    __shared__ float smem[kWarpSize];
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float local_m = -INFINITY;
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        local_m = max_nan_prop(local_m, row_in[c]);
    }
    const float m = block_reduce_max_shfl(local_m, smem);
    if (threadIdx.x == 0U) row_max[row] = m;
}

__global__ void sm_stage2_exp_sum_kernel(
    const float* __restrict__ in,
    const float* __restrict__ row_max,
    float* __restrict__ exp_buf,
    float* __restrict__ row_sum,
    std::size_t classes
) {
    __shared__ float smem[kWarpSize];
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float* row_exp = exp_buf + row * classes;
    const float m = row_max[row];
    float local_s = 0.0F;
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        float e = 0.0F;
        if (isnan(m)) {
            e = qnan();
        } else if (isinf(m) && m > 0.0F) {
            e = (isinf(x) && x > 0.0F) ? 1.0F : 0.0F;
        } else {
            e = expf(x - m);
        }
        row_exp[c] = e;
        local_s += e;
    }
    const float s = block_reduce_sum_shfl(local_s, smem);
    if (threadIdx.x == 0U) row_sum[row] = s;
}

__global__ void sm_stage3_norm_kernel(
    const float* __restrict__ exp_buf,
    const float* __restrict__ row_sum,
    float* __restrict__ out,
    std::size_t classes
) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_exp = exp_buf + row * classes;
    float* row_out = out + row * classes;
    const float s = row_sum[row];
    const float inv = (s > 0.0F && isfinite(s)) ? (1.0F / s) : qnan();
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        row_out[c] = isnan(s) ? qnan() : (row_exp[c] * inv);
    }
}

// --- Softmax Variant B: Shared-memory tree reductions (single block/row) ---
__global__ void softmax_shared_mem_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t classes
) {
    extern __shared__ float smem[];
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float* row_out = out + row * classes;
    const unsigned int tid = threadIdx.x;

    float lm = -INFINITY;
    for (std::size_t c = tid; c < classes; c += blockDim.x) {
        lm = max_nan_prop(lm, row_in[c]);
    }
    smem[tid] = lm;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2U; s > 0U; s >>= 1U) {
        if (tid < s) smem[tid] = max_nan_prop(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    const float m = smem[0];
    __syncthreads();

    float ls = 0.0F;
    for (std::size_t c = tid; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        float e = 0.0F;
        if (isnan(m)) {
            e = qnan();
        } else if (isinf(m) && m > 0.0F) {
            e = (isinf(x) && x > 0.0F) ? 1.0F : 0.0F;
        } else {
            e = expf(x - m);
        }
        ls += e;
    }
    smem[tid] = ls;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2U; s > 0U; s >>= 1U) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    const float denom = smem[0];
    const float inv = (denom > 0.0F && isfinite(denom)) ? (1.0F / denom) : qnan();

    for (std::size_t c = tid; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        float e = 0.0F;
        if (isnan(m) || isnan(denom)) {
            row_out[c] = qnan();
        } else if (isinf(m) && m > 0.0F) {
            e = (isinf(x) && x > 0.0F) ? 1.0F : 0.0F;
            row_out[c] = e * inv;
        } else {
            row_out[c] = expf(x - m) * inv;
        }
    }
}

// --- Softmax Variant C: Warp-shuffle single block/row ---
__global__ void softmax_warp_shuffle_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t classes
) {
    __shared__ float smem[kWarpSize];
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float* row_out = out + row * classes;

    float lm = -INFINITY;
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        lm = max_nan_prop(lm, row_in[c]);
    }
    const float m = block_reduce_max_shfl(lm, smem);

    float ls = 0.0F;
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        if (isnan(m)) {
            ls = qnan();
        } else if (isinf(m) && m > 0.0F) {
            ls += (isinf(x) && x > 0.0F) ? 1.0F : 0.0F;
        } else {
            ls += expf(x - m);
        }
    }
    const float denom = block_reduce_sum_shfl(ls, smem);
    const float inv = (denom > 0.0F && isfinite(denom)) ? (1.0F / denom) : qnan();

    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        if (isnan(m) || isnan(denom)) {
            row_out[c] = qnan();
        } else if (isinf(m) && m > 0.0F) {
            row_out[c] = ((isinf(x) && x > 0.0F) ? 1.0F : 0.0F) * inv;
        } else {
            row_out[c] = expf(x - m) * inv;
        }
    }
}

// --- Softmax Variant D: Online (m, d) single-pass statistics + normalize ---
struct OnlineMD {
    float m;
    float d;
    bool has_nan;
    bool has_pinf;
};

__device__ __forceinline__ OnlineMD combine_md(OnlineMD a, OnlineMD b) {
    if (a.has_nan || b.has_nan) {
        return OnlineMD{qnan(), qnan(), true, false};
    }
    if (a.has_pinf || b.has_pinf) {
        const float d = (a.has_pinf ? a.d : 0.0F) + (b.has_pinf ? b.d : 0.0F);
        return OnlineMD{INFINITY, d, false, true};
    }
    if (a.d == 0.0F) return b;
    if (b.d == 0.0F) return a;
    const float nm = a.m > b.m ? a.m : b.m;
    const float nd = a.d * expf(a.m - nm) + b.d * expf(b.m - nm);
    return OnlineMD{nm, nd, false, false};
}

__device__ __forceinline__ OnlineMD compute_row_online_md(
    const float* row_in, std::size_t classes, float* s_m, float* s_d, int* s_flags
) {
    OnlineMD local{-INFINITY, 0.0F, false, false};
    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        if (isnan(x)) {
            local = OnlineMD{qnan(), qnan(), true, false};
            break;
        }
        if (isinf(x) && x > 0.0F) {
            if (local.has_pinf) {
                local.d += 1.0F;
            } else {
                local = OnlineMD{INFINITY, 1.0F, false, true};
            }
        } else if (!local.has_pinf) {
            if (isinf(x) && x < 0.0F) {
                continue;
            }
            if (local.d == 0.0F) {
                local.m = x;
                local.d = 1.0F;
            } else if (x > local.m) {
                local.d = local.d * expf(local.m - x) + 1.0F;
                local.m = x;
            } else {
                local.d += expf(x - local.m);
            }
        }
    }

    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int wid = threadIdx.x >> 5U;
    const unsigned int nwarps = blockDim.x >> 5U;

    for (int off = 16; off > 0; off >>= 1) {
        OnlineMD o;
        o.m = __shfl_down_sync(kFullMask, local.m, off);
        o.d = __shfl_down_sync(kFullMask, local.d, off);
        o.has_nan = __shfl_down_sync(kFullMask, local.has_nan ? 1 : 0, off) != 0;
        o.has_pinf = __shfl_down_sync(kFullMask, local.has_pinf ? 1 : 0, off) != 0;
        local = combine_md(local, o);
    }
    if (lane == 0U) {
        s_m[wid] = local.m;
        s_d[wid] = local.d;
        s_flags[wid] = (local.has_nan ? 1 : 0) | (local.has_pinf ? 2 : 0);
    }
    __syncthreads();
    if (wid == 0U) {
        OnlineMD wv = {-INFINITY, 0.0F, false, false};
        if (lane < nwarps) {
            const int fl = s_flags[lane];
            wv = OnlineMD{s_m[lane], s_d[lane], (fl & 1) != 0, (fl & 2) != 0};
        }
        for (int off = 16; off > 0; off >>= 1) {
            OnlineMD o;
            o.m = __shfl_down_sync(kFullMask, wv.m, off);
            o.d = __shfl_down_sync(kFullMask, wv.d, off);
            o.has_nan = __shfl_down_sync(kFullMask, wv.has_nan ? 1 : 0, off) != 0;
            o.has_pinf = __shfl_down_sync(kFullMask, wv.has_pinf ? 1 : 0, off) != 0;
            wv = combine_md(wv, o);
        }
        if (lane == 0U) {
            s_m[0] = wv.m;
            s_d[0] = wv.d;
            s_flags[0] = (wv.has_nan ? 1 : 0) | (wv.has_pinf ? 2 : 0);
        }
    }
    __syncthreads();
    const int fl = s_flags[0];
    const OnlineMD out{s_m[0], s_d[0], (fl & 1) != 0, (fl & 2) != 0};
    __syncthreads();
    return out;
}

__global__ void softmax_fused_online_kernel(
    const float* __restrict__ in, float* __restrict__ out, std::size_t classes
) {
    __shared__ float s_m[kWarpSize];
    __shared__ float s_d[kWarpSize];
    __shared__ int s_flags[kWarpSize];
    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float* row_out = out + row * classes;

    const OnlineMD md = compute_row_online_md(row_in, classes, s_m, s_d, s_flags);
    const float inv = (!md.has_nan && md.d > 0.0F && isfinite(md.d)) ? (1.0F / md.d) : qnan();

    for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
        const float x = row_in[c];
        if (md.has_nan || md.d == 0.0F) {
            row_out[c] = qnan();
        } else if (md.has_pinf) {
            row_out[c] = ((isinf(x) && x > 0.0F) ? 1.0F : 0.0F) * inv;
        } else {
            row_out[c] = expf(x - md.m) * inv;
        }
    }
}

// --- Top-K & Fused Softmax+Top-K kernels ---
template <bool ComputeProbs, bool UseSmemCache>
__global__ void topk_or_fused_kernel(
    const float* __restrict__ in,
    float* __restrict__ out_vals,
    std::int64_t* __restrict__ out_idx,
    std::size_t classes,
    int k
) {
    extern __shared__ float smem_logits[];
    __shared__ float s_val[kWarpSize];
    __shared__ int s_idx[kWarpSize];
    __shared__ int s_picked[kMaxTopK];
    __shared__ float s_m[kWarpSize];
    __shared__ float s_d[kWarpSize];
    __shared__ int s_flags[kWarpSize];

    const std::size_t row = static_cast<std::size_t>(blockIdx.x);
    const float* row_in = in + row * classes;
    float* row_vals = out_vals + row * static_cast<std::size_t>(k);
    std::int64_t* row_idx = out_idx + row * static_cast<std::size_t>(k);

    if constexpr (UseSmemCache) {
        for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
            smem_logits[c] = row_in[c];
        }
        __syncthreads();
    }
    const float* src = UseSmemCache ? smem_logits : row_in;

    // Step 1: exact full-distribution online softmax statistics (only when returning probs).
    OnlineMD md{-INFINITY, 0.0F, false, false};
    if constexpr (ComputeProbs) {
        md = compute_row_online_md(src, classes, s_m, s_d, s_flags);
    }

    // Step 2: deterministic warp+shared Top-K selection (lower index wins ties; NaN last).
    for (int step = 0; step < k; ++step) {
        ValIdx best{-INFINITY, -1};
        for (std::size_t c = threadIdx.x; c < classes; c += blockDim.x) {
            bool already = false;
            const int ci = static_cast<int>(c);
            for (int p = 0; p < step; ++p) {
                if (s_picked[p] == ci) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                best = pick_better(best, ValIdx{src[c], ci});
            }
        }
        const ValIdx winner = block_reduce_argmax_shfl(best, s_val, s_idx);
        if (threadIdx.x == 0U) {
            s_picked[step] = winner.idx;
            row_idx[step] = static_cast<std::int64_t>(winner.idx);
            if constexpr (ComputeProbs) {
                if (md.has_nan || md.d == 0.0F || !isfinite(md.d)) {
                    row_vals[step] = qnan();
                } else if (md.has_pinf) {
                    row_vals[step] = ((isinf(winner.val) && winner.val > 0.0F) ? 1.0F : 0.0F) / md.d;
                } else {
                    row_vals[step] = expf(winner.val - md.m) / md.d;
                }
            } else {
                row_vals[step] = winner.val;
            }
        }
        __syncthreads();
    }
}

void launch_softmax(
    const float* d_in,
    float* d_out,
    float* d_row_max,
    float* d_row_sum,
    float* d_exp_buf,
    std::size_t batch,
    std::size_t classes,
    SoftmaxVariant variant,
    int block_size,
    cudaStream_t stream
) {
    if (batch == 0 || classes == 0) return;
    const unsigned int grid = static_cast<unsigned int>(batch);
    const unsigned int blk = static_cast<unsigned int>(block_size);
    switch (variant) {
        case SoftmaxVariant::MultiStage:
            sm_stage1_max_kernel<<<grid, blk, 0, stream>>>(d_in, d_row_max, classes);
            INFERGRID_CUDA_CHECK_LAST("sm_stage1_max_kernel launch");
            sm_stage2_exp_sum_kernel<<<grid, blk, 0, stream>>>(d_in, d_row_max, d_exp_buf, d_row_sum, classes);
            INFERGRID_CUDA_CHECK_LAST("sm_stage2_exp_sum_kernel launch");
            sm_stage3_norm_kernel<<<grid, blk, 0, stream>>>(d_exp_buf, d_row_sum, d_out, classes);
            INFERGRID_CUDA_CHECK_LAST("sm_stage3_norm_kernel launch");
            break;
        case SoftmaxVariant::SharedMem:
            softmax_shared_mem_kernel<<<grid, blk, static_cast<std::size_t>(block_size) * sizeof(float), stream>>>(
                d_in, d_out, classes
            );
            INFERGRID_CUDA_CHECK_LAST("softmax_shared_mem_kernel launch");
            break;
        case SoftmaxVariant::WarpShuffle:
            softmax_warp_shuffle_kernel<<<grid, blk, 0, stream>>>(d_in, d_out, classes);
            INFERGRID_CUDA_CHECK_LAST("softmax_warp_shuffle_kernel launch");
            break;
        case SoftmaxVariant::FusedOnline:
            softmax_fused_online_kernel<<<grid, blk, 0, stream>>>(d_in, d_out, classes);
            INFERGRID_CUDA_CHECK_LAST("softmax_fused_online_kernel launch");
            break;
    }
}

template <bool ComputeProbs>
void launch_topk_or_fused(
    const float* d_in,
    float* d_out_vals,
    std::int64_t* d_out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size,
    cudaStream_t stream
) {
    if (batch == 0 || classes == 0) return;
    const unsigned int grid = static_cast<unsigned int>(batch);
    const unsigned int blk = static_cast<unsigned int>(block_size);
    if (classes <= kSmemTopKCap) {
        const std::size_t smem = classes * sizeof(float);
        topk_or_fused_kernel<ComputeProbs, true><<<grid, blk, smem, stream>>>(
            d_in, d_out_vals, d_out_idx, classes, k
        );
    } else {
        topk_or_fused_kernel<ComputeProbs, false><<<grid, blk, 0, stream>>>(
            d_in, d_out_vals, d_out_idx, classes, k
        );
    }
    INFERGRID_CUDA_CHECK_LAST("topk_or_fused_kernel launch");
}

}  // namespace

void softmax_cpu_f64(const float* in, float* out, std::size_t batch, std::size_t classes) {
    if (batch == 0 || classes == 0) return;
    if (in == nullptr || out == nullptr) throw std::invalid_argument("softmax_cpu_f64 received null pointer");
    std::vector<double> exps(classes);
    for (std::size_t b = 0; b < batch; ++b) {
        const float* r = in + b * classes;
        float* o = out + b * classes;
        bool has_nan = false;
        bool has_pinf = false;
        int pinf_cnt = 0;
        double m = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < classes; ++c) {
            const double x = static_cast<double>(r[c]);
            if (std::isnan(x)) {
                has_nan = true;
                break;
            }
            if (std::isinf(x) && x > 0.0) {
                has_pinf = true;
                ++pinf_cnt;
            }
            if (x > m) m = x;
        }
        if (has_nan) {
            for (std::size_t c = 0; c < classes; ++c) o[c] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        if (has_pinf) {
            const double p = 1.0 / static_cast<double>(pinf_cnt);
            for (std::size_t c = 0; c < classes; ++c) {
                o[c] = (std::isinf(r[c]) && r[c] > 0.0F) ? static_cast<float>(p) : 0.0F;
            }
            continue;
        }
        double sum = 0.0;
        for (std::size_t c = 0; c < classes; ++c) {
            const double e = std::exp(static_cast<double>(r[c]) - m);
            exps[c] = e;
            sum += e;
        }
        if (sum == 0.0 || !std::isfinite(sum)) {
            for (std::size_t c = 0; c < classes; ++c) o[c] = std::numeric_limits<float>::quiet_NaN();
        } else {
            for (std::size_t c = 0; c < classes; ++c) o[c] = static_cast<float>(exps[c] / sum);
        }
    }
}

void topk_cpu_ref(
    const float* in,
    float* out_vals,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k
) {
    if (batch == 0 || classes == 0) return;
    validate_topk(k, classes);
    if (in == nullptr || out_vals == nullptr || out_idx == nullptr) {
        throw std::invalid_argument("topk_cpu_ref received null pointer");
    }
    std::vector<std::size_t> order(classes);
    for (std::size_t b = 0; b < batch; ++b) {
        const float* r = in + b * classes;
        std::iota(order.begin(), order.end(), 0U);
        std::partial_sort(
            order.begin(),
            order.begin() + static_cast<std::ptrdiff_t>(k),
            order.end(),
            [r](std::size_t ia, std::size_t ib) {
                const float va = r[ia];
                const float vb = r[ib];
                const bool na = std::isnan(va);
                const bool nb = std::isnan(vb);
                if (na != nb) return !na;
                if (na && nb) return ia < ib;
                if (va != vb) return va > vb;
                return ia < ib;
            }
        );
        for (int i = 0; i < k; ++i) {
            const std::size_t idx = order[static_cast<std::size_t>(i)];
            out_idx[b * static_cast<std::size_t>(k) + static_cast<std::size_t>(i)] = static_cast<std::int64_t>(idx);
            out_vals[b * static_cast<std::size_t>(k) + static_cast<std::size_t>(i)] = r[idx];
        }
    }
}

PostprocessTimings softmax_cuda(
    const float* in,
    float* out,
    std::size_t batch,
    std::size_t classes,
    SoftmaxVariant variant,
    int block_size,
    int device_index
) {
    ensure_device(device_index);
    validate_block(block_size, device_index);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.block_size = block_size;
    t.variant = softmax_variant_name(variant);
    t.kernel_launches = (variant == SoftmaxVariant::MultiStage) ? 3 : 1;
    t.host_output_bytes = checked_buffer_bytes<float>(elems);
    if (elems == 0) return t;
    if (in == nullptr || out == nullptr) throw std::invalid_argument("softmax_cuda received null pointer");

    const auto t0 = SteadyClock::now();
    DeviceBuffer<float> d_in(elems);
    DeviceBuffer<float> d_out(elems);
    DeviceBuffer<float> d_rmax(variant == SoftmaxVariant::MultiStage ? batch : 0);
    DeviceBuffer<float> d_rsum(variant == SoftmaxVariant::MultiStage ? batch : 0);
    DeviceBuffer<float> d_exp(variant == SoftmaxVariant::MultiStage ? elems : 0);
    t.intermediate_bytes = (d_rmax.bytes() + d_rsum.bytes() + d_exp.bytes());
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), in, t.host_output_bytes, cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_softmax(d_in.get(), d_out.get(), d_rmax.get(), d_rsum.get(), d_exp.get(), batch, classes, variant, block_size, stream.get());
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out, d_out.get(), t.host_output_bytes, cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PostprocessTimings softmax_benchmark_resident(
    const float* in,
    float* out_opt,
    std::size_t batch,
    std::size_t classes,
    SoftmaxVariant variant,
    int block_size,
    int warmup,
    int repeats,
    int device_index
) {
    ensure_device(device_index);
    validate_block(block_size, device_index);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.block_size = block_size;
    t.variant = softmax_variant_name(variant);
    t.kernel_launches = (variant == SoftmaxVariant::MultiStage) ? 3 : 1;
    t.host_output_bytes = checked_buffer_bytes<float>(elems);
    if (elems == 0) return t;
    if (in == nullptr || repeats <= 0) throw std::invalid_argument("Invalid softmax_benchmark_resident args");

    DeviceBuffer<float> d_in(elems);
    DeviceBuffer<float> d_out(elems);
    DeviceBuffer<float> d_rmax(variant == SoftmaxVariant::MultiStage ? batch : 0);
    DeviceBuffer<float> d_rsum(variant == SoftmaxVariant::MultiStage ? batch : 0);
    DeviceBuffer<float> d_exp(variant == SoftmaxVariant::MultiStage ? elems : 0);
    t.intermediate_bytes = (d_rmax.bytes() + d_rsum.bytes() + d_exp.bytes());
    CudaStream stream;
    CudaEvent ev0, ev1;

    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), in, t.host_output_bytes, cudaMemcpyHostToDevice, stream.get()));
    stream.synchronize();
    for (int i = 0; i < warmup; ++i) {
        launch_softmax(d_in.get(), d_out.get(), d_rmax.get(), d_rsum.get(), d_exp.get(), batch, classes, variant, block_size, stream.get());
    }
    stream.synchronize();
    ev0.record(stream.get());
    for (int i = 0; i < repeats; ++i) {
        launch_softmax(d_in.get(), d_out.get(), d_rmax.get(), d_rsum.get(), d_exp.get(), batch, classes, variant, block_size, stream.get());
    }
    ev1.record(stream.get());
    ev1.synchronize();

    t.kernel_ms = static_cast<double>(CudaEvent::elapsed_ms(ev0, ev1)) / static_cast<double>(repeats);
    t.total_ms = t.kernel_ms;
    if (out_opt != nullptr) {
        INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_opt, d_out.get(), t.host_output_bytes, cudaMemcpyDeviceToHost, stream.get()));
        stream.synchronize();
    }
    return t;
}

PostprocessTimings topk_cuda(
    const float* in,
    float* out_vals,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size,
    int device_index
) {
    ensure_device(device_index);
    validate_block(block_size, device_index);
    if (batch > 0 && classes > 0) validate_topk(k, classes);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.k = k;
    t.block_size = block_size;
    t.variant = "topk_logits_only";
    t.kernel_launches = 1;
    t.host_output_bytes = checked_buffer_bytes<float>(bk) + checked_buffer_bytes<std::int64_t>(bk);
    if (elems == 0) return t;
    if (in == nullptr || out_vals == nullptr || out_idx == nullptr) {
        throw std::invalid_argument("topk_cuda received null pointer");
    }

    const auto t0 = SteadyClock::now();
    DeviceBuffer<float> d_in(elems);
    DeviceBuffer<float> d_vals(bk);
    DeviceBuffer<std::int64_t> d_idx(bk);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), in, checked_buffer_bytes<float>(elems), cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_topk_or_fused<false>(d_in.get(), d_vals.get(), d_idx.get(), batch, classes, k, block_size, stream.get());
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_vals, d_vals.get(), checked_buffer_bytes<float>(bk), cudaMemcpyDeviceToHost, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_idx, d_idx.get(), checked_buffer_bytes<std::int64_t>(bk), cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PostprocessTimings softmax_topk_separate_cuda(
    const float* in,
    float* out_probs,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size,
    int device_index
) {
    ensure_device(device_index);
    validate_block(block_size, device_index);
    if (batch > 0 && classes > 0) validate_topk(k, classes);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.k = k;
    t.block_size = block_size;
    t.variant = "separate_softmax_topk";
    t.kernel_launches = 2;
    t.intermediate_bytes = checked_buffer_bytes<float>(elems);
    t.host_output_bytes = checked_buffer_bytes<float>(bk) + checked_buffer_bytes<std::int64_t>(bk);
    if (elems == 0) return t;
    if (in == nullptr || out_probs == nullptr || out_idx == nullptr) {
        throw std::invalid_argument("softmax_topk_separate_cuda received null pointer");
    }

    const auto t0 = SteadyClock::now();
    DeviceBuffer<float> d_in(elems);
    DeviceBuffer<float> d_probs(elems);
    DeviceBuffer<float> d_vals(bk);
    DeviceBuffer<std::int64_t> d_idx(bk);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), in, checked_buffer_bytes<float>(elems), cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_softmax(d_in.get(), d_probs.get(), nullptr, nullptr, nullptr, batch, classes, SoftmaxVariant::FusedOnline, block_size, stream.get());
    launch_topk_or_fused<false>(d_probs.get(), d_vals.get(), d_idx.get(), batch, classes, k, block_size, stream.get());
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_probs, d_vals.get(), checked_buffer_bytes<float>(bk), cudaMemcpyDeviceToHost, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_idx, d_idx.get(), checked_buffer_bytes<std::int64_t>(bk), cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PostprocessTimings softmax_topk_fused_cuda(
    const float* in,
    float* out_probs,
    std::int64_t* out_idx,
    std::size_t batch,
    std::size_t classes,
    int k,
    int block_size,
    int device_index
) {
    ensure_device(device_index);
    validate_block(block_size, device_index);
    if (batch > 0 && classes > 0) validate_topk(k, classes);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.k = k;
    t.block_size = block_size;
    t.variant = "fused_softmax_topk";
    t.kernel_launches = 1;
    t.intermediate_bytes = 0;  // Zero [B, C] probability intermediate!
    t.host_output_bytes = checked_buffer_bytes<float>(bk) + checked_buffer_bytes<std::int64_t>(bk);
    if (elems == 0) return t;
    if (in == nullptr || out_probs == nullptr || out_idx == nullptr) {
        throw std::invalid_argument("softmax_topk_fused_cuda received null pointer");
    }

    const auto t0 = SteadyClock::now();
    DeviceBuffer<float> d_in(elems);
    DeviceBuffer<float> d_vals(bk);
    DeviceBuffer<std::int64_t> d_idx(bk);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(d_in.get(), in, checked_buffer_bytes<float>(elems), cudaMemcpyHostToDevice, stream.get()));
    ev1.record(stream.get());
    launch_topk_or_fused<true>(d_in.get(), d_vals.get(), d_idx.get(), batch, classes, k, block_size, stream.get());
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_probs, d_vals.get(), checked_buffer_bytes<float>(bk), cudaMemcpyDeviceToHost, stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_idx, d_idx.get(), checked_buffer_bytes<std::int64_t>(bk), cudaMemcpyDeviceToHost, stream.get()));
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

// --- Reusable PostprocessWorkspace (mutex + generation-bound ownership) ---
struct PostprocessWorkspace::Impl {
    std::size_t max_b = 0;
    std::size_t max_c = 0;
    int max_k_val = kMaxTopK;
    int dev_idx = 0;
    mutable std::mutex mutex;
    std::uint64_t output_generation = 0;
    std::size_t last_valid_bk = 0;
    std::size_t uploaded_elems = 0;
    DeviceBuffer<float> d_logits;
    DeviceBuffer<float> d_probs;
    DeviceBuffer<float> d_vals;
    DeviceBuffer<std::int64_t> d_idx;
    CudaStream stream;
    CudaEvent ev0;
    CudaEvent ev1;

    Impl(std::size_t mb, std::size_t mc, int mk, int di)
        : max_b(mb),
          max_c(mc),
          max_k_val(mk),
          dev_idx(di),
          d_logits(checked_mul(mb, mc, "max_B*max_C")),
          d_probs(checked_mul(mb, mc, "max_B*max_C")),
          d_vals(checked_mul(mb, static_cast<std::size_t>(mk), "max_B*max_K")),
          d_idx(checked_mul(mb, static_cast<std::size_t>(mk), "max_B*max_K")) {}
};

PostprocessWorkspace::PostprocessWorkspace(std::size_t max_batch, std::size_t max_classes, int max_k, int device_index) {
    if (max_k < 1 || max_k > kMaxTopK) {
        throw std::invalid_argument("max_k must be in [1, 64]");
    }
    ensure_device(device_index);
    impl_ = std::make_unique<Impl>(max_batch, max_classes, max_k, device_index);
}

PostprocessWorkspace::~PostprocessWorkspace() noexcept = default;
PostprocessWorkspace::PostprocessWorkspace(PostprocessWorkspace&&) noexcept = default;
PostprocessWorkspace& PostprocessWorkspace::operator=(PostprocessWorkspace&&) noexcept = default;

std::size_t PostprocessWorkspace::max_batch() const noexcept { return impl_ ? impl_->max_b : 0; }
std::size_t PostprocessWorkspace::max_classes() const noexcept { return impl_ ? impl_->max_c : 0; }
int PostprocessWorkspace::max_k() const noexcept { return impl_ ? impl_->max_k_val : 0; }
int PostprocessWorkspace::device_index() const noexcept { return impl_ ? impl_->dev_idx : -1; }

std::uint64_t PostprocessWorkspace::output_generation() const {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->output_generation;
}

void PostprocessWorkspace::upload_logits(const float* host_logits, std::size_t batch, std::size_t classes) {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_bk = 0;
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    if (elems > impl_->d_logits.size()) throw std::invalid_argument("Logits exceed workspace capacity");
    if (elems == 0) {
        impl_->uploaded_elems = 0;
        return;
    }
    if (host_logits == nullptr) throw std::invalid_argument("upload_logits received null pointer");
    ensure_device(impl_->dev_idx);
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_logits.get(), host_logits, checked_buffer_bytes<float>(elems), cudaMemcpyHostToDevice, impl_->stream.get()
    ));
    impl_->stream.synchronize();
    impl_->uploaded_elems = elems;
}

void PostprocessWorkspace::copy_logits_from_device_ptr(std::uintptr_t src_device_ptr, std::size_t batch, std::size_t classes) {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_bk = 0;
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    if (elems > impl_->d_logits.size()) throw std::invalid_argument("Logits exceed workspace capacity");
    if (elems == 0) {
        impl_->uploaded_elems = 0;
        return;
    }
    if (src_device_ptr == 0) throw std::invalid_argument("Null device pointer");
    ensure_device(impl_->dev_idx);
    void* src_ptr = reinterpret_cast<void*>(src_device_ptr);
    cudaPointerAttributes attrs{};
    if (cudaPointerGetAttributes(&attrs, src_ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::invalid_argument("Rejected unregistered or invalid logits device pointer");
    }
    if (attrs.type != cudaMemoryTypeDevice || attrs.device != impl_->dev_idx) {
        throw std::invalid_argument("Source pointer must be CUDA device memory on workspace device");
    }
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_logits.get(), src_ptr, checked_buffer_bytes<float>(elems), cudaMemcpyDeviceToDevice, impl_->stream.get()
    ));
    impl_->stream.synchronize();
    impl_->uploaded_elems = elems;
}

PostprocessTimings PostprocessWorkspace::run_fused_resident(
    std::size_t batch, std::size_t classes, int k, bool compute_probs, int block_size
) {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_bk = 0;
    ensure_device(impl_->dev_idx);
    validate_block(block_size, impl_->dev_idx);
    if (batch > 0 && classes > 0) validate_topk(k, classes);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    if (elems > impl_->uploaded_elems || bk > impl_->d_vals.size() || k > impl_->max_k_val) {
        throw std::invalid_argument("Requested resident postprocess exceeds uploaded logits or workspace capacity");
    }
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.k = k;
    t.block_size = block_size;
    t.variant = compute_probs ? "fused_softmax_topk_resident" : "topk_logits_only_resident";
    t.kernel_launches = 1;
    t.intermediate_bytes = 0;
    t.host_output_bytes = checked_buffer_bytes<float>(bk) + checked_buffer_bytes<std::int64_t>(bk);
    if (elems == 0) return t;

    impl_->ev0.record(impl_->stream.get());
    if (compute_probs) {
        launch_topk_or_fused<true>(impl_->d_logits.get(), impl_->d_vals.get(), impl_->d_idx.get(), batch, classes, k, block_size, impl_->stream.get());
    } else {
        launch_topk_or_fused<false>(impl_->d_logits.get(), impl_->d_vals.get(), impl_->d_idx.get(), batch, classes, k, block_size, impl_->stream.get());
    }
    impl_->ev1.record(impl_->stream.get());
    impl_->ev1.synchronize();

    t.kernel_ms = CudaEvent::elapsed_ms(impl_->ev0, impl_->ev1);
    t.total_ms = t.kernel_ms;
    impl_->last_valid_bk = bk;
    t.output_generation = impl_->output_generation;
    return t;
}

PostprocessTimings PostprocessWorkspace::run_separate_resident(
    std::size_t batch, std::size_t classes, int k, int block_size
) {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_bk = 0;
    ensure_device(impl_->dev_idx);
    validate_block(block_size, impl_->dev_idx);
    if (batch > 0 && classes > 0) validate_topk(k, classes);
    const std::size_t elems = checked_mul(batch, classes, "B*C");
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    if (elems > impl_->uploaded_elems || bk > impl_->d_vals.size() || k > impl_->max_k_val) {
        throw std::invalid_argument("Requested resident postprocess exceeds uploaded logits or workspace capacity");
    }
    PostprocessTimings t;
    t.batch = batch;
    t.classes = classes;
    t.k = k;
    t.block_size = block_size;
    t.variant = "separate_softmax_topk_resident";
    t.kernel_launches = 2;
    t.intermediate_bytes = checked_buffer_bytes<float>(elems);
    t.host_output_bytes = checked_buffer_bytes<float>(bk) + checked_buffer_bytes<std::int64_t>(bk);
    if (elems == 0) return t;

    impl_->ev0.record(impl_->stream.get());
    launch_softmax(impl_->d_logits.get(), impl_->d_probs.get(), nullptr, nullptr, nullptr, batch, classes, SoftmaxVariant::FusedOnline, block_size, impl_->stream.get());
    launch_topk_or_fused<false>(impl_->d_probs.get(), impl_->d_vals.get(), impl_->d_idx.get(), batch, classes, k, block_size, impl_->stream.get());
    impl_->ev1.record(impl_->stream.get());
    impl_->ev1.synchronize();

    t.kernel_ms = CudaEvent::elapsed_ms(impl_->ev0, impl_->ev1);
    t.total_ms = t.kernel_ms;
    impl_->last_valid_bk = bk;
    t.output_generation = impl_->output_generation;
    return t;
}

void PostprocessWorkspace::download_topk(
    float* out_vals,
    std::int64_t* out_idx,
    std::size_t batch,
    int k,
    std::uint64_t expected_generation
) {
    if (!impl_) throw std::runtime_error("PostprocessWorkspace moved from");
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const std::size_t bk = checked_mul(batch, static_cast<std::size_t>(k), "B*K");
    if (expected_generation != 0 && expected_generation != impl_->output_generation) {
        throw std::runtime_error("Stale or mismatched postprocess output generation");
    }
    if (bk > impl_->last_valid_bk) {
        throw std::runtime_error("No valid postprocess output available");
    }
    if (bk == 0) return;
    if (out_vals == nullptr || out_idx == nullptr) throw std::invalid_argument("download_topk received null pointer");
    ensure_device(impl_->dev_idx);
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_vals, impl_->d_vals.get(), checked_buffer_bytes<float>(bk), cudaMemcpyDeviceToHost, impl_->stream.get()));
    INFERGRID_CUDA_CHECK(cudaMemcpyAsync(out_idx, impl_->d_idx.get(), checked_buffer_bytes<std::int64_t>(bk), cudaMemcpyDeviceToHost, impl_->stream.get()));
    impl_->stream.synchronize();
}

}  // namespace infergrid
