#include "infergrid/preprocess.hpp"

#include "infergrid/cuda_error.hpp"
#include "infergrid/cuda_raii.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infergrid {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr std::size_t kChannels = 3U;

double elapsed_ms_cpu(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (a > 0 && b > (std::numeric_limits<std::size_t>::max() / a)) {
        throw std::overflow_error(std::string("Integer overflow computing ") + label);
    }
    return a * b;
}

std::size_t checked_image_elements(std::size_t batch, std::size_t height, std::size_t width) {
    const std::size_t hw = checked_mul(height, width, "H*W");
    const std::size_t bhw = checked_mul(batch, hw, "B*H*W");
    return checked_mul(bhw, kChannels, "B*H*W*3");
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

int get_max_grid_x(int device_index) {
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    return prop.maxGridSize[0];
}

std::size_t compute_grid_1d(std::size_t items, int block_size, int max_grid_x) {
    if (items == 0) {
        return 0;
    }
    const auto bs = static_cast<std::size_t>(block_size);
    const std::size_t grid = ((items - 1U) / bs) + 1U;
    if (grid > static_cast<std::size_t>(max_grid_x)) {
        throw std::overflow_error(
            "Computed CUDA grid size " + std::to_string(grid) + " exceeds maxGridSize[0]=" +
            std::to_string(max_grid_x)
        );
    }
    return grid;
}

/**
 * Kernel 1: UINT8 [0..255] -> FP32 [0.0..1.0].
 */
__global__ void uint8_to_fp32_kernel(
    const std::uint8_t* __restrict__ in_u8,
    float* __restrict__ out_f32,
    std::size_t count
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < count) {
        out_f32[idx] = static_cast<float>(in_u8[idx]) / 255.0F;
    }
}

/**
 * Kernel 2: FP32 NHWC [B, H, W, 3] -> FP32 NCHW [B, 3, H, W].
 * Each thread processes one spatial pixel (b, hw) and performs 3 coalesced channel writes.
 */
__global__ void hwc_to_chw_kernel(
    const float* __restrict__ in_nhwc,
    float* __restrict__ out_nchw,
    std::size_t batch,
    std::size_t hw
) {
    const std::size_t p =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total_pixels = batch * hw;
    if (p >= total_pixels) {
        return;
    }
    const std::size_t b = p / hw;
    const std::size_t pos = p - (b * hw);
    const std::size_t in_base = p * kChannels;
    const std::size_t out_base = (b * kChannels * hw) + pos;

    out_nchw[out_base] = in_nhwc[in_base];
    out_nchw[out_base + hw] = in_nhwc[in_base + 1U];
    out_nchw[out_base + (2U * hw)] = in_nhwc[in_base + 2U];
}

/**
 * Kernel 3: Per-channel normalization on FP32 NCHW [B, 3, H, W].
 */
__global__ void normalize_nchw_kernel(
    const float* __restrict__ in_nchw,
    float* __restrict__ out_nchw,
    std::size_t batch,
    std::size_t hw,
    PreprocessParams params
) {
    const std::size_t p =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total_pixels = batch * hw;
    if (p >= total_pixels) {
        return;
    }
    const std::size_t b = p / hw;
    const std::size_t pos = p - (b * hw);
    const std::size_t base = (b * kChannels * hw) + pos;

    out_nchw[base] = (in_nchw[base] - params.mean[0]) / params.std[0];
    out_nchw[base + hw] = (in_nchw[base + hw] - params.mean[1]) / params.std[1];
    out_nchw[base + (2U * hw)] =
        (in_nchw[base + (2U * hw)] - params.mean[2]) / params.std[2];
}

/**
 * Kernel 4 (Fused): RGB UINT8 NHWC -> FP32 [0,1] -> NCHW -> per-channel normalize.
 *
 * Single pass over global memory:
 * - Eliminates 2 intermediate FP32 buffers (4x * 2 = 8 bytes/elem saved twice).
 * - Threads in a warp read 96 contiguous uint8 bytes (32 RGB pixels) and issue
 *   three perfectly coalesced 128-byte FP32 writes (one per channel plane).
 */
__global__ void fused_preprocess_nhwc_to_nchw_kernel(
    const std::uint8_t* __restrict__ in_nhwc,
    float* __restrict__ out_nchw,
    std::size_t batch,
    std::size_t hw,
    PreprocessParams params
) {
    const std::size_t p =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total_pixels = batch * hw;
    if (p >= total_pixels) {
        return;
    }
    const std::size_t b = p / hw;
    const std::size_t pos = p - (b * hw);
    const std::size_t in_base = p * kChannels;
    const std::size_t out_base = (b * kChannels * hw) + pos;

    const float r = static_cast<float>(in_nhwc[in_base]) / 255.0F;
    const float g = static_cast<float>(in_nhwc[in_base + 1U]) / 255.0F;
    const float bl = static_cast<float>(in_nhwc[in_base + 2U]) / 255.0F;

    out_nchw[out_base] = (r - params.mean[0]) / params.std[0];
    out_nchw[out_base + hw] = (g - params.mean[1]) / params.std[1];
    out_nchw[out_base + (2U * hw)] = (bl - params.mean[2]) / params.std[2];
}

void validate_params(const PreprocessParams& params) {
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(params.mean[c]) || !std::isfinite(params.std[c])) {
            throw std::invalid_argument("Preprocessing mean/std must be finite");
        }
        if (params.std[c] <= 0.0F) {
            throw std::invalid_argument("Preprocessing std must be strictly positive");
        }
    }
}

void validate_block(int block_size, int device_index) {
    cudaDeviceProp prop{};
    INFERGRID_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    if (block_size <= 0 || block_size > prop.maxThreadsPerBlock) {
        throw std::invalid_argument(
            "block_size must be in [1, " + std::to_string(prop.maxThreadsPerBlock) +
            "], got " + std::to_string(block_size)
        );
    }
}

}  // namespace

void validate_preprocess_args(
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    int device_index
) {
    (void)checked_image_elements(batch, height, width);
    validate_params(params);
    ensure_device_selected(device_index);
    validate_block(block_size, device_index);
}

double preprocess_cpu_ref(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params
) {
    validate_params(params);
    const std::size_t total_elems = checked_image_elements(batch, height, width);
    if (total_elems == 0) {
        return 0.0;
    }
    if (in_nhwc == nullptr || out_nchw == nullptr) {
        throw std::invalid_argument("preprocess_cpu_ref received null pointer");
    }
    const std::size_t hw = height * width;
    const auto t0 = SteadyClock::now();
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t in_b = b * hw * kChannels;
        const std::size_t out_b = b * kChannels * hw;
        for (std::size_t pos = 0; pos < hw; ++pos) {
            const std::size_t in_idx = in_b + (pos * kChannels);
            const float r = static_cast<float>(in_nhwc[in_idx]) / 255.0F;
            const float g = static_cast<float>(in_nhwc[in_idx + 1U]) / 255.0F;
            const float bl = static_cast<float>(in_nhwc[in_idx + 2U]) / 255.0F;
            out_nchw[out_b + pos] = (r - params.mean[0]) / params.std[0];
            out_nchw[out_b + hw + pos] = (g - params.mean[1]) / params.std[1];
            out_nchw[out_b + (2U * hw) + pos] = (bl - params.mean[2]) / params.std[2];
        }
    }
    const auto t1 = SteadyClock::now();
    return elapsed_ms_cpu(t0, t1);
}

PreprocessTimings uint8_to_fp32_cuda(
    const std::uint8_t* in_u8,
    float* out_f32,
    std::size_t count,
    int block_size,
    int device_index
) {
    ensure_device_selected(device_index);
    validate_block(block_size, device_index);
    PreprocessTimings t;
    t.block_size = block_size;
    if (count == 0) {
        return t;
    }
    if (in_u8 == nullptr || out_f32 == nullptr) {
        throw std::invalid_argument("uint8_to_fp32_cuda received null pointer");
    }
    const auto t0 = SteadyClock::now();
    const std::size_t in_bytes = checked_buffer_bytes<std::uint8_t>(count);
    const std::size_t out_bytes = checked_buffer_bytes<float>(count);
    const std::size_t grid = compute_grid_1d(count, block_size, get_max_grid_x(device_index));
    t.grid_size = grid;

    const auto ta0 = SteadyClock::now();
    DeviceBuffer<std::uint8_t> d_in(count);
    DeviceBuffer<float> d_out(count);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    t.alloc_ms = elapsed_ms_cpu(ta0, SteadyClock::now());

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(d_in.get(), in_u8, in_bytes, cudaMemcpyHostToDevice, stream.get())
    );
    ev1.record(stream.get());
    uint8_to_fp32_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_in.get(), d_out.get(), count
    );
    INFERGRID_CUDA_CHECK_LAST("uint8_to_fp32_kernel launch");
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(out_f32, d_out.get(), out_bytes, cudaMemcpyDeviceToHost, stream.get())
    );
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    const auto tf0 = SteadyClock::now();
    d_in.reset();
    d_out.reset();
    t.free_ms = elapsed_ms_cpu(tf0, SteadyClock::now());
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PreprocessTimings hwc_to_chw_cuda(
    const float* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    int block_size,
    int device_index
) {
    ensure_device_selected(device_index);
    validate_block(block_size, device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    if (in_nhwc == nullptr || out_nchw == nullptr) {
        throw std::invalid_argument("hwc_to_chw_cuda received null pointer");
    }
    const auto t0 = SteadyClock::now();
    const std::size_t bytes = checked_buffer_bytes<float>(count);
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const std::size_t grid = compute_grid_1d(pixels, block_size, get_max_grid_x(device_index));
    t.grid_size = grid;

    const auto ta0 = SteadyClock::now();
    DeviceBuffer<float> d_in(count);
    DeviceBuffer<float> d_out(count);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    t.alloc_ms = elapsed_ms_cpu(ta0, SteadyClock::now());

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(d_in.get(), in_nhwc, bytes, cudaMemcpyHostToDevice, stream.get())
    );
    ev1.record(stream.get());
    hwc_to_chw_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_in.get(), d_out.get(), batch, hw
    );
    INFERGRID_CUDA_CHECK_LAST("hwc_to_chw_kernel launch");
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(out_nchw, d_out.get(), bytes, cudaMemcpyDeviceToHost, stream.get())
    );
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    const auto tf0 = SteadyClock::now();
    d_in.reset();
    d_out.reset();
    t.free_ms = elapsed_ms_cpu(tf0, SteadyClock::now());
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PreprocessTimings normalize_nchw_cuda(
    const float* in_nchw,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    int device_index
) {
    validate_preprocess_args(batch, height, width, params, block_size, device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    if (in_nchw == nullptr || out_nchw == nullptr) {
        throw std::invalid_argument("normalize_nchw_cuda received null pointer");
    }
    const auto t0 = SteadyClock::now();
    const std::size_t bytes = checked_buffer_bytes<float>(count);
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const std::size_t grid = compute_grid_1d(pixels, block_size, get_max_grid_x(device_index));
    t.grid_size = grid;

    const auto ta0 = SteadyClock::now();
    DeviceBuffer<float> d_in(count);
    DeviceBuffer<float> d_out(count);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    t.alloc_ms = elapsed_ms_cpu(ta0, SteadyClock::now());

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(d_in.get(), in_nchw, bytes, cudaMemcpyHostToDevice, stream.get())
    );
    ev1.record(stream.get());
    normalize_nchw_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_in.get(), d_out.get(), batch, hw, params
    );
    INFERGRID_CUDA_CHECK_LAST("normalize_nchw_kernel launch");
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(out_nchw, d_out.get(), bytes, cudaMemcpyDeviceToHost, stream.get())
    );
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    const auto tf0 = SteadyClock::now();
    d_in.reset();
    d_out.reset();
    t.free_ms = elapsed_ms_cpu(tf0, SteadyClock::now());
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PreprocessTimings preprocess_separate_cuda(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    int device_index
) {
    validate_preprocess_args(batch, height, width, params, block_size, device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    if (in_nhwc == nullptr || out_nchw == nullptr) {
        throw std::invalid_argument("preprocess_separate_cuda received null pointer");
    }
    const auto t0 = SteadyClock::now();
    const std::size_t in_bytes = checked_buffer_bytes<std::uint8_t>(count);
    const std::size_t out_bytes = checked_buffer_bytes<float>(count);
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const int max_gx = get_max_grid_x(device_index);
    const std::size_t grid_elems = compute_grid_1d(count, block_size, max_gx);
    const std::size_t grid_pix = compute_grid_1d(pixels, block_size, max_gx);
    t.grid_size = grid_pix;

    const auto ta0 = SteadyClock::now();
    DeviceBuffer<std::uint8_t> d_u8(count);
    DeviceBuffer<float> d_tmp_a(count);
    DeviceBuffer<float> d_tmp_b(count);
    DeviceBuffer<float> d_out(count);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    t.alloc_ms = elapsed_ms_cpu(ta0, SteadyClock::now());

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(d_u8.get(), in_nhwc, in_bytes, cudaMemcpyHostToDevice, stream.get())
    );
    ev1.record(stream.get());
    uint8_to_fp32_kernel<<<static_cast<unsigned int>(grid_elems), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_u8.get(), d_tmp_a.get(), count
    );
    INFERGRID_CUDA_CHECK_LAST("uint8_to_fp32_kernel launch");
    hwc_to_chw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_tmp_a.get(), d_tmp_b.get(), batch, hw
    );
    INFERGRID_CUDA_CHECK_LAST("hwc_to_chw_kernel launch");
    normalize_nchw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_tmp_b.get(), d_out.get(), batch, hw, params
    );
    INFERGRID_CUDA_CHECK_LAST("normalize_nchw_kernel launch");
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(out_nchw, d_out.get(), out_bytes, cudaMemcpyDeviceToHost, stream.get())
    );
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    const auto tf0 = SteadyClock::now();
    d_u8.reset();
    d_tmp_a.reset();
    d_tmp_b.reset();
    d_out.reset();
    t.free_ms = elapsed_ms_cpu(tf0, SteadyClock::now());
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

PreprocessTimings preprocess_fused_cuda(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    int device_index
) {
    validate_preprocess_args(batch, height, width, params, block_size, device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    if (in_nhwc == nullptr || out_nchw == nullptr) {
        throw std::invalid_argument("preprocess_fused_cuda received null pointer");
    }
    const auto t0 = SteadyClock::now();
    const std::size_t in_bytes = checked_buffer_bytes<std::uint8_t>(count);
    const std::size_t out_bytes = checked_buffer_bytes<float>(count);
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const std::size_t grid = compute_grid_1d(pixels, block_size, get_max_grid_x(device_index));
    t.grid_size = grid;

    const auto ta0 = SteadyClock::now();
    DeviceBuffer<std::uint8_t> d_u8(count);
    DeviceBuffer<float> d_out(count);
    CudaStream stream;
    CudaEvent ev0, ev1, ev2, ev3;
    t.alloc_ms = elapsed_ms_cpu(ta0, SteadyClock::now());

    ev0.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(d_u8.get(), in_nhwc, in_bytes, cudaMemcpyHostToDevice, stream.get())
    );
    ev1.record(stream.get());
    fused_preprocess_nhwc_to_nchw_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
        d_u8.get(), d_out.get(), batch, hw, params
    );
    INFERGRID_CUDA_CHECK_LAST("fused_preprocess_nhwc_to_nchw_kernel launch");
    ev2.record(stream.get());
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(out_nchw, d_out.get(), out_bytes, cudaMemcpyDeviceToHost, stream.get())
    );
    ev3.record(stream.get());
    stream.synchronize();

    t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
    t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
    t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
    const auto tf0 = SteadyClock::now();
    d_u8.reset();
    d_out.reset();
    t.free_ms = elapsed_ms_cpu(tf0, SteadyClock::now());
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    return t;
}

struct PreprocessWorkspace::Impl {
    std::size_t capacity = 0;
    int device_index = 0;
    bool has_pinned = false;
    mutable std::mutex mutex;
    std::size_t last_valid_elements = 0;
    std::uint64_t output_generation = 0;
    DeviceBuffer<std::uint8_t> d_in_u8;
    DeviceBuffer<float> d_tmp_a;
    DeviceBuffer<float> d_tmp_b;
    DeviceBuffer<float> d_out_f32;
    PinnedHostBuffer<std::uint8_t> h_pinned_in;
    PinnedHostBuffer<float> h_pinned_out;
    CudaStream stream;
    CudaEvent ev0;
    CudaEvent ev1;
    CudaEvent ev2;
    CudaEvent ev3;

    Impl(std::size_t cap, int dev_idx, bool alloc_pinned)
        : capacity(cap),
          device_index(dev_idx),
          has_pinned(alloc_pinned),
          d_in_u8(cap),
          d_tmp_a(cap),
          d_tmp_b(cap),
          d_out_f32(cap),
          h_pinned_in(alloc_pinned ? cap : 0),
          h_pinned_out(alloc_pinned ? cap : 0) {}

    void ensure_not_exceeded(std::size_t count) const {
        if (count > capacity) {
            throw std::invalid_argument(
                "Requested preprocessing element count " + std::to_string(count) +
                " exceeds workspace capacity " + std::to_string(capacity)
            );
        }
    }

    void ensure_valid_output(std::size_t count, std::uint64_t expected_generation) const {
        if (expected_generation != 0 && expected_generation != output_generation) {
            throw std::runtime_error(
                "Stale or mismatched preprocessing output generation: expected " +
                std::to_string(expected_generation) + ", current " +
                std::to_string(output_generation) +
                ". Another call modified or invalidated this workspace."
            );
        }
        if (count > last_valid_elements) {
            throw std::runtime_error(
                "No valid preprocessing output available for " + std::to_string(count) +
                " elements (last_valid_elements=" + std::to_string(last_valid_elements) +
                "). Run preprocessing successfully before reading output."
            );
        }
    }

    PreprocessTimings run_impl(
        bool fused,
        const std::uint8_t* in_nhwc,
        float* out_nchw,
        std::size_t batch,
        std::size_t height,
        std::size_t width,
        const PreprocessParams& params,
        int block_size,
        bool use_pinned_staging,
        bool sync_transfers,
        bool copy_to_host
    ) {
        // Invalidate previous output and advance generation before attempting execution.
        ++output_generation;
        last_valid_elements = 0;
        validate_preprocess_args(batch, height, width, params, block_size, device_index);
        const std::size_t count = checked_image_elements(batch, height, width);
        ensure_not_exceeded(count);
        PreprocessTimings t{batch, height, width, block_size};
        if (count == 0) {
            return t;
        }
        if (in_nhwc == nullptr || (copy_to_host && out_nchw == nullptr)) {
            throw std::invalid_argument("PreprocessWorkspace received null pointer");
        }
        if (use_pinned_staging && !has_pinned) {
            throw std::invalid_argument("Workspace was created without pinned host buffers");
        }

        const auto t0 = SteadyClock::now();
        const std::size_t in_bytes = checked_buffer_bytes<std::uint8_t>(count);
        const std::size_t out_bytes = checked_buffer_bytes<float>(count);
        const std::size_t hw = height * width;
        const std::size_t pixels = batch * hw;
        const int max_gx = get_max_grid_x(device_index);
        const std::size_t grid_pix = compute_grid_1d(pixels, block_size, max_gx);
        const std::size_t grid_elems = compute_grid_1d(count, block_size, max_gx);
        t.grid_size = grid_pix;

        const std::uint8_t* h2d_src = in_nhwc;
        if (use_pinned_staging) {
            const auto ts0 = SteadyClock::now();
            std::memcpy(h_pinned_in.get(), in_nhwc, in_bytes);
            h2d_src = h_pinned_in.get();
            t.stage_ms = elapsed_ms_cpu(ts0, SteadyClock::now());
        }

        ev0.record(stream.get());
        if (sync_transfers) {
            // Ensure previous async work on stream is complete before blocking default copy.
            stream.synchronize();
            INFERGRID_CUDA_CHECK(
                cudaMemcpy(d_in_u8.get(), h2d_src, in_bytes, cudaMemcpyHostToDevice)
            );
        } else {
            INFERGRID_CUDA_CHECK(
                cudaMemcpyAsync(
                    d_in_u8.get(), h2d_src, in_bytes, cudaMemcpyHostToDevice, stream.get()
                )
            );
        }
        ev1.record(stream.get());

        if (fused) {
            fused_preprocess_nhwc_to_nchw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
                d_in_u8.get(), d_out_f32.get(), batch, hw, params
            );
            INFERGRID_CUDA_CHECK_LAST("fused_preprocess_nhwc_to_nchw_kernel launch (workspace)");
        } else {
            uint8_to_fp32_kernel<<<static_cast<unsigned int>(grid_elems), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
                d_in_u8.get(), d_tmp_a.get(), count
            );
            INFERGRID_CUDA_CHECK_LAST("uint8_to_fp32_kernel launch (workspace)");
            hwc_to_chw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
                d_tmp_a.get(), d_tmp_b.get(), batch, hw
            );
            INFERGRID_CUDA_CHECK_LAST("hwc_to_chw_kernel launch (workspace)");
            normalize_nchw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, stream.get()>>>(
                d_tmp_b.get(), d_out_f32.get(), batch, hw, params
            );
            INFERGRID_CUDA_CHECK_LAST("normalize_nchw_kernel launch (workspace)");
        }
        ev2.record(stream.get());

        if (copy_to_host) {
            float* d2h_dst = use_pinned_staging ? h_pinned_out.get() : out_nchw;
            if (sync_transfers) {
                stream.synchronize();
                INFERGRID_CUDA_CHECK(
                    cudaMemcpy(d2h_dst, d_out_f32.get(), out_bytes, cudaMemcpyDeviceToHost)
                );
            } else {
                INFERGRID_CUDA_CHECK(
                    cudaMemcpyAsync(
                        d2h_dst, d_out_f32.get(), out_bytes, cudaMemcpyDeviceToHost, stream.get()
                    )
                );
            }
            ev3.record(stream.get());
            stream.synchronize();
            t.d2h_ms = CudaEvent::elapsed_ms(ev2, ev3);
            if (use_pinned_staging) {
                const auto ts1 = SteadyClock::now();
                std::memcpy(out_nchw, h_pinned_out.get(), out_bytes);
                t.stage_ms += elapsed_ms_cpu(ts1, SteadyClock::now());
            }
        } else {
            // Synchronize so caller can safely reuse pinned staging or consume GPU output.
            stream.synchronize();
            t.d2h_ms = 0.0;
        }

        t.h2d_ms = CudaEvent::elapsed_ms(ev0, ev1);
        t.kernel_ms = CudaEvent::elapsed_ms(ev1, ev2);
        t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
        last_valid_elements = count;
        t.output_generation = output_generation;
        return t;
    }
};

PreprocessWorkspace::PreprocessWorkspace(
    std::size_t max_elements,
    int device_index,
    bool allocate_pinned_host
) {
    ensure_device_selected(device_index);
    impl_ = std::make_unique<Impl>(max_elements, device_index, allocate_pinned_host);
}

PreprocessWorkspace::~PreprocessWorkspace() noexcept = default;
PreprocessWorkspace::PreprocessWorkspace(PreprocessWorkspace&&) noexcept = default;
PreprocessWorkspace& PreprocessWorkspace::operator=(PreprocessWorkspace&&) noexcept = default;

std::size_t PreprocessWorkspace::capacity_elements() const noexcept {
    return impl_ ? impl_->capacity : 0;
}

int PreprocessWorkspace::device_index() const noexcept {
    return impl_ ? impl_->device_index : -1;
}

bool PreprocessWorkspace::has_pinned_host() const noexcept {
    return impl_ ? impl_->has_pinned : false;
}

std::uint64_t PreprocessWorkspace::output_generation() const {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->output_generation;
}

PreprocessTimings PreprocessWorkspace::run_separate(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    bool use_pinned_staging,
    bool sync_transfers,
    bool copy_to_host
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->run_impl(
        false, in_nhwc, out_nchw, batch, height, width, params, block_size,
        use_pinned_staging, sync_transfers, copy_to_host
    );
}

PreprocessTimings PreprocessWorkspace::run_fused(
    const std::uint8_t* in_nhwc,
    float* out_nchw,
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size,
    bool use_pinned_staging,
    bool sync_transfers,
    bool copy_to_host
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->run_impl(
        true, in_nhwc, out_nchw, batch, height, width, params, block_size,
        use_pinned_staging, sync_transfers, copy_to_host
    );
}

void PreprocessWorkspace::upload_uint8(const std::uint8_t* in_nhwc, std::size_t count) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_elements = 0;
    impl_->ensure_not_exceeded(count);
    if (count == 0) {
        return;
    }
    if (in_nhwc == nullptr) {
        throw std::invalid_argument("upload_uint8 received null pointer");
    }
    ensure_device_selected(impl_->device_index);
    const std::size_t in_bytes = checked_buffer_bytes<std::uint8_t>(count);
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(
            impl_->d_in_u8.get(), in_nhwc, in_bytes, cudaMemcpyHostToDevice, impl_->stream.get()
        )
    );
    impl_->stream.synchronize();
}

PreprocessTimings PreprocessWorkspace::run_separate_resident(
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_elements = 0;
    validate_preprocess_args(batch, height, width, params, block_size, impl_->device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    impl_->ensure_not_exceeded(count);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    const auto t0 = SteadyClock::now();
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const int max_gx = get_max_grid_x(impl_->device_index);
    const std::size_t grid_elems = compute_grid_1d(count, block_size, max_gx);
    const std::size_t grid_pix = compute_grid_1d(pixels, block_size, max_gx);
    t.grid_size = grid_pix;

    impl_->ev1.record(impl_->stream.get());
    uint8_to_fp32_kernel<<<static_cast<unsigned int>(grid_elems), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_in_u8.get(), impl_->d_tmp_a.get(), count
    );
    INFERGRID_CUDA_CHECK_LAST("uint8_to_fp32_kernel launch (resident)");
    hwc_to_chw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_tmp_a.get(), impl_->d_tmp_b.get(), batch, hw
    );
    INFERGRID_CUDA_CHECK_LAST("hwc_to_chw_kernel launch (resident)");
    normalize_nchw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_tmp_b.get(), impl_->d_out_f32.get(), batch, hw, params
    );
    INFERGRID_CUDA_CHECK_LAST("normalize_nchw_kernel launch (resident)");
    impl_->ev2.record(impl_->stream.get());
    impl_->ev2.synchronize();

    t.kernel_ms = CudaEvent::elapsed_ms(impl_->ev1, impl_->ev2);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    impl_->last_valid_elements = count;
    t.output_generation = impl_->output_generation;
    return t;
}

PreprocessTimings PreprocessWorkspace::run_fused_resident(
    std::size_t batch,
    std::size_t height,
    std::size_t width,
    const PreprocessParams& params,
    int block_size
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ++impl_->output_generation;
    impl_->last_valid_elements = 0;
    validate_preprocess_args(batch, height, width, params, block_size, impl_->device_index);
    const std::size_t count = checked_image_elements(batch, height, width);
    impl_->ensure_not_exceeded(count);
    PreprocessTimings t{batch, height, width, block_size};
    if (count == 0) {
        return t;
    }
    const auto t0 = SteadyClock::now();
    const std::size_t hw = height * width;
    const std::size_t pixels = batch * hw;
    const std::size_t grid_pix =
        compute_grid_1d(pixels, block_size, get_max_grid_x(impl_->device_index));
    t.grid_size = grid_pix;

    impl_->ev1.record(impl_->stream.get());
    fused_preprocess_nhwc_to_nchw_kernel<<<static_cast<unsigned int>(grid_pix), static_cast<unsigned int>(block_size), 0, impl_->stream.get()>>>(
        impl_->d_in_u8.get(), impl_->d_out_f32.get(), batch, hw, params
    );
    INFERGRID_CUDA_CHECK_LAST("fused_preprocess_nhwc_to_nchw_kernel launch (resident)");
    impl_->ev2.record(impl_->stream.get());
    impl_->ev2.synchronize();

    t.kernel_ms = CudaEvent::elapsed_ms(impl_->ev1, impl_->ev2);
    t.total_ms = elapsed_ms_cpu(t0, SteadyClock::now());
    impl_->last_valid_elements = count;
    t.output_generation = impl_->output_generation;
    return t;
}

void PreprocessWorkspace::download_output(
    float* out_nchw,
    std::size_t count,
    std::uint64_t expected_generation
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->ensure_not_exceeded(count);
    if (count == 0) {
        return;
    }
    impl_->ensure_valid_output(count, expected_generation);
    if (out_nchw == nullptr) {
        throw std::invalid_argument("download_output received null pointer");
    }
    ensure_device_selected(impl_->device_index);
    const std::size_t out_bytes = checked_buffer_bytes<float>(count);
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(
            out_nchw, impl_->d_out_f32.get(), out_bytes, cudaMemcpyDeviceToHost, impl_->stream.get()
        )
    );
    impl_->stream.synchronize();
}

void PreprocessWorkspace::copy_output_to_device_ptr(
    std::uintptr_t dst_device_ptr,
    std::size_t count,
    std::uint64_t expected_generation
) {
    if (!impl_) {
        throw std::runtime_error("PreprocessWorkspace has been moved from");
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->ensure_not_exceeded(count);
    if (count == 0) {
        return;
    }
    impl_->ensure_valid_output(count, expected_generation);
    if (dst_device_ptr == 0) {
        throw std::invalid_argument("copy_output_to_device_ptr received null device pointer");
    }
    ensure_device_selected(impl_->device_index);
    void* dst_ptr = reinterpret_cast<void*>(dst_device_ptr);
    cudaPointerAttributes attrs{};
    const cudaError_t attr_err = cudaPointerGetAttributes(&attrs, dst_ptr);
    if (attr_err != cudaSuccess) {
        // Clear sticky last error and fail closed on unregistered/invalid pointers.
        (void)cudaGetLastError();
        throw std::invalid_argument(
            "copy_output_to_device_ptr rejected unregistered or invalid destination pointer"
        );
    }
    if (attrs.type != cudaMemoryTypeDevice) {
        throw std::invalid_argument(
            "copy_output_to_device_ptr requires a CUDA device-memory pointer"
        );
    }
    if (attrs.device != impl_->device_index) {
        throw std::invalid_argument(
            "copy_output_to_device_ptr destination device " + std::to_string(attrs.device) +
            " does not match workspace device " + std::to_string(impl_->device_index)
        );
    }
    const std::size_t out_bytes = checked_buffer_bytes<float>(count);
    INFERGRID_CUDA_CHECK(
        cudaMemcpyAsync(
            dst_ptr,
            impl_->d_out_f32.get(),
            out_bytes,
            cudaMemcpyDeviceToDevice,
            impl_->stream.get()
        )
    );
    impl_->stream.synchronize();
}

}  // namespace infergrid
