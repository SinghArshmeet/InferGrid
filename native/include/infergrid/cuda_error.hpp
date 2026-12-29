#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace infergrid {

/**
 * Structured exception raised when a CUDA runtime call or validation fails.
 */
class CudaError final : public std::runtime_error {
public:
    CudaError(cudaError_t code, const std::string& context, const char* file, int line)
        : std::runtime_error(format_message(code, context, file, line)), code_(code) {}

    cudaError_t code() const noexcept { return code_; }

    std::string code_name() const { return cudaGetErrorName(code_); }

private:
    cudaError_t code_;

    static std::string format_message(
        cudaError_t code, const std::string& context, const char* file, int line
    ) {
        return std::string("CUDA error [") + cudaGetErrorName(code) + "] (" +
               cudaGetErrorString(code) + ") in " + context + " at " + file + ":" +
               std::to_string(line);
    }
};

/**
 * Verify a CUDA runtime return code and throw CudaError on failure.
 */
inline void check_cuda(cudaError_t err, const char* context, const char* file, int line) {
    if (err != cudaSuccess) {
        throw CudaError(err, context, file, line);
    }
}

#define INFERGRID_CUDA_CHECK(expr) \
    ::infergrid::check_cuda((expr), #expr, __FILE__, __LINE__)

/**
 * Validate asynchronous kernel launch errors immediately after launch.
 */
inline void check_last_cuda_error(const char* context, const char* file, int line) {
    check_cuda(cudaGetLastError(), context, file, line);
}

#define INFERGRID_CUDA_CHECK_LAST(context) \
    ::infergrid::check_last_cuda_error((context), __FILE__, __LINE__)

}  // namespace infergrid
