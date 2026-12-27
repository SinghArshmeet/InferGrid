#include "infergrid/vector_add.hpp"

#include <chrono>
#include <stdexcept>

namespace infergrid {

double vector_add_cpu(const float* a, const float* b, float* c, std::size_t n) {
    if (n == 0) {
        return 0.0;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument("vector_add_cpu received null pointer for non-empty input");
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace infergrid
