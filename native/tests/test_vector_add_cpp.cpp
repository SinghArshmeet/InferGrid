#include "infergrid/cuda_raii.hpp"
#include "infergrid/vector_add.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool check_close(float got, float expected, float atol = 1e-6F, float rtol = 1e-6F) {
    return std::fabs(got - expected) <= (atol + rtol * std::fabs(expected));
}

int verify_length(std::size_t n, int block_size) {
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c_cpu(n);
    std::vector<float> c_gpu(n);
    std::vector<float> c_ws(n);

    for (std::size_t i = 0; i < n; ++i) {
        const float signed_v = (i % 2 == 0 ? 1.0F : -1.0F);
        a[i] = signed_v * static_cast<float>((i % 97) + 0.25);
        b[i] = -0.5F * signed_v * static_cast<float>((i % 53) + 0.125);
    }

    (void)infergrid::vector_add_cpu(a.data(), b.data(), c_cpu.data(), n);
    (void)infergrid::vector_add_cuda(a.data(), b.data(), c_gpu.data(), n, block_size, 0);

    infergrid::VectorAddWorkspace ws(n, 0);
    (void)ws.run_from_host(a.data(), b.data(), c_ws.data(), n, block_size);

    for (std::size_t i = 0; i < n; ++i) {
        if (!check_close(c_gpu[i], c_cpu[i]) || !check_close(c_ws[i], c_cpu[i])) {
            std::cerr << "FAIL n=" << n << " bs=" << block_size << " idx=" << i
                      << " cpu=" << c_cpu[i] << " gpu=" << c_gpu[i]
                      << " ws=" << c_ws[i] << "\n";
            return 1;
        }
    }
    return 0;
}

}  // namespace

int main() {
    const std::vector<std::size_t> lengths = {
        0, 1, 31, 32, 33, 127, 128, 255, 256, 257, 1023, 1024, 1025, 10000
    };
    const std::vector<int> block_sizes = {64, 128, 256, 512, 1024};

    try {
        const auto info = infergrid::get_cuda_device_info(0);
        std::cout << "Device: " << info.name << " sm_" << info.compute_major
                  << info.compute_minor << " warp=" << info.warp_size
                  << " runtime=" << info.runtime_version << "\n";

        for (std::size_t n : lengths) {
            for (int bs : block_sizes) {
                if (verify_length(n, bs) != 0) {
                    return EXIT_FAILURE;
                }
            }
        }
        // Verify overflow check and invalid block-size rejection unwind cleanly with 0 leaks.
        bool caught_overflow = false;
        try {
            (void)infergrid::checked_buffer_bytes<float>(
                (std::numeric_limits<std::size_t>::max() / sizeof(float)) + 1U
            );
        } catch (const std::overflow_error&) {
            caught_overflow = true;
        }
        if (!caught_overflow) {
            std::cerr << "FAIL: checked_buffer_bytes failed to reject overflow\n";
            return EXIT_FAILURE;
        }
        bool caught_bs = false;
        try {
            infergrid::validate_block_size(0, 0);
        } catch (const std::invalid_argument&) {
            caught_bs = true;
        }
        if (!caught_bs) {
            std::cerr << "FAIL: validate_block_size(0) did not throw\n";
            return EXIT_FAILURE;
        }
        std::cout << "PASS: " << lengths.size() << " lengths x " << block_sizes.size()
                  << " block sizes + overflow/error-path checks verified "
                  << "(one-shot + reusable workspace)\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exc) {
        std::cerr << "ERROR: " << exc.what() << "\n";
        return EXIT_FAILURE;
    }
}
