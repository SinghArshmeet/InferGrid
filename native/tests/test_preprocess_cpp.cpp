#include "infergrid/cuda_raii.hpp"
#include "infergrid/preprocess.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

bool check_close(float got, float expected, float atol = 1e-6F, float rtol = 1e-6F) {
    return std::fabs(got - expected) <= (atol + rtol * std::fabs(expected));
}

int verify_shape(std::size_t b, std::size_t h, std::size_t w, int block_size) {
    const std::size_t total = b * h * w * 3U;
    std::vector<std::uint8_t> img(total);
    for (std::size_t i = 0; i < total; ++i) {
        img[i] = static_cast<std::uint8_t>((i * 37U + 13U) & 0xFFU);
    }
    infergrid::PreprocessParams params;
    std::vector<float> ref(total);
    std::vector<float> out_sep(total);
    std::vector<float> out_fus(total);
    std::vector<float> out_ws_pin(total);
    std::vector<float> out_ws_sep(total);

    (void)infergrid::preprocess_cpu_ref(img.data(), ref.data(), b, h, w, params);
    (void)infergrid::preprocess_separate_cuda(
        img.data(), out_sep.data(), b, h, w, params, block_size, 0
    );
    (void)infergrid::preprocess_fused_cuda(
        img.data(), out_fus.data(), b, h, w, params, block_size, 0
    );

    infergrid::PreprocessWorkspace ws(total, 0, true);
    (void)ws.run_separate(
        img.data(), out_ws_sep.data(), b, h, w, params, block_size, false, false, true
    );
    (void)ws.run_fused(
        img.data(), out_ws_pin.data(), b, h, w, params, block_size, true, false, true
    );

    for (std::size_t i = 0; i < total; ++i) {
        if (!check_close(out_sep[i], ref[i]) || !check_close(out_fus[i], ref[i]) ||
            !check_close(out_ws_sep[i], ref[i]) || !check_close(out_ws_pin[i], ref[i])) {
            std::cerr << "FAIL B=" << b << " H=" << h << " W=" << w << " bs=" << block_size
                      << " i=" << i << " ref=" << ref[i] << " sep=" << out_sep[i]
                      << " fus=" << out_fus[i] << " ws_pin=" << out_ws_pin[i] << "\n";
            return 1;
        }
    }

    // Also test resident kernels + download_output for non-empty shapes.
    if (total > 0) {
        ws.upload_uint8(img.data(), total);
        (void)ws.run_fused_resident(b, h, w, params, block_size);
        std::vector<float> out_res(total);
        ws.download_output(out_res.data(), total);
        for (std::size_t i = 0; i < total; ++i) {
            if (!check_close(out_res[i], ref[i])) {
                std::cerr << "FAIL resident fused B=" << b << " H=" << h << " W=" << w << "\n";
                return 1;
            }
        }
    }
    return 0;
}

}  // namespace

int main() {
    struct Shape {
        std::size_t b, h, w;
    };
    const std::vector<Shape> shapes = {
        {0, 224, 224},
        {1, 1, 1},
        {1, 7, 13},
        {2, 31, 33},
        {3, 127, 129},
        {4, 224, 224},
    };
    try {
        for (const auto& s : shapes) {
            if (verify_shape(s.b, s.h, s.w, 128) != 0) {
                return EXIT_FAILURE;
            }
            if (verify_shape(s.b, s.h, s.w, 256) != 0) {
                return EXIT_FAILURE;
            }
        }

        // Verify individual standalone kernels
        const std::size_t b = 2, h = 15, w = 17, n = b * h * w * 3U;
        std::vector<std::uint8_t> u8(n);
        for (std::size_t i = 0; i < n; ++i) {
            u8[i] = static_cast<std::uint8_t>(i % 256U);
        }
        std::vector<float> scaled(n), nchw(n), normed(n), ref(n);
        infergrid::PreprocessParams params;
        (void)infergrid::preprocess_cpu_ref(u8.data(), ref.data(), b, h, w, params);
        (void)infergrid::uint8_to_fp32_cuda(u8.data(), scaled.data(), n, 256, 0);
        (void)infergrid::hwc_to_chw_cuda(scaled.data(), nchw.data(), b, h, w, 256, 0);
        (void)infergrid::normalize_nchw_cuda(nchw.data(), normed.data(), b, h, w, params, 256, 0);
        for (std::size_t i = 0; i < n; ++i) {
            if (!check_close(normed[i], ref[i])) {
                std::cerr << "FAIL standalone chain i=" << i << "\n";
                return EXIT_FAILURE;
            }
        }

        // Verify exception unwinding on invalid std / overflow / capacity exceeded.
        bool caught_std = false;
        try {
            infergrid::PreprocessParams bad;
            bad.std[1] = 0.0F;
            infergrid::validate_preprocess_args(1, 4, 4, bad, 256, 0);
        } catch (const std::invalid_argument&) {
            caught_std = true;
        }
        if (!caught_std) {
            return EXIT_FAILURE;
        }
        bool caught_ovf = false;
        try {
            infergrid::PreprocessParams ok;
            infergrid::validate_preprocess_args(
                std::numeric_limits<std::size_t>::max(), 224, 224, ok, 256, 0
            );
        } catch (const std::overflow_error&) {
            caught_ovf = true;
        }
        if (!caught_ovf) {
            return EXIT_FAILURE;
        }

        // Verify stale output is invalidated on failed run & invalid/host pointers rejected.
        {
            infergrid::PreprocessWorkspace safe_ws(48, 0, true);
            std::vector<std::uint8_t> small(48, 128);
            std::vector<float> out_buf(48, 0.0F);
            infergrid::PreprocessParams ok;
            (void)safe_ws.run_fused(small.data(), out_buf.data(), 1, 4, 4, ok, 64, true, false, false);
            bool caught_host_ptr = false;
            try {
                safe_ws.copy_output_to_device_ptr(reinterpret_cast<std::uintptr_t>(out_buf.data()), 48);
            } catch (const std::invalid_argument&) {
                caught_host_ptr = true;
            }
            if (!caught_host_ptr) {
                std::cerr << "FAIL: host pointer was not rejected by copy_output_to_device_ptr\n";
                return EXIT_FAILURE;
            }
            // Trigger failed run (std=0) -> output must be invalidated so download_output throws.
            bool caught_bad_run = false;
            try {
                infergrid::PreprocessParams bad;
                bad.std[0] = 0.0F;
                (void)safe_ws.run_fused(small.data(), out_buf.data(), 1, 4, 4, bad, 64, true, false, false);
            } catch (const std::invalid_argument&) {
                caught_bad_run = true;
            }
            if (!caught_bad_run) {
                return EXIT_FAILURE;
            }
            bool caught_stale = false;
            try {
                safe_ws.download_output(out_buf.data(), 48);
            } catch (const std::runtime_error&) {
                caught_stale = true;
            }
            if (!caught_stale) {
                std::cerr << "FAIL: stale output was readable after failed run\n";
                return EXIT_FAILURE;
            }
        }

        std::cout << "PASS: preprocess standalone + separate + fused + workspace + error paths\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exc) {
        std::cerr << "ERROR: " << exc.what() << "\n";
        return EXIT_FAILURE;
    }
}
