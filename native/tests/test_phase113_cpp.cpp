#include "infergrid/gemm.hpp"
#include "infergrid/postprocess.hpp"
#include "infergrid/reduce.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace infergrid;

namespace {

bool fail(const char* msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return false;
}

bool test_reduce() {
    // Empty semantics
    auto s0 = reduce_sum_cuda(nullptr, 0, ReduceVariant::Hierarchical, 128);
    auto m0 = reduce_max_cuda(nullptr, 0, ReduceVariant::Hierarchical, 128);
    if (s0.value != 0.0F || !std::isinf(m0.value) || m0.value > 0.0F) {
        return fail("empty reduction semantics mismatch");
    }

    // Odd / non-power-of-two lengths, negatives, mixed magnitudes
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0F, 5.0F);
    for (std::size_t n : {1U, 7U, 31U, 33U, 257U, 4099U}) {
        std::vector<float> x(n);
        for (auto& v : x) v = dist(rng);
        const double ref_sum = reduce_sum_cpu_f64(x.data(), n);
        const double ref_max = reduce_max_cpu_f64(x.data(), n);
        for (auto var : {ReduceVariant::Naive, ReduceVariant::SharedTree,
                         ReduceVariant::WarpShuffle, ReduceVariant::Hierarchical}) {
            auto rs = reduce_sum_cuda(x.data(), n, var, 128);
            auto rm = reduce_max_cuda(x.data(), n, var, 128);
            if (std::abs(static_cast<double>(rs.value) - ref_sum) > 1e-3 * (1.0 + std::abs(ref_sum))) {
                return fail("reduce_sum mismatch");
            }
            if (std::abs(static_cast<double>(rm.value) - ref_max) > 1e-6) {
                return fail("reduce_max mismatch");
            }
        }
    }

    // NaN propagation
    std::vector<float> nan_v = {1.0F, -2.0F, std::numeric_limits<float>::quiet_NaN(), 4.0F};
    if (!std::isnan(reduce_max_cuda(nan_v.data(), nan_v.size(), ReduceVariant::WarpShuffle, 32).value)) {
        return fail("reduce_max NaN propagation failed");
    }
    if (!std::isnan(reduce_sum_cuda(nan_v.data(), nan_v.size(), ReduceVariant::Hierarchical, 32).value)) {
        return fail("reduce_sum NaN propagation failed");
    }
    return true;
}

bool test_gemm() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    // Rectangular non-multiple shapes
    struct Shape { std::size_t m, n, k; };
    for (Shape s : {Shape{17, 29, 37}, Shape{70, 65, 33}}) {
        std::vector<float> a(s.m * s.k), b(s.k * s.n);
        std::vector<float> c_ref(s.m * s.n, 0.0F), c_got(s.m * s.n, 0.0F);
        for (auto& v : a) v = dist(rng);
        for (auto& v : b) v = dist(rng);
        gemm_f32_cuda(a.data(), b.data(), c_ref.data(), s.m, s.n, s.k, GemmVariant::CublasPedantic, 16);
        for (auto [var, tile] : std::vector<std::pair<GemmVariant, int>>{
                 {GemmVariant::Naive, 16},
                 {GemmVariant::SharedTiled, 8},
                 {GemmVariant::SharedTiled, 16},
                 {GemmVariant::SharedTiled, 32},
                 {GemmVariant::RegisterBlocked, 64},
             }) {
            gemm_f32_cuda(a.data(), b.data(), c_got.data(), s.m, s.n, s.k, var, tile);
            for (std::size_t i = 0; i < c_ref.size(); ++i) {
                if (std::abs(c_got[i] - c_ref[i]) > 1e-4F) {
                    return fail("GEMM mismatch vs cuBLAS pedantic FP32");
                }
            }
        }
    }
    return true;
}

bool test_postprocess() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-10.0F, 10.0F);
    for (std::size_t classes : {10U, 37U, 1000U, 4100U}) {
        const std::size_t batch = 3;
        std::vector<float> logits(batch * classes);
        for (auto& v : logits) v = dist(rng);
        // Inject deterministic tie on row 0
        logits[2] = 5.0F;
        logits[5] = 5.0F;
        logits[0] = 5.0F;

        std::vector<float> p_ref(batch * classes), p_got(batch * classes);
        softmax_cpu_f64(logits.data(), p_ref.data(), batch, classes);

        for (auto var : {SoftmaxVariant::MultiStage, SoftmaxVariant::SharedMem,
                         SoftmaxVariant::WarpShuffle, SoftmaxVariant::FusedOnline}) {
            softmax_cuda(logits.data(), p_got.data(), batch, classes, var, 128);
            for (std::size_t i = 0; i < p_ref.size(); ++i) {
                if (std::abs(p_got[i] - p_ref[i]) > 1e-5F) {
                    return fail("softmax mismatch vs FP64 ref");
                }
            }
        }

        const int k = 5;
        std::vector<float> tv_ref(batch * k), tv_fus(batch * k), tv_sep(batch * k);
        std::vector<std::int64_t> ti_ref(batch * k), ti_fus(batch * k), ti_sep(batch * k);
        topk_cpu_ref(logits.data(), tv_ref.data(), ti_ref.data(), batch, classes, k);
        softmax_topk_fused_cuda(logits.data(), tv_fus.data(), ti_fus.data(), batch, classes, k, 128);
        softmax_topk_separate_cuda(logits.data(), tv_sep.data(), ti_sep.data(), batch, classes, k, 128);
        for (std::size_t i = 0; i < batch * k; ++i) {
            const std::size_t b = i / static_cast<std::size_t>(k);
            const float expected_prob = p_ref[b * classes + static_cast<std::size_t>(ti_ref[i])];
            if (ti_fus[i] != ti_ref[i] || ti_sep[i] != ti_ref[i]) {
                return fail("Top-K deterministic index tie-break mismatch");
            }
            if (std::abs(tv_fus[i] - expected_prob) > 1e-5F || std::abs(tv_sep[i] - expected_prob) > 1e-5F) {
                return fail("Top-K probability mismatch");
            }
        }
    }

    // Extreme dynamic range + NaN + Inf softmax test
    std::vector<float> ext = {
        1000.0F, 999.0F, -1000.0F,
        std::numeric_limits<float>::infinity(), 1.0F, std::numeric_limits<float>::infinity(),
    };
    std::vector<float> e_out(6), e_ref(6);
    softmax_cpu_f64(ext.data(), e_ref.data(), 2, 3);
    softmax_cuda(ext.data(), e_out.data(), 2, 3, SoftmaxVariant::FusedOnline, 32);
    for (int i = 0; i < 6; ++i) {
        if (std::abs(e_out[i] - e_ref[i]) > 1e-5F) {
            return fail("extreme/inf softmax mismatch");
        }
    }

    // PostprocessWorkspace generation ownership + stale rejection
    PostprocessWorkspace ws(2, 16, 8);
    std::vector<float> wl(2 * 16, 0.0F);
    wl[3] = 2.0F;
    ws.upload_logits(wl.data(), 2, 16);
    auto t1 = ws.run_fused_resident(2, 16, 5, true, 32);
    auto t2 = ws.run_fused_resident(2, 16, 5, true, 32);
    std::vector<float> ov(10);
    std::vector<std::int64_t> oi(10);
    bool rejected_zero = false;
    try {
        ws.download_topk(ov.data(), oi.data(), 2, 5, 0);
    } catch (...) {
        rejected_zero = true;
    }
    if (!rejected_zero) return fail("zero postprocess generation was not rejected in C++");
    bool rejected = false;
    try {
        ws.download_topk(ov.data(), oi.data(), 2, 5, t1.output_generation);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) return fail("stale postprocess generation was not rejected");
    ws.download_topk(ov.data(), oi.data(), 2, 5, t2.output_generation);
    if (oi[0] != 3) return fail("workspace topk index wrong");
    return true;
}

}  // namespace

int main() {
    if (!test_reduce()) return 1;
    if (!test_gemm()) return 2;
    if (!test_postprocess()) return 3;
    std::cout << "PASS: Phase 11.3 reduce + GEMM/cuBLAS + softmax + topk + fused + workspace\n";
    return 0;
}
