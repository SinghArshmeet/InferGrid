"""Unit and GPU correctness tests for Phase 11.3 custom CUDA kernels."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from engine.native import gemm as gemm_mod  # noqa: E402
from engine.native import postprocess as post_mod  # noqa: E402
from engine.native import reduce as reduce_mod  # noqa: E402
from engine.native.availability import load_native_module  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402


def _has_phase113_cuda() -> bool:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "reduce_cuda"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


_REQUIRES_P113 = pytest.mark.skipif(
    not _has_phase113_cuda(),
    reason="CUDA or Phase 11.3 native extension unavailable",
)


@pytest.mark.unit
def test_phase113_wrapper_validation_cpu_safe() -> None:
    """Wrapper shape/dtype/contiguity validation works without a GPU."""
    with pytest.raises(EngineError) as e_red:
        reduce_mod.reduce_cuda(np.zeros((2, 2), dtype=np.float32))
    assert e_red.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as e_red_dt:
        reduce_mod.reduce_cuda(np.zeros((4,), dtype=np.float64))
    assert e_red_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as e_red_nc:
        reduce_mod.reduce_cuda(np.zeros((8,), dtype=np.float32)[::2])
    assert e_red_nc.value.code is EngineErrorCode.INVALID_INPUT

    with pytest.raises(EngineError) as e_gemm:
        gemm_mod.gemm_f32_cuda(
            np.zeros((2, 3), dtype=np.float32),
            np.zeros((4, 2), dtype=np.float32),
        )
    assert e_gemm.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError) as e_post:
        post_mod.softmax_cuda(np.zeros((4,), dtype=np.float32))
    assert e_post.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as e_post_dt:
        post_mod.topk_cuda(np.zeros((2, 4), dtype=np.float16), 2)
    assert e_post_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE


@_REQUIRES_P113
@pytest.mark.parametrize("n", [0, 1, 7, 31, 33, 255, 257, 4099])
def test_reduce_variants_match_fp64_and_edge_cases(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    x = (
        rng.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)
        if n > 0
        else np.empty(0, dtype=np.float32)
    )
    ref_sum = reduce_mod.reduce_sum_cpu_f64(x)
    ref_max = reduce_mod.reduce_max_cpu_f64(x)
    for var in ("naive", "shared_tree", "warp_shuffle", "hierarchical"):
        rs = reduce_mod.reduce_cuda(x, is_max=False, variant=var, block_size=128)  # type: ignore[arg-type]
        rm = reduce_mod.reduce_cuda(x, is_max=True, variant=var, block_size=128)  # type: ignore[arg-type]
        if n == 0:
            assert rs.value == 0.0
            assert np.isneginf(rm.value)
        else:
            assert abs(rs.value - ref_sum) <= 1e-3 * (1.0 + abs(ref_sum))
            assert abs(rm.value - ref_max) <= 1e-6


@_REQUIRES_P113
def test_reduce_nan_inf_and_negatives() -> None:
    neg = np.array([-10.5, -2.25, -100.0, -0.5], dtype=np.float32)
    assert reduce_mod.reduce_cuda(neg, is_max=True, variant="hierarchical").value == -0.5
    nan_v = np.array([1.0, np.nan, -3.0, 4.0], dtype=np.float32)
    assert np.isnan(reduce_mod.reduce_cuda(nan_v, is_max=True, variant="warp_shuffle").value)
    assert np.isnan(reduce_mod.reduce_cuda(nan_v, is_max=False, variant="hierarchical").value)
    inf_v = np.array([1.0, np.inf, 2.0], dtype=np.float32)
    assert np.isposinf(reduce_mod.reduce_cuda(inf_v, is_max=True, variant="shared_tree").value)


@_REQUIRES_P113
@pytest.mark.parametrize("shape", [(1, 1, 1), (17, 29, 37), (64, 64, 64), (70, 65, 33)])
def test_gemm_variants_match_cublas_and_numpy_strict_fp32(shape: tuple[int, int, int]) -> None:
    m, n, k = shape
    rng = np.random.default_rng(7)
    a = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32)
    ref_np = a @ b
    c_cublas, t_cb = gemm_mod.gemm_f32_cuda(a, b, variant="cublas_pedantic_fp32")
    assert "PEDANTIC" in t_cb.math_mode
    np.testing.assert_allclose(c_cublas, ref_np, rtol=1e-4, atol=1e-4)
    for var, tile in (
        ("naive", 16),
        ("shared_tiled", 8),
        ("shared_tiled", 16),
        ("shared_tiled", 32),
        ("register_blocked", 64),
    ):
        c_got, _ = gemm_mod.gemm_f32_cuda(a, b, variant=var, tile_size=tile)  # type: ignore[arg-type]
        np.testing.assert_allclose(c_got, c_cublas, rtol=1e-4, atol=1e-4)


@_REQUIRES_P113
@pytest.mark.parametrize("classes", [10, 100, 1000, 1024, 4096])
def test_softmax_variants_and_extreme_values(classes: int) -> None:
    import torch

    rng = np.random.default_rng(classes)
    x = rng.standard_normal((4, classes)).astype(np.float32) * 5.0
    x[0, :] = 3.0  # equal logits
    x[1, 0] = 1000.0
    x[1, 1] = 1000.0  # repeated max
    x[2, :] = -1000.0  # extreme negative
    ref_f64 = post_mod.softmax_cpu_f64(x)
    ref_pt = torch.softmax(torch.from_numpy(x).cuda(), dim=-1).cpu().numpy()
    for var in ("multi_stage", "shared_mem", "warp_shuffle", "fused_online"):
        got, _ = post_mod.softmax_cuda(x, variant=var, block_size=256)  # type: ignore[arg-type]
        assert np.all(np.isfinite(got))
        assert np.all(got >= 0.0)
        np.testing.assert_allclose(got.sum(axis=-1), np.ones(4), atol=1e-5)
        np.testing.assert_allclose(got, ref_f64, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(got, ref_pt, atol=1e-5, rtol=1e-4)


@_REQUIRES_P113
def test_topk_fused_determinism_invalid_k_and_workspace_ownership() -> None:
    import torch

    rng = np.random.default_rng(55)
    x = rng.standard_normal((4, 1000)).astype(np.float32)
    # Force ties: indices 1, 7, 3 share max value -> order must be [1, 3, 7]
    x[0, 1] = 9.5
    x[0, 7] = 9.5
    x[0, 3] = 9.5
    # Negative row
    x[1, :] = -np.abs(x[1, :]) - 1.0
    # NaN row (NaN must sort last, non-NaN wins)
    x[2, 0] = np.nan

    probs_ref = post_mod.softmax_cpu_f64(x)
    vals_ref, idx_ref = post_mod.topk_cpu_ref(x, 5)
    probs_topk_ref = np.take_along_axis(probs_ref, idx_ref, axis=-1)

    v_l, i_l, _ = post_mod.topk_cuda(x, 5)
    np.testing.assert_array_equal(i_l, idx_ref)
    assert list(i_l[0, :3]) == [1, 3, 7]
    np.testing.assert_allclose(v_l[:2], vals_ref[:2], atol=1e-6)

    p_f, i_f, t_f = post_mod.softmax_topk_fused_cuda(x, 5)
    p_s, i_s, t_s = post_mod.softmax_topk_separate_cuda(x, 5)
    assert t_f.kernel_launches == 1 and t_f.intermediate_bytes == 0
    assert t_s.kernel_launches == 2 and t_s.intermediate_bytes == x.nbytes
    np.testing.assert_array_equal(i_f, idx_ref)
    # On finite rows (0, 1, 3), separate matches fused identically; on row 2 (one NaN logit),
    # separate propagates NaN across all softmax outputs so deterministic tie-break picks [0..4].
    np.testing.assert_array_equal(i_s[[0, 1, 3]], idx_ref[[0, 1, 3]])
    np.testing.assert_array_equal(i_s[2], np.arange(5, dtype=np.int64))
    np.testing.assert_allclose(p_f[:2], probs_topk_ref[:2], atol=1e-5)
    np.testing.assert_allclose(p_s[:2], probs_topk_ref[:2], atol=1e-5)
    np.testing.assert_allclose(p_f[3], probs_topk_ref[3], atol=1e-5)
    np.testing.assert_allclose(p_s[3], probs_topk_ref[3], atol=1e-5)
    assert np.isnan(p_f[2]).all()
    assert np.isnan(p_s[2]).all()

    # Invalid K
    for bad_k in (0, -1, 65, 1001):
        with pytest.raises(EngineError):
            post_mod.topk_cuda(x, bad_k)

    # Workspace mandatory generation ownership + non-default stream D2D logits
    ws = post_mod.PostprocessWorkspace(4, 1000, max_k=10)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        t_logits = torch.from_numpy(x).cuda()
        ws.copy_logits_from_torch_tensor(t_logits)
    t1 = ws.run_fused_resident(4, 1000, 5, compute_probs=True)
    with pytest.raises(EngineError):
        ws.download_topk(4, 5, expected_generation=0)
    t2 = ws.run_fused_resident(4, 1000, 5, compute_probs=False)
    with pytest.raises(EngineError, match="generation"):
        ws.download_topk(4, 5, expected_generation=t1.output_generation)
    v_ws, i_ws = ws.download_topk(4, 5, expected_generation=t2.output_generation)
    np.testing.assert_array_equal(i_ws, idx_ref)
    np.testing.assert_allclose(v_ws[:2], vals_ref[:2], atol=1e-6)
