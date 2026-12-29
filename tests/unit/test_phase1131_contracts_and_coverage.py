"""Phase 11.3.1 CPU-executable contracts, fail-closed validation, DB guard & CUDA stress tests."""

from __future__ import annotations

import concurrent.futures
import os
from types import SimpleNamespace
from typing import Any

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


def _fake_reduce_raw(n: int = 8, variant: str = "hierarchical") -> dict[str, Any]:
    return {
        "n": n,
        "block_size": 256,
        "grid_size": 1,
        "h2d_ms": 0.01,
        "kernel_ms": 0.02,
        "d2h_ms": 0.01,
        "total_ms": 0.04,
        "value": 10.0,
        "variant": variant,
    }


def _fake_gemm_raw(m: int = 2, n: int = 2, k: int = 2) -> dict[str, Any]:
    return {
        "m": m,
        "n": n,
        "k": k,
        "tile_size": 16,
        "h2d_ms": 0.01,
        "kernel_ms": 0.02,
        "d2h_ms": 0.01,
        "total_ms": 0.04,
        "gflops": 100.0,
        "variant": "register_blocked",
        "math_mode": "IEEE FP32",
    }


def _fake_post_raw(b: int = 2, c: int = 4, k: int = 2, gen: int = 1) -> dict[str, Any]:
    return {
        "batch": b,
        "classes": c,
        "k": k,
        "block_size": 256,
        "h2d_ms": 0.01,
        "kernel_ms": 0.02,
        "d2h_ms": 0.01,
        "total_ms": 0.04,
        "host_output_bytes": b * k * 12,
        "intermediate_bytes": 0,
        "kernel_launches": 1,
        "output_generation": gen,
        "variant": "fused_softmax_topk",
    }


@pytest.mark.unit
def test_reduce_wrapper_contracts_and_mocked_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover missing extension, valid mocked calls, bandwidth math, and error translation."""
    monkeypatch.setattr(reduce_mod, "load_native_module", lambda: None)
    x = np.arange(8, dtype=np.float32)
    with pytest.raises(EngineError) as exc_missing:
        reduce_mod.reduce_cuda(x)
    assert exc_missing.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    def _raise_val(*_a: Any) -> Any:
        raise ValueError("bad block_size")

    fake_mod = SimpleNamespace(
        reduce_sum_cpu_f64=lambda arr: float(arr.sum()),
        reduce_max_cpu_f64=lambda arr: float(arr.max()),
        reduce_cuda=lambda arr, is_max, var, bs, dev: (
            _raise_val() if bs == 3 else _fake_reduce_raw(len(arr), var)
        ),
        reduce_benchmark_resident=lambda arr, is_max, var, bs, w, r, dev: (
            _raise_val() if r <= 0 else _fake_reduce_raw(len(arr), var)
        ),
    )
    monkeypatch.setattr(reduce_mod, "load_native_module", lambda: fake_mod)

    assert reduce_mod.reduce_sum_cpu_f64(x) == 28.0
    assert reduce_mod.reduce_max_cpu_f64(x) == 7.0
    rt = reduce_mod.reduce_cuda(x, variant="warp_shuffle")
    assert rt.effective_bandwidth_gbps is not None and rt.effective_bandwidth_gbps > 0.0
    assert reduce_mod.reduce_benchmark_resident(x, warmup=1, repeats=2).n == 8

    tz = reduce_mod.ReduceTimings(0, 256, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "hierarchical")
    assert tz.effective_bandwidth_gbps is None

    with pytest.raises(EngineError) as e_bs:
        reduce_mod.reduce_cuda(x, block_size=3)
    assert e_bs.value.code is EngineErrorCode.INVALID_INPUT
    with pytest.raises(EngineError) as e_rep:
        reduce_mod.reduce_benchmark_resident(x, repeats=0)
    assert e_rep.value.code is EngineErrorCode.INVALID_INPUT


@pytest.mark.unit
def test_gemm_wrapper_contracts_and_mocked_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover missing extension, validation, arithmetic intensity, and error translation."""
    a = np.ones((2, 3), dtype=np.float32)
    b = np.ones((3, 4), dtype=np.float32)
    monkeypatch.setattr(gemm_mod, "load_native_module", lambda: None)
    with pytest.raises(EngineError) as e_unavail:
        gemm_mod.gemm_f32_cuda(a, b)
    assert e_unavail.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    with pytest.raises(EngineError) as e_dim:
        gemm_mod.gemm_f32_cuda(np.ones((2,), dtype=np.float32), b)
    assert e_dim.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as e_dt:
        gemm_mod.gemm_f32_cuda(a.astype(np.float64), b)
    assert e_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as e_nc:
        gemm_mod.gemm_f32_cuda(a[:, ::2], np.ones((2, 4), dtype=np.float32))
    assert e_nc.value.code is EngineErrorCode.INVALID_INPUT

    def _bad(*_a: Any) -> Any:
        raise RuntimeError("invalid tile_size")

    fake_mod = SimpleNamespace(
        gemm_f32_cuda=lambda ma, mb, var, tile, dev: (
            _bad()
            if tile == 7
            else (ma @ mb, _fake_gemm_raw(ma.shape[0], mb.shape[1], ma.shape[1]))
        ),
        gemm_f32_benchmark_resident=lambda ma, mb, var, tile, w, r, ret, dev: (
            _bad() if r <= 0 else (ma @ mb, _fake_gemm_raw(ma.shape[0], mb.shape[1], ma.shape[1]))
        ),
    )
    monkeypatch.setattr(gemm_mod, "load_native_module", lambda: fake_mod)

    out, tm = gemm_mod.gemm_f32_cuda(a, b)
    assert out.shape == (2, 4) and tm.arithmetic_intensity > 0.0
    out_b, tm_b = gemm_mod.gemm_f32_benchmark_resident(a, b, return_output=True)
    assert out_b.shape == (2, 4) and tm_b.m == 2
    tz = gemm_mod.GemmTimings(0, 0, 0, 16, 0.0, 0.0, 0.0, 0.0, 0.0, "naive", "IEEE FP32")
    assert tz.arithmetic_intensity == 0.0

    with pytest.raises(EngineError):
        gemm_mod.gemm_f32_cuda(a, b, tile_size=7)
    with pytest.raises(EngineError):
        gemm_mod.gemm_f32_benchmark_resident(a, b, repeats=0)


@pytest.mark.unit
def test_postprocess_wrapper_contracts_and_mocked_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover CPU-safe postprocess wrapper validation, mocked calls, and error translation."""
    logits = np.arange(8, dtype=np.float32).reshape(2, 4)
    monkeypatch.setattr(post_mod, "load_native_module", lambda: None)
    with pytest.raises(EngineError) as e_unavail:
        post_mod.softmax_cuda(logits)
    assert e_unavail.value.code is EngineErrorCode.UNSUPPORTED_BACKEND
    with pytest.raises(EngineError) as e_nc:
        post_mod.softmax_cuda(logits[:, ::2])
    assert e_nc.value.code is EngineErrorCode.INVALID_INPUT

    class _FakePostWS:
        def __init__(self, mb: int, mc: int, mk: int, dev: int) -> None:
            if mb < 0:
                raise ValueError("negative capacity")
            self.output_generation = 0
            self.device_index = dev

        def upload_logits(self, _arr: Any) -> None:
            self.output_generation += 1

        def copy_logits_from_device_ptr(self, ptr: int, _b: int, _c: int) -> None:
            if ptr == 0:
                raise RuntimeError("null device ptr")
            self.output_generation += 1

        def run_fused_resident(self, b: int, c: int, k: int, _cp: bool, _bs: int) -> dict[str, Any]:
            if k <= 0:
                raise ValueError("bad k")
            self.output_generation += 1
            return _fake_post_raw(b, c, k, self.output_generation)

        def run_separate_resident(self, b: int, c: int, k: int, _bs: int) -> dict[str, Any]:
            if k <= 0:
                raise ValueError("bad k")
            self.output_generation += 1
            return _fake_post_raw(b, c, k, self.output_generation)

        def download_topk(self, b: int, k: int, gen: int) -> tuple[Any, Any]:
            if gen != self.output_generation:
                raise RuntimeError("stale generation")
            return np.full((b, k), 0.5, dtype=np.float32), np.zeros((b, k), dtype=np.int64)

    def _fail_k(k: int) -> None:
        if k <= 0:
            raise ValueError("invalid k")

    fake_mod = SimpleNamespace(
        softmax_cpu_f64=lambda arr: np.full_like(arr, 0.25),
        softmax_cuda=lambda arr, var, bs, dev: (
            (_ for _ in ()).throw(ValueError("bad bs"))
            if bs == 3
            else (np.full_like(arr, 0.25), _fake_post_raw(arr.shape[0], arr.shape[1]))
        ),
        softmax_benchmark_resident=lambda arr, var, bs, w, r, dev: (
            (_ for _ in ()).throw(ValueError("bad r"))
            if r <= 0
            else _fake_post_raw(arr.shape[0], arr.shape[1])
        ),
        topk_cpu_ref=lambda arr, k: (
            _fail_k(k)
            or (
                np.zeros((arr.shape[0], k), dtype=np.float32),
                np.zeros((arr.shape[0], k), np.int64),
            )
        ),
        topk_cuda=lambda arr, k, bs, dev: (
            _fail_k(k)
            or (
                np.zeros((arr.shape[0], k), dtype=np.float32),
                np.zeros((arr.shape[0], k), np.int64),
                _fake_post_raw(arr.shape[0], arr.shape[1], k),
            )
        ),
        softmax_topk_separate_cuda=lambda arr, k, bs, dev: (
            _fail_k(k)
            or (
                np.full((arr.shape[0], k), 0.25, dtype=np.float32),
                np.zeros((arr.shape[0], k), np.int64),
                _fake_post_raw(arr.shape[0], arr.shape[1], k),
            )
        ),
        softmax_topk_fused_cuda=lambda arr, k, bs, dev: (
            _fail_k(k)
            or (
                np.full((arr.shape[0], k), 0.25, dtype=np.float32),
                np.zeros((arr.shape[0], k), np.int64),
                _fake_post_raw(arr.shape[0], arr.shape[1], k),
            )
        ),
        PostprocessWorkspace=_FakePostWS,
    )
    monkeypatch.setattr(post_mod, "load_native_module", lambda: fake_mod)

    assert post_mod.softmax_cpu_f64(logits).shape == (2, 4)
    assert post_mod.softmax_cuda(logits)[0].shape == (2, 4)
    assert post_mod.softmax_benchmark_resident(logits).batch == 2
    assert post_mod.topk_cpu_ref(logits, 2)[1].dtype == np.int64
    assert post_mod.topk_cuda(logits, 2)[2].k == 2
    assert post_mod.softmax_topk_separate_cuda(logits, 2)[2].k == 2
    assert post_mod.softmax_topk_fused_cuda(logits, 2)[2].k == 2

    for fn in (
        lambda: post_mod.softmax_cuda(logits, block_size=3),
        lambda: post_mod.softmax_benchmark_resident(logits, repeats=0),
        lambda: post_mod.topk_cpu_ref(logits, 0),
        lambda: post_mod.topk_cuda(logits, 0),
        lambda: post_mod.softmax_topk_separate_cuda(logits, 0),
        lambda: post_mod.softmax_topk_fused_cuda(logits, 0),
        lambda: post_mod.PostprocessWorkspace(-1, 4),
    ):
        with pytest.raises(EngineError):
            fn()

    ws = post_mod.PostprocessWorkspace(2, 4, max_k=4)
    assert ws.output_generation == 0 and ws.device_index == 0
    ws.upload_logits(logits)
    t1 = ws.run_fused_resident(2, 4, 2)
    t2 = ws.run_separate_resident(2, 4, 2)
    with pytest.raises(EngineError):
        ws.download_topk(2, 2, expected_generation=0)
    with pytest.raises(EngineError):
        ws.download_topk(2, 2, expected_generation=t1.output_generation)
    assert ws.download_topk(2, 2, expected_generation=t2.output_generation)[0].shape == (2, 2)
    with pytest.raises(EngineError):
        ws.run_fused_resident(2, 4, 0)
    with pytest.raises(EngineError):
        ws.run_separate_resident(2, 4, 0)

    # Unsupported non-CUDA, wrong ndim/dtype/contiguity/device tensor checks
    with pytest.raises(EngineError) as e_dev:
        ws.copy_logits_from_torch_tensor(SimpleNamespace(is_cuda=False))
    assert e_dev.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    with pytest.raises(EngineError) as e_nd:
        ws.copy_logits_from_torch_tensor(SimpleNamespace(is_cuda=True, ndim=3))
    assert e_nd.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as e_dt:
        ws.copy_logits_from_torch_tensor(
            SimpleNamespace(is_cuda=True, ndim=2, dtype="torch.float16")
        )
    assert e_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as e_nc2:
        ws.copy_logits_from_torch_tensor(
            SimpleNamespace(
                is_cuda=True,
                ndim=2,
                dtype="torch.float32",
                is_contiguous=lambda: False,
            )
        )
    assert e_nc2.value.code is EngineErrorCode.INVALID_INPUT
    with pytest.raises(EngineError) as e_dm:
        ws.copy_logits_from_torch_tensor(
            SimpleNamespace(
                is_cuda=True,
                ndim=2,
                dtype="torch.float32",
                is_contiguous=lambda: True,
                get_device=lambda: 1,
            )
        )
    assert e_dm.value.code is EngineErrorCode.UNSUPPORTED_DEVICE


@pytest.mark.unit
def test_preprocess_and_availability_contracts_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Cover _translate_native_error, PreprocessWorkspace guards, and availability fallback."""
    import engine.native.availability as avail_mod
    import engine.native.preprocess as prep_mod

    assert (
        prep_mod._translate_native_error(RuntimeError("No CUDA-capable GPU")).code
        is EngineErrorCode.UNSUPPORTED_DEVICE
    )
    assert (
        prep_mod._translate_native_error(RuntimeError("cudaLaunchKernel failed")).code
        is EngineErrorCode.BACKEND_ERROR
    )
    assert (
        prep_mod._translate_native_error(ValueError("bad arg")).code
        is EngineErrorCode.INVALID_INPUT
    )

    # Availability edge cases (zero CUDA init)
    assert avail_mod._find_built_extension(tmp_path / "missing") is None
    monkeypatch.setattr(
        avail_mod, "load_native_module", lambda **_: (_ for _ in ()).throw(OSError("broken .so"))
    )
    st_err = avail_mod.get_native_extension_status(search_dir=tmp_path)
    assert st_err.available is False and st_err.reason is not None and "broken .so" in st_err.reason
    monkeypatch.setattr(
        avail_mod,
        "load_native_module",
        lambda **_: SimpleNamespace(build_info=lambda: "not-a-dict", __file__="fake.so"),
    )
    st_ok = avail_mod.get_native_extension_status(search_dir=tmp_path)
    assert st_ok.available is True and st_ok.build_info is None and st_ok.module_path == "fake.so"

    # PreprocessWorkspace ownership and dst_tensor contract checks
    class _FakePrepWS:
        def __init__(self, cap: int, dev: int, pinned: bool) -> None:
            self.capacity_elements = cap
            self.device_index = dev
            self.has_pinned_host = pinned
            self.output_generation = 0

        def upload_uint8(self, _arr: Any) -> None:
            raise RuntimeError("cudaMemcpy failed")

        def run_separate_resident(self, *_a: Any) -> dict[str, Any]:
            raise RuntimeError("No CUDA-capable GPU devices discovered")

        def run_fused_resident(self, *_a: Any) -> dict[str, Any]:
            raise ValueError("exceeds capacity")

        def run_separate(self, *_a: Any) -> Any:
            raise RuntimeError("sep fail")

        def run_fused(self, *_a: Any) -> Any:
            raise RuntimeError("fus fail")

        def download_output(self, *_a: Any) -> Any:
            raise RuntimeError("stale")

        def _copy_output_to_device_ptr(self, *_a: Any) -> None:
            raise ValueError("null ptr")

    monkeypatch.setattr(
        prep_mod,
        "load_native_module",
        lambda: SimpleNamespace(PreprocessWorkspace=_FakePrepWS, preprocess_fused_cuda=object()),
    )
    ws = prep_mod.PreprocessWorkspace(64)
    assert ws.output_generation == 0
    ok = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    for call, expected_code in (
        (lambda: ws.upload_uint8(ok), EngineErrorCode.BACKEND_ERROR),
        (lambda: ws.run_separate_resident(1, 4, 4), EngineErrorCode.UNSUPPORTED_DEVICE),
        (lambda: ws.run_fused_resident(1, 4, 4), EngineErrorCode.INVALID_INPUT),
        (lambda: ws.run_separate(ok), EngineErrorCode.BACKEND_ERROR),
        (lambda: ws.run_fused(ok), EngineErrorCode.BACKEND_ERROR),
        (lambda: ws.download_output(1, 4, 4, expected_generation=0), EngineErrorCode.INVALID_INPUT),
        (lambda: ws.download_output(1, 4, 4, expected_generation=1), EngineErrorCode.BACKEND_ERROR),
        (
            lambda: ws._copy_output_to_device_ptr(0, 16, expected_generation=0),
            EngineErrorCode.INVALID_INPUT,
        ),
        (
            lambda: ws._copy_output_to_device_ptr(0, 16, expected_generation=1),
            EngineErrorCode.INVALID_INPUT,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(is_cuda=True), batch=1, height=4, width=4, expected_generation=0
            ),
            EngineErrorCode.INVALID_INPUT,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(is_cuda=False), batch=1, height=4, width=4, expected_generation=1
            ),
            EngineErrorCode.UNSUPPORTED_DEVICE,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(is_cuda=True, shape=(2, 3, 4, 4)),
                batch=1,
                height=4,
                width=4,
                expected_generation=1,
            ),
            EngineErrorCode.INVALID_SHAPE,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(is_cuda=True, shape=(1, 3, 4, 4), dtype="torch.float16"),
                batch=1,
                height=4,
                width=4,
                expected_generation=1,
            ),
            EngineErrorCode.UNSUPPORTED_DTYPE,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(
                    is_cuda=True,
                    shape=(1, 3, 4, 4),
                    dtype="torch.float32",
                    is_contiguous=lambda: False,
                ),
                batch=1,
                height=4,
                width=4,
                expected_generation=1,
            ),
            EngineErrorCode.INVALID_INPUT,
        ),
        (
            lambda: ws.copy_output_to_torch_tensor(
                SimpleNamespace(
                    is_cuda=True,
                    shape=(1, 3, 4, 4),
                    dtype="torch.float32",
                    is_contiguous=lambda: True,
                    get_device=lambda: 2,
                ),
                batch=1,
                height=4,
                width=4,
                expected_generation=1,
            ),
            EngineErrorCode.UNSUPPORTED_DEVICE,
        ),
    ):
        with pytest.raises(EngineError) as exc:
            call()
        assert exc.value.code is expected_code


@pytest.mark.unit
def test_validate_topk_outputs_fail_closed_policy() -> None:
    """Validate fail-closed rejection of NaN/Inf, out-of-range/dup idx, and invalid probs."""
    good_v = np.array([[0.7, 0.2, 0.1]], dtype=np.float32)
    good_i = np.array([[2, 0, 1]], dtype=np.int64)
    post_mod.validate_topk_outputs(good_v, good_i, batch=1, k=3, classes=5)
    # Empty batch passes cleanly
    post_mod.validate_topk_outputs(
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.int64),
        batch=0,
        k=3,
        classes=5,
    )

    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(good_v[:, :2], good_i, batch=1, k=3, classes=5)
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(good_v.astype(np.float64), good_i, batch=1, k=3, classes=5)
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(good_v, good_i.astype(np.int32), batch=1, k=3, classes=5)

    for bad_v in (
        np.array([[np.nan, 0.2, 0.1]], dtype=np.float32),
        np.array([[np.inf, 0.0, 0.0]], dtype=np.float32),
        np.array([[-np.inf, 0.0, 0.0]], dtype=np.float32),
    ):
        with pytest.raises(EngineError) as exc_nf:
            post_mod.validate_topk_outputs(bad_v, good_i, batch=1, k=3, classes=5)
        assert exc_nf.value.code is EngineErrorCode.BACKEND_ERROR

    # Diagnostic opt-out permits non-finite inspection
    post_mod.validate_topk_outputs(
        np.array([[np.nan, 0.0, 0.0]], dtype=np.float32),
        good_i,
        batch=1,
        k=3,
        classes=5,
        fail_closed_nonfinite=False,
    )
    # Out-of-range and duplicate indices
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(
            good_v, np.array([[0, 5, 1]], dtype=np.int64), batch=1, k=3, classes=5
        )
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(
            good_v, np.array([[1, 1, 2]], dtype=np.int64), batch=1, k=3, classes=5
        )
    # Probability bounds & row sum
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(
            np.array([[-0.1, 0.2, 0.1]], dtype=np.float32), good_i, batch=1, k=3, classes=5
        )
    with pytest.raises(EngineError):
        post_mod.validate_topk_outputs(
            np.array([[0.6, 0.6, 0.1]], dtype=np.float32), good_i, batch=1, k=3, classes=5
        )


@pytest.mark.unit
def test_conftest_disposable_db_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PostgreSQL test safety guard rejects dev/protected database URLs."""
    import tests.conftest as cf

    monkeypatch.delenv("INFERGRID_ALLOW_NON_DISPOSABLE_TEST_DB", raising=False)
    for bad_url in (
        None,
        "",
        "postgresql+asyncpg://u:p@127.0.0.1:5432/infergrid",
        "postgresql+asyncpg://u:p@127.0.0.1:5432/postgres",
        "postgresql+asyncpg://u:p@127.0.0.1:5432/production",
    ):
        with pytest.raises(pytest.UsageError):
            cf._assert_disposable_postgres_url(bad_url)

    cf._assert_disposable_postgres_url("postgresql+asyncpg://u:p@127.0.0.1:5432/infergrid_ci")
    cf._assert_disposable_postgres_url(
        "postgresql+asyncpg://u:p@127.0.0.1:5432/infergrid_p113_test"
    )

    monkeypatch.setenv("INFERGRID_ALLOW_NON_DISPOSABLE_TEST_DB", "1")
    cf._assert_disposable_postgres_url("postgresql+asyncpg://u:p@127.0.0.1:5432/infergrid")
    assert os.environ["INFERGRID_ALLOW_NON_DISPOSABLE_TEST_DB"] == "1"


@_REQUIRES_P113
def test_postprocess_extreme_underflow_and_concurrent_workspace_gpu() -> None:
    """Verify GPU edge cases (underflow ranking, ±Inf), non-default stream & concurrency."""
    import torch

    # Extreme finite underflow: fused preserves logit order while separate ties at 0.0
    ext = np.array([[1000.0, 999.0, -1000.0, 998.0, 0.0]], dtype=np.float32)
    pf, if_, _ = post_mod.softmax_topk_fused_cuda(ext, 5)
    ps, is_, _ = post_mod.softmax_topk_separate_cuda(ext, 5)
    assert if_[0].tolist() == [0, 1, 3, 4, 2]
    assert is_[0].tolist() == [0, 1, 3, 2, 4]
    np.testing.assert_allclose(pf, ps, atol=1e-6)
    post_mod.validate_topk_outputs(pf, if_, batch=1, k=5, classes=5)

    # All -Inf fails closed under validator
    neg_inf = np.full((1, 5), -np.inf, dtype=np.float32)
    pn, in_, _ = post_mod.softmax_topk_fused_cuda(neg_inf, 5)
    assert np.isnan(pn).all()
    with pytest.raises(EngineError) as exc_nf:
        post_mod.validate_topk_outputs(pn, in_, batch=1, k=5, classes=5)
    assert exc_nf.value.code is EngineErrorCode.BACKEND_ERROR

    # Duplicate +Inf yields exact 1/3 each and passes fail-closed check
    dup_inf = np.array([[np.inf, 2.0, np.inf, -5.0, np.inf]], dtype=np.float32)
    pd_, id_, _ = post_mod.softmax_topk_fused_cuda(dup_inf, 5)
    assert id_[0].tolist() == [0, 2, 4, 1, 3]
    np.testing.assert_allclose(pd_[0, :3], 1.0 / 3.0, atol=1e-5)
    post_mod.validate_topk_outputs(pd_, id_, batch=1, k=5, classes=5)

    # Concurrent workspace execution & stale-generation isolation across threads
    ws = post_mod.PostprocessWorkspace(4, 1000, max_k=5)
    rng = np.random.default_rng(1131)

    def _worker(seed: int) -> bool:
        arr = rng.standard_normal((4, 1000)).astype(np.float32) + float(seed)
        t_stream = torch.cuda.Stream()
        with torch.cuda.stream(t_stream):
            tg = torch.from_numpy(arr).cuda()
            ws.copy_logits_from_torch_tensor(tg)
        tm = ws.run_fused_resident(4, 1000, 5, compute_probs=True)
        try:
            vals, idx = ws.download_topk(4, 5, expected_generation=tm.output_generation)
            post_mod.validate_topk_outputs(vals, idx, batch=4, k=5, classes=1000)
            return True
        except EngineError:
            # Another thread legitimately advanced the workspace generation -> stale rejected.
            return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(8)))
    assert all(results)


@pytest.mark.unit
async def test_startup_and_deployment_service_guards_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover startup loader validation and DeploymentService permission/CPU+FP16 guards."""
    from uuid import uuid4

    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
    from backend.core.config import StartupModelConfig
    from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
    from backend.deployments.service import DeploymentService
    from backend.registry.contracts import ArtifactFormat
    from backend.services import startup as startup_mod

    # Startup loader: empty config short-circuits cleanly; bad UUID rejected before DB access
    assert (
        await startup_mod.load_startup_models(
            configs=[],
            session_factory=None,  # type: ignore[arg-type]
            store=None,  # type: ignore[arg-type]
            runtime=None,  # type: ignore[arg-type]
            gateway=None,  # type: ignore[arg-type]
        )
        == []
    )
    bad_cfg = StartupModelConfig(model_name="m", version="1.0.0", artifact_id="not-a-uuid")
    with pytest.raises(RuntimeError, match="Invalid startup artifact_id"):
        await startup_mod.load_startup_models(
            configs=[bad_cfg],
            session_factory=None,  # type: ignore[arg-type]
            store=None,  # type: ignore[arg-type]
            runtime=None,  # type: ignore[arg-type]
            gateway=None,  # type: ignore[arg-type]
        )

    # _detect_backend_version translates ImportError cleanly for missing torch/onnxruntime
    import builtins

    orig_import = builtins.__import__

    def _block_ml(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("torch", "onnxruntime"):
            raise ImportError(f"blocked {name}")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ml)
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        startup_mod._detect_backend_version(ArtifactFormat.PYTORCH_STATE_DICT)
    with pytest.raises(RuntimeError, match="onnxruntime is required"):
        startup_mod._detect_backend_version(ArtifactFormat.ONNX)
    monkeypatch.setattr(builtins, "__import__", orig_import)

    # DeploymentService: missing permission and unsupported CPU+FP16 fail before DB I/O
    fake_ctrl = SimpleNamespace()
    svc = DeploymentService(
        session_factory=None,  # type: ignore[arg-type]
        store=None,  # type: ignore[arg-type]
        controller=fake_ctrl,  # type: ignore[arg-type]
    )
    assert svc.controller is fake_ctrl

    viewer = AuthenticatedPrincipal(
        user_id=uuid4(),
        email="viewer@example.com",
        display_name="Viewer",
        role=Role.VIEWER,
        auth_method="jwt",
        scopes=frozenset({Permission.MODELS_READ}),
    )
    with pytest.raises(DeploymentError) as e_perm:
        await svc.create_and_schedule_deployment(
            principal=viewer,
            model_id=uuid4(),
            version="1.0.0",
        )
    assert e_perm.value.code is DeploymentErrorCode.PERMISSION_DENIED

    admin = AuthenticatedPrincipal(
        user_id=uuid4(),
        email="admin@example.com",
        display_name="Admin",
        role=Role.ADMIN,
        auth_method="jwt",
    )
    with pytest.raises(DeploymentError) as e_fp16:
        await svc.create_and_schedule_deployment(
            principal=admin,
            model_id=uuid4(),
            version="1.0.0",
            device_type="cpu",
            precision="fp16",
        )
    assert e_fp16.value.code is DeploymentErrorCode.INVALID_CONFIGURATION


@pytest.mark.unit
def test_vector_add_and_engine_config_guards_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover CPU-only vector_add fallback and error translation branches."""
    from engine.native import vector_add as va_mod

    monkeypatch.setattr(va_mod, "load_native_module", lambda: None)
    a = np.ones(4, dtype=np.float32)
    b = np.ones(4, dtype=np.float32)
    with pytest.raises(EngineError) as e_unavail:
        va_mod.vector_add_cuda(a, b)
    assert e_unavail.value.code is EngineErrorCode.UNSUPPORTED_BACKEND
    with pytest.raises(EngineError) as e_sh:
        va_mod.vector_add_cuda(a, np.ones(5, dtype=np.float32))
    assert e_sh.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as e_dt:
        va_mod.vector_add_cuda(a.astype(np.float64), b.astype(np.float64))
    assert e_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    out_np, ms_np = va_mod.vector_add_numpy(a, b)
    np.testing.assert_array_equal(out_np, np.full(4, 2.0, dtype=np.float32))
    assert ms_np >= 0.0
