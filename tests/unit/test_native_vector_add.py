"""Unit & hardware correctness tests for Phase 11.1 optional native CUDA vector_add."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from engine.native import (  # noqa: E402
    NativeExtensionStatus,
    VectorAddTimings,
    VectorAddWorkspace,
    get_native_extension_status,
    load_native_module,
    vector_add_cpu,
    vector_add_cuda,
    vector_add_numpy,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402

TEST_LENGTHS = [
    0,
    1,
    31,
    32,
    33,
    127,
    128,
    255,
    256,
    257,
    1023,
    1024,
    1025,
    10_000,
    1_000_000,
]

_EXT_STATUS = get_native_extension_status()
_CUDA_DISABLED = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
_REQUIRES_NATIVE_CUDA = pytest.mark.skipif(
    (not _EXT_STATUS.available) or _CUDA_DISABLED,
    reason=(
        "CUDA disabled via CUDA_VISIBLE_DEVICES=''"
        if _CUDA_DISABLED
        else (_EXT_STATUS.reason or "Optional _infergrid_cuda extension not built")
    ),
)


def test_missing_extension_reports_unavailable_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU-only / unbuilt environments fail gracefully with structured metadata/errors."""
    import engine.native.availability as avail

    monkeypatch.setattr(avail, "DEFAULT_NATIVE_BUILD_PYTHON_DIR", tmp_path / "missing")
    monkeypatch.setattr(
        avail.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(ImportError("no _infergrid_cuda")),
    )
    status = avail.get_native_extension_status()
    assert status.available is False
    assert status.module_path is None
    assert status.reason is not None and "not built" in status.reason

    a = np.ones(8, dtype=np.float32)
    b = np.ones(8, dtype=np.float32)
    with pytest.raises(EngineError) as exc_cpu:
        vector_add_cpu(a, b)
    assert exc_cpu.value.code is EngineErrorCode.UNSUPPORTED_BACKEND
    with pytest.raises(EngineError) as exc_cuda:
        vector_add_cuda(a, b)
    assert exc_cuda.value.code is EngineErrorCode.UNSUPPORTED_BACKEND


def test_input_validation_and_bandwidth_math() -> None:
    """Validate dtypes, dimensions, contiguity, length mismatch, and bandwidth helpers."""
    a_ok = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b_ok = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    out, ms = vector_add_numpy(a_ok, b_ok)
    assert np.array_equal(out, np.array([5.0, 7.0, 9.0], dtype=np.float32))
    assert ms >= 0.0

    with pytest.raises(EngineError) as exc_dim:
        vector_add_numpy(a_ok.reshape(1, 3), b_ok.reshape(1, 3))
    assert exc_dim.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError) as exc_dt:
        vector_add_numpy(a_ok.astype(np.float64), b_ok.astype(np.float64))
    assert exc_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE

    with pytest.raises(EngineError) as exc_len:
        vector_add_numpy(a_ok, b_ok[:2])
    assert exc_len.value.code is EngineErrorCode.INVALID_SHAPE

    non_contig = np.arange(6, dtype=np.float32)[::2]
    with pytest.raises(EngineError) as exc_c:
        vector_add_numpy(non_contig, b_ok)
    assert exc_c.value.code is EngineErrorCode.INVALID_INPUT

    t = VectorAddTimings(
        n=1_000_000,
        block_size=256,
        grid_size=3907,
        alloc_ms=0.1,
        h2d_ms=0.5,
        kernel_ms=0.1,
        d2h_ms=0.5,
        free_ms=0.1,
        total_ms=1.3,
        python_total_ms=1.35,
    )
    assert t.effective_bandwidth_gbps == pytest.approx(120.0)
    assert t.effective_bandwidth_gibps == pytest.approx(12_000_000.0 / 0.0001 / (1024**3))

    t_zero = VectorAddTimings(0, 256, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert t_zero.effective_bandwidth_gbps is None
    assert t_zero.effective_bandwidth_gibps is None


def test_missing_cuda_device_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native RuntimeError indicating missing CUDA maps cleanly to UNSUPPORTED_DEVICE."""

    class _FakeNoCudaModule:
        @staticmethod
        def vector_add_cuda(
            _a: object, _b: object, _block_size: int, _device_index: int
        ) -> tuple[object, dict[str, object]]:
            raise RuntimeError("No CUDA-capable GPU devices discovered")

        @staticmethod
        def VectorAddWorkspace(_max_elements: int, _device_index: int) -> object:
            raise RuntimeError("No CUDA-capable GPU devices discovered")

    import engine.native.vector_add as va_mod

    monkeypatch.setattr(va_mod, "load_native_module", lambda: _FakeNoCudaModule())
    a = np.ones(4, dtype=np.float32)
    with pytest.raises(EngineError) as exc1:
        vector_add_cuda(a, a)
    assert exc1.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    with pytest.raises(EngineError) as exc2:
        VectorAddWorkspace(4)
    assert exc2.value.code is EngineErrorCode.UNSUPPORTED_DEVICE


def test_wrapper_contract_and_availability_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test pure-Python wrapper & availability paths without requiring a GPU."""
    import engine.native.availability as avail
    import engine.native.vector_add as va_mod

    def _fake_timings(n: int, bs: int) -> dict[str, Any]:
        return {
            "n": n,
            "block_size": bs,
            "grid_size": (n + bs - 1) // bs if n > 0 else 0,
            "alloc_ms": 0.1,
            "h2d_ms": 0.2,
            "kernel_ms": 0.05,
            "d2h_ms": 0.2,
            "free_ms": 0.05,
            "total_ms": 0.6,
        }

    class _FakeWorkspace:
        def __init__(self, max_elements: int, device_index: int) -> None:
            self.capacity = max_elements
            self.device_index = device_index
            self._buf: Any = np.zeros(max_elements, dtype=np.float32)

        def run_from_host(
            self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any], bs: int
        ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
            if bs <= 0:
                raise ValueError("bad block_size")
            if bs == 9999:
                raise RuntimeError("cuda failure")
            return a + b, _fake_timings(int(a.size), bs)

        def upload_inputs(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> None:
            if a.size > self.capacity:
                raise ValueError("exceeds capacity")
            self._buf[: a.size] = a + b

        def run_kernel_only(self, n: int, bs: int) -> dict[str, Any]:
            if n > self.capacity:
                raise ValueError("exceeds capacity")
            if bs == 9999:
                raise RuntimeError("cuda failure")
            return _fake_timings(n, bs)

        def download_output(self, n: int) -> np.ndarray[Any, Any]:
            if n > self.capacity:
                raise ValueError("exceeds capacity")
            return np.asarray(self._buf[:n], dtype=np.float32)

    fake_mod = SimpleNamespace(
        __file__=str(tmp_path / "_infergrid_cuda.so"),
        build_info=lambda: {"module": "_infergrid_cuda", "cuda_architectures": "89"},
        vector_add_cpu=lambda a, b: (a + b, 0.01),
        vector_add_cuda=lambda a, b, bs, _dev: (
            (_ for _ in ()).throw(ValueError("bad bs"))
            if bs <= 0
            else (_ for _ in ()).throw(RuntimeError("generic error"))
            if bs == 9999
            else (a + b, _fake_timings(int(a.size), bs))
        ),
        VectorAddWorkspace=_FakeWorkspace,
    )

    monkeypatch.setattr(avail, "load_native_module", lambda search_dir=None: fake_mod)
    st = avail.get_native_extension_status()
    assert isinstance(st, NativeExtensionStatus)
    assert st.available is True
    assert st.build_info == {"module": "_infergrid_cuda", "cuda_architectures": "89"}

    monkeypatch.setattr(
        avail,
        "load_native_module",
        lambda search_dir=None: (_ for _ in ()).throw(OSError("dlopen boom")),
    )
    st_err = avail.get_native_extension_status()
    assert st_err.available is False
    assert st_err.reason is not None and "dlopen boom" in st_err.reason

    monkeypatch.setattr(va_mod, "load_native_module", lambda: fake_mod)
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    out_cpu, cpu_ms = vector_add_cpu(a, b)
    assert cpu_ms == pytest.approx(0.01)
    np.testing.assert_array_equal(out_cpu, a + b)

    out_gpu, timings = vector_add_cuda(a, b, block_size=256)
    assert timings.grid_size == 1
    np.testing.assert_array_equal(out_gpu, a + b)

    with pytest.raises(EngineError) as exc_bad_bs:
        vector_add_cuda(a, b, block_size=0)
    assert exc_bad_bs.value.code is EngineErrorCode.INVALID_INPUT

    with pytest.raises(EngineError) as exc_rt:
        vector_add_cuda(a, b, block_size=9999)
    assert exc_rt.value.code is EngineErrorCode.BACKEND_ERROR

    with pytest.raises(EngineError) as exc_cap:
        VectorAddWorkspace(-1)
    assert exc_cap.value.code is EngineErrorCode.INVALID_INPUT

    ws = VectorAddWorkspace(4)
    assert ws.capacity == 4 and ws.device_index == 0
    out_ws, _ = ws.run_from_host(a, b, block_size=128)
    np.testing.assert_array_equal(out_ws, a + b)
    with pytest.raises(EngineError):
        ws.run_from_host(a, b, block_size=0)
    with pytest.raises(EngineError):
        ws.run_from_host(a, b, block_size=9999)
    ws.upload_inputs(a, b)
    t_ko = ws.run_kernel_only(3, block_size=128)
    assert t_ko.n == 3
    np.testing.assert_array_equal(ws.download_output(3), a + b)
    with pytest.raises(EngineError):
        ws.upload_inputs(np.ones(8, dtype=np.float32), np.ones(8, dtype=np.float32))
    with pytest.raises(EngineError):
        ws.run_kernel_only(8, block_size=128)
    with pytest.raises(EngineError):
        ws.run_kernel_only(3, block_size=9999)
    with pytest.raises(EngineError):
        ws.download_output(8)


@_REQUIRES_NATIVE_CUDA
@pytest.mark.parametrize("n", TEST_LENGTHS)
def test_vector_add_cuda_and_cpp_exact_lengths(n: int) -> None:
    """All 15 required lengths match NumPy & PyTorch CUDA across one-shot and workspace paths."""
    rng = np.random.default_rng(1000 + n)
    a = rng.standard_normal(n, dtype=np.float32)
    b = rng.standard_normal(n, dtype=np.float32)
    ref, _ = vector_add_numpy(a, b)

    out_cpp, cpp_ms = vector_add_cpu(a, b)
    assert cpp_ms >= 0.0
    np.testing.assert_allclose(out_cpp, ref, rtol=1e-6, atol=1e-6)

    out_gpu, t_gpu = vector_add_cuda(a, b, block_size=256)
    assert t_gpu.n == n
    assert t_gpu.kernel_ms >= 0.0
    np.testing.assert_allclose(out_gpu, ref, rtol=1e-6, atol=1e-6)

    ws = VectorAddWorkspace(n)
    out_ws, t_ws = ws.run_from_host(a, b, block_size=128)
    assert t_ws.n == n
    np.testing.assert_allclose(out_ws, ref, rtol=1e-6, atol=1e-6)

    if n > 0:
        import torch

        if torch.cuda.is_available():
            pt_ref = (torch.from_numpy(a).cuda() + torch.from_numpy(b).cuda()).cpu().numpy()
            np.testing.assert_allclose(out_gpu, pt_ref, rtol=1e-6, atol=1e-6)


@_REQUIRES_NATIVE_CUDA
def test_vector_add_cuda_special_values_block_sizes_and_repeated_runs() -> None:
    """Cover negative, very small, large finite values, all block sizes, and error paths."""
    a = np.array([-1e30, -1e-30, -3.5, 0.0, 1e-30, 1e30, 12345.678], dtype=np.float32)
    b = np.array([1e30, -1e-30, -2.5, -0.0, 2e-30, 2e30, -12345.678], dtype=np.float32)
    ref, _ = vector_add_numpy(a, b)

    for bs in (1, 31, 32, 64, 128, 256, 512, 1024):
        out, t = vector_add_cuda(a, b, block_size=bs)
        assert t.block_size == bs
        np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    # Invalid block sizes must fail cleanly
    for bad_bs in (0, -32, 2048):
        with pytest.raises(EngineError) as exc:
            vector_add_cuda(a, b, block_size=bad_bs)
        assert exc.value.code is EngineErrorCode.INVALID_INPUT

    # Repeated workspace executions must stay accurate and leak-free.
    ws = VectorAddWorkspace(4096)
    rng = np.random.default_rng(7)
    for _ in range(25):
        x = rng.standard_normal(4096, dtype=np.float32)
        y = rng.standard_normal(4096, dtype=np.float32)
        got, _ = ws.run_from_host(x, y, block_size=256)
        np.testing.assert_allclose(got, x + y, rtol=1e-6, atol=1e-6)

    # Verify build metadata & device info from native module.
    mod = load_native_module()
    assert mod is not None
    binfo = mod.build_info()
    assert "89" in str(binfo["cuda_architectures"])
    dinfo = mod.get_device_info(0)
    assert dinfo["compute_capability"] == "8.9"
    assert dinfo["warp_size"] == 32
