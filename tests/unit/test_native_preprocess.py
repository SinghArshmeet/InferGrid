"""Unit, numerical, wrapper-contract, and sm_89 tests for Phase 11.2 preprocessing."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from engine.native import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessTimings,
    PreprocessWorkspace,
    get_native_extension_status,
    hwc_to_chw_cuda,
    normalize_nchw_cuda,
    preprocess_cpp_ref,
    preprocess_fused_cuda,
    preprocess_numpy_ref,
    preprocess_separate_cuda,
    uint8_to_fp32_cuda,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402

_EXT_STATUS = get_native_extension_status()
_CUDA_DISABLED = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
_REQUIRES_NATIVE_CUDA = pytest.mark.skipif(
    (not _EXT_STATUS.available) or _CUDA_DISABLED,
    reason="CUDA disabled or optional _infergrid_cuda extension not built",
)


def test_preprocess_validation_and_bandwidth_math() -> None:
    """Validate shapes, dtypes, contiguity, mean/std, and bandwidth helpers on CPU."""
    ok = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    out, ms = preprocess_numpy_ref(ok)
    assert out.shape == (2, 3, 4, 4) and out.dtype == np.float32 and ms >= 0.0

    with pytest.raises(EngineError) as exc_dim:
        preprocess_numpy_ref(np.zeros((4, 4, 3), dtype=np.uint8))
    assert exc_dim.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError) as exc_ch:
        preprocess_numpy_ref(np.zeros((1, 4, 4, 4), dtype=np.uint8))
    assert exc_ch.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError) as exc_dt:
        preprocess_numpy_ref(np.zeros((1, 4, 4, 3), dtype=np.float32))
    assert exc_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE

    non_contig = np.zeros((1, 8, 8, 3), dtype=np.uint8)[:, ::2, ::2, :]
    with pytest.raises(EngineError) as exc_c:
        preprocess_numpy_ref(non_contig)
    assert exc_c.value.code is EngineErrorCode.INVALID_INPUT

    with pytest.raises(EngineError):
        preprocess_numpy_ref(ok, std=(0.2, 0.0, 0.2))
    with pytest.raises(EngineError):
        preprocess_numpy_ref(ok, mean=(float("nan"), 0.0, 0.0))
    with pytest.raises(EngineError):
        preprocess_numpy_ref(ok, mean=(0.5, 0.5))  # type: ignore[arg-type]

    t = PreprocessTimings(1, 224, 224, 256, 196, 0.0, 0.0, 0.05, 0.01, 0.05, 0.0, 0.11, 0.12)
    assert t.fused_useful_bytes == 224 * 224 * 3 * 5
    assert t.effective_bandwidth_gbps == pytest.approx(t.fused_useful_bytes / 1e-5 / 1e9)
    assert t.effective_bandwidth_gibps == pytest.approx(t.fused_useful_bytes / 1e-5 / (1024**3))
    tz = PreprocessTimings(0, 224, 224, 256, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert tz.effective_bandwidth_gbps is None and tz.effective_bandwidth_gibps is None


def test_preprocess_wrapper_contract_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise Python wrapper validation and error translation strictly on CPU."""
    import engine.native.preprocess as prep_mod

    monkeypatch.setattr(prep_mod, "load_native_module", lambda: None)
    ok = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    with pytest.raises(EngineError) as exc_unavail:
        preprocess_fused_cuda(ok)
    assert exc_unavail.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    def _raw(b: int, h: int, w: int) -> dict[str, Any]:
        return {
            "batch": b,
            "height": h,
            "width": w,
            "block_size": 256,
            "grid_size": 1,
            "alloc_ms": 0.0,
            "stage_ms": 0.0,
            "h2d_ms": 0.01,
            "kernel_ms": 0.005,
            "d2h_ms": 0.01,
            "free_ms": 0.0,
            "total_ms": 0.03,
        }

    class _FakeWS:
        def __init__(self, cap: int, dev: int, pinned: bool) -> None:
            self.capacity_elements = cap
            self.device_index = dev
            self.has_pinned_host = pinned

        def run_separate(self, arr: Any, *_args: Any) -> tuple[Any, dict[str, Any]]:
            b, h, w, _ = arr.shape
            return np.zeros((b, 3, h, w), dtype=np.float32), _raw(b, h, w)

        def run_fused(self, arr: Any, *_args: Any) -> tuple[Any, dict[str, Any]]:
            b, h, w, _ = arr.shape
            return np.zeros((b, 3, h, w), dtype=np.float32), _raw(b, h, w)

        def upload_uint8(self, _arr: Any) -> None:
            return None

        def run_separate_resident(self, b: int, h: int, w: int, *_args: Any) -> dict[str, Any]:
            return _raw(b, h, w)

        def run_fused_resident(self, b: int, h: int, w: int, *_args: Any) -> dict[str, Any]:
            return _raw(b, h, w)

        def download_output(self, b: int, h: int, w: int, _expected_gen: int = 0) -> Any:
            return np.zeros((b, 3, h, w), dtype=np.float32)

        def _copy_output_to_device_ptr(self, ptr: int, _count: int, _expected_gen: int = 0) -> None:
            if ptr == 0:
                raise ValueError("null device ptr")

    fake_mod = SimpleNamespace(
        preprocess_cpu_ref=lambda arr, *_: (
            np.zeros((arr.shape[0], 3, arr.shape[1], arr.shape[2]), dtype=np.float32),
            0.01,
        ),
        uint8_to_fp32_cuda=lambda arr, *_: (arr.astype(np.float32) / 255.0, _raw(1, 4, 4)),
        hwc_to_chw_cuda=lambda arr, *_: (arr.transpose(0, 3, 1, 2), _raw(1, 4, 4)),
        normalize_nchw_cuda=lambda arr, *_: (arr, _raw(1, 4, 4)),
        preprocess_separate_cuda=lambda arr, *_: (
            np.zeros((1, 3, 4, 4), dtype=np.float32),
            _raw(1, 4, 4),
        ),
        preprocess_fused_cuda=lambda _arr, _m, _s, _bs, dev: (
            (_ for _ in ()).throw(RuntimeError("No CUDA-capable GPU devices discovered"))
            if dev == 99
            else (np.zeros((1, 3, 4, 4), dtype=np.float32), _raw(1, 4, 4))
        ),
        PreprocessWorkspace=_FakeWS,
    )
    monkeypatch.setattr(prep_mod, "load_native_module", lambda: fake_mod)

    out_c, _ = preprocess_cpp_ref(ok)
    assert out_c.shape == (1, 3, 4, 4)
    out_u, _ = uint8_to_fp32_cuda(ok)
    assert out_u.dtype == np.float32
    out_t, _ = hwc_to_chw_cuda(np.zeros((1, 4, 4, 3), dtype=np.float32))
    assert out_t.shape == (1, 3, 4, 4)
    out_n, _ = normalize_nchw_cuda(np.zeros((1, 3, 4, 4), dtype=np.float32))
    assert out_n.shape == (1, 3, 4, 4)
    out_s, _ = preprocess_separate_cuda(ok)
    assert out_s.shape == (1, 3, 4, 4)
    out_f, _ = preprocess_fused_cuda(ok)
    assert out_f.shape == (1, 3, 4, 4)

    with pytest.raises(EngineError) as exc_cap:
        PreprocessWorkspace(-1)
    assert exc_cap.value.code is EngineErrorCode.INVALID_INPUT
    with pytest.raises(EngineError) as exc_u_dt:
        uint8_to_fp32_cuda(np.zeros((1, 4), dtype=np.float32))
    assert exc_u_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as exc_t_dt:
        hwc_to_chw_cuda(ok)
    assert exc_t_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as exc_n_sh:
        normalize_nchw_cuda(np.zeros((1, 4, 4, 3), dtype=np.float32))
    assert exc_n_sh.value.code is EngineErrorCode.INVALID_SHAPE

    ws = PreprocessWorkspace(64)
    assert ws.capacity_elements == 64 and ws.device_index == 0 and ws.has_pinned_host is True
    assert ws.run_separate(ok)[0].shape == (1, 3, 4, 4)
    assert ws.run_fused(ok, use_pinned_staging=True)[0].shape == (1, 3, 4, 4)
    ws.upload_uint8(ok)
    assert ws.run_separate_resident(1, 4, 4).batch == 1
    assert ws.run_fused_resident(1, 4, 4).batch == 1
    with pytest.raises(EngineError) as exc_missing_gen:
        ws.download_output(1, 4, 4, expected_generation=0)
    assert exc_missing_gen.value.code is EngineErrorCode.INVALID_INPUT
    assert ws.download_output(1, 4, 4, expected_generation=1).shape == (1, 3, 4, 4)
    assert not hasattr(PreprocessWorkspace, "copy_output_to_device_ptr")
    with pytest.raises(EngineError):
        ws._copy_output_to_device_ptr(0, 48, expected_generation=1)


@_REQUIRES_NATIVE_CUDA
@pytest.mark.parametrize(
    "shape",
    [
        (0, 224, 224, 3),
        (1, 1, 1, 3),
        (1, 7, 13, 3),
        (2, 31, 33, 3),
        (1, 224, 224, 3),
        (2, 224, 224, 3),
        (4, 224, 224, 3),
        (8, 224, 224, 3),
        (16, 224, 224, 3),
        (32, 224, 224, 3),
    ],
)
def test_cuda_preprocess_matches_numpy_and_pytorch(shape: tuple[int, int, int, int]) -> None:
    """All 4 kernels (standalone, separate, fused, workspace pinned/sync/resident) match ref."""
    b, h, w, c = shape
    rng = np.random.default_rng(2026 + b + h + w)
    imgs = rng.integers(0, 256, size=(b, h, w, c), dtype=np.uint8)
    ref, _ = preprocess_numpy_ref(imgs, mean=IMAGENET_MEAN, std=IMAGENET_STD)

    cpp_out, _ = preprocess_cpp_ref(imgs)
    sep_out, _ = preprocess_separate_cuda(imgs)
    fus_out, _ = preprocess_fused_cuda(imgs)

    np.testing.assert_allclose(cpp_out, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sep_out, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fus_out, ref, rtol=1e-6, atol=1e-6)

    if b <= 8:
        ws = PreprocessWorkspace(max(1, imgs.size), allocate_pinned_host=True)
        ws_page, _ = ws.run_fused(imgs, use_pinned_staging=False, sync_transfers=False)
        ws_pin, _ = ws.run_fused(imgs, use_pinned_staging=True, sync_transfers=False)
        ws_sync, _ = ws.run_fused(imgs, use_pinned_staging=True, sync_transfers=True)
        np.testing.assert_allclose(ws_page, ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ws_pin, ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ws_sync, ref, rtol=1e-6, atol=1e-6)

    if b > 0 and b <= 4:
        import torch

        if torch.cuda.is_available():
            m_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
            s_t = torch.tensor(IMAGENET_STD, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
            pt_ref = (
                (torch.from_numpy(imgs).cuda().float() / 255.0).permute(0, 3, 1, 2) - m_t
            ) / s_t
            np.testing.assert_allclose(fus_out, pt_ref.cpu().numpy(), rtol=1e-6, atol=1e-6)


@_REQUIRES_NATIVE_CUDA
def test_cuda_preprocess_patterns_standalone_and_d2d_copy() -> None:
    """Verify all-0, all-255, channel patterns, standalone chain, and D2D copy into PyTorch."""
    import torch

    zeros = np.zeros((1, 17, 19, 3), dtype=np.uint8)
    ones255 = np.full((1, 17, 19, 3), 255, dtype=np.uint8)
    ch_pat = np.zeros((1, 17, 19, 3), dtype=np.uint8)
    ch_pat[..., 0] = 255  # pure red
    ch_pat[..., 1] = 128  # mid green
    ch_pat[..., 2] = 1  # near-zero blue

    for arr in (zeros, ones255, ch_pat):
        ref, _ = preprocess_numpy_ref(arr)
        fus, _ = preprocess_fused_cuda(arr)
        np.testing.assert_allclose(fus, ref, rtol=1e-6, atol=1e-6)

    # Standalone 3-kernel chain
    scaled, _ = uint8_to_fp32_cuda(ch_pat)
    trans, _ = hwc_to_chw_cuda(np.ascontiguousarray(scaled))
    normed, _ = normalize_nchw_cuda(np.ascontiguousarray(trans))
    ref_pat, _ = preprocess_numpy_ref(ch_pat)
    np.testing.assert_allclose(normed, ref_pat, rtol=1e-6, atol=1e-6)

    # Zero-host-roundtrip owner-aware D2D copy directly into a PyTorch CUDA tensor
    ws = PreprocessWorkspace(ch_pat.size, allocate_pinned_host=True)
    _, t_fus = ws.run_fused(ch_pat, use_pinned_staging=True, copy_to_host=False)
    gen = t_fus.output_generation
    dst_gpu = torch.empty((1, 3, 17, 19), dtype=torch.float32, device="cuda")
    with pytest.raises(EngineError) as exc_zero_gen:
        ws.copy_output_to_torch_tensor(dst_gpu, batch=1, height=17, width=19, expected_generation=0)
    assert exc_zero_gen.value.code is EngineErrorCode.INVALID_INPUT
    ws.copy_output_to_torch_tensor(dst_gpu, batch=1, height=17, width=19, expected_generation=gen)
    torch.cuda.synchronize()
    np.testing.assert_allclose(dst_gpu.cpu().numpy(), ref_pat, rtol=1e-6, atol=1e-6)

    # Atomic convenience wrapper captures generation and copies D2D
    dst_owned = torch.empty((1, 3, 17, 19), dtype=torch.float32, device="cuda")
    t_owned = ws.run_fused_to_torch_tensor(ch_pat, dst_owned, use_pinned_staging=True)
    assert t_owned.output_generation > gen
    np.testing.assert_allclose(dst_owned.cpu().numpy(), ref_pat, rtol=1e-6, atol=1e-6)
    gen = t_owned.output_generation

    # Owner-aware validation rejects CPU, wrong-shape, wrong-dtype, and non-contiguous tensors.
    with pytest.raises(EngineError) as exc_cpu_dst:
        ws.copy_output_to_torch_tensor(
            torch.empty((1, 3, 17, 19), dtype=torch.float32),
            batch=1,
            height=17,
            width=19,
            expected_generation=gen,
        )
    assert exc_cpu_dst.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    with pytest.raises(EngineError) as exc_sh_dst:
        ws.copy_output_to_torch_tensor(
            torch.empty((1, 3, 8, 8), dtype=torch.float32, device="cuda"),
            batch=1,
            height=17,
            width=19,
            expected_generation=gen,
        )
    assert exc_sh_dst.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as exc_dt_dst:
        ws.copy_output_to_torch_tensor(
            torch.empty((1, 3, 17, 19), dtype=torch.float16, device="cuda"),
            batch=1,
            height=17,
            width=19,
            expected_generation=gen,
        )
    assert exc_dt_dst.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    non_c_dst = torch.empty((1, 17, 19, 3), dtype=torch.float32, device="cuda").permute(0, 3, 1, 2)
    with pytest.raises(EngineError) as exc_nc_dst:
        ws.copy_output_to_torch_tensor(
            non_c_dst, batch=1, height=17, width=19, expected_generation=gen
        )
    assert exc_nc_dst.value.code is EngineErrorCode.INVALID_INPUT

    # Private low-level helper rejects unregistered / host pointers cleanly.
    assert not hasattr(ws, "copy_output_to_device_ptr")
    with pytest.raises(EngineError) as exc_host_ptr:
        ws._copy_output_to_device_ptr(int(ch_pat.ctypes.data), ch_pat.size, expected_generation=gen)
    assert exc_host_ptr.value.code is EngineErrorCode.INVALID_INPUT

    # Failed native execution (exceeds workspace capacity) invalidates previous output.
    with pytest.raises(EngineError) as exc_cap:
        ws.run_fused(np.zeros((2, 17, 19, 3), dtype=np.uint8), use_pinned_staging=True)
    assert exc_cap.value.code is EngineErrorCode.INVALID_INPUT
    with pytest.raises(EngineError):
        ws.download_output(1, 17, 19, expected_generation=gen)

    # Concurrent multi-threaded reuse on the same workspace is mutex-serialized & accurate.
    import threading

    rng = np.random.default_rng(99)
    xs = [rng.integers(0, 256, size=(1, 17, 19, 3), dtype=np.uint8) for _ in range(8)]
    errs: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for _ in range(5):
                got, _ = ws.run_fused(xs[idx], use_pinned_staging=True)
                xr, _ = preprocess_numpy_ref(xs[idx])
                np.testing.assert_allclose(got, xr, rtol=1e-6, atol=1e-6)
        except BaseException as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errs, errs
