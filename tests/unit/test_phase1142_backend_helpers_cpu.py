"""Deterministic CPU-only unit tests for Phase 11.4.2 NativeWorkspaceHolder & helpers.

Exercises allocation/reuse/growth, explicit PyTorch-vs-native cudaMalloc byte accounting,
external destination view (TensorRT direct buffer path), invalid input/shape/top_k/non-finite
rejection, and release cleanup without requiring CUDA hardware.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from engine.contracts.configuration import TensorDType  # noqa: E402
from engine.contracts.native_exec import (  # noqa: E402
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
)
from engine.contracts.requests import TensorPayload  # noqa: E402
from engine.native.backend_helpers import NativeMemoryBreakdown, NativeWorkspaceHolder  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402


class _FakeTensor:
    def __init__(self, arr: np.ndarray[Any, Any]) -> None:
        self._arr = arr
        self.shape = tuple(int(d) for d in arr.shape)
        self.ndim = arr.ndim

    def numel(self) -> int:
        return int(self._arr.size)

    def element_size(self) -> int:
        return int(self._arr.dtype.itemsize)

    def detach(self) -> _FakeTensor:
        return self

    def contiguous(self) -> _FakeTensor:
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def __getitem__(self, sl: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[sl])


class _FakeBoolResult:
    def __init__(self, val: bool) -> None:
        self._val = val

    def all(self) -> _FakeBoolResult:
        return self

    def item(self) -> bool:
        return self._val


class _FakeTorch:
    float32 = np.float32

    @staticmethod
    def device(spec: str) -> str:
        return spec

    @staticmethod
    def empty(shape: tuple[int, ...], *, dtype: Any, device: Any) -> _FakeTensor:
        _ = device
        return _FakeTensor(np.zeros(shape, dtype=dtype))

    @staticmethod
    def isfinite(tensor: _FakeTensor) -> _FakeBoolResult:
        return _FakeBoolResult(bool(np.isfinite(tensor._arr).all()))


@dataclass
class _FakePreTiming:
    stage_ms: float = 0.1
    h2d_ms: float = 0.2


@dataclass
class _FakePostTiming:
    output_generation: int = 7
    kernel_ms: float = 0.05


class _FakePreWorkspace:
    def __init__(self, cap: int, *, device_index: int = 0, allocate_pinned_host: bool = True):
        self.cap = cap
        self.device_index = device_index
        self.allocate_pinned_host = allocate_pinned_host
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def run_fused_to_torch_tensor(
        self,
        nhwc_u8: np.ndarray[Any, Any],
        dst_view: _FakeTensor,
        *,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        block_size: int,
        use_pinned_staging: bool,
        sync_transfers: bool,
    ) -> _FakePreTiming:
        _ = (mean, std, block_size, use_pinned_staging, sync_transfers)
        self.calls.append((tuple(nhwc_u8.shape), dst_view.shape))
        return _FakePreTiming()


class _FakePostWorkspace:
    def __init__(self, max_b: int, num_cls: int, *, max_k: int = 16, device_index: int = 0):
        self.max_b = max_b
        self.num_cls = num_cls
        self.max_k = max_k
        self.device_index = device_index
        self.last_logits: np.ndarray[Any, Any] | None = None

    def copy_logits_from_torch_tensor(self, tensor: _FakeTensor) -> None:
        self.last_logits = tensor._arr.copy()

    def run_fused_resident(
        self, batch_sz: int, num_cls: int, top_k: int, *, compute_probs: bool, block_size: int
    ) -> _FakePostTiming:
        _ = (batch_sz, num_cls, top_k, compute_probs, block_size)
        return _FakePostTiming(output_generation=7, kernel_ms=0.05)

    def download_topk(
        self, batch_sz: int, top_k: int, *, expected_generation: int
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        assert expected_generation == 7
        assert self.last_logits is not None
        x = self.last_logits.astype(np.float64)
        x -= x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        probs = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        idx = np.argsort(-self.last_logits, axis=-1, kind="stable")[:, :top_k].astype(np.int64)
        vals = np.take_along_axis(probs, idx, axis=-1).astype(np.float32)
        return vals[:batch_sz], idx[:batch_sz]


def _install_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import engine.native.postprocess as post_mod
    import engine.native.preprocess as pre_mod

    monkeypatch.setattr(pre_mod, "PreprocessWorkspace", _FakePreWorkspace)
    monkeypatch.setattr(post_mod, "PostprocessWorkspace", _FakePostWorkspace)
    fake_torch_mod: Any = types.SimpleNamespace(
        float32=_FakeTorch.float32,
        device=_FakeTorch.device,
        empty=_FakeTorch.empty,
        isfinite=_FakeTorch.isfinite,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)


@pytest.mark.unit
def test_native_workspace_holder_lifecycle_and_memory_breakdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    holder = NativeWorkspaceHolder()
    assert holder.memory_breakdown() == NativeMemoryBreakdown()

    # Allocate pre workspace + owned _in_buf, then reuse, then grow.
    ws1, v1, reused1 = holder.ensure_pre_workspace(
        batch=2, height=4, width=4, max_batch_size=4, dev_idx=0, allocate_in_buf=True
    )
    assert not reused1 and v1 is not None and v1.shape == (2, 3, 4, 4)
    ws2, v2, reused2 = holder.ensure_pre_workspace(
        batch=4, height=4, width=4, max_batch_size=4, dev_idx=0, allocate_in_buf=True
    )
    assert reused2 and ws2 is ws1 and v2 is not None and v2.shape == (4, 3, 4, 4)
    ws3, v3, reused3 = holder.ensure_pre_workspace(
        batch=6, height=4, width=4, max_batch_size=4, dev_idx=0, allocate_in_buf=True
    )
    assert not reused3 and ws3 is not ws1 and v3 is not None and v3.shape == (6, 3, 4, 4)

    # TRT direct-buffer path (allocate_in_buf=False)
    ws4, v4, reused4 = holder.ensure_pre_workspace(
        batch=2, height=4, width=4, max_batch_size=4, dev_idx=0, allocate_in_buf=False
    )
    assert reused4 and ws4 is ws3 and v4 is None

    # Output buffer alloc, reuse, and growth
    o1 = holder.ensure_out_buf(batch=2, classes=10, max_batch_size=4, dev_idx=0)
    assert o1.shape == (2, 10)
    o2 = holder.ensure_out_buf(batch=3, classes=10, max_batch_size=4, dev_idx=0)
    assert o2.shape == (3, 10)
    o3 = holder.ensure_out_buf(batch=8, classes=10, max_batch_size=4, dev_idx=0)
    assert o3.shape == (8, 10)

    # Postprocess workspace alloc, reuse, and growth
    pw1, p_re1 = holder.ensure_post_workspace(batch=2, classes=10, k=5, max_batch_size=4, dev_idx=0)
    assert not p_re1
    pw2, p_re2 = holder.ensure_post_workspace(batch=4, classes=10, k=5, max_batch_size=4, dev_idx=0)
    assert p_re2 and pw2 is pw1
    pw3, p_re3 = holder.ensure_post_workspace(
        batch=6, classes=10, k=20, max_batch_size=4, dev_idx=0
    )
    assert not p_re3 and pw3 is not pw1

    # Verify explicit separation of PyTorch allocator vs native cudaMalloc bytes
    bd = holder.memory_breakdown()
    assert bd.pytorch_in_buf_bytes == 6 * 3 * 4 * 4 * 4
    assert bd.pytorch_out_buf_bytes == 8 * 10 * 4
    assert bd.native_pre_cuda_bytes == (6 * 4 * 4 * 3) * 5
    assert bd.native_post_cuda_bytes == (2 * 6 * 10 * 4) + (6 * 20 * 12)
    assert bd.pinned_host_bytes == 6 * 4 * 4 * 3
    assert bd.total_native_cuda_bytes == bd.native_pre_cuda_bytes + bd.native_post_cuda_bytes
    assert bd.total_gpu_bytes == (
        bd.pytorch_in_buf_bytes
        + bd.pytorch_out_buf_bytes
        + bd.native_pre_cuda_bytes
        + bd.native_post_cuda_bytes
    )

    holder.release()
    assert holder.memory_breakdown() == NativeMemoryBreakdown()


@pytest.mark.unit
def test_native_workspace_holder_run_pre_and_post_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch)
    holder = NativeWorkspaceHolder()
    comb = NativeExecutionConfig(
        mode=NativeAccelerationMode.COMBINED,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=3,
    )

    # Reject non-UINT8 input
    bad_f32 = TensorPayload(
        "input", (1, 4, 4, 3), TensorDType.FLOAT32, np.zeros((1, 4, 4, 3), np.float32).tobytes()
    )
    with pytest.raises(EngineError) as exc_dt:
        holder.run_preprocess(payload=bad_f32, native_exec=comb, max_batch_size=2, dev_idx=0)
    assert exc_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE

    # Valid run_preprocess with external_dst_view (TensorRT direct path)
    u8_arr = np.full((2, 4, 4, 3), 127, dtype=np.uint8)
    p_u8 = TensorPayload("input", u8_arr.shape, TensorDType.UINT8, u8_arr.tobytes())
    ext_dst = _FakeTensor(np.zeros((2, 3, 4, 4), dtype=np.float32))
    out_v, prep_ms, h2d_ms, total_pre_ms, _ = holder.run_preprocess(
        payload=p_u8,
        native_exec=comb,
        max_batch_size=2,
        dev_idx=0,
        external_dst_view=ext_dst,
    )
    assert out_v is ext_dst
    assert prep_ms >= 0.0 and h2d_ms >= 0.0 and total_pre_ms >= 0.0

    # Reject non-2D logits
    with pytest.raises(EngineError) as exc_sh:
        holder.run_postprocess(
            logits_gpu=_FakeTensor(np.zeros((2, 3, 4), dtype=np.float32)),
            native_exec=comb,
            max_batch_size=2,
            dev_idx=0,
            output_name="logits",
        )
    assert exc_sh.value.code is EngineErrorCode.INVALID_SHAPE

    # Reject invalid top_k > classes
    with pytest.raises(EngineError) as exc_k:
        holder.run_postprocess(
            logits_gpu=_FakeTensor(np.zeros((2, 2), dtype=np.float32)),
            native_exec=comb,
            max_batch_size=2,
            dev_idx=0,
            output_name="logits",
        )
    assert exc_k.value.code is EngineErrorCode.INVALID_INPUT

    # Reject non-finite logit fail-closed
    bad_logits = np.zeros((2, 5), dtype=np.float32)
    bad_logits[1, 4] = float("-inf")
    with pytest.raises(EngineError) as exc_nf:
        holder.run_postprocess(
            logits_gpu=_FakeTensor(bad_logits),
            native_exec=comb,
            max_batch_size=2,
            dev_idx=0,
            output_name="logits",
        )
    assert exc_nf.value.code is EngineErrorCode.BACKEND_ERROR

    # Valid run_postprocess
    ok_logits = np.array([[0.1, 2.5, -1.0, 0.7, 1.2], [3.0, 0.2, 0.1, -0.5, 2.0]], np.float32)
    out_p, compact, d2h_ms, post_ms, out_prep_ms, _ = holder.run_postprocess(
        logits_gpu=_FakeTensor(ok_logits),
        native_exec=comb,
        max_batch_size=2,
        dev_idx=0,
        output_name="logits",
    )
    assert out_p.shape == (2, 3) and compact.batch_size == 2 and compact.k == 3
    assert compact.total_bytes == 2 * 3 * 12
    assert d2h_ms >= 0.0 and post_ms >= 0.0 and out_prep_ms >= 0.0
    got_i = np.frombuffer(compact.indices_data, dtype=np.int64).reshape(2, 3)
    np.testing.assert_array_equal(got_i[0], np.array([1, 4, 3]))
    np.testing.assert_array_equal(got_i[1], np.array([0, 4, 1]))
