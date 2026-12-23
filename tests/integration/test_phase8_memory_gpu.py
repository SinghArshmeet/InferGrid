"""Integration tests for worker-isolated GPU/CPU memory telemetry and peak resets."""

from __future__ import annotations

import struct

import pytest
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.memory import MemoryManagementConfig
from engine.runtime.manager import RuntimeManager

torch = pytest.importorskip("torch")


def _tiny_spec(device: DeviceKind, version: str = "1.0.0") -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny-mem", version=version),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=device,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            warmup_iterations=1,
            use_pretrained=False,
        ),
        min_batch_size=1,
        max_batch_size=4,
    )


def test_cpu_worker_memory_snapshot_never_initializes_cuda() -> None:
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt.start()
    try:
        assert rt.worker_generation == 1
        snap = rt.get_gpu_memory_snapshot(refresh=True, probe_cuda=False)
        assert snap.cuda_initialized is False
        assert snap.worker_generation == 1
        # Resetting peak stats on CPU-only worker is a safe no-op returning False.
        assert rt.reset_peak_memory() is False
        rt.restart_worker()
        assert rt.worker_generation == 2
        snap2 = rt.get_gpu_memory_snapshot(refresh=True, probe_cuda=False)
        assert snap2.worker_generation == 2
    finally:
        rt.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_worker_memory_isolation_peak_reset_and_cycles() -> None:
    # Earlier GPU tests in the same pytest process may already have initialized CUDA.
    # Verify our RuntimeManager does NOT newly initialize a CUDA context in the parent.
    cuda_init_before = torch.cuda.is_initialized()
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt.start()
    try:
        spec = _tiny_spec(DeviceKind.CUDA)
        post_unload_alloc: list[int] = []
        raw_in = struct.pack("<768f", *([0.1] * 768))
        for cycle in range(3):
            rt.load_model(spec)
            snap_loaded = rt.get_gpu_memory_snapshot(refresh=True)
            assert snap_loaded.cuda_initialized is True
            assert snap_loaded.device_total_bytes is not None and snap_loaded.device_total_bytes > 0
            assert snap_loaded.device_free_bytes is not None and snap_loaded.device_free_bytes > 0
            assert snap_loaded.allocator_allocated_bytes is not None
            assert snap_loaded.allocator_reserved_bytes is not None
            assert snap_loaded.allocator_reserved_bytes >= snap_loaded.allocator_allocated_bytes
            assert rt.reset_peak_memory() is True

            req = InferenceRequest(
                request_id=f"p8-cuda-{cycle}",
                model=spec.identity,
                tensor=TensorPayload(
                    name="input",
                    shape=(1, 3, 16, 16),
                    dtype=TensorDType.FLOAT32,
                    data=raw_in,
                ),
            )
            resp = rt.infer(req)
            assert resp.output.shape == (1, 10)
            assert rt.unload_model(spec.identity) is True
            snap_after = rt.get_gpu_memory_snapshot(refresh=True)
            post_unload_alloc.append(int(snap_after.allocator_allocated_bytes or 0))

        # No sustained live tensor leak across load/infer/unload cycles.
        assert post_unload_alloc[-1] <= post_unload_alloc[0] + 1024 * 1024
        # Parent process CUDA initialization state unchanged by RuntimeManager.
        assert torch.cuda.is_initialized() is cuda_init_before
    finally:
        rt.shutdown()
