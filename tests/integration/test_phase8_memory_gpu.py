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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_production_profile_population_and_consumption() -> None:
    """Loading a CUDA model automatically populates ModelMemoryProfileStore via worker load."""
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt.start()
    try:
        spec = _tiny_spec(DeviceKind.CUDA, version="2.0.0")
        assert len(rt.memory_profile_store) == 0
        rt.load_model(spec)
        assert len(rt.memory_profile_store) == 1
        public_profiles = rt.memory_profile_store.list_public_profiles()
        assert len(public_profiles) == 1
        p = public_profiles[0]
        assert p["architecture"] == "tiny_conv"
        assert p["device_type"] == "cuda"
        assert p["batch_size"] == 1
        assert float(p["model_load_allocated_mib"]) > 0.0  # type: ignore[arg-type]
        assert float(p["peak_inference_allocated_mib"]) >= float(  # type: ignore[arg-type]
            p["model_load_allocated_mib"]  # type: ignore[arg-type]
        )
        # Unload has not occurred during load/warmup profiling -> MUST be None, never 0.0.
        assert p["post_unload_allocated_mib"] is None
        assert p["post_unload_reserved_mib"] is None
        assert p["source"] == "worker_load_warmup"

        # Run real CUDA inference -> should hit the auto-populated profile!
        req = InferenceRequest(
            request_id="p82-prof-hit",
            model=spec.identity,
            tensor=TensorPayload(
                name="input",
                shape=(1, 3, 16, 16),
                dtype=TensorDType.FLOAT32,
                data=struct.pack("<768f", *([0.1] * 768)),
            ),
        )
        resp = rt.infer(req)
        assert resp.output.shape == (1, 10)
        count, hits, _misses = rt.memory_profile_store.stats()
        assert count == 1
        assert hits >= 1
        rt.unload_model(spec.identity)
    finally:
        rt.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_backend_and_worker_oom_recovery_with_unaffected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fault-inject torch.OutOfMemoryError on real CUDA backend/worker without exhausting VRAM."""
    from engine.backends.pytorch import PyTorchBackend
    from engine.runtime.exceptions import EngineError, EngineErrorCode
    from engine.workers.process import _WorkerState
    from engine.workers.protocol import model_identity_to_dict, model_spec_to_dict

    # 1. Real CUDA PyTorchBackend: load OOM cleanup + warmup OOM + infer OOM with healthy sibling.
    healthy_be = PyTorchBackend()
    healthy_spec = _tiny_spec(DeviceKind.CUDA, version="3.0.0")
    healthy_be.load(healthy_spec)
    raw_in = struct.pack("<768f", *([0.2] * 768))
    tensor = TensorPayload(
        name="input", shape=(1, 3, 16, 16), dtype=TensorDType.FLOAT32, data=raw_in
    )

    # Load OOM on CUDA cleans up partial model before _spec is assigned.
    boom_be = PyTorchBackend()
    orig_to = torch.nn.Module.to

    def _fail_cuda_to(self: torch.nn.Module, *args: object, **kwargs: object) -> torch.nn.Module:
        raise torch.OutOfMemoryError("injected CUDA load OOM")

    monkeypatch.setattr(torch.nn.Module, "to", _fail_cuda_to)
    with pytest.raises(EngineError) as exc_load:
        boom_be.load(_tiny_spec(DeviceKind.CUDA, version="3.1.0"))
    assert exc_load.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert boom_be.is_loaded is False
    assert boom_be._oom_count == 1
    monkeypatch.setattr(torch.nn.Module, "to", orig_to)

    # 2. Real CUDA _WorkerState IPC-level handler: inject OOM on model B, keep model A healthy.
    ws = _WorkerState()
    ws.handle_load_model({"spec": model_spec_to_dict(healthy_spec)})
    spec_b = _tiny_spec(DeviceKind.CUDA, version="3.2.0")
    ws.handle_load_model({"spec": model_spec_to_dict(spec_b)})
    slot_b = ws.slots[spec_b.identity.key]
    orig_model_b = slot_b.backend._model  # type: ignore[attr-defined]

    class _FailOnceCuda(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fail = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.fail:
                self.fail = False
                raise torch.OutOfMemoryError("injected CUDA worker infer OOM")
            return orig_model_b(x)

    slot_b.backend._model = _FailOnceCuda()  # type: ignore[attr-defined]
    infer_hdr_b = {
        "request_id": "oom-b-1",
        "identity": model_identity_to_dict(spec_b.identity),
        "admission_timestamp_ns": 1,
        "tensor": {"name": "input", "shape": [1, 3, 16, 16], "dtype": "float32"},
    }
    with pytest.raises(EngineError) as exc_inf:
        ws.handle_infer(infer_hdr_b, raw_in)
    assert exc_inf.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert exc_inf.value.retryable is True
    assert ws.oom_count == 1
    assert slot_b.in_flight_requests == 0

    # Unaffected resident model A continues serving real CUDA inference!
    infer_hdr_a = {
        "request_id": "ok-a-1",
        "identity": model_identity_to_dict(healthy_spec.identity),
        "admission_timestamp_ns": 1,
        "tensor": {"name": "input", "shape": [1, 3, 16, 16], "dtype": "float32"},
    }
    out_a, _ = ws.handle_infer(infer_hdr_a, raw_in)
    assert out_a["device"] == "cuda"
    assert out_a["tensor"]["shape"] == [1, 10]

    # Model B recovers cleanly on subsequent CUDA inference!
    out_b2, _ = ws.handle_infer({**infer_hdr_b, "request_id": "ok-b-2"}, raw_in)
    assert out_b2["device"] == "cuda"
    assert out_b2["tensor"]["shape"] == [1, 10]

    # Healthy standalone backend remains usable.
    out_h, _ = healthy_be.infer(tensor, 1)
    assert out_h.shape == (1, 10)
    ws.handle_unload_model({"identity": model_identity_to_dict(healthy_spec.identity)})
    ws.handle_unload_model({"identity": model_identity_to_dict(spec_b.identity)})
    healthy_be.unload()
