"""GPU integration tests for the spawn-isolated PyTorch inference worker."""

from __future__ import annotations

import os
import struct

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available"),
]


def test_gpu_worker_isolation_memory_and_precision_policy() -> None:
    from engine.contracts import (
        BackendConfig,
        BackendType,
        DeviceKind,
        ExecutionMode,
        InferenceRequest,
        ModelIdentity,
        ModelLifecycleState,
        ModelSpec,
        PrecisionKind,
        PrecisionPolicy,
        TensorDType,
        TensorPayload,
        TensorSpec,
    )
    from engine.runtime import EngineError, EngineErrorCode, RuntimeManager

    mgr = RuntimeManager(max_queue_size=8, default_timeout_s=30.0)
    mgr.start()
    try:
        # Parent process must never initialize CUDA before spawning worker.
        # (Worker owns CUDA context cleanly inside its own PID.)
        worker_pid = mgr.health_check().worker_pid
        assert worker_pid is not None and worker_pid != os.getpid()

        spec_f32 = ModelSpec(
            identity=ModelIdentity(model_id="tiny_gpu", version="fp32"),
            architecture="tiny_conv",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 32, 32), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=8,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=2,
                use_pretrained=False,
                seed=42,
            ),
        )
        status = mgr.load_model(spec_f32)
        assert status.state is ModelLifecycleState.READY
        assert status.memory is not None
        assert status.memory.gpu_allocated_mib is not None and status.memory.gpu_allocated_mib > 0.0
        assert status.memory.gpu_reserved_mib is not None and status.memory.gpu_reserved_mib > 0.0

        gen = torch.Generator(device="cpu").manual_seed(7)
        inp = torch.randn((2, 3, 32, 32), generator=gen, dtype=torch.float32)
        payload = TensorPayload(
            name="input",
            shape=(2, 3, 32, 32),
            dtype=TensorDType.FLOAT32,
            data=inp.contiguous().numpy().tobytes(),
        )
        resp = mgr.infer(
            InferenceRequest(request_id="gpu-1", model=spec_f32.identity, tensor=payload)
        )
        assert resp.device == "cuda"
        assert resp.precision is PrecisionKind.FP32
        assert resp.output.shape == (2, 10)
        assert resp.timing.model_exec_ms > 0.0
        vals = struct.unpack(f"<{resp.output.element_count}f", resp.output.data)
        assert all(torch.isfinite(torch.tensor(v)).item() for v in vals)

        # No silent precision change allowed.
        with pytest.raises(EngineError) as exc_prec:
            mgr.infer(
                InferenceRequest(
                    request_id="gpu-wrong-prec",
                    model=spec_f32.identity,
                    tensor=payload,
                    precision=PrecisionKind.FP16,
                )
            )
        assert exc_prec.value.code is EngineErrorCode.UNSUPPORTED_PRECISION

        # Unload cleans up cleanly AND worker health_check still reports real GPU memory (not None).
        assert mgr.unload_model(spec_f32.identity) is True
        health = mgr.health_check()
        assert health.loaded_models == 0
        assert health.memory is not None
        assert health.memory.gpu_allocated_mib is not None
        assert health.memory.gpu_reserved_mib is not None
        assert health.memory.gpu_allocated_mib >= 0.0
        assert health.memory.gpu_reserved_mib >= health.memory.gpu_allocated_mib

        # Ensure precision eligibility enforces Phase 2.5 ResNet-50 bs=32 FP16 failure
        spec_r50_f16 = ModelSpec(
            identity=ModelIdentity(model_id="r50_demo", version="fp16"),
            architecture="resnet50",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=32,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(
                    requested=PrecisionKind.FP16,
                    execution_mode=ExecutionMode.STANDARD,
                ),
                warmup_iterations=1,
                use_pretrained=False,
                seed=42,
            ),
        )
        # Verify precision check rejects bs=32 in STANDARD mode without a 32-img GPU run.
        from engine.runtime.precision import enforce_precision_eligibility

        with pytest.raises(EngineError) as exc_r50:
            enforce_precision_eligibility(
                architecture=spec_r50_f16.architecture,
                device=DeviceKind.CUDA,
                precision=PrecisionKind.FP16,
                batch_size=32,
                execution_mode=ExecutionMode.STANDARD,
            )
        assert exc_r50.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
    finally:
        mgr.shutdown()
