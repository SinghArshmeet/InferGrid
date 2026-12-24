"""Integration tests for ONNX Runtime CUDAExecutionProvider, profiling, and I/O binding."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from engine.backends.onnxruntime import ONNXRuntimeBackend  # noqa: E402
from engine.backends.pytorch import PyTorchBackend  # noqa: E402
from engine.contracts.configuration import (  # noqa: E402
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload  # noqa: E402
from engine.onnx import export_pytorch_model_to_onnx  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402

_HAS_ORT_CUDA = (
    torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()
)


@pytest.mark.skipif(not _HAS_ORT_CUDA, reason="ONNX Runtime CUDAExecutionProvider unavailable")
def test_ort_cuda_provider_activation_profiling_iobinding_and_parity(tmp_path: Path) -> None:
    """Verify real CUDAExecutionProvider placement (via profiler), I/O binding, and parity."""
    onnx_path = tmp_path / "tiny_conv_cuda.onnx"
    manifest = export_pytorch_model_to_onnx(
        "tiny_conv", onnx_path, use_pretrained=False, seed=42, opset_version=18
    )

    spec_base = ModelSpec(
        identity=ModelIdentity(model_id="tiny-ort-cuda", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=False,
            ),
            warmup_iterations=2,
            artifact_path=str(onnx_path),
            artifact_sha256=manifest.artifact_sha256,
            onnx_graph_opt_level="all",
            onnx_enable_io_binding=False,
        ),
        min_batch_size=1,
        max_batch_size=16,
    )

    # 1. Standard session.run with ORT profiler verifying CUDA kernel execution!
    ort_std = ONNXRuntimeBackend(enable_profiling=True)
    ort_std.load(spec_base)
    assert ort_std.active_providers[0] == "CUDAExecutionProvider"
    assert ort_std.warmup(2) >= 0.0

    # Verify execution-time fallback is disabled on CUDA sessions.
    assert ort_std.fallback_disabled is True
    assert ort_std.health_check() is True
    # ORT memory telemetry must not report PyTorch allocator stats.
    mem = ort_std.get_memory_usage()
    assert mem.gpu_allocated_mib is None
    assert mem.gpu_reserved_mib is None

    rng = np.random.default_rng(13)
    arr = rng.standard_normal((4, 3, 16, 16), dtype=np.float32)
    payload = TensorPayload(
        name="input", shape=arr.shape, dtype=TensorDType.FLOAT32, data=arr.tobytes()
    )
    out_std, t_std = ort_std.infer(payload, 1)
    assert t_std.model_exec_ms >= 0.0
    prof_path = ort_std.end_profiling()
    assert prof_path is not None and Path(prof_path).is_file()
    events = json.loads(Path(prof_path).read_text(encoding="utf-8"))
    cuda_nodes = [
        ev
        for ev in events
        if ev.get("cat") == "Node" and ev.get("args", {}).get("provider") == "CUDAExecutionProvider"
    ]
    assert len(cuda_nodes) > 0, "Expected actual CUDAExecutionProvider kernel nodes in ORT profile"
    Path(prof_path).unlink(missing_ok=True)
    ort_std.unload()

    # 2. CUDA I/O binding parity against standard execution AND PyTorch CPU FP32.
    spec_iob = ModelSpec(
        identity=spec_base.identity,
        architecture=spec_base.architecture,
        input_spec=spec_base.input_spec,
        output_spec=spec_base.output_spec,
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            precision=spec_base.backend_config.precision,
            warmup_iterations=2,
            artifact_path=str(onnx_path),
            artifact_sha256=manifest.artifact_sha256,
            onnx_graph_opt_level="all",
            onnx_enable_io_binding=True,
        ),
        min_batch_size=1,
        max_batch_size=16,
    )
    ort_iob = ONNXRuntimeBackend()
    ort_iob.load(spec_iob)
    out_iob, t_iob = ort_iob.infer(payload, 1)
    assert t_iob.h2d_transfer_ms >= 0.0 and t_iob.d2h_transfer_ms >= 0.0
    ort_iob.unload()

    pt_be = PyTorchBackend()
    pt_be.load(
        ModelSpec(
            identity=ModelIdentity(model_id="tiny-pt-ref", version="1.0.0"),
            architecture="tiny_conv",
            input_spec=spec_base.input_spec,
            output_spec=spec_base.output_spec,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CPU,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                warmup_iterations=1,
                use_pretrained=False,
                seed=42,
            ),
            min_batch_size=1,
            max_batch_size=16,
        )
    )
    out_pt, _ = pt_be.infer(payload, 1)
    pt_be.unload()

    a_pt = np.frombuffer(out_pt.data, dtype=np.float32).reshape(4, 10)
    a_std = np.frombuffer(out_std.data, dtype=np.float32).reshape(4, 10)
    a_iob = np.frombuffer(out_iob.data, dtype=np.float32).reshape(4, 10)
    assert float(np.max(np.abs(a_pt - a_std))) < 1e-4
    assert float(np.max(np.abs(a_std - a_iob))) < 1e-5

    # 3. Worker isolation: parent CUDA state unchanged when ORT CUDA runs in worker.
    cuda_init_before = torch.cuda.is_initialized()
    rt = RuntimeManager()
    rt.start()
    try:
        rt.load_model(spec_base)
        req = InferenceRequest(
            request_id="ort-cuda-wrk-1",
            model=spec_base.identity,
            tensor=TensorPayload(
                name="input",
                shape=(1, 3, 16, 16),
                dtype=TensorDType.FLOAT32,
                data=struct.pack("<768f", *([0.1] * 768)),
            ),
        )
        resp = rt.infer(req)
        assert resp.backend == "onnxruntime"
        assert resp.device == "cuda"
        assert resp.output.shape == (1, 10)
        assert torch.cuda.is_initialized() is cuda_init_before
        rt.unload_model(spec_base.identity)
    finally:
        rt.shutdown()
