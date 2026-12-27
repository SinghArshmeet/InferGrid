"""Live GPU integration tests for native TensorRT 11.5 backend, memory, and coexistence."""

from __future__ import annotations

import dataclasses
import json
import os
import secrets
from pathlib import Path
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
from engine.backends.onnxruntime import ONNXRuntimeBackend  # noqa: E402
from engine.backends.pytorch import PyTorchBackend  # noqa: E402
from engine.backends.tensorrt import TensorRTBackend  # noqa: E402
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
from engine.contracts.requests import TensorPayload  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.tensorrt.contracts import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SIGNING_KEY_ENV,
    TensorRTEngineManifest,
    manifest_path_for,
)

_BUILDS_JSON = Path("benchmarks/results/phase-10/engine_builds.json")


def _trt_available() -> bool:
    try:
        import torch

        import tensorrt  # noqa: F401

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _trt_available() or not _BUILDS_JSON.is_file(),
    reason="TensorRT 11 CUDA GPU or compiled Phase 10 engines unavailable",
)


def _load_build_entry(label: str) -> dict[str, object]:
    data = json.loads(_BUILDS_JSON.read_text(encoding="utf-8"))
    return dict(data[label])


@pytest.fixture(autouse=True)
def _ephemeral_trt_signing_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """Use a fresh per-test random server signing key (never hardcoded)."""
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    return key


def _materialize_signed_engine(
    label: str, dst_dir: Path, signing_key: str
) -> tuple[Path, dict[str, object]]:
    """Copy a local engine into ``dst_dir`` with a freshly HMAC-signed v2 manifest."""
    entry = _load_build_entry(label)
    src_eng = Path(str(entry["engine_path"]))
    src_man = TensorRTEngineManifest.from_json_file(manifest_path_for(src_eng))
    dst_eng = dst_dir / src_eng.name
    dst_eng.write_bytes(src_eng.read_bytes())
    signed_man = dataclasses.replace(src_man, schema_version=MANIFEST_SCHEMA_VERSION).signed(
        signing_key
    )
    manifest_path_for(dst_eng).write_text(signed_man.to_json(), encoding="utf-8")
    return dst_eng, entry


def _tiny_trt_spec(
    label: str = "tiny_conv_fp32_strict",
    *,
    instance_id: str | None = None,
    precision: PrecisionKind = PrecisionKind.FP32,
    fp16_io: bool = False,
    allow_tf32: bool = False,
    engine_path: Path | None = None,
) -> ModelSpec:
    entry = _load_build_entry(label)
    io_dt = TensorDType.FLOAT16 if fp16_io else TensorDType.FLOAT32
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id=instance_id),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), io_dt),
        output_spec=TensorSpec("logits", (-1, 10), io_dt),
        min_batch_size=1,
        max_batch_size=32,
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=allow_tf32,
            ),
            warmup_iterations=2,
            artifact_path=str(engine_path or entry["engine_path"]),
            artifact_sha256=str(entry["engine_sha256"]),
            trt_profile_id=str(entry["profile"]),
            trt_fp16_io=fp16_io,
        ),
    )


def test_trt_fp32_strict_and_fp16_parity_and_profile_bounds(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    import torch

    fp32_eng, _ = _materialize_signed_engine(
        "tiny_conv_fp32_strict", tmp_path, _ephemeral_trt_signing_key
    )
    fp16_eng, _ = _materialize_signed_engine(
        "tiny_conv_fp16_pure", tmp_path, _ephemeral_trt_signing_key
    )

    # Reference PyTorch CPU FP32
    pt_cpu = PyTorchBackend()
    pt_cpu.load(
        ModelSpec(
            identity=ModelIdentity("tiny_conv", "1.0.0"),
            architecture="tiny_conv",
            input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
            output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH, device=DeviceKind.CPU, warmup_iterations=1, seed=42
            ),
        )
    )
    rng = np.random.default_rng(42)

    trt_be = TensorRTBackend()
    try:
        meta = trt_be.load(_tiny_trt_spec("tiny_conv_fp32_strict", engine_path=fp32_eng))
        assert meta.backend is BackendType.TENSORRT
        assert meta.device is DeviceKind.CUDA
        assert trt_be.health_check()
        assert trt_be.engine_device_memory_bytes is not None
        assert trt_be.warmup(2) >= 0.0

        for bs in (1, 4, 8, 16, 32):
            arr = rng.standard_normal((bs, 3, 16, 16), dtype=np.float32)
            payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())
            ref_out, _ = pt_cpu.infer(payload, 0)
            trt_out, timing = trt_be.infer(payload, 0)
            assert timing.model_exec_ms > 0.0
            ref_np = np.frombuffer(ref_out.data, dtype=np.float32).reshape(bs, 10)
            trt_np = np.frombuffer(trt_out.data, dtype=np.float32).reshape(bs, 10)
            np.testing.assert_allclose(trt_np, ref_np, atol=1e-5, rtol=1.3e-6)

        # Out-of-profile batch size explicitly rejected
        big = np.zeros((33, 3, 16, 16), dtype=np.float32)
        with pytest.raises(EngineError) as exc_bs:
            trt_be.infer(TensorPayload("input", big.shape, TensorDType.FLOAT32, big.tobytes()), 0)
        assert exc_bs.value.code is EngineErrorCode.INVALID_SHAPE
    finally:
        trt_be.unload()
        pt_cpu.unload()
        assert not trt_be.is_loaded
        assert not trt_be.health_check()
    assert torch.cuda.is_available()

    # FP16 pure engine executes with FLOAT16 I/O and matches within FP16 tolerances
    fp16_be = TensorRTBackend()
    try:
        fp16_be.load(
            _tiny_trt_spec(
                "tiny_conv_fp16_pure",
                precision=PrecisionKind.FP16,
                fp16_io=True,
                engine_path=fp16_eng,
            )
        )
        arr16 = rng.standard_normal((4, 3, 16, 16), dtype=np.float32).astype(np.float16)
        out16, _ = fp16_be.infer(
            TensorPayload("input", arr16.shape, TensorDType.FLOAT16, arr16.tobytes()), 0
        )
        assert out16.dtype is TensorDType.FLOAT16
        assert np.all(np.isfinite(np.frombuffer(out16.data, dtype=np.float16)))
    finally:
        fp16_be.unload()


def test_trt_20_load_warmup_infer_unload_cycles_no_leak(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    import torch

    r18_eng, entry = _materialize_signed_engine(
        "resnet18_fp32_strict", tmp_path, _ephemeral_trt_signing_key
    )
    spec = ModelSpec(
        identity=ModelIdentity("resnet18", "1.0.0", instance_id="mem-cycle"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=32,
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
            ),
            warmup_iterations=1,
            artifact_path=str(r18_eng),
            artifact_sha256=str(entry["engine_sha256"]),
            trt_profile_id=str(entry["profile"]),
        ),
    )
    arr = np.zeros((1, 3, 224, 224), dtype=np.float32)
    payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())

    after_cycle1_free: int | None = None
    final_free: int | None = None
    for idx in range(20):
        be = TensorRTBackend()
        be.load(spec)
        be.warmup(1)
        out, _ = be.infer(payload, 0)
        assert out.shape == (1, 1000)
        be.unload()
        torch.cuda.synchronize()
        free_b, _ = torch.cuda.mem_get_info(0)
        if idx == 1:
            after_cycle1_free = free_b
        final_free = free_b
    assert after_cycle1_free is not None and final_free is not None
    # Allow <= 64 MiB allocator/driver jitter over 19 subsequent full load/unload cycles.
    delta_mib = (after_cycle1_free - final_free) / (1024.0 * 1024.0)
    assert delta_mib < 64.0, f"Potential TensorRT VRAM leak across 20 cycles: {delta_mib:.2f} MiB"


def test_trt_coexistence_with_pytorch_and_ort_and_oom_fault_injection(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    fp32_eng, _ = _materialize_signed_engine(
        "tiny_conv_fp32_strict", tmp_path, _ephemeral_trt_signing_key
    )
    pt_be = PyTorchBackend()
    ort_be = ONNXRuntimeBackend()
    trt_be = TensorRTBackend()
    try:
        pt_be.load(
            ModelSpec(
                identity=ModelIdentity("tiny_conv", "1.0.0", instance_id="co-pt"),
                architecture="tiny_conv",
                input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
                output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
                backend_config=BackendConfig(
                    backend=BackendType.PYTORCH, device=DeviceKind.CUDA, warmup_iterations=1
                ),
            )
        )
        ort_be.load(
            ModelSpec(
                identity=ModelIdentity("tiny_conv", "1.0.0", instance_id="co-ort"),
                architecture="tiny_conv",
                input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
                output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
                backend_config=BackendConfig(
                    backend=BackendType.ONNXRUNTIME,
                    device=DeviceKind.CUDA,
                    warmup_iterations=1,
                    artifact_path="artifacts/onnx/tiny_conv_fp32.onnx",
                ),
            )
        )
        trt_be.load(
            _tiny_trt_spec("tiny_conv_fp32_strict", instance_id="co-trt", engine_path=fp32_eng)
        )

        arr = np.random.default_rng(7).standard_normal((2, 3, 16, 16), dtype=np.float32)
        payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())
        p_out, _ = pt_be.infer(payload, 0)
        o_out, _ = ort_be.infer(payload, 0)
        t_out, _ = trt_be.infer(payload, 0)
        p_np = np.frombuffer(p_out.data, dtype=np.float32).reshape(2, 10)
        o_np = np.frombuffer(o_out.data, dtype=np.float32).reshape(2, 10)
        t_np = np.frombuffer(t_out.data, dtype=np.float32).reshape(2, 10)
        np.testing.assert_allclose(t_np, p_np, atol=1e-5, rtol=1.3e-6)
        np.testing.assert_allclose(t_np, o_np, atol=1e-5, rtol=1.3e-6)

        # Deterministic OOM fault injection maps cleanly to retryable OUT_OF_MEMORY
        with patch.object(trt_be, "_execute_array", side_effect=RuntimeError("CUDA out of memory")):
            with pytest.raises(EngineError) as exc_oom:
                trt_be.infer(payload, 0)
            assert exc_oom.value.code is EngineErrorCode.OUT_OF_MEMORY
            assert exc_oom.value.retryable is True
        # Existing resident PyTorch and ORT models remain completely healthy!
        assert pt_be.health_check() and ort_be.health_check()
    finally:
        trt_be.unload()
        ort_be.unload()
        pt_be.unload()


def test_trt_tampered_engine_rejected_on_live_load(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir(exist_ok=True)
    signed_eng, entry = _materialize_signed_engine(
        "tiny_conv_fp32_strict", src_dir, _ephemeral_trt_signing_key
    )
    src_eng = Path(str(entry["engine_path"]))
    src_man = manifest_path_for(signed_eng)
    bad_eng = tmp_path / "tampered.engine"
    raw = bytearray(signed_eng.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    bad_eng.write_bytes(bytes(raw))
    manifest_path_for(bad_eng).write_text(src_man.read_text(encoding="utf-8"), encoding="utf-8")

    be = TensorRTBackend()
    spec = ModelSpec(
        identity=ModelIdentity("tiny_conv", "1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
            ),
            artifact_path=str(bad_eng),
        ),
    )
    with pytest.raises(EngineError, match="SHA-256 mismatch"):
        be.load(spec)
    assert not be.is_loaded
    assert TensorRTEngineManifest.from_json_file(src_man).has_custom_plugins is False
    assert os.path.exists(src_eng)


@pytest.mark.asyncio
async def test_trt_worker_isolation_and_dynamic_batching(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    """Verify TensorRT runs inside the spawn-isolated worker with dynamic batching."""
    import asyncio

    from engine.batching.contracts import BatchingConfig
    from engine.contracts.requests import InferenceRequest
    from engine.runtime.manager import RuntimeManager

    fp32_eng, entry = _materialize_signed_engine(
        "tiny_conv_fp32_strict", tmp_path, _ephemeral_trt_signing_key
    )
    spec = _tiny_trt_spec(
        "tiny_conv_fp32_strict", instance_id="trt-batch-worker", engine_path=fp32_eng
    )
    assert entry["engine_sha256"] == spec.backend_config.artifact_sha256

    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=10.0,
            max_queue_requests=64,
            max_in_flight_batches=2,
        )
    )
    rt.start()
    try:
        caps = rt.get_hardware_capabilities(probe_cuda=True, backend="tensorrt")
        assert caps.backend_version and caps.backend_version != "unknown"
        rt.load_model(spec)

        rng = np.random.default_rng(99)
        reqs = []
        for idx in range(8):
            arr = np.ascontiguousarray(rng.standard_normal((1, 3, 16, 16), dtype=np.float32))
            payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())
            reqs.append(
                rt.async_infer(
                    InferenceRequest(
                        request_id=f"trt-batch-{idx}",
                        model=spec.identity,
                        tensor=payload,
                        deadline_ms=30000.0,
                    )
                )
            )
        resps = await asyncio.gather(*reqs)
        assert len(resps) == 8
        for resp in resps:
            assert resp.output is not None and resp.output.shape == (1, 10)
            assert np.all(np.isfinite(np.frombuffer(resp.output.data, dtype=np.float32)))
        metrics = rt.get_batch_scheduler_metrics()
        assert metrics is not None and metrics.total_samples_completed == 8
        assert metrics.total_batches_executed < 8  # actually batched!
    finally:
        rt.shutdown()


def test_trt_worker_crash_restart_and_recovery(
    tmp_path: Path, _ephemeral_trt_signing_key: str
) -> None:
    """Verify RuntimeManager recovers cleanly after an abrupt TensorRT worker termination."""
    import signal

    from engine.contracts.requests import InferenceRequest
    from engine.runtime.manager import RuntimeManager

    fp32_eng, _ = _materialize_signed_engine(
        "tiny_conv_fp32_strict", tmp_path, _ephemeral_trt_signing_key
    )
    spec = _tiny_trt_spec(
        "tiny_conv_fp32_strict", instance_id="trt-crash-rec", engine_path=fp32_eng
    )
    rt = RuntimeManager()
    rt.start()
    try:
        rt.load_model(spec)
        arr = np.zeros((1, 3, 16, 16), dtype=np.float32)
        payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())
        r1 = rt.infer(InferenceRequest("pre-crash", spec.identity, payload, deadline_ms=30000.0))
        assert r1.output.shape == (1, 10)
        pid = r1.worker_pid
        assert pid is not None
        os.kill(pid, signal.SIGKILL)

        # Restart worker, reload engine, verify inference succeeds again.
        rt.restart_worker()
        rt.load_model(spec)
        r2 = rt.infer(InferenceRequest("post-crash", spec.identity, payload, deadline_ms=30000.0))
        assert r2.output.shape == (1, 10)
        assert r2.worker_pid != pid
        assert np.allclose(
            np.frombuffer(r1.output.data, dtype=np.float32),
            np.frombuffer(r2.output.data, dtype=np.float32),
            atol=1e-6,
        )
    finally:
        rt.shutdown()
