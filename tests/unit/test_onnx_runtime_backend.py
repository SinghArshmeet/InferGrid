"""Deterministic Phase 9 tests for ONNX export, validation, ORT backend, and registry."""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import MagicMock

import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from backend.registry.contracts import ArtifactFormat  # noqa: E402
from backend.services.registry_adapter import (  # noqa: E402
    backend_for_artifact_format,
    select_deterministic_artifact,
)
from engine.backends.factory import create_backend, supported_backends  # noqa: E402
from engine.backends.onnxruntime import ONNXRuntimeBackend, _check_provider_placement  # noqa: E402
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
from engine.onnx import (  # noqa: E402
    export_pytorch_model_to_onnx,
    inspect_and_validate_onnx_artifact,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402


def _tiny_onnx_spec(
    onnx_path: Path,
    *,
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    sha256: str | None = None,
    opt_level: str = "all",
    io_binding: bool = False,
    version: str = "1.0.0",
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny-onnx", version=version),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=device,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=False,
            ),
            warmup_iterations=1,
            use_pretrained=False,
            seed=42,
            artifact_path=str(onnx_path),
            artifact_sha256=sha256,
            onnx_graph_opt_level=opt_level,
            onnx_enable_io_binding=io_binding,
        ),
        min_batch_size=1,
        max_batch_size=16,
    )


def test_onnxruntime_registered_and_format_mapping() -> None:
    assert BackendType.ONNXRUNTIME in supported_backends()
    be = create_backend(BackendType.ONNXRUNTIME)
    assert isinstance(be, ONNXRuntimeBackend)
    assert backend_for_artifact_format(ArtifactFormat.ONNX) is BackendType.ONNXRUNTIME
    assert backend_for_artifact_format(ArtifactFormat.PYTORCH_STATE_DICT) is BackendType.PYTORCH


def test_export_validate_and_numerical_parity_cpu(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny_conv.onnx"
    manifest = export_pytorch_model_to_onnx(
        "tiny_conv", onnx_path, use_pretrained=False, seed=42, opset_version=18
    )
    assert onnx_path.is_file()
    assert manifest.artifact_size_bytes > 0
    assert manifest.opset_version >= 17
    assert manifest.input_name == "input"
    assert manifest.output_name == "logits"
    assert manifest.input_shape[1:] == [3, 16, 16]
    assert manifest.output_shape[1:] == [10]
    assert (tmp_path / "tiny_conv.manifest.json").is_file()

    # Check dynamic batch sizes 1 and 4 against PyTorch CPU FP32 reference.
    pt_be = PyTorchBackend()
    pt_spec = ModelSpec(
        identity=ModelIdentity(model_id="tiny-pt", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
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
    pt_be.load(pt_spec)
    ort_be = ONNXRuntimeBackend()
    ort_be.load(_tiny_onnx_spec(onnx_path, sha256=manifest.artifact_sha256))
    assert "CPUExecutionProvider" in ort_be.active_providers
    assert ort_be.warmup(2) >= 0.0
    assert ort_be.health_check() is True

    # ORT memory usage must NOT fabricate PyTorch GPU allocator numbers.
    mem = ort_be.get_memory_usage()
    assert mem.gpu_allocated_mib is None
    assert mem.gpu_reserved_mib is None

    rng = np.random.default_rng(7)
    for bs in (1, 4):
        arr = rng.standard_normal((bs, 3, 16, 16), dtype=np.float32)
        payload = TensorPayload(
            name="input", shape=arr.shape, dtype=TensorDType.FLOAT32, data=arr.tobytes()
        )
        ort_be.validate(payload)
        pt_out, _ = pt_be.infer(payload, 1)
        ort_out, timing = ort_be.infer(payload, 1)
        assert timing.model_exec_ms >= 0.0
        pt_arr = np.frombuffer(pt_out.data, dtype=np.float32).reshape(bs, 10)
        ort_arr = np.frombuffer(ort_out.data, dtype=np.float32).reshape(bs, 10)
        max_err = float(np.max(np.abs(pt_arr - ort_arr)))
        assert max_err < 1e-4, f"Unexpected ORT vs PyTorch FP32 delta: {max_err}"

    ort_be.unload()
    assert ort_be.is_loaded is False
    pt_be.unload()


def test_invalid_artifacts_checksum_custom_op_and_external_data_traversal(
    tmp_path: Path,
) -> None:
    # 1. Malformed ONNX bytes
    bad = tmp_path / "corrupt.onnx"
    bad.write_bytes(b"not-a-valid-onnx-protobuf")
    with pytest.raises(EngineError) as exc_bad:
        inspect_and_validate_onnx_artifact(bad)
    assert exc_bad.value.code is EngineErrorCode.BACKEND_ERROR

    # 2. Checksum mismatch
    good = tmp_path / "tiny.onnx"
    export_pytorch_model_to_onnx("tiny_conv", good, use_pretrained=False, seed=42)
    with pytest.raises(EngineError) as exc_sha:
        inspect_and_validate_onnx_artifact(good, expected_sha256="0" * 64)
    assert "SHA-256" in exc_sha.value.message

    # 3. Untrusted custom operator domain rejected
    proto = onnx.load(str(good))
    custom = proto.opset_import.add()
    custom.domain = "com.untrusted.custom"
    custom.version = 1
    custom_path = tmp_path / "custom.onnx"
    onnx.save(proto, str(custom_path))
    with pytest.raises(EngineError) as exc_dom:
        inspect_and_validate_onnx_artifact(custom_path)
    assert exc_dom.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    # 4. External-data path traversal rejected before loading weights
    ext_proto = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["y"])],
            "g",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2])],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2])],
            initializer=[onnx.helper.make_tensor("w", onnx.TensorProto.FLOAT, [2], [1.0, 2.0])],
        )
    )
    init = ext_proto.graph.initializer[0]
    init.ClearField("float_data")
    init.data_location = onnx.TensorProto.EXTERNAL
    kv = init.external_data.add()
    kv.key = "location"
    kv.value = "../../etc/passwd"
    trav_path = tmp_path / "traversal.onnx"
    onnx.save(ext_proto, str(trav_path))
    with pytest.raises(EngineError) as exc_trav:
        inspect_and_validate_onnx_artifact(trav_path)
    assert exc_trav.value.code is EngineErrorCode.INVALID_INPUT


def test_provider_fallback_prevention_and_dtype_shape_errors(tmp_path: Path) -> None:
    onnx_path = tmp_path / "tiny.onnx"
    export_pytorch_model_to_onnx("tiny_conv", onnx_path, use_pretrained=False, seed=42)

    # CUDA requested but unavailable -> MUST refuse silent CPU fallback.
    with pytest.raises(EngineError) as exc_unavail:
        _check_provider_placement(
            requested_device=DeviceKind.CUDA,
            available_providers=["CPUExecutionProvider"],
            active_providers=["CPUExecutionProvider"],
        )
    assert exc_unavail.value.code is EngineErrorCode.UNSUPPORTED_DEVICE

    # CUDA available, session silently placed CPU first -> MUST reject.
    with pytest.raises(EngineError) as exc_fb:
        _check_provider_placement(
            requested_device=DeviceKind.CUDA,
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            active_providers=["CPUExecutionProvider"],
        )
    assert exc_fb.value.code is EngineErrorCode.UNSUPPORTED_DEVICE

    # CPU FP16 rejected cleanly.
    be = ONNXRuntimeBackend()
    with pytest.raises(EngineError) as exc_fp16:
        be.load(_tiny_onnx_spec(onnx_path, device=DeviceKind.CPU, precision=PrecisionKind.FP16))
    assert exc_fp16.value.code is EngineErrorCode.UNSUPPORTED_PRECISION

    # Wrong input dtype rejected cleanly.
    bad_dtype_spec = ModelSpec(
        identity=ModelIdentity(model_id="tiny-dt", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT16),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
            ),
            artifact_path=str(onnx_path),
        ),
    )
    with pytest.raises(EngineError) as exc_dt:
        be.load(bad_dtype_spec)
    assert exc_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE


def test_ort_oom_fault_injection_and_worker_coexistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_path = tmp_path / "tiny.onnx"
    export_pytorch_model_to_onnx("tiny_conv", onnx_path, use_pretrained=False, seed=42)

    # Inject ORT OOM during session.run() -> structured OUT_OF_MEMORY + retryable=True.
    be = ONNXRuntimeBackend()
    be.load(_tiny_onnx_spec(onnx_path))
    real_sess = be._session
    boom_sess = MagicMock()
    boom_sess.run.side_effect = RuntimeError(
        "BFCArena::AllocateRawInternal failed to allocate memory (CUDA out of memory)"
    )
    be._session = boom_sess
    payload = TensorPayload(
        name="input",
        shape=(1, 3, 16, 16),
        dtype=TensorDType.FLOAT32,
        data=struct.pack("<768f", *([0.1] * 768)),
    )
    with pytest.raises(EngineError) as exc_oom:
        be.infer(payload, 1)
    assert exc_oom.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert exc_oom.value.retryable is True
    assert be._oom_count == 1
    # Restore real session -> recovers cleanly!
    be._session = real_sess
    out, _ = be.infer(payload, 1)
    assert out.shape == (1, 10)
    be.unload()

    # Coexistence: PyTorch AND ONNX Runtime loaded simultaneously inside isolated worker!
    rt = RuntimeManager()
    rt.start()
    try:
        pt_spec = ModelSpec(
            identity=ModelIdentity(model_id="coexist-pt", version="1.0.0"),
            architecture="tiny_conv",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CPU,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                warmup_iterations=1,
                use_pretrained=False,
                seed=42,
            ),
            min_batch_size=1,
            max_batch_size=8,
        )
        ort_spec = _tiny_onnx_spec(onnx_path, version="1.0.0")
        rt.load_model(pt_spec)
        rt.load_model(ort_spec)
        r_pt = rt.infer(
            InferenceRequest(request_id="co-pt", model=pt_spec.identity, tensor=payload)
        )
        r_ort = rt.infer(
            InferenceRequest(request_id="co-ort", model=ort_spec.identity, tensor=payload)
        )
        assert r_pt.backend == "pytorch" and r_ort.backend == "onnxruntime"
        a_pt = np.frombuffer(r_pt.output.data, dtype=np.float32)
        a_ort = np.frombuffer(r_ort.output.data, dtype=np.float32)
        assert float(np.max(np.abs(a_pt - a_ort))) < 1e-4
        rt.unload_model(pt_spec.identity)
        rt.unload_model(ort_spec.identity)
    finally:
        rt.shutdown()


def test_registry_select_deterministic_artifact_rejects_mixed_ambiguity() -> None:
    from datetime import UTC, datetime
    from uuid import uuid4

    from backend.registry.contracts import (
        ArtifactRecord,
        ModelRecord,
        ModelVersionRecord,
        VersionStatus,
    )

    now = datetime.now(tz=UTC)
    mid, vid = uuid4(), uuid4()
    model = ModelRecord(
        id=mid,
        name="m",
        normalized_name="m-onnx",
        description="",
        task_type="classification",
        architecture="tiny_conv",
        created_at=now,
        updated_at=now,
    )
    ver = ModelVersionRecord(
        id=vid,
        model_id=mid,
        version="1.0.0",
        version_major=1,
        version_minor=0,
        version_patch=0,
        status=VersionStatus.READY,
        input_schema={"shape": [-1, 3, 16, 16], "dtype": "float32"},
        output_schema={"shape": [-1, 10], "dtype": "float32"},
        framework="onnx",
        model_metadata={},
        created_at=now,
    )
    a_pt = ArtifactRecord(
        id=uuid4(),
        model_version_id=vid,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        storage_backend="local",
        storage_key="k1",
        sha256_digest="1" * 64,
        size_bytes=100,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    a_onnx = ArtifactRecord(
        id=uuid4(),
        model_version_id=vid,
        artifact_format=ArtifactFormat.ONNX,
        storage_backend="local",
        storage_key="k2",
        sha256_digest="2" * 64,
        size_bytes=100,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    # Single ONNX artifact auto-selects when format=None.
    assert (
        select_deterministic_artifact([a_onnx], model=model, version=ver, artifact_format=None)
        == a_onnx
    )
    # Mixed PyTorch + ONNX with no explicit selector MUST reject ambiguity!
    with pytest.raises(Exception, match="Ambiguous"):
        select_deterministic_artifact(
            [a_pt, a_onnx], model=model, version=ver, artifact_format=None
        )
    # Explicit format selects cleanly.
    assert (
        select_deterministic_artifact(
            [a_pt, a_onnx], model=model, version=ver, artifact_format=ArtifactFormat.ONNX
        )
        == a_onnx
    )


def test_onnxruntime_evaluation_adapter_cpu_roundtrip(tmp_path: Path) -> None:
    from evaluation.adapters.onnxruntime import ONNXRuntimeEvaluationAdapter

    onnx_path = tmp_path / "tiny_eval.onnx"
    manifest = export_pytorch_model_to_onnx("tiny_conv", onnx_path, use_pretrained=False, seed=42)
    adapter = ONNXRuntimeEvaluationAdapter(
        model_name="tiny_conv",
        onnx_path=str(onnx_path),
        device="cpu",
        precision="fp32",
        artifact_sha256=manifest.artifact_sha256,
    )
    adapter.load()
    try:
        assert adapter.backend_name == "onnxruntime"
        assert adapter.device == "cpu"
        assert adapter.precision == "fp32"
        assert adapter.timing_method == "ort_session_run"
        assert adapter.model_load_time_s >= 0.0
        assert adapter.get_peak_memory_mib() == (None, None)
        batch = np.zeros((2, 3, 16, 16), dtype=np.float32)
        res = adapter.execute_batch(batch)
        assert res.logits.shape == (2, 10)
        assert res.model_only_ms >= 0.0
    finally:
        adapter.unload()


def test_onnx_cudnn_conv_algo_search_config_validation_and_ipc(tmp_path: Path) -> None:
    from engine.workers.protocol import model_spec_from_dict, model_spec_to_dict

    onnx_path = tmp_path / "dummy.onnx"
    onnx_path.write_bytes(b"placeholder")
    default_spec = _tiny_onnx_spec(onnx_path)
    assert default_spec.backend_config.onnx_cudnn_conv_algo_search == "EXHAUSTIVE"

    for valid in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
        cfg = BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            onnx_cudnn_conv_algo_search=valid,
        )
        assert cfg.onnx_cudnn_conv_algo_search == valid

    with pytest.raises(ValueError, match="onnx_cudnn_conv_algo_search"):
        BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            onnx_cudnn_conv_algo_search="INVALID_ALGO",
        )

    # Round-trip via IPC JSON codec + backward compatibility when field is absent.
    spec_def = ModelSpec(
        identity=default_spec.identity,
        architecture=default_spec.architecture,
        input_spec=default_spec.input_spec,
        output_spec=default_spec.output_spec,
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.EXPERIMENTAL,
            ),
            artifact_path=str(onnx_path),
            onnx_cudnn_conv_algo_search="DEFAULT",
        ),
    )
    wire = model_spec_to_dict(spec_def)
    assert wire["backend_config"]["onnx_cudnn_conv_algo_search"] == "DEFAULT"
    restored = model_spec_from_dict(wire)
    assert restored.backend_config.onnx_cudnn_conv_algo_search == "DEFAULT"
    del wire["backend_config"]["onnx_cudnn_conv_algo_search"]
    restored_compat = model_spec_from_dict(wire)
    assert restored_compat.backend_config.onnx_cudnn_conv_algo_search == "EXHAUSTIVE"


def test_worker_capabilities_backend_aware_no_pytorch_alloc_attribution() -> None:
    from engine.workers.process import _WorkerState

    state = _WorkerState()
    ort_caps = state.handle_get_hardware_capabilities(
        {"device_index": 0, "probe_cuda": False, "backend": "onnxruntime"}
    )["capabilities"]
    assert ort_caps["backend_version"] == str(ort.__version__)
    assert ort_caps["gpu_allocated_mib"] is None
    assert ort_caps["gpu_reserved_mib"] is None

    pt_caps = state.handle_get_hardware_capabilities(
        {"device_index": 0, "probe_cuda": False, "backend": "pytorch"}
    )["capabilities"]
    assert pt_caps["backend_version"] == str(torch.__version__)


@pytest.mark.asyncio
async def test_dynamic_batching_ineligible_batch_sizes_no_starvation() -> None:
    import asyncio

    from engine.batching.contracts import BatchingConfig
    from engine.batching.scheduler import DynamicBatchScheduler
    from engine.contracts.responses import InferenceResponse, InferenceTiming
    from engine.runtime.precision import (
        ArtifactBatchValidationSnapshot,
        format_execution_config_signature,
    )

    sha = "a" * 64
    dispatched_sizes: list[int] = []
    ort_sig = format_execution_config_signature(
        input_signature="(-1,3,16,16):float32",
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="EXHAUSTIVE",
    )

    async def _fake_exec(
        batch_req: InferenceRequest,
        batch_spec: ModelSpec,
        _timeout_s: float | None = None,
        **_kwargs: object,
    ) -> InferenceResponse:
        bs = int(batch_req.tensor.shape[0])
        dispatched_sizes.append(bs)
        out = np.zeros((bs, 10), dtype=np.float32)
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_spec.identity,
            backend="onnxruntime",
            device="cuda",
            precision=PrecisionKind.FP32,
            output=TensorPayload(
                name="logits",
                shape=(bs, 10),
                dtype=TensorDType.FLOAT32,
                data=out.tobytes(),
            ),
            timing=InferenceTiming(
                admission_timestamp_ns=1,
                queue_wait_ms=0.0,
                model_exec_ms=0.1,
                worker_total_ms=0.2,
                total_ms=0.3,
            ),
            batch_id=batch_req.request_id,
            batch_size=bs,
            is_batched=bs > 1,
        )

    # Case 1: BS=1,4,8 allowed, BS=2 explicitly failed -> splits two BS=1 requests without starving.
    snap_gap = ArtifactBatchValidationSnapshot(
        model_id="r50-ort",
        model_version="1.0.0",
        artifact_id="art-1",
        artifact_sha256=sha,
        backend="onnxruntime",
        backend_version="1.32.0",
        device_type="cuda",
        device_hardware_identity="RTX",
        precision="fp32",
        input_signature=ort_sig,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1, 4, 8}),
        failed_batch_sizes=frozenset({2}),
    )
    spec_gap = ModelSpec(
        identity=ModelIdentity(model_id="r50-ort", version="1.0.0"),
        architecture="resnet50",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.STANDARD,
                allow_tf32=False,
            ),
            artifact_sha256=sha,
        ),
        min_batch_size=1,
        max_batch_size=32,
        validation_snapshot=snap_gap,
    )
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=5.0,
        ),
        _fake_exec,
    )
    sched.start()
    try:
        raw1 = np.zeros((1, 3, 16, 16), dtype=np.float32).tobytes()
        pl1 = TensorPayload(
            name="input", shape=(1, 3, 16, 16), dtype=TensorDType.FLOAT32, data=raw1
        )
        r1, r2 = await asyncio.gather(
            sched.submit(
                InferenceRequest(request_id="g1", model=spec_gap.identity, tensor=pl1), spec_gap
            ),
            sched.submit(
                InferenceRequest(request_id="g2", model=spec_gap.identity, tensor=pl1), spec_gap
            ),
        )
        assert r1.batch_size == 1 and r2.batch_size == 1
        assert 2 not in dispatched_sizes
        assert dispatched_sizes == [1, 1]

        # Case 2: Exact ResNet-50 ORT CUDA EXHAUSTIVE snapshot: BS=1,2 failed, BS=4..32 passed.
        snap_r50 = ArtifactBatchValidationSnapshot(
            model_id="r50-ort",
            model_version="1.0.0",
            artifact_id="art-1",
            artifact_sha256=sha,
            backend="onnxruntime",
            backend_version="1.32.0",
            device_type="cuda",
            device_hardware_identity="RTX",
            precision="fp32",
            input_signature=ort_sig,
            policy_version="combined_v1",
            passed_batch_sizes=frozenset({4, 8, 16, 32}),
            failed_batch_sizes=frozenset({1, 2}),
        )
        spec_r50 = ModelSpec(
            identity=ModelIdentity(model_id="r50-ort", version="1.0.0"),
            architecture="resnet50",
            input_spec=spec_gap.input_spec,
            output_spec=spec_gap.output_spec,
            backend_config=spec_gap.backend_config,
            min_batch_size=1,
            max_batch_size=32,
            validation_snapshot=snap_r50,
        )
        dispatched_sizes.clear()
        with pytest.raises(EngineError) as exc_b1:
            await sched.submit(
                InferenceRequest(request_id="r1", model=spec_r50.identity, tensor=pl1), spec_r50
            )
        assert exc_b1.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
        raw2 = np.zeros((2, 3, 16, 16), dtype=np.float32).tobytes()
        pl2 = TensorPayload(
            name="input", shape=(2, 3, 16, 16), dtype=TensorDType.FLOAT32, data=raw2
        )
        with pytest.raises(EngineError) as exc_b2:
            await sched.submit(
                InferenceRequest(request_id="r2", model=spec_r50.identity, tensor=pl2), spec_r50
            )
        assert exc_b2.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
        assert dispatched_sizes == []
        # BS=4 IS eligible and executes normally.
        raw4 = np.zeros((4, 3, 16, 16), dtype=np.float32).tobytes()
        pl4 = TensorPayload(
            name="input", shape=(4, 3, 16, 16), dtype=TensorDType.FLOAT32, data=raw4
        )
        r4 = await sched.submit(
            InferenceRequest(request_id="r4", model=spec_r50.identity, tensor=pl4), spec_r50
        )
        assert r4.batch_size == 4
        assert dispatched_sizes == [4]
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_controller_refresh_validation_snapshot_preserves_onnx_backend() -> None:
    from datetime import UTC, datetime
    from unittest.mock import AsyncMock, patch
    from uuid import uuid4

    from backend.deployments.contracts import DeploymentRecord, DeploymentState
    from backend.deployments.controller import DeploymentController
    from backend.deployments.routing import DeploymentRouter
    from backend.registry.contracts import (
        ArtifactRecord,
        ModelRecord,
        ModelVersionRecord,
        ValidationEvidenceRecord,
        ValidationOutcome,
        VersionStatus,
    )
    from backend.services.inference import InferenceGatewayService

    now = datetime.now(tz=UTC)
    mid, vid, aid, did = uuid4(), uuid4(), uuid4(), uuid4()
    sha = "b" * 64
    dep = DeploymentRecord(
        id=did,
        model_id=mid,
        model_version_id=vid,
        artifact_id=aid,
        artifact_sha256=sha,
        backend="onnxruntime",
        backend_version="1.32.0",
        device_type="cuda",
        device_identity="RTX",
        precision="fp32",
        validated_batch_sizes=(4, 8),
        validation_policy_version="combined_v1",
        max_batch_size=32,
        deployment_config={},
        runtime_instance_key=f"m:1.0.0#{did}",
        desired_state=DeploymentState.ACTIVE,
        observed_state=DeploymentState.ACTIVE,
        generation=1,
        created_by_user_id=None,
        created_by_actor="admin",
        previous_deployment_id=None,
        created_at=now,
        updated_at=now,
        activated_at=now,
        last_health_check_at=None,
        failure_code=None,
        failure_reason=None,
        retry_count=0,
    )
    model = ModelRecord(
        id=mid,
        name="m",
        normalized_name="m",
        description="",
        task_type="classification",
        architecture="resnet50",
        created_at=now,
        updated_at=now,
    )
    ver = ModelVersionRecord(
        id=vid,
        model_id=mid,
        version="1.0.0",
        version_major=1,
        version_minor=0,
        version_patch=0,
        status=VersionStatus.READY,
        input_schema={"shape": [-1, 3, 224, 224], "dtype": "float32"},
        output_schema={"shape": [-1, 1000], "dtype": "float32"},
        framework="onnx",
        model_metadata={},
        created_at=now,
    )
    art = ArtifactRecord(
        id=aid,
        model_version_id=vid,
        artifact_format=ArtifactFormat.ONNX,
        storage_backend="local",
        storage_key="k",
        sha256_digest=sha,
        size_bytes=100,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    from engine.runtime.precision import format_execution_config_signature

    ort_r50_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="EXHAUSTIVE",
    )
    ev = [
        ValidationEvidenceRecord(
            id=uuid4(),
            artifact_id=aid,
            artifact_digest=sha,
            backend="onnxruntime",
            backend_version="1.32.0",
            device_type="cuda",
            device_hardware_identity="RTX",
            precision="fp32",
            batch_size=4,
            input_signature=ort_r50_sig,
            validation_policy_version="combined_v1",
            numerical_metrics={},
            validation_status=ValidationOutcome.VALIDATED_PASS,
            created_at=now,
        ),
        ValidationEvidenceRecord(
            id=uuid4(),
            artifact_id=aid,
            artifact_digest=sha,
            backend="onnxruntime",
            backend_version="1.32.0",
            device_type="cuda",
            device_hardware_identity="RTX",
            precision="fp32",
            batch_size=1,
            input_signature=ort_r50_sig,
            validation_policy_version="combined_v1",
            numerical_metrics={},
            validation_status=ValidationOutcome.VALIDATED_FAIL,
            created_at=now,
        ),
    ]

    gateway = MagicMock(spec=InferenceGatewayService)
    captured = {}

    def _capture(
        name: str, version: str, snapshot: object, *, instance_id: str | None = None
    ) -> None:
        captured["snapshot"] = snapshot

    gateway.update_validation_snapshot.side_effect = _capture
    ctrl = DeploymentController(
        session_factory=MagicMock(),
        store=MagicMock(),
        gateway=gateway,
        router=DeploymentRouter(),
    )

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_scope(_sf: object):
        yield MagicMock()

    with (
        patch("backend.deployments.controller.session_scope", _fake_scope),
        patch("backend.deployments.controller.DeploymentRepository") as mock_dep_repo,
        patch("backend.deployments.controller.ModelRegistryService") as mock_reg_cls,
    ):
        mock_dep_repo.return_value.get_deployment = AsyncMock(return_value=dep)
        reg = mock_reg_cls.return_value
        reg.get_model_by_id = AsyncMock(return_value=model)
        reg.list_versions = AsyncMock(return_value=[ver])
        reg.list_artifacts_for_version = AsyncMock(return_value=[art])
        reg.list_validation_records_for_version = AsyncMock(return_value=ev)

        ok = await ctrl.refresh_validation_snapshot(deployment_id=did)

    assert ok is True
    snap = captured["snapshot"]
    assert snap.backend == "onnxruntime"
    assert snap.input_signature == ort_r50_sig
    assert snap.passed_batch_sizes == frozenset({4})
    assert snap.failed_batch_sizes == frozenset({1})


def test_ort_graph_assignment_and_runtime_provider_fallback_guards(tmp_path: Path) -> None:
    """Phase 9.2: reject CPU compute partitioning, runtime EP switch, and unhealthy state."""
    from types import SimpleNamespace

    from engine.backends.onnxruntime import _check_graph_assignment_no_cpu_compute

    # Legitimate metadata/shape ops on CPU are permitted.
    ok_assign = [
        SimpleNamespace(
            ep_name="CUDAExecutionProvider",
            get_nodes=lambda: [SimpleNamespace(op_type="Conv", name="c1")],
        ),
        SimpleNamespace(
            ep_name="CPUExecutionProvider",
            get_nodes=lambda: [
                SimpleNamespace(op_type="Shape", name="s1"),
                SimpleNamespace(op_type="Constant", name="k1"),
                SimpleNamespace(op_type="ConstantOfShape", name="cs1"),
                SimpleNamespace(op_type="Identity", name="id1"),
            ],
        ),
    ]
    _check_graph_assignment_no_cpu_compute(ok_assign)

    # Unexpected compute operator partitioned onto CPU MUST raise UNSUPPORTED_DEVICE.
    bad_assign = [
        SimpleNamespace(
            ep_name="CPUExecutionProvider",
            get_nodes=lambda: [SimpleNamespace(op_type="Conv", name="/layer1/Conv")],
        )
    ]
    with pytest.raises(EngineError) as exc_part:
        _check_graph_assignment_no_cpu_compute(bad_assign)
    assert exc_part.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    assert "Conv" in exc_part.value.message

    onnx_path = tmp_path / "tiny_rt_fb.onnx"
    export_pytorch_model_to_onnx("tiny_conv", onnx_path, use_pretrained=False, seed=42)
    payload = TensorPayload(
        name="input",
        shape=(1, 3, 16, 16),
        dtype=TensorDType.FLOAT32,
        data=struct.pack("<768f", *([0.1] * 768)),
    )

    def _retarget_cuda(be: ONNXRuntimeBackend) -> None:
        assert be._spec is not None
        be._spec = ModelSpec(
            identity=be._spec.identity,
            architecture=be._spec.architecture,
            input_spec=be._spec.input_spec,
            output_spec=be._spec.output_spec,
            backend_config=BackendConfig(
                backend=BackendType.ONNXRUNTIME,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(
                    requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
                ),
                artifact_path=str(onnx_path),
            ),
        )

    # 1. Provider switched away from CUDAExecutionProvider before execution.
    be = ONNXRuntimeBackend()
    be.load(_tiny_onnx_spec(onnx_path, device=DeviceKind.CPU))
    _retarget_cuda(be)
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["CPUExecutionProvider"]
    be._session = fake_sess
    with pytest.raises(EngineError) as exc_sw:
        be.infer(payload, 1)
    assert exc_sw.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    assert be.health_check() is False
    # Subsequent calls stay fail-closed until unloaded/reloaded.
    with pytest.raises(EngineError) as exc_unhealthy:
        be.infer(payload, 1)
    assert exc_unhealthy.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    be.unload()

    # 2. Execution-time CUDA/EP failure marks backend unhealthy.
    be.load(_tiny_onnx_spec(onnx_path, device=DeviceKind.CPU))
    _retarget_cuda(be)
    boom_ep = MagicMock()
    boom_ep.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    boom_ep.run.side_effect = RuntimeError("CUDA execution provider internal failure")
    be._session = boom_ep
    with pytest.raises(EngineError) as exc_ep:
        be.infer(payload, 1)
    assert exc_ep.value.code is EngineErrorCode.BACKEND_ERROR
    assert be.health_check() is False
    be.unload()


def test_execution_config_evidence_identity_isolation() -> None:
    """Phase 9.2: DEFAULT evidence cannot authorize EXHAUSTIVE/HEURISTIC; legacy ORT fails safe."""
    from backend.deployments.contracts import DeploymentConfig
    from engine.runtime.precision import (
        ArtifactBatchValidationSnapshot,
        enforce_artifact_batch_eligibility,
        format_execution_config_signature,
    )

    sha = "c" * 64
    base_sig = "(-1,3,224,224):float32"

    # PyTorch signature remains unchanged so legacy PyTorch evidence stays valid.
    pt_sig = format_execution_config_signature(
        input_signature=base_sig, backend="pytorch", device_type="cuda", allow_tf32=False
    )
    assert pt_sig == base_sig
    pt_snap = ArtifactBatchValidationSnapshot(
        model_id="r50",
        model_version="1.0.0",
        artifact_id="a1",
        artifact_sha256=sha,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="RTX",
        precision="fp32",
        input_signature=base_sig,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1}),
    )
    enforce_artifact_batch_eligibility(
        snapshot=pt_snap,
        architecture="resnet50",
        model_id="r50",
        model_version="1.0.0",
        artifact_sha256=sha,
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        batch_size=1,
        execution_mode=ExecutionMode.STANDARD,
        expected_input_signature=pt_sig,
        expected_backend="pytorch",
    )

    # ORT signatures bind TF32, graph opt level, cuDNN algo search, and I/O binding.
    sig_default = format_execution_config_signature(
        input_signature=base_sig,
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="DEFAULT",
    )
    sig_exh = format_execution_config_signature(
        input_signature=base_sig,
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="EXHAUSTIVE",
    )
    sig_heu = format_execution_config_signature(
        input_signature=base_sig,
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="HEURISTIC",
    )
    sig_tf32 = format_execution_config_signature(
        input_signature=base_sig,
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=True,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=False,
        onnx_cudnn_conv_algo_search="DEFAULT",
    )
    assert len({sig_default, sig_exh, sig_heu, sig_tf32, base_sig}) == 5

    # DEFAULT passing snapshot authorizes DEFAULT, MUST NOT authorize EXHAUSTIVE/HEURISTIC/TF32.
    snap_default = ArtifactBatchValidationSnapshot(
        model_id="r50-ort",
        model_version="1.0.0",
        artifact_id="a2",
        artifact_sha256=sha,
        backend="onnxruntime",
        backend_version="1.32.0",
        device_type="cuda",
        device_hardware_identity="RTX",
        precision="fp32",
        input_signature=sig_default,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1, 2, 4}),
    )
    enforce_artifact_batch_eligibility(
        snapshot=snap_default,
        architecture="resnet50",
        model_id="r50-ort",
        model_version="1.0.0",
        artifact_sha256=sha,
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        batch_size=1,
        execution_mode=ExecutionMode.STANDARD,
        expected_input_signature=sig_default,
        expected_backend="onnxruntime",
    )
    for other_sig in (sig_exh, sig_heu, sig_tf32):
        with pytest.raises(EngineError) as exc_cfg:
            enforce_artifact_batch_eligibility(
                snapshot=snap_default,
                architecture="resnet50",
                model_id="r50-ort",
                model_version="1.0.0",
                artifact_sha256=sha,
                device=DeviceKind.CUDA,
                precision=PrecisionKind.FP32,
                batch_size=1,
                execution_mode=ExecutionMode.STANDARD,
                expected_input_signature=other_sig,
                expected_backend="onnxruntime",
            )
        assert exc_cfg.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED

    # Legacy ORT evidence lacking execution-config identity MUST fail safely.
    snap_legacy_ort = ArtifactBatchValidationSnapshot(
        model_id="r50-ort",
        model_version="1.0.0",
        artifact_id="a2",
        artifact_sha256=sha,
        backend="onnxruntime",
        backend_version="1.32.0",
        device_type="cuda",
        device_hardware_identity="RTX",
        precision="fp32",
        input_signature=base_sig,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1, 2, 4}),
    )
    with pytest.raises(EngineError) as exc_leg:
        enforce_artifact_batch_eligibility(
            snapshot=snap_legacy_ort,
            architecture="resnet50",
            model_id="r50-ort",
            model_version="1.0.0",
            artifact_sha256=sha,
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
            expected_input_signature=sig_default,
            expected_backend="onnxruntime",
        )
    assert exc_leg.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED

    # DeploymentConfig round-trips and validates ONNX execution settings.
    dc = DeploymentConfig.from_dict(
        {
            "allow_tf32": False,
            "onnx_graph_opt_level": "extended",
            "onnx_enable_io_binding": True,
            "onnx_cudnn_conv_algo_search": "DEFAULT",
        }
    )
    assert dc.to_dict()["onnx_cudnn_conv_algo_search"] == "DEFAULT"
    with pytest.raises(ValueError, match="onnx_cudnn_conv_algo_search"):
        DeploymentConfig.from_dict({"onnx_cudnn_conv_algo_search": "BAD"})
