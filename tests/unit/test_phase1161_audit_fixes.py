"""Phase 11.6.1 deterministic regression tests for overnight audit corrections.

Covers:
  1. provenance.py normalization propagation + legacy unnormalized signature rejection
  2. Exact 41.594 MiB persistent native CUDA workspace accounting & synthetic budget rejection
  3. ClientDisconnect handling in read_exact_binary_body() (HTTP 499, no traceback)
  4. Fresh-subprocess CUDA isolation proof (FastAPI parent remains CUDA-uninitialized)
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from backend.api.binary_protocol import read_exact_binary_body
from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.provenance import build_engine_model_spec
from engine.batching.contracts import BatchCompatibilityKey
from engine.contracts.configuration import (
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
from engine.contracts.native_exec import (
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
    estimate_native_workspace_bytes,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import MemoryManagementConfig, RuntimeManager
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
    format_execution_config_signature,
)
from fastapi import HTTPException
from starlette.requests import ClientDisconnect


def _make_reg_fixtures(
    model_metadata: dict[str, object],
) -> tuple[
    ModelRecord,
    ModelVersionRecord,
    ArtifactRecord,
    ValidationEvidenceRecord,
]:
    now = datetime.now(tz=UTC)
    mid, vid, aid = uuid4(), uuid4(), uuid4()
    sha = "b" * 64
    model = ModelRecord(
        id=mid,
        name="r18-norm-test",
        normalized_name="r18-norm-test",
        description="test",
        task_type="image_classification",
        architecture="resnet18",
        owner_user_id=uuid4(),
        visibility="private",
        created_at=now,
        updated_at=now,
        archived_at=None,
    )
    ver = ModelVersionRecord(
        id=vid,
        model_id=mid,
        version="1.0.0",
        version_major=1,
        version_minor=0,
        version_patch=0,
        framework="pytorch",
        input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
        model_metadata=dict(model_metadata),
        status=VersionStatus.READY,
        created_at=now,
        archived_at=None,
    )
    art = ArtifactRecord(
        id=aid,
        model_version_id=vid,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        storage_backend="local",
        storage_key="k",
        sha256_digest=sha,
        size_bytes=64,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    ev = ValidationEvidenceRecord(
        id=uuid4(),
        artifact_id=aid,
        artifact_digest=sha,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="cuda:0",
        precision="fp32",
        batch_size=1,
        input_signature="(-1,3,224,224):float32",
        validation_policy_version="combined_v1",
        numerical_metrics={},
        validation_status=ValidationOutcome.VALIDATED_PASS,
        created_at=now,
    )
    return model, ver, art, ev


@pytest.mark.unit
def test_provenance_normalization_propagation_and_signature_isolation() -> None:
    """Verify metadata propagation & legacy unnormalized evidence rejection."""
    model, ver_norm, art, ev_legacy = _make_reg_fixtures(
        {
            "normalize_input": True,
            "input_mean": list(IMAGENET_DEFAULT_MEAN),
            "input_std": list(IMAGENET_DEFAULT_STD),
        }
    )
    spec_norm = build_engine_model_spec(
        model=model,
        version=ver_norm,
        artifact=art,
        evidence=ev_legacy,
        device=DeviceKind.CUDA,
    )
    assert spec_norm.normalize_input is True
    assert spec_norm.input_mean == IMAGENET_DEFAULT_MEAN
    assert spec_norm.input_std == IMAGENET_DEFAULT_STD

    m_raw, ver_raw, art_raw, ev_raw = _make_reg_fixtures({})
    spec_raw = build_engine_model_spec(
        model=m_raw,
        version=ver_raw,
        artifact=art_raw,
        evidence=ev_raw,
        device=DeviceKind.CUDA,
    )
    assert spec_raw.normalize_input is False
    assert spec_raw.input_mean == () and spec_raw.input_std == ()

    # Signature keeps unnormalized byte-identical, isolates normalized deployments!
    sig_legacy = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="pytorch",
        device_type="cuda",
        normalize_input=False,
    )
    sig_norm = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="pytorch",
        device_type="cuda",
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    )
    assert sig_legacy == "(-1,3,224,224):float32"
    assert sig_norm != sig_legacy and "|norm=" in sig_norm
    assert len(sig_norm) <= 128

    legacy_snap = ArtifactBatchValidationSnapshot(
        model_id="r18-norm-test",
        model_version="1.0.0",
        artifact_id=str(art.id),
        artifact_sha256=art.sha256_digest,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="cuda:0",
        precision="fp32",
        input_signature=sig_legacy,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1}),
    )
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=legacy_snap,
            architecture="resnet18",
            model_id="r18-norm-test",
            model_version="1.0.0",
            artifact_sha256=art.sha256_digest,
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
            expected_input_signature=sig_norm,
            expected_backend="pytorch",
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_exact_native_gpu_memory_accounting_and_synthetic_budget_gate() -> None:
    """Verify exact 41.594 MiB accounting, persistence across requests, and no double counting."""
    comb = NativeExecutionConfig(
        mode=NativeAccelerationMode.COMBINED,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=5,
    )
    # PyTorch BS=1 with max_batch_size=32 allocates full BS=32 + alloc_k=16 immediately!
    pt_b = estimate_native_workspace_bytes(
        native_exec=comb,
        batch_size=1,
        alloc_batch_size=32,
        input_chw=(3, 224, 224),
        num_classes=1000,
        include_in_buf=True,
        include_output_buf=False,
    )
    assert pt_b == 43_614_208  # exact 41.59375 MiB (18.375 + 22.96875 + 0.25)

    trt_b = estimate_native_workspace_bytes(
        native_exec=comb,
        batch_size=1,
        alloc_batch_size=32,
        input_chw=(3, 224, 224),
        num_classes=1000,
        include_in_buf=False,
        include_output_buf=False,
    )
    assert trt_b == 24_346_624  # excludes engine-owned _input_buf (23.21875 MiB)

    ort_b = estimate_native_workspace_bytes(
        native_exec=comb,
        batch_size=1,
        alloc_batch_size=32,
        input_chw=(3, 224, 224),
        num_classes=1000,
        include_in_buf=True,
        include_output_buf=True,
    )
    assert ort_b == pt_b + (32 * 1000 * 4)

    spec = ModelSpec(
        identity=ModelIdentity("r18_mem", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=32,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
        ),
    )
    req = InferenceRequest(
        "m1",
        spec.identity,
        TensorPayload("input", (1, 224, 224, 3), TensorDType.UINT8, b"\x00" * 150528),
        native_exec=comb,
    )
    ck = BatchCompatibilityKey.from_spec_and_request(spec, req)

    # Base r18 heuristic = 30.0 MiB + corrected native = 41.594 MiB -> 71.594 MiB total.
    # Budget 64 MiB (between old ~48.4 MiB and corrected 71.594 MiB): MUST reject!
    rt_tight = RuntimeManager(
        memory_config=MemoryManagementConfig(enabled=True, synthetic_budget_bytes=64 * 1024 * 1024)
    )
    ok_tight, reason = rt_tight._reserve_batch_memory(ck, spec, 1, 150528, "b-tight")
    assert not ok_tight and "exceeds synthetic memory budget" in reason
    assert rt_tight.persistent_native_workspace_bytes == 0

    # Budget 105 MiB: admits 1st (71.6 MiB) and 2nd (41.6 persistent + 30.0 = 71.6 MiB < 105 MiB).
    # If native were double-counted (41.6 + 41.6 + 30 = 113.2 MiB > 105 MiB), 2nd would fail!
    rt_ok = RuntimeManager(
        memory_config=MemoryManagementConfig(enabled=True, synthetic_budget_bytes=105 * 1024 * 1024)
    )
    ok1, reason1 = rt_ok._reserve_batch_memory(ck, spec, 1, 150528, "b-1")
    assert ok1, reason1
    assert rt_ok.persistent_native_workspace_bytes == pt_b
    # Worker completion commits the persistent allocation; transient 30 MiB is released.
    rt_ok._finalize_request_id("batch-b-1")
    assert rt_ok.persistent_native_workspace_bytes == pt_b
    assert rt_ok.active_workspace_bytes == pt_b

    # Second concurrent batch with transient 30 MiB + persistent 41.6 MiB fits inside 105 MiB!
    ok2, reason2 = rt_ok._reserve_batch_memory(ck, spec, 1, 150528, "b-2")
    assert ok2, reason2
    assert rt_ok.persistent_native_workspace_bytes == pt_b  # zero double counting!
    assert rt_ok.active_workspace_bytes == pt_b + 31_457_280
    rt_ok._finalize_request_id("batch-b-2")
    assert rt_ok.active_workspace_bytes == pt_b

    # Simulate model unload cleanup clears persistent accounting cleanly
    with rt_ok._lock:
        rt_ok._persistent_native_ws.pop(spec.identity.key, None)
    assert rt_ok.persistent_native_workspace_bytes == 0


@pytest.mark.unit
async def test_read_exact_binary_body_client_disconnect_returns_499() -> None:
    """Mid-upload ClientDisconnect must raise HTTP 499 cleanly without unhandled traceback."""

    class _DisconnectRequest:
        async def stream(self):  # type: ignore[no-untyped-def]
            yield b"\x01\x02\x03\x04"
            raise ClientDisconnect()

    with pytest.raises(HTTPException) as exc:
        await read_exact_binary_body(
            _DisconnectRequest(),  # type: ignore[arg-type]
            expected_bytes=16,
            max_inference_bytes=1024,
        )
    assert exc.value.status_code == 499
    assert "disconnected" in str(exc.value.detail).lower()


def _has_cuda_ext() -> bool:
    try:
        import torch
        from engine.native.availability import load_native_module

        mod = load_native_module()
        if mod is None or not hasattr(mod, "preprocess_fused_cuda"):
            return False
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.mark.skipif(not _has_cuda_ext(), reason="CUDA + native ext required")
def test_fresh_parent_process_remains_cuda_uninitialized_during_worker_inference() -> None:
    """Definitive isolated-subprocess proof that FastAPI/parent never initializes CUDA."""
    code = r"""
import numpy as np
import torch
from backend.api.app import create_app
from backend.core.config import AppEnvironment, Settings
from engine.contracts.configuration import (
    BackendConfig, BackendType, DeviceKind, ModelIdentity, ModelSpec,
    PrecisionKind, PrecisionPolicy, TensorDType, TensorSpec,
)
from engine.contracts.native_exec import (
    DEFAULT_PREPROCESSING_ID, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD,
    InputLayout, NativeAccelerationMode, NativeExecutionConfig, OutputMode,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.manager import RuntimeManager

assert not torch.cuda.is_initialized(), "CUDA already initialized at fresh startup!"
_app = create_app(Settings(environment=AppEnvironment.TESTING, inference_enabled=False))
assert not torch.cuda.is_initialized(), "create_app() initialized CUDA!"

rt = RuntimeManager()
rt.start()
try:
    spec = ModelSpec(
        identity=ModelIdentity("iso_r18", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1, max_batch_size=4,
        normalize_input=True, input_mean=IMAGENET_DEFAULT_MEAN, input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH, device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=1, use_pretrained=True,
        ),
    )
    rt.load_model(spec)
    comb = NativeExecutionConfig(
        mode=NativeAccelerationMode.COMBINED,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN, input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES, top_k=5,
    )
    u8 = np.zeros((1, 224, 224, 3), dtype=np.uint8)
    payload = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
    resp = rt.infer(InferenceRequest("iso-1", spec.identity, payload, native_exec=comb))
    assert resp.classification_output is not None and resp.timing.output_bytes == 60
    assert not torch.cuda.is_initialized(), "Parent initialized CUDA during worker inference!"
finally:
    rt.shutdown()
print("ISOLATED_PARENT_CUDA_UNINITIALIZED=OK")
"""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env={**os.environ},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ISOLATED_PARENT_CUDA_UNINITIALIZED=OK" in proc.stdout
