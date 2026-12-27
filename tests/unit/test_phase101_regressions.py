"""Phase 10.1 regression tests for full SHA-256 identity, ORT warning flood, and 429 headers."""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock
from uuid import uuid4

from backend.registry.contracts import ArtifactFormat, ValidationOutcome
from backend.registry.provenance import match_validation_evidence
from engine.runtime.precision import format_execution_config_signature


def test_full_64char_trt_engine_sha256_evidence_isolation() -> None:
    """Two TensorRT engines sharing the first 63 hex chars cannot reuse validation evidence."""
    sha_a = "a" * 63 + "0"
    sha_b = "a" * 63 + "1"
    assert sha_a[:16] == sha_b[:16]  # identical 16-char prefix!

    sig_a = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        trt_engine_sha256=sha_a,
        trt_profile_id="1-16-32",
        trt_builder_opt_level=3,
    )
    sig_b = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        trt_engine_sha256=sha_b,
        trt_profile_id="1-16-32",
        trt_builder_opt_level=3,
    )
    assert sig_a == sig_b  # prefix inside String(128) input_signature matches

    art_id = uuid4()
    art_b = MagicMock(
        id=art_id,
        artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        sha256_digest=sha_b,
    )
    rec_a = MagicMock(
        artifact_id=art_id,
        artifact_digest=sha_a,
        backend="tensorrt",
        backend_version="11.5.0.63",
        device_type="cuda",
        device_hardware_identity="RTX 4060 (sm_8.9)",
        precision="fp32",
        batch_size=1,
        input_signature=sig_a,
        validation_policy_version="combined_v1",
        validation_status=ValidationOutcome.VALIDATED_PASS,
    )
    # Full 64-char artifact_digest mismatch MUST return None (fail closed)!
    assert (
        match_validation_evidence(
            [rec_a],
            artifact=art_b,
            backend="tensorrt",
            backend_version="11.5.0.63",
            device_type="cuda",
            device_hardware_identity="RTX 4060 (sm_8.9)",
            precision="fp32",
            batch_size=1,
            input_signature=sig_b,
            require_hardware_identity=True,
        )
        is None
    )

    # Matching full 64-char digest succeeds.
    art_a = MagicMock(
        id=art_id,
        artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        sha256_digest=sha_a,
    )
    matched = match_validation_evidence(
        [rec_a],
        artifact=art_a,
        backend="tensorrt",
        backend_version="11.5.0.63",
        device_type="cuda",
        device_hardware_identity="RTX 4060 (sm_8.9)",
        precision="fp32",
        batch_size=1,
        input_signature=sig_a,
        require_hardware_identity=True,
    )
    assert matched is rec_a
    assert len(hashlib.sha256(b"x").hexdigest()) == 64


def test_ort_backend_sets_error_log_severity_level() -> None:
    """Ensure ONNXRuntimeBackend suppresses per-batch WARNING floods while keeping ERROR logs."""
    import inspect

    from engine.backends import onnxruntime as ort_mod

    src = inspect.getsource(ort_mod.ONNXRuntimeBackend.load)
    assert "so.log_severity_level = 3" in src


def test_inference_route_emits_engine_error_code_header() -> None:
    """Ensure QUEUE_FULL 429 carries X-InferGrid-Error-Code distinguishing it from Redis 429."""
    import inspect

    from backend.api.routes_v1 import inference as inf_mod

    src = inspect.getsource(inf_mod)
    assert "X-InferGrid-Error-Code" in src
    assert "exc.code.value.lower()" in src
