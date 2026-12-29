"""Precision eligibility policy backed by Phase 2.5 numerical validation records.

Deliberately contains zero hardcoded throughput or latency numbers — stores
only validation status records suitable for future persistence in the model
registry.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from engine.contracts.configuration import DeviceKind, ExecutionMode, PrecisionKind
from engine.runtime.exceptions import EngineError, EngineErrorCode


class ValidationStatus(StrEnum):
    """Numerical validation outcome for a (model, device, precision, batch) tuple."""

    VALIDATED_PASS = "validated_pass"  # noqa: S105
    VALIDATED_FAIL = "validated_fail"
    UNVALIDATED = "unvalidated"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class PrecisionValidationRecord:
    """Registry-friendly numerical eligibility record for a model configuration."""

    architecture: str
    device: DeviceKind
    precision: PrecisionKind
    min_batch_size: int
    max_batch_size: int
    diagnostic_policy_version: str
    diagnostic_status: ValidationStatus
    strict_policy_status: ValidationStatus
    notes: str

    def covers_batch(self, batch_size: int) -> bool:
        return self.min_batch_size <= batch_size <= self.max_batch_size


# Authoritative Phase 2.5 numerical validation outcomes (reference: cpu_fp32, seed=42,
# strict allow_tf32=False, combined_v1: fp32 atol=1e-5 rtol=1.3e-6, fp16 atol=1e-2 rtol=1e-2).
PHASE25_VALIDATION_RECORDS: tuple[PrecisionValidationRecord, ...] = (
    # Reference CPU FP32 configurations
    PrecisionValidationRecord(
        architecture="tiny_conv",
        device=DeviceKind.CPU,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Reference CPU FP32 execution.",
    ),
    PrecisionValidationRecord(
        architecture="resnet18",
        device=DeviceKind.CPU,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Reference CPU FP32 execution (ResNet18_Weights.IMAGENET1K_V1).",
    ),
    PrecisionValidationRecord(
        architecture="resnet50",
        device=DeviceKind.CPU,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Reference CPU FP32 execution (ResNet50_Weights.IMAGENET1K_V2).",
    ),
    # Tiny conv CUDA test network
    PrecisionValidationRecord(
        architecture="tiny_conv",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Verified in Phase 2/3 unit and GPU integration tests.",
    ),
    PrecisionValidationRecord(
        architecture="tiny_conv",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Verified in Phase 2/3 GPU integration tests.",
    ),
    # ResNet-18 CUDA
    PrecisionValidationRecord(
        architecture="resnet18",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=16,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Phase 2.5 audit: 0 failing elements; exact Top-1/Top-5 agreement.",
    ),
    PrecisionValidationRecord(
        architecture="resnet18",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        min_batch_size=32,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_FAIL,
        notes=(
            "Phase 2.5 audit: 0/32000 combined_v1 failures. Strict policy failed on "
            "Top-5=0.994 due to exact 0.0 CPU tie on sample #18 (class 65 vs 4, +1.907e-6)."
        ),
    ),
    PrecisionValidationRecord(
        architecture="resnet18",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        min_batch_size=1,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_FAIL,
        notes=(
            "Phase 2.5 audit: 0 failing elements under combined_v1 (atol=1e-2, rtol=1e-2). "
            "Strict policy failed on near-zero max_rel_error (6.49-29.54)."
        ),
    ),
    # ResNet-50 CUDA
    PrecisionValidationRecord(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        min_batch_size=1,
        max_batch_size=8,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_PASS,
        notes="Phase 2.5 audit: 0 failing elements; exact Top-1/Top-5 agreement.",
    ),
    PrecisionValidationRecord(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        min_batch_size=16,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_FAIL,
        notes=(
            "Phase 2.5 audit: 0 failing elements under combined_v1. Strict policy failed "
            "on single near-zero logit max_rel_error (7.37e-2 / 8.04e-2, s=9 c=967)."
        ),
    ),
    PrecisionValidationRecord(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        min_batch_size=1,
        max_batch_size=16,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_PASS,
        strict_policy_status=ValidationStatus.VALIDATED_FAIL,
        notes=(
            "Phase 2.5 audit: 0 failing elements under combined_v1 (bs=1..16). "
            "Strict policy failed on near-zero max_rel_error (9.78-46.60)."
        ),
    ),
    # Explicitly preserved Phase 2.5 combined_v1 FAILURE:
    PrecisionValidationRecord(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        min_batch_size=32,
        max_batch_size=32,
        diagnostic_policy_version="combined_v1",
        diagnostic_status=ValidationStatus.VALIDATED_FAIL,
        strict_policy_status=ValidationStatus.VALIDATED_FAIL,
        notes=(
            "Phase 2.5 audit FAILURE preserved: 1/32000 elements (0.003125%) exceeded "
            "combined_v1 (s=13 c=591: ref=-0.030818, cand=-0.020447, abs_err=0.010372 > "
            "allowed=0.010308, excess_ratio=1.00615). Rejected in STANDARD mode."
        ),
    ),
)


def lookup_validation_record(
    architecture: str,
    device: DeviceKind,
    precision: PrecisionKind,
    batch_size: int,
    records: tuple[PrecisionValidationRecord, ...] = PHASE25_VALIDATION_RECORDS,
) -> PrecisionValidationRecord | None:
    """Find the validation record covering ``(architecture, device, precision, batch_size)``."""
    arch = architecture.lower()
    for rec in records:
        if (
            rec.architecture == arch
            and rec.device is device
            and rec.precision is precision
            and rec.covers_batch(batch_size)
        ):
            return rec
    return None


@dataclass(frozen=True)
class ArtifactBatchValidationSnapshot:
    """Immutable artifact-specific validation snapshot (no range interpolation).

    Binds eligibility strictly to exact model identity, immutable version,
    artifact UUID, SHA-256 digest, backend/version, device/hardware identity,
    precision, input signature, policy version, and discrete validated batch sets.
    If an artifact is re-validated or replaced, reload the model version in
    ``RuntimeManager`` to refresh its snapshot.
    """

    model_id: str
    model_version: str
    artifact_id: str
    artifact_sha256: str
    backend: str
    backend_version: str
    device_type: str
    device_hardware_identity: str
    precision: str
    input_signature: str
    policy_version: str
    passed_batch_sizes: frozenset[int]
    failed_batch_sizes: frozenset[int] = frozenset()

    def is_batch_allowed(self, batch_size: int) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` strictly from discrete validated batch sets."""
        if batch_size in self.failed_batch_sizes:
            return (
                False,
                f"Batch size {batch_size} failed validation ({self.policy_version}) "
                f"for artifact '{self.artifact_sha256[:12]}...'.",
            )
        if batch_size not in self.passed_batch_sizes:
            return (
                False,
                f"Batch size {batch_size} has no matching validation evidence "
                f"for artifact '{self.artifact_sha256[:12]}...' "
                f"(validated={sorted(self.passed_batch_sizes)}).",
            )
        return True, ""


_MAX_INPUT_SIGNATURE_LEN = 128


def extract_normalization_config(
    metadata: Mapping[str, Any] | None,
) -> tuple[bool, tuple[float, ...], tuple[float, ...]]:
    """Extract canonical ``(normalize_input, input_mean, input_std)`` from model metadata."""
    if not isinstance(metadata, Mapping):
        return False, (), ()
    norm_in = bool(metadata.get("normalize_input", False))
    if not norm_in:
        return False, (), ()
    raw_mean = metadata.get("input_mean")
    raw_std = metadata.get("input_std")
    in_mean = (
        tuple(float(v) for v in raw_mean)
        if isinstance(raw_mean, (list, tuple)) and len(raw_mean) > 0
        else ()
    )
    in_std = (
        tuple(float(v) for v in raw_std)
        if isinstance(raw_std, (list, tuple)) and len(raw_std) > 0
        else ()
    )
    return True, in_mean, in_std


def format_execution_config_signature(
    *,
    input_signature: str,
    backend: str,
    device_type: str,
    allow_tf32: bool = False,
    onnx_graph_opt_level: str = "all",
    onnx_enable_io_binding: bool = False,
    onnx_cudnn_conv_algo_search: str = "EXHAUSTIVE",
    trt_engine_sha256: str | None = None,
    trt_profile_id: str | None = None,
    trt_builder_opt_level: int = 3,
    trt_fp16_io: bool = False,
    normalize_input: bool = False,
    input_mean: tuple[float, ...] = (),
    input_std: tuple[float, ...] = (),
) -> str:
    """Build deterministic validation-evidence signature binding output-affecting settings.

    Preserves ``input_signature`` unchanged for unnormalized PyTorch so existing
    unnormalized validation evidence remains 100% valid. When ``normalize_input=True``,
    appends a compact full-precision SHA-256 digest (``|norm=<12-hex>``) of the
    canonical IEEE-754 ``mean``/``std`` values so signatures stay strictly within
    PostgreSQL's ``validation_records.input_signature`` ``VARCHAR(128)`` column while
    preserving exact float distinction and isolating legacy unnormalized evidence.
    """
    norm_suffix = ""
    if normalize_input:
        canon = json.dumps(
            {
                "m": [repr(float(v)) for v in input_mean],
                "s": [repr(float(v)) for v in input_std],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        norm_hash = hashlib.sha256(canon).hexdigest()[:12]
        norm_suffix = f"|norm={norm_hash}"
    if backend == "tensorrt":
        eng_tag = trt_engine_sha256.strip().lower()[:16] if trt_engine_sha256 else "none"
        prof_tag = trt_profile_id.strip() if trt_profile_id else "none"
        sig = (
            f"{input_signature}|tf32={int(bool(allow_tf32))}"
            f"|opt={int(trt_builder_opt_level)}|prof={prof_tag}"
            f"|fp16io={int(bool(trt_fp16_io))}|eng={eng_tag}{norm_suffix}"
        )
    elif backend != "onnxruntime":
        sig = f"{input_signature}{norm_suffix}"
    else:
        base = f"{input_signature}|tf32={int(bool(allow_tf32))}|opt={onnx_graph_opt_level}"
        if device_type == DeviceKind.CUDA.value:
            sig = (
                f"{base}|algo={onnx_cudnn_conv_algo_search}"
                f"|iobind={int(bool(onnx_enable_io_binding))}{norm_suffix}"
            )
        else:
            sig = f"{base}{norm_suffix}"
    if len(sig) > _MAX_INPUT_SIGNATURE_LEN:
        raise ValueError(
            f"Execution-config signature length ({len(sig)}) exceeds database limit "
            f"({_MAX_INPUT_SIGNATURE_LEN}): '{sig}'."
        )
    return sig


def enforce_artifact_batch_eligibility(
    *,
    snapshot: ArtifactBatchValidationSnapshot | None,
    architecture: str,
    model_id: str,
    model_version: str,
    artifact_sha256: str | None,
    device: DeviceKind,
    precision: PrecisionKind,
    batch_size: int,
    execution_mode: ExecutionMode,
    expected_input_signature: str | None = None,
    expected_backend: str | None = None,
) -> None:
    """Enforce artifact-specific batch eligibility without inheriting historical records.

    For registered artifacts (``artifact_sha256`` set), static Phase 2.5
    architecture records are NEVER consulted as fallback approval.
    """
    if device is DeviceKind.CPU and precision is PrecisionKind.FP16:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_PRECISION,
            f"Precision 'fp16' is unsupported on CPU for model '{architecture}'.",
        )

    if artifact_sha256 is not None:
        if execution_mode is ExecutionMode.EXPERIMENTAL:
            return
        if snapshot is None:
            raise EngineError(
                EngineErrorCode.PRECISION_NOT_VALIDATED,
                f"Registered artifact '{artifact_sha256[:12]}...' has no artifact-specific "
                "validation snapshot under STANDARD mode.",
            )
        if (
            snapshot.model_id != model_id
            or snapshot.model_version != model_version
            or snapshot.artifact_sha256.lower() != artifact_sha256.lower()
            or snapshot.device_type != device.value
            or snapshot.precision != precision.value
            or (expected_backend is not None and snapshot.backend != expected_backend)
        ):
            raise EngineError(
                EngineErrorCode.PRECISION_NOT_VALIDATED,
                "Validation snapshot provenance does not match the loaded artifact.",
            )
        if expected_input_signature is not None and (
            snapshot.input_signature != expected_input_signature
        ):
            raise EngineError(
                EngineErrorCode.PRECISION_NOT_VALIDATED,
                "Validation snapshot execution-configuration signature "
                f"'{snapshot.input_signature}' does not match requested "
                f"'{expected_input_signature}'.",
            )
        allowed, reason = snapshot.is_batch_allowed(batch_size)
        if not allowed:
            raise EngineError(EngineErrorCode.PRECISION_NOT_VALIDATED, reason)
        return

    # Unregistered direct development/benchmark fixture path only
    enforce_precision_eligibility(
        architecture=architecture,
        device=device,
        precision=precision,
        batch_size=batch_size,
        execution_mode=execution_mode,
    )


def enforce_precision_eligibility(
    *,
    architecture: str,
    device: DeviceKind,
    precision: PrecisionKind,
    batch_size: int,
    execution_mode: ExecutionMode,
    records: tuple[PrecisionValidationRecord, ...] = PHASE25_VALIDATION_RECORDS,
) -> PrecisionValidationRecord | None:
    """Validate precision eligibility without ever silently changing precision.

    Raises:
        EngineError(UNSUPPORTED_PRECISION) for unsupported pairs (e.g. CPU FP16).
        EngineError(PRECISION_NOT_VALIDATED) in STANDARD mode when a tuple is
        either unvalidated or recorded as ``VALIDATED_FAIL``.
    """
    if device is DeviceKind.CPU and precision is PrecisionKind.FP16:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_PRECISION,
            f"Precision 'fp16' is unsupported on CPU for model '{architecture}'.",
        )

    rec = lookup_validation_record(architecture, device, precision, batch_size, records)
    if execution_mode is ExecutionMode.EXPERIMENTAL:
        return rec

    if rec is None:
        raise EngineError(
            EngineErrorCode.PRECISION_NOT_VALIDATED,
            f"Configuration ({architecture}, {device.value}, {precision.value}, "
            f"batch_size={batch_size}) is unvalidated under STANDARD mode. "
            "Use FP32 or opt into EXPERIMENTAL mode explicitly.",
        )

    if rec.diagnostic_status is ValidationStatus.VALIDATED_FAIL:
        raise EngineError(
            EngineErrorCode.PRECISION_NOT_VALIDATED,
            f"Configuration ({architecture}, {device.value}, {precision.value}, "
            f"batch_size={batch_size}) failed validation ({rec.diagnostic_policy_version}). "
            "Rejected in STANDARD mode; use smaller batch size, FP32, or EXPERIMENTAL mode.",
        )

    return rec


def enforce_native_exec_eligibility(
    *,
    spec_backend: str,
    device: DeviceKind,
    precision: PrecisionKind,
    allow_tf32: bool,
    normalize_input: bool,
    spec_input_mean: tuple[float, ...],
    spec_input_std: tuple[float, ...],
    spec_output_classes: int,
    native_exec: object | None,
    execution_mode: ExecutionMode,
) -> None:
    """Enforce Phase 11.4.1 scope and configuration safety for native CUDA acceleration.

    - Standard mode (``None`` or ``mode=STANDARD``) is a no-op, preserving existing paths.
    - Accelerated modes strictly require PyTorch + CUDA + FP32 + ``allow_tf32=False``.
    - Double normalization and mismatched preprocessing constants are rejected.
    - Top-K bounds are checked against loaded model output classes.
    """
    from engine.contracts.native_exec import NativeExecutionConfig

    if native_exec is None:
        return
    if not isinstance(native_exec, NativeExecutionConfig):
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Invalid native_exec configuration object.",
        )
    if not native_exec.is_accelerated:
        return

    if spec_backend not in {"pytorch", "onnxruntime", "tensorrt"}:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            f"Native CUDA acceleration does not support backend '{spec_backend}'.",
        )
    if device is not DeviceKind.CUDA:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DEVICE,
            f"Native CUDA acceleration requires device='cuda' (got '{device.value}').",
        )
    if precision is not PrecisionKind.FP32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_PRECISION,
            f"Native CUDA acceleration currently targets strict FP32 only "
            f"(got precision='{precision.value}').",
        )
    if allow_tf32 and execution_mode is ExecutionMode.STANDARD:
        raise EngineError(
            EngineErrorCode.PRECISION_NOT_VALIDATED,
            "Native CUDA acceleration requires allow_tf32=False under STANDARD mode.",
        )

    if native_exec.uses_native_preprocess:
        if not normalize_input:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "Native preprocessing applies channel normalization and cannot be used "
                "with a model whose normalization metadata is disabled or missing "
                "(normalize_input=False).",
            )
        if len(spec_input_mean) != 3 or len(spec_input_std) != 3:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "Native preprocessing requires 3-channel finite ModelSpec normalization "
                "constants (input_mean/input_std).",
            )
        for m_val, s_val in zip(spec_input_mean, spec_input_std, strict=True):
            if not (math.isfinite(float(m_val)) and math.isfinite(float(s_val))):
                raise EngineError(
                    EngineErrorCode.INVALID_INPUT,
                    "ModelSpec normalization constants must be finite.",
                )
            if float(s_val) <= 0.0:
                raise EngineError(
                    EngineErrorCode.INVALID_INPUT,
                    "ModelSpec input_std values must be strictly positive.",
                )
        if tuple(float(v) for v in spec_input_mean) != tuple(
            float(v) for v in native_exec.input_mean
        ) or tuple(float(v) for v in spec_input_std) != tuple(
            float(v) for v in native_exec.input_std
        ):
            # Ensure exact normalization constants match when replacing backend normalization.
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "Native preprocessing mean/std do not match ModelSpec normalization constants.",
            )

    if native_exec.uses_native_postprocess:
        top_k = int(native_exec.top_k or 0)
        if spec_output_classes <= 0 or top_k > spec_output_classes:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Requested top_k={top_k} exceeds model output classes ({spec_output_classes}).",
            )
