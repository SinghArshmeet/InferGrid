"""Registry-to-engine precision provenance adapter.

Keeps ``engine/`` completely free of database/SQLAlchemy imports by translating
persisted registry records into backend-neutral ``engine.contracts`` objects.
"""

from __future__ import annotations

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
from engine.runtime.precision import PrecisionValidationRecord, ValidationStatus

from backend.registry.contracts import (
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode


def match_validation_evidence(
    evidence_list: list[ValidationEvidenceRecord],
    *,
    artifact: ArtifactRecord,
    backend: str,
    backend_version: str,
    device_type: str,
    precision: str,
    batch_size: int,
    input_signature: str,
    device_hardware_identity: str | None = None,
    policy_version: str = "combined_v1",
    require_hardware_identity: bool = False,
) -> ValidationEvidenceRecord | None:
    """Return validation evidence matching exact artifact SHA-256 and runtime identity.

    A different artifact digest, backend version, hardware identity, precision,
    device, batch size, or input signature intentionally returns ``None`` so
    validation is never inherited across distinct artifacts or machines.

    When ``require_hardware_identity=True`` (enforced for STANDARD CUDA
    deployments), an omitted or empty ``device_hardware_identity`` returns
    ``None`` instead of matching arbitrary GPU records.
    """
    cleaned_hw = device_hardware_identity.strip() if device_hardware_identity else None
    if require_hardware_identity and not cleaned_hw:
        return None
    for rec in evidence_list:
        hw_match = cleaned_hw is None or rec.device_hardware_identity == cleaned_hw
        if (
            rec.artifact_id == artifact.id
            and rec.artifact_digest == artifact.sha256_digest
            and rec.backend == backend
            and rec.backend_version == backend_version
            and rec.device_type == device_type
            and hw_match
            and rec.precision == precision
            and rec.batch_size == batch_size
            and rec.input_signature == input_signature
            and rec.validation_policy_version == policy_version
        ):
            return rec
    return None


def resolve_precision_eligibility(
    evidence: ValidationEvidenceRecord | None,
    *,
    artifact: ArtifactRecord,
    execution_mode: ExecutionMode,
) -> ValidationOutcome:
    """Enforce persisted digest-bound validation evidence before engine admission."""
    if execution_mode is ExecutionMode.EXPERIMENTAL:
        return evidence.validation_status if evidence is not None else ValidationOutcome.UNVALIDATED

    if evidence is None:
        raise RegistryError(
            RegistryErrorCode.PRECISION_NOT_VALIDATED,
            f"No matching validation evidence for artifact digest "
            f"'{artifact.sha256_digest[:12]}...' under STANDARD mode.",
        )

    if evidence.artifact_digest != artifact.sha256_digest:
        raise RegistryError(
            RegistryErrorCode.PRECISION_NOT_VALIDATED,
            "Validation evidence digest does not match artifact SHA-256 digest.",
        )

    if evidence.validation_status is not ValidationOutcome.VALIDATED_PASS:
        raise RegistryError(
            RegistryErrorCode.PRECISION_NOT_VALIDATED,
            f"Artifact '{artifact.sha256_digest[:12]}...' has validation status "
            f"'{evidence.validation_status.value}' under policy "
            f"'{evidence.validation_policy_version}'.",
        )

    return evidence.validation_status


def to_engine_validation_record(
    model: ModelRecord,
    evidence: ValidationEvidenceRecord,
) -> PrecisionValidationRecord:
    """Convert a persisted evidence record into an engine ``PrecisionValidationRecord``."""
    status_map = {
        ValidationOutcome.VALIDATED_PASS: ValidationStatus.VALIDATED_PASS,
        ValidationOutcome.VALIDATED_FAIL: ValidationStatus.VALIDATED_FAIL,
        ValidationOutcome.UNVALIDATED: ValidationStatus.UNVALIDATED,
    }
    mapped = status_map[evidence.validation_status]
    return PrecisionValidationRecord(
        architecture=model.architecture,
        device=DeviceKind(evidence.device_type),
        precision=PrecisionKind(evidence.precision),
        min_batch_size=evidence.batch_size,
        max_batch_size=evidence.batch_size,
        diagnostic_policy_version=evidence.validation_policy_version,
        diagnostic_status=mapped,
        strict_policy_status=mapped,
        notes=(
            f"artifact_sha256={evidence.artifact_digest} "
            f"backend={evidence.backend}=={evidence.backend_version} "
            f"sig={evidence.input_signature}"
        ),
    )


def build_engine_model_spec(
    *,
    model: ModelRecord,
    version: ModelVersionRecord,
    artifact: ArtifactRecord,
    evidence: ValidationEvidenceRecord | None,
    backend: BackendType = BackendType.PYTORCH,
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    execution_mode: ExecutionMode = ExecutionMode.STANDARD,
    max_batch_size: int = 32,
    warmup_iterations: int = 2,
    artifact_path: str | None = None,
    instance_id: str | None = None,
    allow_tf32: bool = False,
    onnx_graph_opt_level: str = "all",
    onnx_enable_io_binding: bool = False,
    onnx_cudnn_conv_algo_search: str = "EXHAUSTIVE",
    trt_source_onnx_sha256: str | None = None,
    trt_profile_id: str | None = None,
    trt_builder_opt_level: int = 3,
    trt_workspace_limit_bytes: int | None = None,
    trt_fp16_io: bool = False,
) -> ModelSpec:
    """Validate ownership + provenance and construct an engine ``ModelSpec``."""
    if version.model_id != model.id:
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Version '{version.id}' does not belong to model '{model.id}'.",
        )
    if artifact.model_version_id != version.id:
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Artifact '{artifact.id}' does not belong to version '{version.id}'.",
        )
    resolve_precision_eligibility(evidence, artifact=artifact, execution_mode=execution_mode)

    in_schema = version.input_schema
    out_schema = version.output_schema
    ver_meta = version.model_metadata or {}
    norm_in = bool(ver_meta.get("normalize_input", False))
    raw_mean = ver_meta.get("input_mean")
    raw_std = ver_meta.get("input_std")
    in_mean = (
        tuple(float(v) for v in raw_mean)
        if norm_in and isinstance(raw_mean, (list, tuple)) and len(raw_mean) > 0
        else ()
    )
    in_std = (
        tuple(float(v) for v in raw_std)
        if norm_in and isinstance(raw_std, (list, tuple)) and len(raw_std) > 0
        else ()
    )
    return ModelSpec(
        identity=ModelIdentity(
            model_id=model.normalized_name,
            version=version.version,
            instance_id=instance_id,
        ),
        architecture=model.architecture,
        input_spec=TensorSpec(
            name=str(in_schema.get("name", "input")),
            shape=tuple(int(d) for d in in_schema["shape"]),
            dtype=TensorDType(in_schema.get("dtype", "float32")),
        ),
        output_spec=TensorSpec(
            name=str(out_schema.get("name", "logits")),
            shape=tuple(int(d) for d in out_schema["shape"]),
            dtype=TensorDType(out_schema.get("dtype", "float32")),
        ),
        min_batch_size=1,
        max_batch_size=max_batch_size,
        normalize_input=norm_in,
        input_mean=in_mean,
        input_std=in_std,
        backend_config=BackendConfig(
            backend=backend,
            device=device,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=execution_mode,
                allow_tf32=allow_tf32,
            ),
            warmup_iterations=warmup_iterations,
            use_pretrained=False,
            artifact_path=artifact_path,
            artifact_sha256=artifact.sha256_digest if artifact_path is not None else None,
            onnx_graph_opt_level=onnx_graph_opt_level,
            onnx_enable_io_binding=onnx_enable_io_binding,
            onnx_cudnn_conv_algo_search=onnx_cudnn_conv_algo_search,
            trt_source_onnx_sha256=trt_source_onnx_sha256,
            trt_profile_id=trt_profile_id,
            trt_builder_opt_level=trt_builder_opt_level,
            trt_workspace_limit_bytes=trt_workspace_limit_bytes,
            trt_fp16_io=trt_fp16_io,
        ),
    )
