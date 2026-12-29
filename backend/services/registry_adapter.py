"""Deterministic artifact selection and verified adapter to engine ModelSpec."""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID

from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelSpec,
    PrecisionKind,
)
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    extract_normalization_config,
    format_execution_config_signature,
)

from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.provenance import build_engine_model_spec, match_validation_evidence
from backend.registry.service import ModelRegistryService
from backend.storage.base import ArtifactStore

_EXECUTABLE_FORMATS: frozenset[ArtifactFormat] = frozenset(
    {ArtifactFormat.PYTORCH_STATE_DICT, ArtifactFormat.ONNX, ArtifactFormat.TENSORRT_ENGINE}
)


def backend_for_artifact_format(artifact_format: ArtifactFormat) -> BackendType:
    """Map a registered artifact format to its execution backend type."""
    if artifact_format is ArtifactFormat.TENSORRT_ENGINE:
        return BackendType.TENSORRT
    if artifact_format is ArtifactFormat.ONNX:
        return BackendType.ONNXRUNTIME
    if artifact_format is ArtifactFormat.PYTORCH_STATE_DICT:
        return BackendType.PYTORCH
    raise RegistryError(
        RegistryErrorCode.INVALID_INPUT,
        f"Artifact format '{artifact_format.value}' has no executable backend.",
    )


def select_deterministic_artifact(
    artifacts: list[ArtifactRecord],
    *,
    model: ModelRecord,
    version: ModelVersionRecord,
    artifact_format: ArtifactFormat | None = ArtifactFormat.PYTORCH_STATE_DICT,
    artifact_id: UUID | None = None,
    artifact_sha256: str | None = None,
) -> ArtifactRecord:
    """Select exactly one compatible artifact deterministically or reject ambiguity.

    Rules:
    - Only artifacts belonging to ``version.id`` with matching ``artifact_format``
      (or any executable format when ``artifact_format is None``) qualify.
    - If ``artifact_id`` is provided, match strictly by immutable UUID (and digest if given).
    - Else if ``artifact_sha256`` is provided, match strictly by digest; reject 0 or >1 matches.
    - Else allow automatic selection strictly when exactly ONE compatible artifact exists.
      Reject multiple compatible artifacts as ambiguous rather than picking the first row.
    """
    candidates = [
        a
        for a in artifacts
        if a.model_version_id == version.id
        and (
            a.artifact_format is artifact_format
            if artifact_format is not None
            else a.artifact_format in _EXECUTABLE_FORMATS
        )
    ]
    if not candidates:
        fmt_desc = artifact_format.value if artifact_format is not None else "executable"
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_MISSING,
            f"No {fmt_desc} artifact registered for '{model.normalized_name}:{version.version}'.",
        )

    expected_sha = artifact_sha256.strip().lower() if artifact_sha256 is not None else None

    if artifact_id is not None:
        matched = [a for a in candidates if a.id == artifact_id]
        if not matched:
            raise RegistryError(
                RegistryErrorCode.ARTIFACT_MISSING,
                f"Artifact '{artifact_id}' not found for "
                f"'{model.normalized_name}:{version.version}'.",
            )
        chosen = matched[0]
        if expected_sha is not None and chosen.sha256_digest.lower() != expected_sha:
            raise RegistryError(
                RegistryErrorCode.CHECKSUM_MISMATCH,
                f"Selected artifact '{chosen.id}' digest does not match expected SHA-256.",
            )
        return chosen

    if expected_sha is not None:
        matched = [a for a in candidates if a.sha256_digest.lower() == expected_sha]
        if not matched:
            raise RegistryError(
                RegistryErrorCode.ARTIFACT_MISSING,
                f"No artifact matching digest '{expected_sha[:12]}...' for "
                f"'{model.normalized_name}:{version.version}'.",
            )
        if len(matched) > 1:
            raise RegistryError(
                RegistryErrorCode.INVALID_INPUT,
                f"Multiple artifacts match digest '{expected_sha[:12]}...'; "
                "specify explicit artifact_id.",
            )
        return matched[0]

    if len(candidates) > 1:
        ids = ", ".join(str(a.id) for a in sorted(candidates, key=lambda x: str(x.id)))
        fmt_desc = artifact_format.value if artifact_format is not None else "executable"
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Ambiguous artifact selection: {len(candidates)} compatible "
            f"{fmt_desc} artifacts exist for "
            f"'{model.normalized_name}:{version.version}' ({ids}). "
            "Specify explicit artifact_id or artifact_sha256.",
        )

    return candidates[0]


def build_artifact_validation_snapshot(
    evidence_list: list[ValidationEvidenceRecord],
    *,
    model: ModelRecord,
    version: ModelVersionRecord,
    artifact: ArtifactRecord,
    backend: str,
    backend_version: str,
    device_type: str,
    device_hardware_identity: str | None,
    precision: str,
    input_signature: str,
    policy_version: str = "combined_v1",
    require_hardware_identity: bool = False,
) -> ArtifactBatchValidationSnapshot:
    """Build an immutable discrete batch-eligibility snapshot strictly for one artifact.

    Never interpolates intermediate batch sizes between min and max. Any batch size
    with a ``VALIDATED_FAIL`` record is excluded from ``passed_batch_sizes``.
    When ``require_hardware_identity=True``, an omitted/blank hardware identity
    produces an empty snapshot so CUDA deployments never inherit foreign-GPU evidence.
    """
    passed: set[int] = set()
    failed: set[int] = set()
    cleaned_hw = device_hardware_identity.strip() if device_hardware_identity else None
    hw_id = cleaned_hw or ""

    if not (require_hardware_identity and not cleaned_hw):
        for rec in evidence_list:
            hw_ok = cleaned_hw is None or rec.device_hardware_identity == cleaned_hw
            if not (
                rec.artifact_id == artifact.id
                and rec.artifact_digest.lower() == artifact.sha256_digest.lower()
                and rec.backend == backend
                and rec.backend_version == backend_version
                and rec.device_type == device_type
                and hw_ok
                and rec.precision == precision
                and rec.input_signature == input_signature
                and rec.validation_policy_version == policy_version
            ):
                continue
            if rec.validation_status is ValidationOutcome.VALIDATED_PASS:
                passed.add(rec.batch_size)
            elif rec.validation_status is ValidationOutcome.VALIDATED_FAIL:
                failed.add(rec.batch_size)

    # Fail-safe: any recorded failure overrides a passing record for the same batch size.
    passed -= failed
    return ArtifactBatchValidationSnapshot(
        model_id=model.normalized_name,
        model_version=version.version,
        artifact_id=str(artifact.id),
        artifact_sha256=artifact.sha256_digest,
        backend=backend,
        backend_version=backend_version,
        device_type=device_type,
        device_hardware_identity=hw_id,
        precision=precision,
        input_signature=input_signature,
        policy_version=policy_version,
        passed_batch_sizes=frozenset(passed),
        failed_batch_sizes=frozenset(failed),
    )


async def resolve_verified_model_spec(
    *,
    registry: ModelRegistryService,
    store: ArtifactStore,
    model: ModelRecord,
    version: ModelVersionRecord,
    backend_version: str,
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    device_hardware_identity: str | None = None,
    batch_size: int = 1,
    require_validation_evidence: bool = True,
    max_batch_size: int = 32,
    warmup_iterations: int = 1,
    artifact_id: UUID | None = None,
    artifact_sha256: str | None = None,
    artifact_format: ArtifactFormat | None = None,
    instance_id: str | None = None,
    require_hardware_identity: bool | None = None,
    allow_tf32: bool = False,
    onnx_graph_opt_level: str = "all",
    onnx_enable_io_binding: bool = False,
    onnx_cudnn_conv_algo_search: str = "EXHAUSTIVE",
    trt_source_onnx_sha256: str | None = None,
    trt_profile_id: str | None = None,
    trt_builder_opt_level: int = 3,
    trt_workspace_limit_bytes: int | None = None,
    trt_fp16_io: bool = False,
) -> tuple[ModelSpec, ArtifactRecord]:
    """Deterministically resolve, verify, and translate a registered artifact into ``ModelSpec``.

    Returns ``(model_spec, selected_artifact_record)``.
    """
    artifacts = await registry.list_artifacts_for_version(version.id)
    artifact = select_deterministic_artifact(
        artifacts,
        model=model,
        version=version,
        artifact_format=artifact_format,
        artifact_id=artifact_id,
        artifact_sha256=artifact_sha256,
    )
    resolved_backend = backend_for_artifact_format(artifact.artifact_format)

    if not store.exists(artifact.storage_key):
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_MISSING,
            f"Artifact file missing for '{model.normalized_name}:{version.version}'.",
        )
    if not store.verify(artifact.storage_key, artifact.sha256_digest):
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_CORRUPT,
            f"Artifact checksum mismatch for '{model.normalized_name}:{version.version}'.",
        )

    evidence = None
    snapshot: ArtifactBatchValidationSnapshot | None = None
    enforce_hw = (
        require_hardware_identity
        if require_hardware_identity is not None
        else (require_validation_evidence and device is DeviceKind.CUDA)
    )
    if require_validation_evidence:
        if enforce_hw and not (device_hardware_identity and device_hardware_identity.strip()):
            raise RegistryError(
                RegistryErrorCode.PRECISION_NOT_VALIDATED,
                "STANDARD CUDA deployments require a verified device_hardware_identity "
                "matching validation evidence.",
            )
        ev_list = await registry.list_validation_records_for_version(version.id)
        in_shape = tuple(int(d) for d in version.input_schema["shape"])
        in_dtype = str(version.input_schema.get("dtype", "float32"))
        base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
        norm_in, norm_mean, norm_std = extract_normalization_config(version.model_metadata)
        sig = format_execution_config_signature(
            input_signature=base_sig,
            backend=resolved_backend.value,
            device_type=device.value,
            allow_tf32=allow_tf32,
            onnx_graph_opt_level=onnx_graph_opt_level,
            onnx_enable_io_binding=onnx_enable_io_binding,
            onnx_cudnn_conv_algo_search=onnx_cudnn_conv_algo_search,
            trt_engine_sha256=artifact.sha256_digest,
            trt_profile_id=trt_profile_id,
            trt_builder_opt_level=trt_builder_opt_level,
            trt_fp16_io=trt_fp16_io,
            normalize_input=norm_in,
            input_mean=norm_mean,
            input_std=norm_std,
        )
        evidence = match_validation_evidence(
            ev_list,
            artifact=artifact,
            backend=resolved_backend.value,
            backend_version=backend_version,
            device_type=device.value,
            device_hardware_identity=device_hardware_identity,
            precision=precision.value,
            batch_size=batch_size,
            input_signature=sig,
            require_hardware_identity=enforce_hw,
        )
        snapshot = build_artifact_validation_snapshot(
            ev_list,
            model=model,
            version=version,
            artifact=artifact,
            backend=resolved_backend.value,
            backend_version=backend_version,
            device_type=device.value,
            device_hardware_identity=device_hardware_identity,
            precision=precision.value,
            input_signature=sig,
            require_hardware_identity=enforce_hw,
        )

    resolved_path = store.get(artifact.storage_key)
    spec = build_engine_model_spec(
        model=model,
        version=version,
        artifact=artifact,
        evidence=evidence,
        backend=resolved_backend,
        device=device,
        precision=precision,
        execution_mode=(
            ExecutionMode.STANDARD if require_validation_evidence else ExecutionMode.EXPERIMENTAL
        ),
        max_batch_size=max_batch_size,
        warmup_iterations=warmup_iterations,
        artifact_path=str(resolved_path),
        instance_id=instance_id,
        allow_tf32=allow_tf32,
        onnx_graph_opt_level=onnx_graph_opt_level,
        onnx_enable_io_binding=onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=onnx_cudnn_conv_algo_search,
        trt_source_onnx_sha256=trt_source_onnx_sha256,
        trt_profile_id=trt_profile_id,
        trt_builder_opt_level=trt_builder_opt_level,
        trt_workspace_limit_bytes=trt_workspace_limit_bytes,
        trt_fp16_io=trt_fp16_io,
    )
    if snapshot is not None:
        spec = replace(spec, validation_snapshot=snapshot)
    return spec, artifact
