"""Verified adapter linking persisted registry artifacts to engine ModelSpec."""

from __future__ import annotations

from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelSpec,
    PrecisionKind,
)

from backend.registry.contracts import ArtifactFormat, ModelRecord, ModelVersionRecord
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.provenance import build_engine_model_spec, match_validation_evidence
from backend.registry.service import ModelRegistryService
from backend.storage.base import ArtifactStore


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
) -> tuple[ModelSpec, str]:
    """Resolve artifact path, verify SHA-256 integrity, and build an engine ``ModelSpec``.

    Returns ``(model_spec, artifact_sha256_digest)``.
    """
    artifacts = await registry.list_artifacts_for_version(version.id)
    pt_artifacts = [a for a in artifacts if a.artifact_format is ArtifactFormat.PYTORCH_STATE_DICT]
    if not pt_artifacts:
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_MISSING,
            f"No PyTorch artifact registered for '{model.normalized_name}:{version.version}'.",
        )
    artifact = pt_artifacts[0]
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
    if require_validation_evidence:
        ev_list = await registry.list_validation_records_for_version(version.id)
        in_shape = tuple(int(d) for d in version.input_schema["shape"])
        in_dtype = str(version.input_schema.get("dtype", "float32"))
        sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
        evidence = match_validation_evidence(
            ev_list,
            artifact=artifact,
            backend=BackendType.PYTORCH.value,
            backend_version=backend_version,
            device_type=device.value,
            device_hardware_identity=device_hardware_identity,
            precision=precision.value,
            batch_size=batch_size,
            input_signature=sig,
        )

    resolved_path = store.get(artifact.storage_key)
    spec = build_engine_model_spec(
        model=model,
        version=version,
        artifact=artifact,
        evidence=evidence,
        backend=BackendType.PYTORCH,
        device=device,
        precision=precision,
        execution_mode=(
            ExecutionMode.STANDARD if require_validation_evidence else ExecutionMode.EXPERIMENTAL
        ),
        max_batch_size=max_batch_size,
        warmup_iterations=warmup_iterations,
        artifact_path=str(resolved_path),
    )
    return spec, artifact.sha256_digest
