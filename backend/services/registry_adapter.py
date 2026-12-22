"""Deterministic artifact selection and verified adapter to engine ModelSpec."""

from __future__ import annotations

from uuid import UUID

from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelSpec,
    PrecisionKind,
)

from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.provenance import build_engine_model_spec, match_validation_evidence
from backend.registry.service import ModelRegistryService
from backend.storage.base import ArtifactStore


def select_deterministic_artifact(
    artifacts: list[ArtifactRecord],
    *,
    model: ModelRecord,
    version: ModelVersionRecord,
    artifact_format: ArtifactFormat = ArtifactFormat.PYTORCH_STATE_DICT,
    artifact_id: UUID | None = None,
    artifact_sha256: str | None = None,
) -> ArtifactRecord:
    """Select exactly one compatible artifact deterministically or reject ambiguity.

    Rules:
    - Only artifacts belonging to ``version.id`` with matching ``artifact_format`` qualify.
    - If ``artifact_id`` is provided, match strictly by immutable UUID (and digest if given).
    - Else if ``artifact_sha256`` is provided, match strictly by digest; reject 0 or >1 matches.
    - Else allow automatic selection strictly when exactly ONE compatible artifact exists.
      Reject multiple compatible artifacts as ambiguous rather than picking the first row.
    """
    candidates = [
        a
        for a in artifacts
        if a.model_version_id == version.id and a.artifact_format is artifact_format
    ]
    if not candidates:
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_MISSING,
            f"No {artifact_format.value} artifact registered for "
            f"'{model.normalized_name}:{version.version}'.",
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
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Ambiguous artifact selection: {len(candidates)} compatible "
            f"{artifact_format.value} artifacts exist for "
            f"'{model.normalized_name}:{version.version}' ({ids}). "
            "Specify explicit artifact_id or artifact_sha256.",
        )

    return candidates[0]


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
) -> tuple[ModelSpec, ArtifactRecord]:
    """Deterministically resolve, verify, and translate a registered artifact into ``ModelSpec``.

    Returns ``(model_spec, selected_artifact_record)``.
    """
    artifacts = await registry.list_artifacts_for_version(version.id)
    artifact = select_deterministic_artifact(
        artifacts,
        model=model,
        version=version,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        artifact_id=artifact_id,
        artifact_sha256=artifact_sha256,
    )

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
    return spec, artifact
