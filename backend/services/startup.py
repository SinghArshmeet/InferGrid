"""Explicit development startup loader for trusted registered model versions."""

from __future__ import annotations

from uuid import UUID

from engine.contracts.configuration import DeviceKind, PrecisionKind
from engine.contracts.metadata import ModelLifecycleState
from engine.runtime.manager import RuntimeManager
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.core.config import StartupModelConfig
from backend.core.logging import get_logger
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import session_scope
from backend.registry.contracts import ArtifactFormat, VersionStatus
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.services.registry_adapter import (
    backend_for_artifact_format,
    resolve_verified_model_spec,
    select_deterministic_artifact,
)
from backend.storage.base import ArtifactStore

logger = get_logger(__name__)


def _detect_torch_version() -> str:
    try:
        import torch

        return str(torch.__version__)
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to load startup models when inference is enabled."
        ) from exc


def _detect_backend_version(artifact_format: ArtifactFormat) -> str:
    if artifact_format is ArtifactFormat.ONNX:
        try:
            import onnxruntime as ort

            return str(ort.__version__)
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required to load ONNX startup models when inference is enabled."
            ) from exc
    return _detect_torch_version()


async def load_startup_models(
    *,
    configs: list[StartupModelConfig],
    session_factory: async_sessionmaker[AsyncSession],
    store: ArtifactStore,
    runtime: RuntimeManager,
    gateway: InferenceGatewayService,
) -> list[LoadedModelProvenance]:
    """Validate, verify, load, and warm up explicitly configured startup models.

    Raises on any invalid configuration, archived/non-READY status, missing or
    corrupt artifact, precision violation, or worker load failure. Callers must
    clean up worker/pool resources on exception.
    """
    if not configs:
        return []

    loaded: list[LoadedModelProvenance] = []

    for cfg in configs:
        parsed_artifact_id: UUID | None = None
        if cfg.artifact_id is not None:
            try:
                parsed_artifact_id = UUID(cfg.artifact_id)
            except ValueError as exc:
                raise RuntimeError(
                    f"Invalid startup artifact_id '{cfg.artifact_id}' for '{cfg.model_name}'."
                ) from exc

        async with session_scope(session_factory) as session:
            registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await registry.get_model_by_name(cfg.model_name)
            if model.archived_at is not None:
                raise RegistryError(
                    RegistryErrorCode.INVALID_STATE_TRANSITION,
                    f"Startup model '{model.normalized_name}' is archived.",
                )

            versions = await registry.list_versions(model.id, include_archived=True, limit=1000)
            version = next((v for v in versions if v.version == cfg.version), None)
            if version is None:
                raise RegistryError(
                    RegistryErrorCode.VERSION_NOT_FOUND,
                    f"Startup model '{model.normalized_name}:{cfg.version}' not found.",
                )
            if version.archived_at is not None or version.status is not VersionStatus.READY:
                raise RegistryError(
                    RegistryErrorCode.INVALID_STATE_TRANSITION,
                    f"Startup model '{model.normalized_name}:{version.version}' is not READY "
                    f"(status={version.status.value}).",
                )

            device = DeviceKind(cfg.device)
            precision = PrecisionKind(cfg.precision)
            artifacts = await registry.list_artifacts_for_version(version.id)
            chosen_artifact = select_deterministic_artifact(
                artifacts,
                model=model,
                version=version,
                artifact_format=None,
                artifact_id=parsed_artifact_id,
                artifact_sha256=cfg.artifact_sha256,
            )
            backend_version = _detect_backend_version(chosen_artifact.artifact_format)
            backend_type = backend_for_artifact_format(chosen_artifact.artifact_format)
            spec, artifact = await resolve_verified_model_spec(
                registry=registry,
                store=store,
                model=model,
                version=version,
                backend_version=backend_version,
                device=device,
                precision=precision,
                device_hardware_identity=cfg.device_hardware_identity,
                batch_size=cfg.validation_batch_size,
                require_validation_evidence=cfg.require_validation_evidence,
                max_batch_size=cfg.max_batch_size,
                warmup_iterations=cfg.warmup_iterations,
                artifact_id=chosen_artifact.id,
                artifact_sha256=chosen_artifact.sha256_digest,
            )

        # DB session is now closed before worker load & GPU warm-up.
        status = runtime.load_model(spec)
        if status.state is not ModelLifecycleState.READY:
            raise RuntimeError(
                f"Startup model '{model.normalized_name}:{version.version}' failed to reach READY "
                f"(state={status.state.value})."
            )

        prov = LoadedModelProvenance(
            model_id=model.id,
            normalized_name=model.normalized_name,
            version_id=version.id,
            version=version.version,
            artifact_id=artifact.id,
            artifact_sha256=artifact.sha256_digest,
            device=device.value,
            precision=precision.value,
            validation_snapshot=spec.validation_snapshot,
            backend=backend_type.value,
        )
        gateway.register_loaded_provenance(prov)
        loaded.append(prov)
        logger.info(
            "startup_model_loaded",
            model=model.normalized_name,
            version=version.version,
            artifact_id=str(artifact.id),
            device=device.value,
            precision=precision.value,
        )

    return loaded
