"""Registry business logic service with repository dependency inversion."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ConsistencyReport,
    ModelRecord,
    ModelVersionRecord,
    RegistryEventRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
    VersionStatus,
    VersionTagRecord,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.validation import (
    ensure_version_transition,
    normalize_model_name,
    validate_version_tag,
)
from backend.registry.versioning import SemanticVersion
from backend.storage.base import ArtifactStore


class RegistryRepositoryProtocol(Protocol):
    """Persistence contract implemented by the PostgreSQL SQLAlchemy repository."""

    async def create_model(
        self,
        *,
        name: str,
        normalized_name: str,
        description: str,
        task_type: str,
        architecture: str,
        owner_user_id: UUID | None = None,
        visibility: str = "private",
    ) -> ModelRecord: ...

    async def get_model_by_id(self, model_id: UUID) -> ModelRecord | None: ...

    async def get_model_by_normalized_name(self, normalized_name: str) -> ModelRecord | None: ...

    async def list_models(
        self,
        *,
        include_archived: bool = False,
        architecture: str | None = None,
        task_type: str | None = None,
        owner_user_id: UUID | None = None,
        include_shared: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelRecord]: ...

    async def archive_model(self, model_id: UUID) -> ModelRecord: ...

    async def create_version(
        self,
        *,
        model_id: UUID,
        version: SemanticVersion,
        framework: str,
        input_schema: dict[str, Any],
        output_schema: dict[str, Any],
        model_metadata: dict[str, Any],
        status: VersionStatus,
    ) -> ModelVersionRecord: ...

    async def get_version(self, model_id: UUID, version_str: str) -> ModelVersionRecord | None: ...

    async def get_version_by_id(self, version_id: UUID) -> ModelVersionRecord | None: ...

    async def list_versions(
        self,
        model_id: UUID,
        *,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelVersionRecord]: ...

    async def update_version_status(
        self,
        version_id: UUID,
        new_status: VersionStatus,
    ) -> ModelVersionRecord: ...

    async def archive_version(self, version_id: UUID) -> ModelVersionRecord: ...

    async def create_artifact(
        self,
        *,
        model_version_id: UUID,
        artifact_format: ArtifactFormat,
        storage_backend: str,
        storage_key: str,
        sha256_digest: str,
        size_bytes: int,
        source_artifact_id: UUID | None,
        metadata: dict[str, Any],
    ) -> ArtifactRecord: ...

    async def list_artifacts_for_version(self, version_id: UUID) -> list[ArtifactRecord]: ...

    async def list_all_artifacts(self) -> list[ArtifactRecord]: ...

    async def create_validation_record(
        self,
        *,
        artifact_id: UUID,
        artifact_digest: str,
        backend: str,
        backend_version: str,
        device_type: str,
        device_hardware_identity: str,
        precision: str,
        batch_size: int,
        input_signature: str,
        validation_policy_version: str,
        numerical_metrics: dict[str, Any],
        validation_status: ValidationOutcome,
    ) -> ValidationEvidenceRecord: ...

    async def list_validation_records(
        self,
        artifact_id: UUID,
    ) -> list[ValidationEvidenceRecord]: ...

    async def add_tag(self, model_version_id: UUID, tag: str) -> VersionTagRecord: ...

    async def append_event(
        self,
        *,
        event_type: str,
        model_id: UUID | None,
        version_id: UUID | None,
        actor: str,
        metadata: dict[str, Any],
        correlation_id: str | None,
    ) -> RegistryEventRecord: ...


def _fsync_dir(directory: Path) -> None:
    """Fsync a directory fd so newly linked immutable sidecars are crash-durable."""
    import os

    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _verify_existing_trt_manifest(dest_manifest: Path, manifest_bytes: bytes) -> None:
    """Verify an existing sidecar is a regular file with byte-identical metadata."""
    import hmac

    from engine.tensorrt.contracts import read_regular_file_bytes_no_follow

    existing = read_regular_file_bytes_no_follow(
        dest_manifest, max_bytes=1024 * 1024, label="existing TensorRT manifest sidecar"
    )
    if not hmac.compare_digest(existing, manifest_bytes):
        raise RegistryError(
            RegistryErrorCode.ARTIFACT_CORRUPT,
            "Refusing to overwrite existing immutable TensorRT manifest sidecar "
            "with different metadata.",
        )


def _write_trt_manifest_sidecar(engine_blob_path: Path, manifest_bytes: bytes) -> None:
    """Atomically publish the verified TensorRT manifest sidecar without overwrite.

    Uses ``os.link()`` onto ``dest_manifest`` so concurrent writers (threads or
    independent processes) cannot replace an existing manifest even when both
    observe it missing before writing. ``os.link()`` also refuses to follow or
    replace a symlink at ``dest_manifest``.
    """
    import contextlib
    import os
    import tempfile

    from engine.tensorrt.contracts import manifest_path_for

    dest_manifest = manifest_path_for(engine_blob_path)
    if dest_manifest.exists() or dest_manifest.is_symlink():
        _verify_existing_trt_manifest(dest_manifest, manifest_bytes)
        return

    fd, tmp_name = tempfile.mkstemp(
        prefix=".trt-manifest-", suffix=".tmp", dir=str(dest_manifest.parent)
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(manifest_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp_name, dest_manifest)
        except FileExistsError:
            _verify_existing_trt_manifest(dest_manifest, manifest_bytes)
            return
        _fsync_dir(dest_manifest.parent)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)


class ModelRegistryService:
    """High-level registry operations coordinating DB persistence and artifact storage."""

    def __init__(
        self,
        repo: RegistryRepositoryProtocol,
        artifact_store: ArtifactStore,
        *,
        trt_manifest_signing_key: str | None = None,
    ) -> None:
        self._repo = repo
        self._store = artifact_store
        self._trt_manifest_signing_key = trt_manifest_signing_key

    async def register_model(
        self,
        *,
        name: str,
        description: str,
        task_type: str,
        architecture: str,
        owner_user_id: UUID | None = None,
        visibility: str = "private",
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ModelRecord:
        if visibility not in {"private", "shared"}:
            raise RegistryError(
                RegistryErrorCode.INVALID_INPUT,
                f"Invalid model visibility '{visibility}'. Allowed: private, shared.",
            )
        normalized = normalize_model_name(name)
        model = await self._repo.create_model(
            name=name.strip(),
            normalized_name=normalized,
            description=description,
            task_type=task_type.strip(),
            architecture=architecture.strip().lower(),
            owner_user_id=owner_user_id,
            visibility=visibility,
        )
        await self._repo.append_event(
            event_type="model.registered",
            model_id=model.id,
            version_id=None,
            actor=actor,
            metadata={"normalized_name": normalized, "architecture": model.architecture},
            correlation_id=correlation_id,
        )
        return model

    async def get_model_by_id(self, model_id: UUID) -> ModelRecord:
        model = await self._repo.get_model_by_id(model_id)
        if model is None:
            raise RegistryError(RegistryErrorCode.MODEL_NOT_FOUND, f"Model '{model_id}' not found.")
        return model

    async def list_models(
        self,
        *,
        include_archived: bool = False,
        architecture: str | None = None,
        task_type: str | None = None,
        owner_user_id: UUID | None = None,
        include_shared: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelRecord]:
        return await self._repo.list_models(
            include_archived=include_archived,
            architecture=architecture,
            task_type=task_type,
            owner_user_id=owner_user_id,
            include_shared=include_shared,
            limit=limit,
            offset=offset,
        )

    async def get_version_by_id(self, version_id: UUID) -> ModelVersionRecord:
        ver = await self._repo.get_version_by_id(version_id)
        if ver is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        return ver

    async def list_artifacts_for_version(self, version_id: UUID) -> list[ArtifactRecord]:
        await self.get_version_by_id(version_id)
        return await self._repo.list_artifacts_for_version(version_id)

    async def list_validation_records_for_version(
        self, version_id: UUID
    ) -> list[ValidationEvidenceRecord]:
        await self.get_version_by_id(version_id)
        artifacts = await self._repo.list_artifacts_for_version(version_id)
        records: list[ValidationEvidenceRecord] = []
        for art in artifacts:
            records.extend(await self._repo.list_validation_records(art.id))
        return records

    async def get_model_by_name(self, name: str) -> ModelRecord:
        normalized = normalize_model_name(name)
        model = await self._repo.get_model_by_normalized_name(normalized)
        if model is None:
            raise RegistryError(RegistryErrorCode.MODEL_NOT_FOUND, f"Model '{name}' not found.")
        return model

    async def create_version(
        self,
        *,
        model_id: UUID,
        version: str,
        framework: str,
        input_schema: dict[str, Any],
        output_schema: dict[str, Any],
        model_metadata: dict[str, Any] | None = None,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ModelVersionRecord:
        parsed = SemanticVersion.parse(version)
        await self.get_model_by_id(model_id)
        ver = await self._repo.create_version(
            model_id=model_id,
            version=parsed,
            framework=framework.strip().lower(),
            input_schema=input_schema,
            output_schema=output_schema,
            model_metadata=model_metadata or {},
            status=VersionStatus.REGISTERED,
        )
        await self._repo.append_event(
            event_type="version.created",
            model_id=model_id,
            version_id=ver.id,
            actor=actor,
            metadata={"version": str(parsed), "framework": ver.framework},
            correlation_id=correlation_id,
        )
        return ver

    async def list_versions(
        self,
        model_id: UUID,
        *,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelVersionRecord]:
        return await self._repo.list_versions(
            model_id,
            include_archived=include_archived,
            limit=limit,
            offset=offset,
        )

    async def resolve_latest_eligible_version(self, model_id: UUID) -> ModelVersionRecord:
        """Return highest numeric semantic version in ``READY`` (non-archived) state."""
        versions = await self._repo.list_versions(model_id, include_archived=False, limit=1000)
        eligible = [v for v in versions if v.status is VersionStatus.READY]
        if not eligible:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"No READY non-archived version available for model '{model_id}'.",
            )
        return max(
            eligible,
            key=lambda v: SemanticVersion(v.version_major, v.version_minor, v.version_patch),
        )

    async def register_artifact(
        self,
        *,
        version_id: UUID,
        source_path: Path,
        artifact_format: ArtifactFormat = ArtifactFormat.PYTORCH_STATE_DICT,
        expected_sha256: str | None = None,
        source_artifact_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ArtifactRecord:
        """Stage artifact into storage first, then record metadata in PostgreSQL.

        If database persistence fails after writing a content-addressed file,
        the file is preserved rather than blindly deleted (safe recovery via
        ``inspect_consistency()`` prevents races with concurrent deduplicated
        registrations sharing the same SHA-256 key).
        """
        version = await self._repo.get_version_by_id(version_id)
        if version is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        if version.status in {VersionStatus.READY, VersionStatus.ARCHIVED}:
            raise RegistryError(
                RegistryErrorCode.VERSION_IMMUTABLE,
                f"Cannot attach artifacts to immutable version in state '{version.status.value}'.",
            )

        manifest_bytes: bytes | None = None
        verified_trt_engine_bytes: bytes | None = None
        if artifact_format is ArtifactFormat.TENSORRT_ENGINE:
            from engine.tensorrt.contracts import TensorRTEngineManifest, manifest_path_for

            src_manifest_path = manifest_path_for(source_path)
            trt_manifest = TensorRTEngineManifest.from_json_file(src_manifest_path)
            verified_trt_engine_bytes = trt_manifest.verify_before_deserialize(
                source_path,
                signing_key=self._trt_manifest_signing_key,
                require_signature=True,
                expected_engine_sha256=expected_sha256,
            )
            manifest_bytes = trt_manifest.to_json().encode("utf-8")

        if verified_trt_engine_bytes is not None:
            # Stage the EXACT verified bytes into storage — never re-read caller source_path!
            import contextlib
            import hashlib
            import os
            import tempfile

            expected_verified_sha = hashlib.sha256(verified_trt_engine_bytes).hexdigest()
            fd, staged_name = tempfile.mkstemp(prefix=".trt-verified-", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(verified_trt_engine_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                stored = self._store.put(Path(staged_name), expected_sha256=expected_verified_sha)
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(staged_name)
        else:
            stored = self._store.put(source_path, expected_sha256=expected_sha256)
        if manifest_bytes is not None:
            _write_trt_manifest_sidecar(self._store.get(stored.storage_key), manifest_bytes)
        artifact = await self._repo.create_artifact(
            model_version_id=version_id,
            artifact_format=artifact_format,
            storage_backend=stored.storage_backend,
            storage_key=stored.storage_key,
            sha256_digest=stored.sha256_digest,
            size_bytes=stored.size_bytes,
            source_artifact_id=source_artifact_id,
            metadata={**(metadata or {}), "deduplicated": stored.deduplicated},
        )
        await self._repo.append_event(
            event_type="artifact.registered",
            model_id=version.model_id,
            version_id=version.id,
            actor=actor,
            metadata={
                "artifact_id": str(artifact.id),
                "sha256_digest": artifact.sha256_digest,
                "size_bytes": artifact.size_bytes,
                "format": artifact.artifact_format.value,
            },
            correlation_id=correlation_id,
        )
        return artifact

    async def transition_version_status(
        self,
        *,
        version_id: UUID,
        target: VersionStatus,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ModelVersionRecord:
        version = await self._repo.get_version_by_id(version_id)
        if version is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        ensure_version_transition(version.status, target)

        if target is VersionStatus.READY:
            artifacts = await self._repo.list_artifacts_for_version(version_id)
            if not artifacts:
                raise RegistryError(
                    RegistryErrorCode.ARTIFACT_MISSING,
                    "Cannot mark version READY without at least one verified artifact.",
                )
            for art in artifacts:
                if not self._store.exists(art.storage_key) or not self._store.verify(
                    art.storage_key, art.sha256_digest
                ):
                    raise RegistryError(
                        RegistryErrorCode.ARTIFACT_CORRUPT,
                        f"Artifact '{art.storage_key}' missing or failed SHA-256 verification.",
                    )

        updated = await self._repo.update_version_status(version_id, target)
        await self._repo.append_event(
            event_type=f"version.{target.value}",
            model_id=version.model_id,
            version_id=version.id,
            actor=actor,
            metadata={"from": version.status.value, "to": target.value},
            correlation_id=correlation_id,
        )
        return updated

    async def record_validation_evidence(
        self,
        *,
        artifact: ArtifactRecord,
        backend: str,
        backend_version: str,
        device_type: str,
        device_hardware_identity: str,
        precision: str,
        batch_size: int,
        input_signature: str,
        validation_policy_version: str,
        numerical_metrics: dict[str, Any],
        validation_status: ValidationOutcome,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ValidationEvidenceRecord:
        rec = await self._repo.create_validation_record(
            artifact_id=artifact.id,
            artifact_digest=artifact.sha256_digest,
            backend=backend,
            backend_version=backend_version,
            device_type=device_type,
            device_hardware_identity=device_hardware_identity,
            precision=precision,
            batch_size=batch_size,
            input_signature=input_signature,
            validation_policy_version=validation_policy_version,
            numerical_metrics=numerical_metrics,
            validation_status=validation_status,
        )
        ver = await self._repo.get_version_by_id(artifact.model_version_id)
        await self._repo.append_event(
            event_type="artifact.validated",
            model_id=ver.model_id if ver else None,
            version_id=artifact.model_version_id,
            actor=actor,
            metadata={
                "artifact_id": str(artifact.id),
                "sha256_digest": artifact.sha256_digest,
                "precision": precision,
                "batch_size": batch_size,
                "status": validation_status.value,
            },
            correlation_id=correlation_id,
        )
        return rec

    async def add_tag(
        self,
        *,
        version_id: UUID,
        tag: str,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> VersionTagRecord:
        clean_tag = validate_version_tag(tag)
        ver = await self._repo.get_version_by_id(version_id)
        if ver is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        rec = await self._repo.add_tag(version_id, clean_tag)
        await self._repo.append_event(
            event_type="version.tagged",
            model_id=ver.model_id,
            version_id=version_id,
            actor=actor,
            metadata={"tag": clean_tag},
            correlation_id=correlation_id,
        )
        return rec

    async def archive_version(
        self,
        *,
        version_id: UUID,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ModelVersionRecord:
        ver = await self._repo.get_version_by_id(version_id)
        if ver is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        ensure_version_transition(ver.status, VersionStatus.ARCHIVED)
        archived = await self._repo.archive_version(version_id)
        await self._repo.append_event(
            event_type="version.archived",
            model_id=ver.model_id,
            version_id=version_id,
            actor=actor,
            metadata={"version": ver.version},
            correlation_id=correlation_id,
        )
        return archived

    async def archive_model(
        self,
        *,
        model_id: UUID,
        actor: str = "system",
        correlation_id: str | None = None,
    ) -> ModelRecord:
        await self.get_model_by_id(model_id)
        archived = await self._repo.archive_model(model_id)
        await self._repo.append_event(
            event_type="model.archived",
            model_id=model_id,
            version_id=None,
            actor=actor,
            metadata={"normalized_name": archived.normalized_name},
            correlation_id=correlation_id,
        )
        return archived

    async def inspect_consistency(self) -> ConsistencyReport:
        """Non-destructively detect missing, corrupt, or orphaned artifacts."""
        db_artifacts = await self._repo.list_all_artifacts()
        referenced_keys: set[str] = set()
        missing: list[str] = []
        corrupt: list[str] = []

        for art in db_artifacts:
            referenced_keys.add(art.storage_key)
            if not self._store.exists(art.storage_key):
                missing.append(art.storage_key)
            elif not self._store.verify(art.storage_key, art.sha256_digest):
                corrupt.append(art.storage_key)

        storage_keys = list(self._store.list_keys())
        orphans = [key for key in storage_keys if key not in referenced_keys]

        return ConsistencyReport(
            checked_db_artifacts=len(db_artifacts),
            checked_storage_keys=len(storage_keys),
            missing_in_storage=missing,
            corrupt_in_storage=corrupt,
            orphan_in_storage=orphans,
        )
