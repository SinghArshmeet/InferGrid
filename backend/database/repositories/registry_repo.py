"""Async PostgreSQL SQLAlchemy implementation of the registry repository."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.models.registry import (
    ModelArtifactORM,
    ModelORM,
    ModelVersionORM,
    RegistryEventORM,
    ValidationRecordORM,
    VersionTagORM,
)
from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    RegistryEventRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
    VersionStatus,
    VersionTagRecord,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.versioning import SemanticVersion


def _to_model(row: ModelORM) -> ModelRecord:
    return ModelRecord(
        id=row.id,
        name=row.name,
        normalized_name=row.normalized_name,
        description=row.description,
        task_type=row.task_type,
        architecture=row.architecture,
        created_at=row.created_at,
        updated_at=row.updated_at,
        owner_user_id=row.owner_user_id,
        visibility=row.visibility,
        archived_at=row.archived_at,
    )


def _to_version(row: ModelVersionORM) -> ModelVersionRecord:
    return ModelVersionRecord(
        id=row.id,
        model_id=row.model_id,
        version=row.version,
        version_major=row.version_major,
        version_minor=row.version_minor,
        version_patch=row.version_patch,
        framework=row.framework,
        input_schema=dict(row.input_schema),
        output_schema=dict(row.output_schema),
        model_metadata=dict(row.model_metadata),
        status=VersionStatus(row.status),
        created_at=row.created_at,
        archived_at=row.archived_at,
    )


def _to_artifact(row: ModelArtifactORM) -> ArtifactRecord:
    return ArtifactRecord(
        id=row.id,
        model_version_id=row.model_version_id,
        artifact_format=ArtifactFormat(row.artifact_format),
        storage_backend=row.storage_backend,
        storage_key=row.storage_key,
        sha256_digest=row.sha256_digest,
        size_bytes=row.size_bytes,
        source_artifact_id=row.source_artifact_id,
        metadata=dict(row.artifact_metadata),
        created_at=row.created_at,
    )


def _to_validation(row: ValidationRecordORM) -> ValidationEvidenceRecord:
    return ValidationEvidenceRecord(
        id=row.id,
        artifact_id=row.artifact_id,
        artifact_digest=row.artifact_digest,
        backend=row.backend,
        backend_version=row.backend_version,
        device_type=row.device_type,
        device_hardware_identity=row.device_hardware_identity,
        precision=row.precision,
        batch_size=row.batch_size,
        input_signature=row.input_signature,
        validation_policy_version=row.validation_policy_version,
        numerical_metrics=dict(row.numerical_metrics),
        validation_status=ValidationOutcome(row.validation_status),
        created_at=row.created_at,
    )


def _to_tag(row: VersionTagORM) -> VersionTagRecord:
    return VersionTagRecord(
        id=row.id,
        model_version_id=row.model_version_id,
        tag=row.tag,
        created_at=row.created_at,
    )


def _to_event(row: RegistryEventORM) -> RegistryEventRecord:
    return RegistryEventRecord(
        id=row.id,
        event_type=row.event_type,
        model_id=row.model_id,
        version_id=row.version_id,
        actor=row.actor,
        metadata=dict(row.event_metadata),
        correlation_id=row.correlation_id,
        created_at=row.created_at,
    )


class SqlAlchemyRegistryRepository:
    """Async repository executing registry persistence inside an ``AsyncSession``."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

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
    ) -> ModelRecord:
        row = ModelORM(
            name=name,
            normalized_name=normalized_name,
            description=description,
            task_type=task_type,
            architecture=architecture,
            owner_user_id=owner_user_id,
            visibility=visibility,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise RegistryError(
                RegistryErrorCode.MODEL_ALREADY_EXISTS,
                f"Model '{normalized_name}' already exists.",
            ) from exc
        return _to_model(row)

    async def get_model_by_id(self, model_id: UUID) -> ModelRecord | None:
        row = await self._session.get(ModelORM, model_id)
        return _to_model(row) if row is not None else None

    async def get_model_by_normalized_name(self, normalized_name: str) -> ModelRecord | None:
        stmt = select(ModelORM).where(ModelORM.normalized_name == normalized_name)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_model(row) if row is not None else None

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
        from sqlalchemy import or_

        stmt = select(ModelORM)
        if not include_archived:
            stmt = stmt.where(ModelORM.archived_at.is_(None))
        if architecture is not None:
            stmt = stmt.where(ModelORM.architecture == architecture.strip().lower())
        if task_type is not None:
            stmt = stmt.where(ModelORM.task_type == task_type.strip())
        if owner_user_id is not None:
            if include_shared:
                stmt = stmt.where(
                    or_(
                        ModelORM.owner_user_id == owner_user_id,
                        ModelORM.visibility == "shared",
                    )
                )
            else:
                stmt = stmt.where(ModelORM.owner_user_id == owner_user_id)
        elif include_shared:
            stmt = stmt.where(ModelORM.visibility == "shared")
        stmt = stmt.order_by(ModelORM.normalized_name, ModelORM.id).limit(limit).offset(offset)
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_model(r) for r in rows]

    async def archive_model(self, model_id: UUID) -> ModelRecord:
        row = await self._session.get(ModelORM, model_id)
        if row is None:
            raise RegistryError(RegistryErrorCode.MODEL_NOT_FOUND, f"Model '{model_id}' not found.")
        now = datetime.now(tz=UTC)
        row.archived_at = now
        row.updated_at = now
        await self._session.flush()
        return _to_model(row)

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
    ) -> ModelVersionRecord:
        row = ModelVersionORM(
            model_id=model_id,
            version=str(version),
            version_major=version.major,
            version_minor=version.minor,
            version_patch=version.patch,
            framework=framework,
            input_schema=input_schema,
            output_schema=output_schema,
            model_metadata=model_metadata,
            status=status.value,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise RegistryError(
                RegistryErrorCode.VERSION_ALREADY_EXISTS,
                f"Version '{version}' already exists for model '{model_id}'.",
            ) from exc
        return _to_version(row)

    async def get_version(self, model_id: UUID, version_str: str) -> ModelVersionRecord | None:
        stmt = select(ModelVersionORM).where(
            ModelVersionORM.model_id == model_id,
            ModelVersionORM.version == version_str,
        )
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_version(row) if row is not None else None

    async def get_version_by_id(self, version_id: UUID) -> ModelVersionRecord | None:
        row = await self._session.get(ModelVersionORM, version_id)
        return _to_version(row) if row is not None else None

    async def list_versions(
        self,
        model_id: UUID,
        *,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelVersionRecord]:
        stmt = select(ModelVersionORM).where(ModelVersionORM.model_id == model_id)
        if not include_archived:
            stmt = stmt.where(ModelVersionORM.archived_at.is_(None))
        stmt = (
            stmt.order_by(
                desc(ModelVersionORM.version_major),
                desc(ModelVersionORM.version_minor),
                desc(ModelVersionORM.version_patch),
                ModelVersionORM.id,
            )
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_version(r) for r in rows]

    async def update_version_status(
        self,
        version_id: UUID,
        new_status: VersionStatus,
    ) -> ModelVersionRecord:
        row = await self._session.get(ModelVersionORM, version_id)
        if row is None:
            raise RegistryError(
                RegistryErrorCode.VERSION_NOT_FOUND,
                f"Model version '{version_id}' not found.",
            )
        row.status = new_status.value
        if new_status is VersionStatus.ARCHIVED and row.archived_at is None:
            row.archived_at = datetime.now(tz=UTC)
        await self._session.flush()
        return _to_version(row)

    async def archive_version(self, version_id: UUID) -> ModelVersionRecord:
        return await self.update_version_status(version_id, VersionStatus.ARCHIVED)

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
    ) -> ArtifactRecord:
        row = ModelArtifactORM(
            model_version_id=model_version_id,
            artifact_format=artifact_format.value,
            storage_backend=storage_backend,
            storage_key=storage_key,
            sha256_digest=sha256_digest,
            size_bytes=size_bytes,
            source_artifact_id=source_artifact_id,
            artifact_metadata=metadata,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise RegistryError(
                RegistryErrorCode.INVALID_INPUT,
                f"Duplicate or invalid artifact record for version '{model_version_id}'.",
            ) from exc
        return _to_artifact(row)

    async def list_artifacts_for_version(self, version_id: UUID) -> list[ArtifactRecord]:
        stmt = (
            select(ModelArtifactORM)
            .where(ModelArtifactORM.model_version_id == version_id)
            .order_by(ModelArtifactORM.created_at, ModelArtifactORM.id)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_artifact(r) for r in rows]

    async def list_all_artifacts(self) -> list[ArtifactRecord]:
        stmt = select(ModelArtifactORM).order_by(ModelArtifactORM.created_at, ModelArtifactORM.id)
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_artifact(r) for r in rows]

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
    ) -> ValidationEvidenceRecord:
        row = ValidationRecordORM(
            artifact_id=artifact_id,
            artifact_digest=artifact_digest,
            backend=backend,
            backend_version=backend_version,
            device_type=device_type,
            device_hardware_identity=device_hardware_identity,
            precision=precision,
            batch_size=batch_size,
            input_signature=input_signature,
            validation_policy_version=validation_policy_version,
            numerical_metrics=numerical_metrics,
            validation_status=validation_status.value,
        )
        self._session.add(row)
        await self._session.flush()
        return _to_validation(row)

    async def list_validation_records(
        self,
        artifact_id: UUID,
    ) -> list[ValidationEvidenceRecord]:
        stmt = (
            select(ValidationRecordORM)
            .where(ValidationRecordORM.artifact_id == artifact_id)
            .order_by(desc(ValidationRecordORM.created_at), ValidationRecordORM.id)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_validation(r) for r in rows]

    async def add_tag(self, model_version_id: UUID, tag: str) -> VersionTagRecord:
        row = VersionTagORM(model_version_id=model_version_id, tag=tag)
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise RegistryError(
                RegistryErrorCode.TAG_ALREADY_EXISTS,
                f"Tag '{tag}' is already assigned to version '{model_version_id}'.",
            ) from exc
        return _to_tag(row)

    async def append_event(
        self,
        *,
        event_type: str,
        model_id: UUID | None,
        version_id: UUID | None,
        actor: str,
        metadata: dict[str, Any],
        correlation_id: str | None,
    ) -> RegistryEventRecord:
        row = RegistryEventORM(
            event_type=event_type,
            model_id=model_id,
            version_id=version_id,
            actor=actor,
            event_metadata=metadata,
            correlation_id=correlation_id,
        )
        self._session.add(row)
        await self._session.flush()
        return _to_event(row)
