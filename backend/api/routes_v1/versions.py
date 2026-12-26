"""Model version, streaming artifact upload, archival, and validation evidence routes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)

from backend.api.dependencies import (
    enforce_rate_limit,
    get_app_settings,
    get_registry_service,
    raise_for_registry_error,
    require_permission,
)
from backend.api.v1_schemas import (
    ArtifactResponse,
    ValidationRecordResponse,
    VersionResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.core.config import Settings
from backend.core.logging import get_request_id
from backend.registry.contracts import ArtifactFormat
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService

router = APIRouter(prefix="/versions", tags=["versions"])


@router.get("/{version_id}", response_model=VersionResponse, summary="Get version details")
async def get_version(
    version_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> VersionResponse:
    try:
        ver = await registry.get_version_by_id(version_id)
        model = await registry.get_model_by_id(ver.model_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return VersionResponse(
        id=ver.id,
        model_id=ver.model_id,
        version=ver.version,
        framework=ver.framework,
        input_schema=ver.input_schema,
        output_schema=ver.output_schema,
        model_metadata=ver.model_metadata,
        status=ver.status.value,
        created_at=ver.created_at,
        archived_at=ver.archived_at,
    )


@router.post(
    "/{version_id}/artifacts",
    response_model=ArtifactResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Stream upload a verified model weight artifact",
)
async def upload_artifact(
    version_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.ARTIFACTS_WRITE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    file: Annotated[UploadFile, File(...)],
    artifact_format: Annotated[str, Form()] = ArtifactFormat.PYTORCH_STATE_DICT.value,
    expected_sha256: Annotated[str | None, Form()] = None,
) -> ArtifactResponse:
    await enforce_rate_limit(request, response, "artifact_upload", principal.actor_label)

    try:
        ver = await registry.get_version_by_id(version_id)
        model = await registry.get_model_by_id(ver.model_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_mutate_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    try:
        fmt = ArtifactFormat(artifact_format)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported artifact format '{artifact_format}'.",
        ) from exc

    tmp_path: Path | None = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".upload") as tmp_file:
            tmp_path = Path(tmp_file.name)
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="Artifact upload exceeds maximum allowed size.",
                    )
                tmp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded artifact file is empty.",
            )

        artifact = await registry.register_artifact(
            version_id=version_id,
            source_path=tmp_path,
            artifact_format=fmt,
            expected_sha256=expected_sha256.strip() if expected_sha256 else None,
            actor=principal.actor_label,
            correlation_id=get_request_id(),
        )
        meta_cache = getattr(request.app.state, "inference_metadata_cache", None)
        if meta_cache is not None:
            meta_cache.invalidate_version(version_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return ArtifactResponse(
        id=artifact.id,
        model_version_id=artifact.model_version_id,
        artifact_format=artifact.artifact_format.value,
        storage_backend=artifact.storage_backend,
        sha256_digest=artifact.sha256_digest,
        size_bytes=artifact.size_bytes,
        metadata=artifact.metadata,
        created_at=artifact.created_at,
    )


@router.get(
    "/{version_id}/artifacts",
    response_model=list[ArtifactResponse],
    summary="List artifacts attached to a version (no filesystem paths exposed)",
)
async def list_artifacts(
    version_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> list[ArtifactResponse]:
    try:
        ver = await registry.get_version_by_id(version_id)
        model = await registry.get_model_by_id(ver.model_id)
        artifacts = await registry.list_artifacts_for_version(version_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return [
        ArtifactResponse(
            id=a.id,
            model_version_id=a.model_version_id,
            artifact_format=a.artifact_format.value,
            storage_backend=a.storage_backend,
            sha256_digest=a.sha256_digest,
            size_bytes=a.size_bytes,
            metadata=a.metadata,
            created_at=a.created_at,
        )
        for a in artifacts
    ]


@router.post("/{version_id}/archive", response_model=VersionResponse, summary="Archive a version")
async def archive_version(
    version_id: UUID,
    request: Request,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_ARCHIVE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> VersionResponse:
    try:
        ver = await registry.get_version_by_id(version_id)
        model = await registry.get_model_by_id(ver.model_id)
        if not principal.can_mutate_model(model):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
        archived = await registry.archive_version(
            version_id=version_id,
            actor=principal.actor_label,
            correlation_id=get_request_id(),
        )
        meta_cache = getattr(request.app.state, "inference_metadata_cache", None)
        if meta_cache is not None:
            meta_cache.invalidate_version(version_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    return VersionResponse(
        id=archived.id,
        model_id=archived.model_id,
        version=archived.version,
        framework=archived.framework,
        input_schema=archived.input_schema,
        output_schema=archived.output_schema,
        model_metadata=archived.model_metadata,
        status=archived.status.value,
        created_at=archived.created_at,
        archived_at=archived.archived_at,
    )


@router.get(
    "/{version_id}/validation",
    response_model=list[ValidationRecordResponse],
    summary="List digest-pinned numerical validation evidence",
)
async def list_validation_records(
    version_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> list[ValidationRecordResponse]:
    try:
        ver = await registry.get_version_by_id(version_id)
        model = await registry.get_model_by_id(ver.model_id)
        recs = await registry.list_validation_records_for_version(version_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return [
        ValidationRecordResponse(
            id=r.id,
            artifact_id=r.artifact_id,
            artifact_digest=r.artifact_digest,
            backend=r.backend,
            backend_version=r.backend_version,
            device_type=r.device_type,
            device_hardware_identity=r.device_hardware_identity,
            precision=r.precision,
            batch_size=r.batch_size,
            input_signature=r.input_signature,
            validation_policy_version=r.validation_policy_version,
            numerical_metrics=r.numerical_metrics,
            validation_status=r.validation_status.value,
            created_at=r.created_at,
        )
        for r in recs
    ]
