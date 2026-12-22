"""Model registry REST endpoints (models + model versions)."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.api.dependencies import (
    get_registry_service,
    raise_for_registry_error,
    require_permission,
)
from backend.api.v1_schemas import (
    ModelCreateRequest,
    ModelListResponse,
    ModelResponse,
    VersionCreateRequest,
    VersionListResponse,
    VersionResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
from backend.core.logging import get_request_id
from backend.registry.contracts import ModelRecord, ModelVersionRecord
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService

router = APIRouter(prefix="/models", tags=["models"])


def _model_resp(m: ModelRecord) -> ModelResponse:
    return ModelResponse(
        id=m.id,
        name=m.name,
        normalized_name=m.normalized_name,
        description=m.description,
        task_type=m.task_type,
        architecture=m.architecture,
        owner_user_id=m.owner_user_id,
        visibility=m.visibility,
        created_at=m.created_at,
        updated_at=m.updated_at,
        archived_at=m.archived_at,
    )


def _ver_resp(v: ModelVersionRecord) -> VersionResponse:
    return VersionResponse(
        id=v.id,
        model_id=v.model_id,
        version=v.version,
        framework=v.framework,
        input_schema=v.input_schema,
        output_schema=v.output_schema,
        model_metadata=v.model_metadata,
        status=v.status.value,
        created_at=v.created_at,
        archived_at=v.archived_at,
    )


@router.get("", response_model=ModelListResponse, summary="List permitted models")
async def list_models(
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    include_archived: bool = False,
    architecture: str | None = None,
    task_type: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ModelListResponse:
    if principal.role is Role.ADMIN:
        rows = await registry.list_models(
            include_archived=include_archived,
            architecture=architecture,
            task_type=task_type,
            limit=limit,
            offset=offset,
        )
    else:
        rows = await registry.list_models(
            include_archived=include_archived,
            architecture=architecture,
            task_type=task_type,
            owner_user_id=principal.user_id,
            include_shared=True,
            limit=limit,
            offset=offset,
        )
    return ModelListResponse(items=[_model_resp(r) for r in rows], limit=limit, offset=offset)


@router.post(
    "",
    response_model=ModelResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new logical model",
)
async def create_model(
    payload: ModelCreateRequest,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_WRITE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> ModelResponse:
    try:
        model = await registry.register_model(
            name=payload.name,
            description=payload.description,
            task_type=payload.task_type,
            architecture=payload.architecture,
            owner_user_id=principal.user_id,
            visibility=payload.visibility,
            actor=principal.actor_label,
            correlation_id=get_request_id(),
        )
    except RegistryError as exc:
        raise_for_registry_error(exc)
    return _model_resp(model)


@router.get("/{model_id}", response_model=ModelResponse, summary="Get model metadata")
async def get_model(
    model_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> ModelResponse:
    try:
        model = await registry.get_model_by_id(model_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return _model_resp(model)


@router.post("/{model_id}/archive", response_model=ModelResponse, summary="Archive a model")
async def archive_model(
    model_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_ARCHIVE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> ModelResponse:
    try:
        model = await registry.get_model_by_id(model_id)
        if not principal.can_mutate_model(model):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
        archived = await registry.archive_model(
            model_id=model_id,
            actor=principal.actor_label,
            correlation_id=get_request_id(),
        )
    except RegistryError as exc:
        raise_for_registry_error(exc)
    return _model_resp(archived)


@router.get(
    "/{model_id}/versions",
    response_model=VersionListResponse,
    summary="List versions (numeric semver descending)",
)
async def list_versions(
    model_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_READ))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    include_archived: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> VersionListResponse:
    try:
        model = await registry.get_model_by_id(model_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)
    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    rows = await registry.list_versions(
        model_id,
        include_archived=include_archived,
        limit=limit,
        offset=offset,
    )
    return VersionListResponse(items=[_ver_resp(r) for r in rows], limit=limit, offset=offset)


@router.post(
    "/{model_id}/versions",
    response_model=VersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an immutable model version",
)
async def create_version(
    model_id: UUID,
    payload: VersionCreateRequest,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.MODELS_WRITE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
) -> VersionResponse:
    try:
        model = await registry.get_model_by_id(model_id)
        if not principal.can_mutate_model(model):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
        ver = await registry.create_version(
            model_id=model_id,
            version=payload.version,
            framework=payload.framework,
            input_schema=payload.input_schema,
            output_schema=payload.output_schema,
            model_metadata=payload.model_metadata,
            actor=principal.actor_label,
            correlation_id=get_request_id(),
        )
    except RegistryError as exc:
        raise_for_registry_error(exc)
    return _ver_resp(ver)
