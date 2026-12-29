"""Scoped API key management routes."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status

from backend.api.dependencies import get_auth_service, require_permission
from backend.api.v1_schemas import (
    ApiKeyCreatedResponse,
    ApiKeyCreateRequest,
    ApiKeySummaryResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.auth.service import AuthError, AuthService
from backend.core.logging import get_request_id

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


@router.post(
    "",
    response_model=ApiKeyCreatedResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create scoped API key (secret returned once)",
)
async def create_api_key(
    payload: ApiKeyCreateRequest,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.API_KEYS_MANAGE))
    ],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> ApiKeyCreatedResponse:
    try:
        created = await auth_service.create_api_key(
            principal=principal,
            name=payload.name,
            scopes=payload.scopes,
            expires_in_days=payload.expires_in_days,
            correlation_id=get_request_id(),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    rec = created.record
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return ApiKeyCreatedResponse(
        id=rec.id,
        name=rec.name,
        public_id=rec.public_id,
        scopes=list(rec.scopes),
        created_at=rec.created_at,
        expires_at=rec.expires_at,
        revoked_at=rec.revoked_at,
        last_used_at=rec.last_used_at,
        secret_key=created.plaintext_key,
    )


@router.get("", response_model=list[ApiKeySummaryResponse], summary="List API keys (no secrets)")
async def list_api_keys(
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.API_KEYS_MANAGE))
    ],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> list[ApiKeySummaryResponse]:
    rows = await auth_service.list_api_keys(principal)
    return [
        ApiKeySummaryResponse(
            id=r.id,
            name=r.name,
            public_id=r.public_id,
            scopes=list(r.scopes),
            created_at=r.created_at,
            expires_at=r.expires_at,
            revoked_at=r.revoked_at,
            last_used_at=r.last_used_at,
        )
        for r in rows
    ]


@router.delete(
    "/{key_id}",
    response_model=ApiKeySummaryResponse,
    summary="Revoke an API key immediately",
)
async def revoke_api_key(
    key_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.API_KEYS_MANAGE))
    ],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> ApiKeySummaryResponse:
    try:
        r = await auth_service.revoke_api_key(
            principal=principal,
            key_id=key_id,
            correlation_id=get_request_id(),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return ApiKeySummaryResponse(
        id=r.id,
        name=r.name,
        public_id=r.public_id,
        scopes=list(r.scopes),
        created_at=r.created_at,
        expires_at=r.expires_at,
        revoked_at=r.revoked_at,
        last_used_at=r.last_used_at,
    )
