"""Authentication routes: login, refresh rotation, logout, and current principal."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.api.dependencies import (
    enforce_rate_limit,
    get_app_settings,
    get_auth_service,
    get_current_principal,
    resolve_client_ip,
)
from backend.api.v1_schemas import (
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    TokenResponse,
    UserResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal
from backend.auth.service import AuthError, AuthService
from backend.core.config import Settings
from backend.core.logging import get_request_id

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse, summary="Authenticate user")
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> TokenResponse:
    client_ip = resolve_client_ip(request, settings)
    await enforce_rate_limit(request, response, "login", f"ip:{client_ip}")
    try:
        user, pair = await auth_service.login(
            email=payload.email,
            password=payload.password,
            correlation_id=get_request_id(),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return TokenResponse(
        access_token=pair.access_token,
        access_expires_at=pair.access_expires_at,
        refresh_token=pair.refresh_token,
        refresh_expires_at=pair.refresh_expires_at,
        user=UserResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,
            auth_method="jwt",
        ),
    )


@router.post("/refresh", response_model=TokenResponse, summary="Rotate refresh token")
async def refresh_tokens(
    payload: RefreshRequest,
    request: Request,
    response: Response,
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> TokenResponse:
    client_ip = resolve_client_ip(request, settings)
    await enforce_rate_limit(request, response, "login", f"refresh:{client_ip}")
    try:
        user, pair = await auth_service.refresh(
            refresh_token=payload.refresh_token,
            correlation_id=get_request_id(),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return TokenResponse(
        access_token=pair.access_token,
        access_expires_at=pair.access_expires_at,
        refresh_token=pair.refresh_token,
        refresh_expires_at=pair.refresh_expires_at,
        user=UserResponse(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=user.role,
            auth_method="jwt",
        ),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Revoke refresh session")
async def logout(
    payload: LogoutRequest,
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> Response:
    await auth_service.logout(
        refresh_token=payload.refresh_token,
        actor=principal.actor_label,
        correlation_id=get_request_id(),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=UserResponse, summary="Current authenticated identity")
async def get_me(
    response: Response,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> UserResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return UserResponse(
        id=principal.user_id,
        email=principal.email,
        display_name=principal.display_name,
        role=principal.role.value,
        auth_method=principal.auth_method,
        scopes=sorted(p.value for p in principal.scopes),
    )
