"""FastAPI dependency providers for DB sessions, auth, RBAC, and rate limiting."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth.api_keys import API_KEY_PREFIX
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.auth.service import AuthConfig, AuthError, AuthService
from backend.core.config import Settings
from backend.core.profiling import get_active_stage_record, time_stage
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import session_scope
from backend.rate_limiting.limiter import RateLimiterUnavailableError, RedisRateLimiter
from backend.rate_limiting.policies import RateLimitPolicy
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def resolve_client_ip(request: Request, settings: Settings) -> str:
    """Resolve client IP without trusting arbitrary ``X-Forwarded-For`` headers."""
    peer_ip = request.client.host if request.client is not None else "unknown"
    if peer_ip in settings.trusted_proxy_ips:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            first_hop = forwarded.split(",", 1)[0].strip()
            if first_hop:
                return first_hop
    return peer_ip


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured or unavailable.",
        )
    async with session_scope(factory) as session:
        yield session


def get_auth_config(settings: Annotated[Settings, Depends(get_app_settings)]) -> AuthConfig:
    if not settings.jwt_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication secret is not configured.",
        )
    return AuthConfig(
        jwt_secret=settings.jwt_secret,
        jwt_issuer=settings.jwt_issuer,
        jwt_audience=settings.jwt_audience,
        access_token_ttl_s=settings.access_token_ttl_s,
        refresh_token_ttl_s=settings.refresh_token_ttl_s,
        last_used_debounce_s=settings.api_key_last_used_debounce_s,
    )


def get_auth_service(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    cfg: Annotated[AuthConfig, Depends(get_auth_config)],
) -> AuthService:
    factory = getattr(request.app.state, "db_session_factory", None)
    return AuthService(AuthRepository(session), cfg, security_session_factory=factory)


def get_artifact_store(request: Request) -> LocalArtifactStore:
    store: LocalArtifactStore | None = getattr(request.app.state, "artifact_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Artifact storage is not initialized.",
        )
    return store


def get_registry_service(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    store: Annotated[LocalArtifactStore, Depends(get_artifact_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> ModelRegistryService:
    return ModelRegistryService(
        SqlAlchemyRegistryRepository(session),
        store,
        trt_manifest_signing_key=settings.trt_manifest_signing_key,
    )


def get_inference_gateway(request: Request) -> InferenceGatewayService:
    gateway: InferenceGatewayService = request.app.state.inference_gateway
    return gateway


def get_rate_limiter(request: Request) -> RedisRateLimiter | None:
    limiter: RedisRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    return limiter


async def enforce_rate_limit(
    request: Request,
    response: Response,
    policy_name: str,
    subject: str,
) -> None:
    policies: dict[str, RateLimitPolicy] = request.app.state.rate_policies
    policy = policies[policy_name]
    limiter = get_rate_limiter(request)
    if limiter is None:
        if policy.fail_closed:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Rate-limiting backend is unavailable.",
            )
        return
    try:
        res = await limiter.check(policy, subject)
    except RateLimiterUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    for header_k, header_v in res.headers().items():
        response.headers[header_k] = header_v
    if not res.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers=res.headers(),
        )


async def enforce_rate_limits_many(
    request: Request,
    response: Response,
    checks: list[tuple[str, str]],
) -> None:
    """Evaluate multiple rate-limit policies in one Redis Lua round-trip."""
    policies: dict[str, RateLimitPolicy] = request.app.state.rate_policies
    resolved = [(policies[name], subject) for name, subject in checks]
    limiter = get_rate_limiter(request)
    if limiter is None:
        for policy, _ in resolved:
            if policy.fail_closed:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Rate-limiting backend is unavailable.",
                )
        return
    try:
        results = await limiter.check_many(resolved)
    except RateLimiterUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    for res in results:
        for header_k, header_v in res.headers().items():
            response.headers[header_k] = header_v
        if not res.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry later.",
                headers=res.headers(),
            )


def extract_auth_credentials(
    authorization: str | None,
    x_api_key: str | None,
) -> tuple[str | None, str | None]:
    """Extract ``(raw_api_key, bearer_token)`` or raise HTTP 401."""
    raw_api_key: str | None = x_api_key.strip() if x_api_key else None
    bearer_token: str | None = None

    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].strip()
            if candidate.startswith(API_KEY_PREFIX):
                raw_api_key = candidate
            else:
                bearer_token = candidate
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authorization header scheme.",
            )

    if not raw_api_key and not bearer_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return raw_api_key, bearer_token


async def get_current_principal(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_app_settings)],
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> AuthenticatedPrincipal:
    """Authenticate caller in a short-lived DB transaction and release immediately.

    Unlike injecting ``get_auth_service`` (which holds a FastAPI ``yield`` DB
    session open for the entire request/response lifetime), this helper opens
    an isolated ``session_scope``, validates live JWT/API-key state against
    PostgreSQL, materializes an immutable ``AuthenticatedPrincipal``, commits
    (e.g. ``last_used_at`` for API keys), and returns the connection to the pool
    *before* rate limiting, body decoding, admission, scheduling, or GPU work.
    """
    raw_api_key, bearer_token = extract_auth_credentials(authorization, x_api_key)

    cfg = get_auth_config(settings)
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured or unavailable.",
        )

    # Short-lived DB transaction: closed before rate limiting, body decode, admission, or GPU work.
    try:
        with time_stage("auth_total_ms", accumulate=False):
            async with session_scope(
                factory,
                profile_bucket="auth",
                readonly=(bearer_token is not None and not raw_api_key),
            ) as auth_session:
                auth_service = AuthService(
                    AuthRepository(auth_session),
                    cfg,
                    security_session_factory=factory,
                )
                if raw_api_key:
                    principal = await auth_service.authenticate_api_key(raw_api_key)
                    subject = f"apikey:{principal.api_key_id}"
                elif bearer_token:
                    principal = await auth_service.authenticate_access_token(bearer_token)
                    subject = f"user:{principal.user_id}"
                else:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Authentication required.",
                    )
        rec = get_active_stage_record()
        if rec is not None:
            rec.auth_method = principal.auth_method
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    with time_stage("rate_limit_api_ms"):
        await enforce_rate_limit(request, response, "api", subject)
    return principal


def require_permission(
    permission: Permission,
) -> Callable[..., Coroutine[Any, Any, AuthenticatedPrincipal]]:
    async def _checker(
        principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    ) -> AuthenticatedPrincipal:
        if not principal.has_permission(permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return principal

    return _checker


def raise_for_registry_error(exc: RegistryError) -> None:
    """Translate domain ``RegistryError`` codes into consistent HTTP errors."""
    status_map: dict[RegistryErrorCode, int] = {
        RegistryErrorCode.MODEL_NOT_FOUND: status.HTTP_404_NOT_FOUND,
        RegistryErrorCode.VERSION_NOT_FOUND: status.HTTP_404_NOT_FOUND,
        RegistryErrorCode.ARTIFACT_MISSING: status.HTTP_404_NOT_FOUND,
        RegistryErrorCode.MODEL_ALREADY_EXISTS: status.HTTP_409_CONFLICT,
        RegistryErrorCode.VERSION_ALREADY_EXISTS: status.HTTP_409_CONFLICT,
        RegistryErrorCode.TAG_ALREADY_EXISTS: status.HTTP_409_CONFLICT,
        RegistryErrorCode.VERSION_IMMUTABLE: status.HTTP_409_CONFLICT,
        RegistryErrorCode.INVALID_STATE_TRANSITION: status.HTTP_409_CONFLICT,
        RegistryErrorCode.INVALID_INPUT: status.HTTP_400_BAD_REQUEST,
        RegistryErrorCode.INVALID_VERSION: status.HTTP_400_BAD_REQUEST,
        RegistryErrorCode.CHECKSUM_MISMATCH: status.HTTP_400_BAD_REQUEST,
        RegistryErrorCode.ARTIFACT_CORRUPT: status.HTTP_409_CONFLICT,
        RegistryErrorCode.ARTIFACT_TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
        RegistryErrorCode.INVALID_STORAGE_KEY: status.HTTP_400_BAD_REQUEST,
        RegistryErrorCode.PRECISION_NOT_VALIDATED: status.HTTP_409_CONFLICT,
    }
    code = status_map.get(exc.code, status.HTTP_400_BAD_REQUEST)
    raise HTTPException(status_code=code, detail=exc.message) from exc
