"""JWT access tokens (HS256 allowlist) and opaque refresh token utilities."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import jwt

ALLOWED_JWT_ALGORITHMS: tuple[str, ...] = ("HS256",)


class TokenError(Exception):
    """Raised when an access token is invalid, expired, or has bad claims."""


@dataclass(frozen=True)
class AccessTokenClaims:
    """Validated claims extracted from a short-lived InferGrid access token."""

    user_id: UUID
    role: str
    jti: str
    issued_at: datetime
    expires_at: datetime


def hash_opaque_token(token: str) -> str:
    """Return lowercase SHA-256 hex digest for storing opaque tokens safely."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_refresh_token() -> str:
    """Generate a high-entropy opaque refresh token."""
    return f"igr_{secrets.token_urlsafe(48)}"


def create_access_token(
    *,
    user_id: UUID,
    role: str,
    secret: str,
    issuer: str,
    audience: str,
    ttl_seconds: int,
) -> tuple[str, datetime]:
    """Create a signed HS256 JWT access token and return ``(token, expires_at)``."""
    if not secret or len(secret) < 32:
        raise ValueError("JWT secret must be at least 32 characters long.")
    now = datetime.now(tz=UTC)
    exp = now + timedelta(seconds=ttl_seconds)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "typ": "access",
        "jti": str(uuid4()),
        "iss": issuer,
        "aud": audience,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm="HS256")
    return token, exp


def decode_access_token(
    token: str,
    *,
    secret: str,
    issuer: str,
    audience: str,
) -> AccessTokenClaims:
    """Strictly validate JWT signature, algorithm allowlist, issuer, audience, and type."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=list(ALLOWED_JWT_ALGORITHMS),
            issuer=issuer,
            audience=audience,
            options={"require": ["sub", "role", "typ", "jti", "iss", "aud", "iat", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenError("Access token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise TokenError("Invalid access token.") from exc

    if payload.get("typ") != "access":
        raise TokenError("Invalid token type.")

    try:
        uid = UUID(str(payload["sub"]))
    except ValueError as exc:
        raise TokenError("Invalid subject claim.") from exc

    role = str(payload.get("role", ""))
    if role not in {"admin", "developer", "viewer"}:
        raise TokenError("Invalid role claim.")

    return AccessTokenClaims(
        user_id=uid,
        role=role,
        jti=str(payload["jti"]),
        issued_at=datetime.fromtimestamp(int(payload["iat"]), tz=UTC),
        expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
    )
