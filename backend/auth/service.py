"""Authentication, refresh-token rotation, API key lifecycle, and audit service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.auth.api_keys import (
    generate_api_key,
    parse_api_key_public_id,
    verify_api_key_digest,
)
from backend.auth.passwords import hash_password, verify_dummy_password, verify_password
from backend.auth.permissions import (
    AuthenticatedPrincipal,
    Permission,
    Role,
    validate_requested_scopes,
)
from backend.auth.tokens import (
    TokenError,
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_opaque_token,
)
from backend.core.profiling import time_stage
from backend.database.models.auth import ApiKeyORM, UserORM
from backend.database.repositories.auth_repo import AuthConflictError, AuthRepository
from backend.database.session import session_scope


class AuthError(Exception):
    """Domain authentication/authorization error mapped cleanly to HTTP responses."""

    def __init__(self, code: str, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class AuthConfig:
    """Authentication token configuration passed from typed settings."""

    jwt_secret: str
    jwt_issuer: str = "infergrid"
    jwt_audience: str = "infergrid-api"
    access_token_ttl_s: int = 900  # 15 min
    refresh_token_ttl_s: int = 604800  # 7 days
    last_used_debounce_s: int = 0


@dataclass(frozen=True)
class TokenPair:
    """Issued access token + opaque refresh token pair."""

    access_token: str
    access_expires_at: datetime
    refresh_token: str
    refresh_expires_at: datetime
    token_type: str = "bearer"  # noqa: S105


@dataclass(frozen=True)
class CreatedApiKey:
    """API key DB row paired with its ONE-TIME plaintext secret."""

    record: ApiKeyORM
    plaintext_key: str


class AuthService:
    """Coordinates user login, session rotation, API keys, and security audits."""

    def __init__(
        self,
        repo: AuthRepository,
        config: AuthConfig,
        *,
        security_session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._repo = repo
        self._cfg = config
        self._security_session_factory = security_session_factory

    async def _persist_isolated_security_event(
        self,
        *,
        actor: str,
        event_type: str,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        revoke_all_for_user: UUID | None = None,
        revoke_session_digest: str | None = None,
    ) -> None:
        """Persist security audits/revocations in a dedicated DB transaction.

        Never commits the caller's request session, preventing unrelated pending
        writes from being committed when an auth check subsequently raises 401/403.
        """
        if self._security_session_factory is not None:
            async with session_scope(self._security_session_factory) as sec_session:
                sec_repo = AuthRepository(sec_session)
                if revoke_all_for_user is not None:
                    await sec_repo.revoke_all_user_sessions(revoke_all_for_user)
                if revoke_session_digest is not None:
                    srow = await sec_repo.get_session_by_digest(
                        revoke_session_digest, for_update=True
                    )
                    if srow is not None:
                        await sec_repo.revoke_session(srow)
                await sec_repo.append_security_event(
                    actor=actor,
                    event_type=event_type,
                    correlation_id=correlation_id,
                    metadata=metadata,
                )
            return

        # Fallback when invoked standalone without a dedicated session factory
        if revoke_all_for_user is not None:
            await self._repo.revoke_all_user_sessions(revoke_all_for_user)
        if revoke_session_digest is not None:
            srow = await self._repo.get_session_by_digest(revoke_session_digest, for_update=True)
            if srow is not None:
                await self._repo.revoke_session(srow)
        await self._repo.append_security_event(
            actor=actor,
            event_type=event_type,
            correlation_id=correlation_id,
            metadata=metadata,
        )

    async def bootstrap_user(
        self,
        *,
        email: str,
        password: str,
        display_name: str,
        role: Role,
        actor: str = "cli:bootstrap",
        correlation_id: str | None = None,
    ) -> UserORM:
        """Create a local user account explicitly (no default credentials shipped)."""
        pw_hash = hash_password(password)
        try:
            user = await self._repo.create_user(
                email=email,
                password_hash=pw_hash,
                display_name=display_name,
                role=role.value,
                is_active=True,
            )
        except AuthConflictError as exc:
            raise AuthError("user_exists", "A user with that email already exists.", 409) from exc
        await self._repo.append_security_event(
            actor=actor,
            event_type="user.created",
            correlation_id=correlation_id,
            metadata={"user_id": str(user.id), "role": user.role},
        )
        return user

    async def login(
        self,
        *,
        email: str,
        password: str,
        correlation_id: str | None = None,
    ) -> tuple[UserORM, TokenPair]:
        """Verify credentials with generic errors and open a rotatable refresh session."""
        user = await self._repo.get_user_by_email(email)
        if user is None:
            verify_dummy_password(password)
            await self._persist_isolated_security_event(
                actor="anonymous",
                event_type="auth.login_failed",
                correlation_id=correlation_id,
                metadata={"reason": "invalid_credentials"},
            )
            raise AuthError("invalid_credentials", "Invalid email or password.", 401)

        if not verify_password(password, user.password_hash):
            await self._persist_isolated_security_event(
                actor=f"user:{user.id}",
                event_type="auth.login_failed",
                correlation_id=correlation_id,
                metadata={"reason": "invalid_credentials"},
            )
            raise AuthError("invalid_credentials", "Invalid email or password.", 401)

        if not user.is_active:
            await self._persist_isolated_security_event(
                actor=f"user:{user.id}",
                event_type="auth.login_blocked_disabled",
                correlation_id=correlation_id,
            )
            raise AuthError("account_disabled", "Account is disabled.", 403)

        await self._repo.touch_user_login(user)
        pair = await self._issue_session_tokens(user)
        await self._repo.append_security_event(
            actor=f"user:{user.id}",
            event_type="auth.login_succeeded",
            correlation_id=correlation_id,
            metadata={"role": user.role},
        )
        return user, pair

    async def _refresh_in_repo(
        self,
        repo: AuthRepository,
        *,
        refresh_token: str,
        correlation_id: str | None = None,
    ) -> tuple[UserORM | None, TokenPair | None, AuthError | None]:
        """Execute complete refresh validation/rotation/revocation inside one transaction.

        Returns ``(user, pair, error)`` instead of raising inside the transaction
        so security revocations and audit rows commit cleanly and row locks are
        released *before* raising the HTTP-facing ``AuthError``.
        """
        digest = hash_opaque_token(refresh_token)
        session_row = await repo.get_session_by_digest(digest, for_update=True)
        if session_row is None:
            return (
                None,
                None,
                AuthError("invalid_refresh_token", "Invalid or expired refresh token.", 401),
            )

        if session_row.revoked_at is not None:
            # Refresh token replay detected -> revoke entire active session family atomically.
            await repo.revoke_all_user_sessions(session_row.user_id)
            await repo.append_security_event(
                actor=f"user:{session_row.user_id}",
                event_type="auth.refresh_reuse_detected",
                correlation_id=correlation_id,
                metadata={"session_id": str(session_row.id)},
            )
            return (
                None,
                None,
                AuthError("invalid_refresh_token", "Invalid or expired refresh token.", 401),
            )

        now = datetime.now(tz=UTC)
        if session_row.expires_at <= now:
            await repo.revoke_session(session_row)
            await repo.append_security_event(
                actor=f"user:{session_row.user_id}",
                event_type="auth.refresh_expired",
                correlation_id=correlation_id,
                metadata={"session_id": str(session_row.id)},
            )
            return (
                None,
                None,
                AuthError("invalid_refresh_token", "Invalid or expired refresh token.", 401),
            )

        user = await repo.get_user_by_id(session_row.user_id)
        if user is None or not user.is_active:
            await repo.revoke_session(session_row)
            await repo.append_security_event(
                actor=f"user:{session_row.user_id}",
                event_type="auth.refresh_blocked_disabled",
                correlation_id=correlation_id,
                metadata={"session_id": str(session_row.id)},
            )
            return None, None, AuthError("account_disabled", "Account is disabled.", 403)

        access_tok, access_exp = create_access_token(
            user_id=user.id,
            role=user.role,
            secret=self._cfg.jwt_secret,
            issuer=self._cfg.jwt_issuer,
            audience=self._cfg.jwt_audience,
            ttl_seconds=self._cfg.access_token_ttl_s,
        )
        refresh_tok = generate_refresh_token()
        refresh_exp = now + timedelta(seconds=self._cfg.refresh_token_ttl_s)
        new_session = await repo.create_session(
            user_id=user.id,
            refresh_token_digest=hash_opaque_token(refresh_tok),
            expires_at=refresh_exp,
        )
        await repo.revoke_session(session_row, replaced_by_id=new_session.id)
        await repo.append_security_event(
            actor=f"user:{user.id}",
            event_type="auth.token_refreshed",
            correlation_id=correlation_id,
            metadata={"old_session_id": str(session_row.id), "new_session_id": str(new_session.id)},
        )
        return (
            user,
            TokenPair(
                access_token=access_tok,
                access_expires_at=access_exp,
                refresh_token=refresh_tok,
                refresh_expires_at=refresh_exp,
            ),
            None,
        )

    async def refresh(
        self,
        *,
        refresh_token: str,
        correlation_id: str | None = None,
    ) -> tuple[UserORM, TokenPair]:
        """Rotate a refresh token atomically inside a dedicated transaction.

        Never acquires a second transaction while holding a ``SELECT FOR UPDATE``
        lock on ``auth_sessions``, eliminating self-blocking deadlocks on expired,
        disabled, or replayed refresh tokens while keeping unrelated pending writes
        on the caller's request session completely isolated.
        """
        if self._security_session_factory is not None:
            async with session_scope(self._security_session_factory) as refresh_session:
                user, pair, err = await self._refresh_in_repo(
                    AuthRepository(refresh_session),
                    refresh_token=refresh_token,
                    correlation_id=correlation_id,
                )
        else:
            user, pair, err = await self._refresh_in_repo(
                self._repo,
                refresh_token=refresh_token,
                correlation_id=correlation_id,
            )

        # Row lock is now released and security state is durably committed.
        if err is not None:
            raise err
        if user is None or pair is None:
            raise AuthError("invalid_refresh_token", "Invalid or expired refresh token.", 401)
        return user, pair

    async def logout(
        self,
        *,
        refresh_token: str,
        actor: str,
        correlation_id: str | None = None,
    ) -> None:
        """Revoke the provided refresh session (idempotent)."""
        digest = hash_opaque_token(refresh_token)
        session_row = await self._repo.get_session_by_digest(digest)
        if session_row is not None:
            await self._repo.revoke_session(session_row)
        await self._repo.append_security_event(
            actor=actor,
            event_type="auth.logout",
            correlation_id=correlation_id,
        )

    async def authenticate_access_token(self, token: str) -> AuthenticatedPrincipal:
        """Validate JWT and verify live user record is still active (no stale roles)."""
        with time_stage("auth_jwt_ms"):
            try:
                claims = decode_access_token(
                    token,
                    secret=self._cfg.jwt_secret,
                    issuer=self._cfg.jwt_issuer,
                    audience=self._cfg.jwt_audience,
                )
            except TokenError as exc:
                raise AuthError("invalid_token", str(exc), 401) from exc

        with time_stage("auth_owner_lookup_ms"):
            user = await self._repo.get_user_by_id(claims.user_id)
        if user is None or not user.is_active:
            raise AuthError("unauthorized", "Authentication required.", 401)

        return AuthenticatedPrincipal(
            user_id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=Role(user.role),
            auth_method="jwt",
        )

    async def authenticate_api_key(self, plaintext_key: str) -> AuthenticatedPrincipal:
        """Look up and verify an API key live against PostgreSQL (never stale cache)."""
        public_id = parse_api_key_public_id(plaintext_key)
        if public_id is None:
            raise AuthError("invalid_api_key", "Invalid API key.", 401)

        with time_stage("auth_api_key_lookup_ms"):
            joined_getter = getattr(self._repo, "get_api_key_with_owner_by_public_id", None)
            if callable(joined_getter):
                pair = await joined_getter(public_id)
                row, owner = pair if pair is not None else (None, None)
            else:
                row = await self._repo.get_api_key_by_public_id(public_id)
                owner = None
        with time_stage("auth_verify_ms"):
            valid = row is not None and verify_api_key_digest(plaintext_key, row.key_digest)
        if row is None or not valid:
            raise AuthError("invalid_api_key", "Invalid API key.", 401)

        if row.revoked_at is not None:
            raise AuthError("api_key_revoked", "API key has been revoked.", 401)

        now = datetime.now(tz=UTC)
        if row.expires_at is not None and row.expires_at <= now:
            raise AuthError("api_key_expired", "API key has expired.", 401)

        if owner is None:
            with time_stage("auth_owner_lookup_ms"):
                owner = await self._repo.get_user_by_id(row.user_id)
        if owner is None or not owner.is_active:
            raise AuthError("unauthorized", "API key owner account is inactive.", 401)

        debounce_s = self._cfg.last_used_debounce_s
        should_touch = debounce_s <= 0 or (
            row.last_used_at is None or (now - row.last_used_at) >= timedelta(seconds=debounce_s)
        )
        if should_touch:
            with time_stage("auth_last_used_update_ms"):
                cond_touch = getattr(self._repo, "touch_api_key_used_conditional", None)
                if debounce_s > 0 and callable(cond_touch):
                    await cond_touch(row.id, debounce_s=debounce_s)
                else:
                    await self._repo.touch_api_key_used(row)
        owner_role = Role(owner.role)
        # Never allow API key scopes to exceed owner's current role permissions.
        valid_scopes = frozenset(
            Permission(s) for s in row.scopes if s in {p.value for p in Permission}
        )
        return AuthenticatedPrincipal(
            user_id=owner.id,
            email=owner.email,
            display_name=owner.display_name,
            role=owner_role,
            auth_method="api_key",
            api_key_id=row.id,
            scopes=valid_scopes,
        )

    async def create_api_key(
        self,
        *,
        principal: AuthenticatedPrincipal,
        name: str,
        scopes: list[str],
        expires_in_days: int | None = None,
        correlation_id: str | None = None,
    ) -> CreatedApiKey:
        """Issue a scoped API key whose plaintext secret is returned strictly once."""
        if not name.strip():
            raise AuthError("invalid_input", "API key name must not be empty.", 400)
        try:
            clean_scopes = validate_requested_scopes(principal.role, scopes)
        except ValueError as exc:
            raise AuthError("invalid_scopes", str(exc), 403) from exc

        expires_at: datetime | None = None
        if expires_in_days is not None:
            if expires_in_days <= 0 or expires_in_days > 3650:
                raise AuthError("invalid_input", "expires_in_days must be 1..3650.", 400)
            expires_at = datetime.now(tz=UTC) + timedelta(days=expires_in_days)

        generated = generate_api_key()
        row = await self._repo.create_api_key(
            user_id=principal.user_id,
            name=name,
            public_id=generated.public_id,
            key_digest=generated.key_digest,
            scopes=clean_scopes,
            expires_at=expires_at,
        )
        await self._repo.append_security_event(
            actor=principal.actor_label,
            event_type="api_key.created",
            correlation_id=correlation_id,
            metadata={
                "api_key_id": str(row.id),
                "public_id": row.public_id,
                "scopes": clean_scopes,
            },
        )
        return CreatedApiKey(record=row, plaintext_key=generated.plaintext_key)

    async def list_api_keys(self, principal: AuthenticatedPrincipal) -> list[ApiKeyORM]:
        if principal.role is Role.ADMIN:
            return await self._repo.list_api_keys(user_id=None)
        return await self._repo.list_api_keys(user_id=principal.user_id)

    async def revoke_api_key(
        self,
        *,
        principal: AuthenticatedPrincipal,
        key_id: UUID,
        correlation_id: str | None = None,
    ) -> ApiKeyORM:
        row = await self._repo.get_api_key_by_id(key_id)
        if row is None:
            raise AuthError("not_found", "API key not found.", 404)
        if principal.role is not Role.ADMIN and row.user_id != principal.user_id:
            raise AuthError("forbidden", "Insufficient permissions to revoke this API key.", 403)
        await self._repo.revoke_api_key(row)
        await self._repo.append_security_event(
            actor=principal.actor_label,
            event_type="api_key.revoked",
            correlation_id=correlation_id,
            metadata={"api_key_id": str(row.id), "public_id": row.public_id},
        )
        return row

    async def record_audit(
        self,
        *,
        actor: str,
        event_type: str,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._repo.append_security_event(
            actor=actor,
            event_type=event_type,
            correlation_id=correlation_id,
            metadata=metadata,
        )

    async def _issue_session_tokens(self, user: UserORM) -> TokenPair:
        pair, _ = await self._issue_session_tokens_with_id(user)
        return pair

    async def _issue_session_tokens_with_id(self, user: UserORM) -> tuple[TokenPair, UUID]:
        access_tok, access_exp = create_access_token(
            user_id=user.id,
            role=user.role,
            secret=self._cfg.jwt_secret,
            issuer=self._cfg.jwt_issuer,
            audience=self._cfg.jwt_audience,
            ttl_seconds=self._cfg.access_token_ttl_s,
        )
        refresh_tok = generate_refresh_token()
        refresh_exp = datetime.now(tz=UTC) + timedelta(seconds=self._cfg.refresh_token_ttl_s)
        session_row = await self._repo.create_session(
            user_id=user.id,
            refresh_token_digest=hash_opaque_token(refresh_tok),
            expires_at=refresh_exp,
        )
        return (
            TokenPair(
                access_token=access_tok,
                access_expires_at=access_exp,
                refresh_token=refresh_tok,
                refresh_expires_at=refresh_exp,
            ),
            session_row.id,
        )
