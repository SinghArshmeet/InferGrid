"""Async PostgreSQL repository for users, API keys, sessions, and security audit logs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.models.auth import (
    ApiKeyORM,
    AuthSessionORM,
    SecurityAuditEventORM,
    UserORM,
)


class AuthConflictError(Exception):
    """Raised when a unique constraint fails in the auth repository."""


class AuthRepository:
    """Persistence helper operating inside an externally managed ``AsyncSession``."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_user(
        self,
        *,
        email: str,
        password_hash: str,
        display_name: str,
        role: str,
        is_active: bool = True,
    ) -> UserORM:
        row = UserORM(
            email=email.strip().lower(),
            password_hash=password_hash,
            display_name=display_name.strip(),
            role=role,
            is_active=is_active,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise AuthConflictError("A user with that email already exists.") from exc
        return row

    async def get_user_by_id(self, user_id: UUID) -> UserORM | None:
        return await self._session.get(UserORM, user_id)

    async def get_user_by_email(self, email: str) -> UserORM | None:
        stmt = select(UserORM).where(UserORM.email == email.strip().lower())
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def touch_user_login(self, user: UserORM) -> None:
        user.last_login_at = datetime.now(tz=UTC)
        await self._session.flush()

    async def create_session(
        self,
        *,
        user_id: UUID,
        refresh_token_digest: str,
        expires_at: datetime,
    ) -> AuthSessionORM:
        row = AuthSessionORM(
            user_id=user_id,
            refresh_token_digest=refresh_token_digest,
            expires_at=expires_at,
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def get_session_by_digest(
        self, digest: str, *, for_update: bool = False
    ) -> AuthSessionORM | None:
        stmt = select(AuthSessionORM).where(AuthSessionORM.refresh_token_digest == digest)
        if for_update:
            stmt = stmt.with_for_update()
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def revoke_session(
        self,
        session_row: AuthSessionORM,
        *,
        replaced_by_id: UUID | None = None,
    ) -> None:
        if session_row.revoked_at is None:
            session_row.revoked_at = datetime.now(tz=UTC)
        if replaced_by_id is not None:
            session_row.replaced_by_session_id = replaced_by_id
        await self._session.flush()

    async def revoke_all_user_sessions(self, user_id: UUID) -> None:
        now = datetime.now(tz=UTC)
        await self._session.execute(
            update(AuthSessionORM)
            .where(AuthSessionORM.user_id == user_id, AuthSessionORM.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        await self._session.flush()

    async def create_api_key(
        self,
        *,
        user_id: UUID,
        name: str,
        public_id: str,
        key_digest: str,
        scopes: list[str],
        expires_at: datetime | None,
    ) -> ApiKeyORM:
        row = ApiKeyORM(
            user_id=user_id,
            name=name.strip(),
            public_id=public_id,
            key_digest=key_digest,
            scopes=scopes,
            expires_at=expires_at,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise AuthConflictError("API key identifier collision; retry.") from exc
        return row

    async def get_api_key_by_public_id(self, public_id: str) -> ApiKeyORM | None:
        stmt = select(ApiKeyORM).where(ApiKeyORM.public_id == public_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_api_key_with_owner_by_public_id(
        self, public_id: str
    ) -> tuple[ApiKeyORM, UserORM] | None:
        stmt = (
            select(ApiKeyORM, UserORM)
            .join(UserORM, UserORM.id == ApiKeyORM.user_id)
            .where(ApiKeyORM.public_id == public_id)
        )
        row = (await self._session.execute(stmt)).first()
        if row is None:
            return None
        return row[0], row[1]

    async def get_api_key_by_id(self, key_id: UUID) -> ApiKeyORM | None:
        return await self._session.get(ApiKeyORM, key_id)

    async def list_api_keys(
        self,
        *,
        user_id: UUID | None = None,
    ) -> list[ApiKeyORM]:
        stmt = select(ApiKeyORM)
        if user_id is not None:
            stmt = stmt.where(ApiKeyORM.user_id == user_id)
        stmt = stmt.order_by(ApiKeyORM.created_at.desc(), ApiKeyORM.id)
        return list((await self._session.execute(stmt)).scalars().all())

    async def revoke_api_key(self, row: ApiKeyORM) -> None:
        if row.revoked_at is None:
            row.revoked_at = datetime.now(tz=UTC)
            await self._session.flush()

    async def touch_api_key_used(self, row: ApiKeyORM) -> None:
        row.last_used_at = datetime.now(tz=UTC)
        await self._session.flush()

    async def touch_api_key_used_conditional(self, key_id: UUID, *, debounce_s: int) -> bool:
        now = datetime.now(tz=UTC)
        stmt = update(ApiKeyORM).where(ApiKeyORM.id == key_id)
        if debounce_s > 0:
            cutoff = now - timedelta(seconds=debounce_s)
            stmt = stmt.where(
                (ApiKeyORM.last_used_at.is_(None)) | (ApiKeyORM.last_used_at < cutoff)
            )
        res = await self._session.execute(stmt.values(last_used_at=now))
        await self._session.flush()
        return bool(getattr(res, "rowcount", 0))

    async def append_security_event(
        self,
        *,
        actor: str,
        event_type: str,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SecurityAuditEventORM:
        row = SecurityAuditEventORM(
            actor=actor,
            event_type=event_type,
            correlation_id=correlation_id,
            event_metadata=metadata or {},
        )
        self._session.add(row)
        await self._session.flush()
        return row
