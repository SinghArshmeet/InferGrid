"""Typed PostgreSQL database configuration (Supabase PostgreSQL compatible)."""

from __future__ import annotations

import os

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Database connection and pooling settings loaded from ``INFERGRID_`` env vars."""

    model_config = SettingsConfigDict(
        env_prefix="INFERGRID_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    database_url: str = Field(
        default="postgresql+asyncpg://infergrid:change-me-local-only@127.0.0.1:5432/infergrid",
        description="Async SQLAlchemy URL for PostgreSQL (compatible with Supabase URLs).",
    )
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout_s: float = Field(default=30.0, gt=0.0)
    db_pool_pre_ping: bool = Field(default=True)
    db_pool_recycle_s: int = Field(default=1800, ge=0, le=86400)
    db_echo: bool = Field(default=False)

    @field_validator("database_url")
    @classmethod
    def _validate_postgres_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith(("postgresql+asyncpg://", "postgresql://")):
            raise ValueError(
                "database_url must use PostgreSQL scheme ('postgresql+asyncpg://' or 'postgresql://')."
            )
        return stripped

    @model_validator(mode="after")
    def _forbid_echo_in_production(self) -> DatabaseSettings:
        env_name = os.environ.get("INFERGRID_ENVIRONMENT", "").strip().lower()
        if env_name == "production" and self.db_echo:
            raise ValueError("db_echo must be disabled when INFERGRID_ENVIRONMENT is 'production'")
        return self
