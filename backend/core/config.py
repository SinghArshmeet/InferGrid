"""Typed environment-based configuration for InferGrid."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnvironment(StrEnum):
    """Supported deployment environments."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    """Supported log severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(StrEnum):
    """Supported log output formats."""

    CONSOLE = "console"
    JSON = "json"


class Settings(BaseSettings):
    """Application settings loaded and validated from environment variables.

    All variables use the ``INFERGRID_`` prefix (for example,
    ``INFERGRID_API_PORT=9000``). Values may also be supplied in a local
    ``.env`` file during development.
    """

    model_config = SettingsConfigDict(
        env_prefix="INFERGRID_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        frozen=True,
    )

    app_name: str = Field(default="InferGrid", description="Human-readable service name.")
    app_version: str = Field(default="0.1.0", description="Semantic application version.")
    environment: AppEnvironment = Field(
        default=AppEnvironment.DEVELOPMENT,
        description="Runtime environment (development, testing, staging, production).",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode (disallowed in production).",
    )
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Minimum log severity to emit.",
    )
    log_format: LogFormat | None = Field(
        default=None,
        description=(
            "Log output format ('console' or 'json'). Defaults to 'console' in "
            "development/testing and 'json' in staging/production."
        ),
    )
    api_host: str = Field(
        default="127.0.0.1",
        description="Network interface address for the HTTP server.",
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="TCP port for the HTTP server.",
    )
    api_prefix: str = Field(
        default="/api/v1",
        description="URL prefix for versioned API routes.",
    )

    @field_validator("app_name", "app_version", "api_host")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty or whitespace")
        return stripped

    @field_validator("api_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith("/"):
            raise ValueError("api_prefix must start with '/'")
        if any(ch.isspace() for ch in stripped):
            raise ValueError("api_prefix must not contain whitespace")
        if len(stripped) > 1 and stripped.endswith("/"):
            raise ValueError("api_prefix must not end with a trailing '/'")
        if "//" in stripped:
            raise ValueError("api_prefix must not contain consecutive slashes")
        return stripped

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("environment", "log_format", mode="before")
    @classmethod
    def _normalize_lowercase_enum(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip().lower()
            return stripped or None
        return value

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> Settings:
        if self.environment is AppEnvironment.PRODUCTION and self.debug:
            raise ValueError("debug mode must be disabled when environment is 'production'")
        return self

    @property
    def resolved_log_format(self) -> LogFormat:
        """Return the effective log format after applying environment defaults."""
        if self.log_format is not None:
            return self.log_format
        if self.environment in {AppEnvironment.PRODUCTION, AppEnvironment.STAGING}:
            return LogFormat.JSON
        return LogFormat.CONSOLE


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from the environment."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached Settings instance (primarily for tests)."""
    get_settings.cache_clear()
