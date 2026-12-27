"""Typed environment-based configuration for InferGrid."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import BaseModel, Field, field_validator, model_validator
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


class StartupModelConfig(BaseModel):
    """Explicit development startup model configuration (disabled by default)."""

    model_name: str = Field(..., min_length=1, max_length=128)
    version: str = Field(..., min_length=1, max_length=32)
    artifact_id: str | None = Field(default=None, description="Explicit artifact UUID selector.")
    artifact_sha256: str | None = Field(
        default=None, description="Explicit 64-hex SHA-256 artifact digest selector."
    )
    device: str = Field(default="cpu", pattern="^(cpu|cuda)$")
    precision: str = Field(default="fp32", pattern="^(fp32|fp16)$")
    max_batch_size: int = Field(default=32, ge=1, le=256)
    warmup_iterations: int = Field(default=1, ge=0, le=50)
    validation_batch_size: int = Field(default=1, ge=1, le=256)
    device_hardware_identity: str | None = Field(default=None, max_length=128)
    require_validation_evidence: bool = Field(default=True)

    @field_validator("artifact_sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
            raise ValueError("artifact_sha256 must be a 64-character hex string")
        return cleaned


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
    # --- Phase 5: Auth, Redis, Rate Limiting, Storage, Runtime ---
    database_url: str | None = Field(
        default=None,
        description="Optional async PostgreSQL URL (falls back to DatabaseSettings when omitted).",
    )
    redis_url: str | None = Field(
        default=None,
        description="Optional Redis URL for atomic sliding-window rate limiting.",
    )
    jwt_secret: str | None = Field(
        default=None,
        description="Signing secret for HS256 JWT access tokens (>= 32 chars).",
    )
    trt_manifest_signing_key: str | None = Field(
        default=None,
        repr=False,
        description="Server HMAC-SHA256 key authenticating TensorRT manifests (>= 32 chars).",
    )
    jwt_issuer: str = Field(default="infergrid")
    jwt_audience: str = Field(default="infergrid-api")
    access_token_ttl_s: int = Field(default=900, ge=60, le=86400)
    refresh_token_ttl_s: int = Field(default=604800, ge=300, le=2592000)
    artifact_store_root: str = Field(default="artifact_store")
    max_upload_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    max_inference_bytes: int = Field(default=16 * 1024 * 1024, ge=1)
    max_http_request_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    max_http_inference_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    rate_limit_login_per_min: int = Field(default=5, ge=1)
    rate_limit_api_per_min: int = Field(default=120, ge=1)
    rate_limit_inference_per_min: int = Field(default=60, ge=1)
    rate_limit_upload_per_min: int = Field(default=10, ge=1)
    inference_enabled: bool = Field(
        default=False,
        description="When True, API lifespan starts the isolated inference worker.",
    )
    startup_models: list[StartupModelConfig] = Field(
        default_factory=list,
        description="Explicitly configured trusted registered models to load on startup.",
    )
    # --- Phase 6: Persistent Deployment Manager ---
    deployment_manager_enabled: bool = Field(
        default=False,
        description=(
            "Enable persistent PostgreSQL-backed deployment manager. "
            "Mutually exclusive with startup_models."
        ),
    )
    deployment_reconcile_on_startup: bool = Field(
        default=True,
        description="Run startup reconciliation when deployment_manager_enabled is True.",
    )
    deployment_gpu_headroom_mib: float = Field(default=512.0, ge=0.0)
    deployment_cpu_headroom_mib: float = Field(default=512.0, ge=0.0)
    trusted_proxy_ips: list[str] = Field(default_factory=list)
    # --- Phase 7: Dynamic Batching Scheduler ---
    batching_enabled: bool = Field(
        default=False,
        description="Enable asynchronous dynamic batching scheduler (disabled by default).",
    )
    batching_max_batch_size: int = Field(default=32, ge=1, le=256)
    batching_preferred_batch_sizes: list[int] = Field(default_factory=lambda: [4, 8, 16, 32])
    batching_max_queue_delay_ms: float = Field(default=2.0, ge=0.0, le=5000.0)
    batching_max_queue_requests: int = Field(default=256, ge=1)
    batching_max_queue_tensor_bytes: int = Field(default=268_435_456, ge=1)
    batching_max_in_flight_batches: int = Field(default=4, ge=1)
    # --- Phase 8: GPU Memory Management ---
    memory_management_enabled: bool = Field(
        default=False,
        description="Enable memory-aware dynamic batch sizing and profile-based admission.",
    )
    memory_eviction_enabled: bool = Field(
        default=False,
        description="Enable optional LRU eviction of explicitly evictable idle models.",
    )
    memory_snapshot_max_age_ms: float = Field(default=5000.0, gt=0.0, le=60000.0)
    memory_elevated_threshold: float = Field(default=0.70, gt=0.0, lt=1.0)
    memory_high_threshold: float = Field(default=0.85, gt=0.0, lt=1.0)
    memory_critical_threshold: float = Field(default=0.93, gt=0.0, le=1.0)
    memory_max_oom_retries: int = Field(default=1, ge=0, le=1)
    memory_max_pending_reservations: int = Field(default=16, ge=1, le=256)
    memory_profile_store_max_entries: int = Field(default=256, ge=1, le=4096)
    # --- Phase 9.5: Opt-in Request-Stage Profiling & Performance Controls ---
    request_profiling_enabled: bool = Field(
        default=False,
        description="Enable opt-in bounded, credential-free request-stage profiling.",
    )
    request_profiling_max_samples: int = Field(default=4096, ge=64, le=65536)
    api_key_last_used_debounce_s: int = Field(
        default=60,
        ge=0,
        le=3600,
        description=(
            "Minimum interval (seconds) between conditional api_keys.last_used_at updates. "
            "Set to 0 to update on every request."
        ),
    )
    metadata_cache_enabled: bool = Field(
        default=True,
        description=(
            "Enable bounded process-local cache strictly for immutable version/artifact "
            "descriptors (never caches auth, ownership, archival, routing, or validation)."
        ),
    )
    metadata_cache_max_entries: int = Field(default=512, ge=16, le=16384)
    metadata_cache_ttl_s: float = Field(default=300.0, gt=0.0, le=86400.0)
    db_pool_pre_ping: bool = Field(default=True)
    db_pool_recycle_s: int = Field(default=1800, ge=0, le=86400)
    db_pool_size: int | None = Field(default=None, ge=1, le=100)
    db_max_overflow: int | None = Field(default=None, ge=0, le=100)
    db_pool_timeout_s: float | None = Field(default=None, gt=0.0)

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

    @field_validator("trt_manifest_signing_key")
    @classmethod
    def _normalize_trt_signing_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if len(stripped) < 32:
            raise ValueError(
                "trt_manifest_signing_key must be at least 32 non-whitespace characters "
                "long when configured"
            )
        return stripped

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> Settings:
        if self.environment is AppEnvironment.PRODUCTION and self.debug:
            raise ValueError("debug mode must be disabled when environment is 'production'")
        if self.jwt_secret is not None and len(self.jwt_secret) < 32:
            raise ValueError("jwt_secret must be at least 32 characters long when configured")
        if self.trt_manifest_signing_key is not None and len(self.trt_manifest_signing_key) < 32:
            raise ValueError(
                "trt_manifest_signing_key must be at least 32 non-whitespace characters "
                "long when configured"
            )
        if "*" in self.cors_allowed_origins:
            raise ValueError("wildcard '*' is disallowed in cors_allowed_origins")
        if self.deployment_manager_enabled and self.startup_models:
            raise ValueError(
                "deployment_manager_enabled and startup_models are mutually exclusive; "
                "use persistent deployments when deployment_manager_enabled=True."
            )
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
