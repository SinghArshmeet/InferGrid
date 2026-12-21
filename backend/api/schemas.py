"""Pydantic response schemas for the InferGrid HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Structured error payload returned by all API error handlers."""

    code: str = Field(..., description="Stable machine-readable error identifier.")
    message: str = Field(..., description="Human-readable summary of the error.")
    request_id: str | None = Field(
        default=None,
        description="Correlation ID matching the X-Request-ID response header.",
    )


class ErrorResponse(BaseModel):
    """Envelope wrapping structured error details."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Liveness check response."""

    status: Literal["ok"]
    service: str
    version: str
    timestamp: datetime


class ComponentStatus(BaseModel):
    """Readiness state for a single initialized runtime component."""

    status: Literal["ready", "not_ready"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    """Aggregated readiness report for initialized application components only."""

    status: Literal["ready", "not_ready"]
    components: dict[str, ComponentStatus]
    timestamp: datetime


class AppInfoResponse(BaseModel):
    """Non-sensitive runtime metadata describing the running service."""

    name: str
    version: str
    environment: str
    debug: bool
    api_prefix: str
    log_level: str
    log_format: str
