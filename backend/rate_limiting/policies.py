"""Configurable rate-limiting policy definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitPolicy:
    """Sliding-window rate limit rule."""

    name: str
    limit: int
    window_seconds: int
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")


def build_default_policies(
    *,
    login_per_min: int = 5,
    api_per_min: int = 120,
    inference_per_min: int = 60,
    upload_per_min: int = 10,
) -> dict[str, RateLimitPolicy]:
    """Construct default configurable policies aligned with Phase 5 security rules."""
    return {
        "login": RateLimitPolicy(
            name="login",
            limit=login_per_min,
            window_seconds=60,
            fail_closed=True,  # Never lose brute-force protection during Redis outage.
        ),
        "api": RateLimitPolicy(
            name="api",
            limit=api_per_min,
            window_seconds=60,
            fail_closed=False,
        ),
        "inference": RateLimitPolicy(
            name="inference",
            limit=inference_per_min,
            window_seconds=60,
            fail_closed=True,
        ),
        "artifact_upload": RateLimitPolicy(
            name="artifact_upload",
            limit=upload_per_min,
            window_seconds=60,
            fail_closed=True,
        ),
    }
