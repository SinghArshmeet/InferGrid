"""Shared pytest fixtures for InferGrid tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from backend.core.config import AppEnvironment, LogFormat, LogLevel, Settings, clear_settings_cache


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """Ensure cached settings never leak across tests."""
    clear_settings_cache()
    yield
    clear_settings_cache()


@pytest.fixture
def test_settings() -> Settings:
    """Return isolated deterministic settings for API tests."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="InferGrid Test",
        app_version="0.1.0-test",
        environment=AppEnvironment.TESTING,
        debug=False,
        log_level=LogLevel.INFO,
        log_format=LogFormat.JSON,
        api_host="127.0.0.1",
        api_port=8000,
        api_prefix="/api/v1",
        database_url=None,
        redis_url=None,
        inference_enabled=False,
    )
