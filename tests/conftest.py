"""Shared pytest fixtures for InferGrid tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from urllib.parse import urlparse

import pytest
from backend.core.config import AppEnvironment, LogFormat, LogLevel, Settings, clear_settings_cache

_DISPOSABLE_DB_SUFFIXES = ("_test", "_ci")
_PROTECTED_DB_NAMES = {"infergrid", "postgres", "template0", "template1"}


def _assert_disposable_postgres_url(db_url: str | None) -> None:
    """Fail closed when live PostgreSQL tests point at a non-disposable database."""
    if os.environ.get("INFERGRID_ALLOW_NON_DISPOSABLE_TEST_DB") == "1":
        return
    if not db_url:
        raise pytest.UsageError(
            "INFERGRID_RUN_POSTGRES_TESTS=1 requires INFERGRID_DATABASE_URL pointing to a "
            "disposable *_test or *_ci database."
        )
    db_name = urlparse(db_url).path.lstrip("/")
    if (
        not db_name
        or db_name in _PROTECTED_DB_NAMES
        or not db_name.endswith(_DISPOSABLE_DB_SUFFIXES)
    ):
        raise pytest.UsageError(
            f"Refusing to run destructive PostgreSQL integration tests against non-disposable "
            f"database '{db_name or '<empty>'}'. Use a *_test or *_ci database, or explicitly "
            "set INFERGRID_ALLOW_NON_DISPOSABLE_TEST_DB=1."
        )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Guard against accidentally mutating the development database during test runs."""
    if os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") == "1":
        _assert_disposable_postgres_url(os.environ.get("INFERGRID_DATABASE_URL"))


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
