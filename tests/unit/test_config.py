"""Unit tests for typed configuration loading and validation."""

from __future__ import annotations

import pytest
from backend.core.config import (
    AppEnvironment,
    LogFormat,
    LogLevel,
    Settings,
    clear_settings_cache,
    get_settings,
)
from pydantic import ValidationError


@pytest.mark.unit
def test_default_settings_are_safe() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.app_name == "InferGrid"
    assert settings.app_version == "0.1.0"
    assert settings.environment is AppEnvironment.DEVELOPMENT
    assert settings.debug is False
    assert settings.log_level is LogLevel.INFO
    assert settings.resolved_log_format is LogFormat.CONSOLE
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.api_prefix == "/api/v1"


@pytest.mark.unit
def test_environment_variable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERGRID_APP_NAME", "InferGrid Staging")
    monkeypatch.setenv("INFERGRID_APP_VERSION", "1.2.3")
    monkeypatch.setenv("INFERGRID_ENVIRONMENT", "STAGING")
    monkeypatch.setenv("INFERGRID_DEBUG", "true")
    monkeypatch.setenv("INFERGRID_LOG_LEVEL", "debug")
    monkeypatch.setenv("INFERGRID_API_HOST", "192.0.2.10")
    monkeypatch.setenv("INFERGRID_API_PORT", "9090")
    monkeypatch.setenv("INFERGRID_API_PREFIX", "/api/v2")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.app_name == "InferGrid Staging"
    assert settings.app_version == "1.2.3"
    assert settings.environment is AppEnvironment.STAGING
    assert settings.debug is True
    assert settings.log_level is LogLevel.DEBUG
    assert settings.resolved_log_format is LogFormat.JSON
    assert settings.api_host == "192.0.2.10"
    assert settings.api_port == 9090
    assert settings.api_prefix == "/api/v2"


@pytest.mark.unit
def test_explicit_log_format_overrides_environment_default() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment=AppEnvironment.PRODUCTION,
        log_level=LogLevel.WARNING,
        log_format=LogFormat.CONSOLE,
    )
    assert settings.log_level is LogLevel.WARNING
    assert settings.resolved_log_format is LogFormat.CONSOLE


@pytest.mark.unit
def test_empty_log_format_falls_back_to_environment_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERGRID_ENVIRONMENT", "production")
    monkeypatch.setenv("INFERGRID_LOG_FORMAT", "   ")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.log_format is None
    assert settings.resolved_log_format is LogFormat.JSON


@pytest.mark.unit
@pytest.mark.parametrize("bad_port", [0, -1, 65536, 100000])
def test_invalid_port_rejected(bad_port: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=bad_port)  # type: ignore[call-arg]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_prefix",
    [
        "api/v1",
        "/api/v1/",
        "/api//v1",
        "/api v1",
        "",
    ],
)
def test_invalid_api_prefix_rejected(bad_prefix: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_prefix=bad_prefix)  # type: ignore[call-arg]


@pytest.mark.unit
@pytest.mark.parametrize("field_name", ["app_name", "app_version", "api_host"])
def test_blank_string_fields_rejected(field_name: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field_name: "   "})  # type: ignore[arg-type,call-arg]


@pytest.mark.unit
def test_debug_disallowed_in_production() -> None:
    with pytest.raises(ValidationError, match="debug mode must be disabled"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment=AppEnvironment.PRODUCTION,
            debug=True,
        )


@pytest.mark.unit
def test_invalid_enum_values_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="invalid")  # type: ignore[arg-type,call-arg]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="TRACE")  # type: ignore[arg-type,call-arg]


@pytest.mark.unit
def test_settings_are_frozen() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        settings.api_port = 9999  # type: ignore[misc]


@pytest.mark.unit
def test_get_settings_caches_until_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERGRID_APP_NAME", "FirstName")
    first = get_settings()
    monkeypatch.setenv("INFERGRID_APP_NAME", "SecondName")
    second = get_settings()
    assert first is second
    assert second.app_name == "FirstName"

    clear_settings_cache()
    third = get_settings()
    assert third.app_name == "SecondName"
