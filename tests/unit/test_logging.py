"""Unit tests for structured logging, correlation IDs, and redaction."""

from __future__ import annotations

import io
import json
from datetime import datetime

import pytest
from backend.core.config import LogFormat, LogLevel
from backend.core.logging import (
    REDACTED,
    configure_logging,
    get_logger,
    get_request_id,
    reset_request_id,
    set_request_id,
)


@pytest.mark.unit
def test_json_logging_includes_utc_timestamp_and_request_id() -> None:
    buf = io.StringIO()
    configure_logging(level=LogLevel.INFO, log_format=LogFormat.JSON, stream=buf)
    logger = get_logger("tests.logging.json")

    token = set_request_id("req-abc-123")
    try:
        assert get_request_id() == "req-abc-123"
        logger.info("model_metadata_checked", item_count=3)
    finally:
        reset_request_id(token)

    assert get_request_id() is None
    record = json.loads(buf.getvalue().strip())
    assert record["event"] == "model_metadata_checked"
    assert record["level"] == "info"
    assert record["logger"] == "tests.logging.json"
    assert record["request_id"] == "req-abc-123"
    assert record["item_count"] == 3
    parsed_ts = datetime.fromisoformat(record["timestamp"])
    assert parsed_ts.utcoffset() is not None
    assert parsed_ts.utcoffset().total_seconds() == 0


@pytest.mark.unit
def test_console_logging_emits_human_readable_output() -> None:
    buf = io.StringIO()
    configure_logging(level=LogLevel.INFO, log_format=LogFormat.CONSOLE, stream=buf)
    logger = get_logger("tests.logging.console")

    logger.info("dev_event_ready", port=8000)
    output = buf.getvalue()
    assert "dev_event_ready" in output
    assert "port=8000" in output
    assert "[info" in output


@pytest.mark.unit
def test_log_level_filters_lower_severity_events() -> None:
    buf = io.StringIO()
    configure_logging(level=LogLevel.WARNING, log_format=LogFormat.JSON, stream=buf)
    logger = get_logger("tests.logging.level")

    logger.debug("debug_suppressed")
    logger.info("info_suppressed")
    logger.warning("warning_emitted")

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "warning_emitted"


@pytest.mark.unit
def test_sensitive_fields_and_bearer_tokens_are_redacted() -> None:
    buf = io.StringIO()
    configure_logging(level=LogLevel.INFO, log_format=LogFormat.JSON, stream=buf)
    logger = get_logger("tests.logging.redaction")

    logger.info(
        "auth_header_observed",
        password="super-secret-password",
        api_key="sk-live-12345",
        authorization="Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        nested={
            "client_secret": "shh",
            "note": "Used Bearer my.secret.token in header",
            "safe": "visible",
        },
        items=[{"access_token": "tok-1"}, ("Bearer another-token",)],
    )

    record = json.loads(buf.getvalue().strip())
    assert record["password"] == REDACTED
    assert record["api_key"] == REDACTED
    assert record["authorization"] == REDACTED
    assert record["nested"]["client_secret"] == REDACTED
    assert record["nested"]["note"] == f"Used Bearer {REDACTED} in header"
    assert record["nested"]["safe"] == "visible"
    assert record["items"][0]["access_token"] == REDACTED
    assert record["items"][1][0] == f"Bearer {REDACTED}"
    assert "super-secret-password" not in buf.getvalue()
    assert "sk-live-12345" not in buf.getvalue()
    assert "eyJhbGciOiJIUzI1NiJ9" not in buf.getvalue()


@pytest.mark.unit
def test_exception_logging_captures_traceback() -> None:
    buf = io.StringIO()
    configure_logging(level=LogLevel.ERROR, log_format=LogFormat.JSON, stream=buf)
    logger = get_logger("tests.logging.exc")

    try:
        raise RuntimeError("boom during startup")
    except RuntimeError:
        logger.exception("startup_failed")

    record = json.loads(buf.getvalue().strip())
    assert record["event"] == "startup_failed"
    assert record["level"] == "error"
    assert "RuntimeError: boom during startup" in record["exception"]
