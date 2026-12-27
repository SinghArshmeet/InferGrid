"""Structured logging configuration with request correlation and redaction."""

from __future__ import annotations

import contextvars
import logging
import re
import sys
from collections.abc import Mapping, MutableMapping
from typing import Any, TextIO

import structlog

from backend.core.config import LogFormat, LogLevel

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
    "session_id",
)

_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_DSN_CRED_PATTERN = re.compile(
    r"(?i)((?:postgres(?:ql)?(?:\+\w+)?|rediss?)://[^:/@\s]*:)([^@\s]+)(@)"
)
_JWT_PATTERN = re.compile(
    r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"
)
_INFERGRID_CREDENTIAL_PATTERN = re.compile(
    r"\b(?:ig_(?:live|test)_[A-Za-z0-9_\-]{8,}|igr_[A-Za-z0-9_\-]{16,})\b"
)
_INLINE_SECRET_PATTERN = re.compile(
    r"(?i)(\b(?:password|passwd|secret|api_key|apikey|access_token|refresh_token|"
    r"signing_key|private_key)\s*[=:]\s*)([\"']?)([^\s,\"';&}\)]+)\2"
)

_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "infergrid_request_id",
    default=None,
)


def get_request_id() -> str | None:
    """Return the correlation ID bound to the current execution context."""
    return _request_id_var.get()


def set_request_id(request_id: str) -> contextvars.Token[str | None]:
    """Bind a correlation ID to the current execution context."""
    return _request_id_var.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    """Restore the previous correlation ID using the token from ``set_request_id``."""
    _request_id_var.reset(token)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(token in normalized for token in _SENSITIVE_KEY_TOKENS)


def _redact_string(text: str) -> str:
    redacted = _BEARER_PATTERN.sub(f"Bearer {REDACTED}", text)
    redacted = _DSN_CRED_PATTERN.sub(rf"\g<1>{REDACTED}\g<3>", redacted)
    redacted = _JWT_PATTERN.sub(REDACTED, redacted)
    redacted = _INFERGRID_CREDENTIAL_PATTERN.sub(REDACTED, redacted)
    redacted = _INLINE_SECRET_PATTERN.sub(rf"\g<1>\g<2>{REDACTED}\g<2>", redacted)
    return redacted


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, Mapping):
        return {
            k: REDACTED if isinstance(k, str) and _is_sensitive_key(k) else _redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


def _inject_request_id(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    request_id = get_request_id()
    if request_id is not None and "request_id" not in event_dict:
        event_dict["request_id"] = request_id
    return event_dict


def _redact_sensitive_data(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    for key in list(event_dict.keys()):
        if _is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(event_dict[key])
    return event_dict


def build_shared_processors() -> list[structlog.types.Processor]:
    """Return processors shared between structlog and stdlib log formatting."""
    return [
        structlog.contextvars.merge_contextvars,
        _inject_request_id,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        _redact_sensitive_data,
    ]


def configure_logging(
    level: LogLevel = LogLevel.INFO,
    log_format: LogFormat = LogFormat.CONSOLE,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and Python stdlib logging consistently.

    Parameters
    ----------
    level:
        Minimum severity level to record.
    log_format:
        ``LogFormat.JSON`` emits single-line JSON logs; ``LogFormat.CONSOLE``
        emits human-readable development logs.
    stream:
        Optional output stream (defaults to ``sys.stdout``). Passing an
        in-memory stream simplifies deterministic testing.
    """
    shared_processors = build_shared_processors()
    renderer: structlog.types.Processor
    if log_format is LogFormat.JSON:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=False)

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level.value)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        target = logging.getLogger(logger_name)
        target.handlers.clear()
        target.propagate = True

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to ``name``."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
