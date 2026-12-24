"""Pure ASGI middleware for request correlation IDs and access logging."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.logging import get_logger, get_request_id, reset_request_id, set_request_id
from backend.core.profiling import (
    RequestProfiler,
    RequestStageRecord,
    reset_active_stage_record,
    set_active_stage_record,
)

logger = get_logger(__name__)
_stdlib_logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_HEADER_BYTES = b"x-request-id"
_CONTENT_LENGTH_HEADER_BYTES = b"content-length"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_MULTIPART_FRAMING_HEADROOM_BYTES = 1024 * 1024  # 1 MiB for boundary & form fields


class _PayloadTooLargeError(Exception):
    """Internal control-flow signal raised when streamed request bytes exceed limit."""


def _resolve_body_limit(
    path: str,
    method: str,
    *,
    default_limit: int,
    inference_limit: int,
    upload_limit: int,
    api_prefix: str,
) -> int:
    if method.upper() == "POST":
        if path.startswith(f"{api_prefix}/versions/") and path.endswith("/artifacts"):
            return upload_limit + _MULTIPART_FRAMING_HEADROOM_BYTES
        if path.startswith(f"{api_prefix}/inference/"):
            return inference_limit
    return default_limit


async def _send_413(scope: Scope, send: Send, max_bytes: int) -> None:
    request_id = get_request_id() or scope.get("state", {}).get("request_id")
    payload = json.dumps(
        {
            "error": {
                "code": "payload_too_large",
                "message": f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
                "request_id": request_id if isinstance(request_id, str) else None,
            }
        }
    ).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode("latin-1")),
    ]
    if isinstance(request_id, str):
        headers.append((_REQUEST_ID_HEADER_BYTES, request_id.encode("latin-1")))
    await send({"type": "http.response.start", "status": 413, "headers": headers})
    await send({"type": "http.response.body", "body": payload})


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing streaming body-size limits before JSON/multipart parsing.

    Checks ``Content-Length`` immediately when present and also counts streamed
    ``http.request`` chunks when ``Content-Length`` is omitted or inaccurate.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        default_max_bytes: int,
        inference_max_bytes: int,
        upload_max_bytes: int,
        api_prefix: str = "/api/v1",
    ) -> None:
        self._app = app
        self._default_max_bytes = default_max_bytes
        self._inference_max_bytes = inference_max_bytes
        self._upload_max_bytes = upload_max_bytes
        self._api_prefix = api_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        method: str = scope.get("method", "GET")
        path: str = scope.get("path", "/")
        max_bytes = _resolve_body_limit(
            path,
            method,
            default_limit=self._default_max_bytes,
            inference_limit=self._inference_max_bytes,
            upload_limit=self._upload_max_bytes,
            api_prefix=self._api_prefix,
        )

        # Fast reject via Content-Length before reading any body bytes.
        for name, value in scope.get("headers", []):
            if name.lower() == _CONTENT_LENGTH_HEADER_BYTES:
                try:
                    declared = int(value.decode("latin-1").strip())
                except ValueError:
                    break
                if declared > max_bytes:
                    await _send_413(scope, send, max_bytes)
                    return

        received_bytes = 0
        response_started = False

        async def counting_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk: bytes = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > max_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, counting_receive, tracking_send)
        except _PayloadTooLargeError:
            if not response_started:
                await _send_413(scope, send, max_bytes)
            else:
                raise


def _extract_or_generate_request_id(scope: Scope) -> str:
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for name, value in headers:
        if name.lower() == _REQUEST_ID_HEADER_BYTES:
            candidate = value.decode("latin-1").strip()
            if _VALID_REQUEST_ID.match(candidate):
                return candidate
            break
    return uuid.uuid4().hex


class RequestCorrelationMiddleware:
    """Assign a correlation ID to each HTTP request and log request completion.

    Implemented as a pure ASGI middleware to avoid extra response buffering
    and context-variable propagation issues associated with higher-level
    wrappers.
    """

    def __init__(self, app: ASGIApp, *, profiler: RequestProfiler | None = None) -> None:
        self._app = app
        self._profiler = profiler

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = _extract_or_generate_request_id(scope)
        scope.setdefault("state", {})["request_id"] = request_id
        token = set_request_id(request_id)
        start = time.perf_counter()
        status_code = 500
        method: str = scope.get("method", "UNKNOWN")
        path: str = scope.get("path", "/")
        stage_record: RequestStageRecord | None = None
        stage_token = None
        if self._profiler is not None:
            stage_record = RequestStageRecord(path=path, method=method)
            stage_token = set_active_stage_record(stage_record)

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                raw_headers: list[tuple[bytes, bytes]] = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() != _REQUEST_ID_HEADER_BYTES
                ]
                raw_headers.append((_REQUEST_ID_HEADER_BYTES, request_id.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self._app(scope, receive, send_with_request_id)
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            if stage_record is not None and self._profiler is not None and stage_token is not None:
                stage_record.status_code = status_code
                stage_record.set_ms("total_ms", duration_ms)
                self._profiler.record(stage_record)
                reset_active_stage_record(stage_token)
            if _stdlib_logger.isEnabledFor(logging.INFO):
                logger.info(
                    "http_request_completed",
                    method=method,
                    path=path,
                    status_code=status_code,
                    duration_ms=round(duration_ms, 2),
                )
            reset_request_id(token)
