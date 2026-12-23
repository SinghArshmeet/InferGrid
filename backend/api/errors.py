"""Consistent JSON exception handlers for the FastAPI application."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import TimeoutError as SATimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.schemas import ErrorDetail, ErrorResponse
from backend.core.logging import get_logger, get_request_id

logger = get_logger(__name__)

_STATUS_CODE_NAMES: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: "bad_request",
    status.HTTP_401_UNAUTHORIZED: "unauthorized",
    status.HTTP_403_FORBIDDEN: "forbidden",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_405_METHOD_NOT_ALLOWED: "method_not_allowed",
    status.HTTP_409_CONFLICT: "conflict",
    status.HTTP_413_CONTENT_TOO_LARGE: "payload_too_large",
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: "unsupported_media_type",
    status.HTTP_422_UNPROCESSABLE_CONTENT: "validation_error",
    status.HTTP_429_TOO_MANY_REQUESTS: "rate_limited",
    status.HTTP_500_INTERNAL_SERVER_ERROR: "internal_server_error",
    status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
    status.HTTP_504_GATEWAY_TIMEOUT: "gateway_timeout",
}


def _resolve_request_id(request: Request) -> str | None:
    request_id = get_request_id()
    if request_id is not None:
        return request_id
    state_id = getattr(request.state, "request_id", None)
    return state_id if isinstance(state_id, str) else None


def _build_error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = _resolve_request_id(request)
    payload = ErrorResponse(
        error=ErrorDetail(code=code, message=message, request_id=request_id),
    )
    headers: dict[str, str] = {}
    if extra_headers:
        headers.update(extra_headers)
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, StarletteHTTPException):
        code = _STATUS_CODE_NAMES.get(exc.status_code, f"http_{exc.status_code}")
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        extra = dict(exc.headers) if exc.headers else None
        return _build_error_response(request, exc.status_code, code, message, extra_headers=extra)
    return await _handle_unhandled_exception(request, exc)


async def _handle_validation_exception(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, RequestValidationError):
        logger.warning(
            "request_validation_failed",
            error_count=len(exc.errors()),
            request_id=_resolve_request_id(request),
        )
        return _build_error_response(
            request,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "validation_error",
            "Request validation failed.",
        )
    return await _handle_unhandled_exception(request, exc)


async def _handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    request_id = _resolve_request_id(request)
    logger.exception(
        "unhandled_exception",
        method=request.method,
        path=request.url.path,
        error_type=type(exc).__name__,
        request_id=request_id,
    )
    return _build_error_response(
        request,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_server_error",
        "An unexpected internal error occurred.",
    )


async def _handle_db_pool_timeout(request: Request, exc: Exception) -> JSONResponse:
    request_id = _resolve_request_id(request)
    logger.warning(
        "db_pool_timeout",
        method=request.method,
        path=request.url.path,
        error_type=type(exc).__name__,
        request_id=request_id,
    )
    return _build_error_response(
        request,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "service_unavailable",
        "Database service is temporarily busy. Please retry later.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent structured error handlers to ``app``."""
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(RequestValidationError, _handle_validation_exception)
    app.add_exception_handler(SATimeoutError, _handle_db_pool_timeout)
    app.add_exception_handler(Exception, _handle_unhandled_exception)
