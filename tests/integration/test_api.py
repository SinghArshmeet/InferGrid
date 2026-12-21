"""Integration tests for the FastAPI application, middleware, and error handlers."""

from __future__ import annotations

import io
import json

import pytest
from backend.api.app import create_app
from backend.api.schemas import ComponentStatus
from backend.core.config import LogFormat, LogLevel, Settings
from backend.core.logging import configure_logging
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel


def _add_test_routes(app: FastAPI) -> None:
    class EchoBody(BaseModel):
        count: int

    @app.get("/_test/boom")
    async def boom() -> dict[str, str]:
        raise RuntimeError("sensitive internal detail")

    @app.get("/_test/http-error")
    async def http_error() -> dict[str, str]:
        raise HTTPException(status_code=400, detail="bad test request")

    @app.post("/_test/validate")
    async def validate(body: EchoBody) -> dict[str, int]:
        return {"count": body.count}


@pytest.mark.integration
def test_health_endpoint(test_settings: Settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "InferGrid Test"
    assert body["version"] == "0.1.0-test"
    assert "timestamp" in body
    assert response.headers["x-request-id"]


@pytest.mark.integration
def test_readiness_reports_only_initialized_components(test_settings: Settings) -> None:
    app = create_app(test_settings)
    # Before lifespan startup, logging and lifecycle are not ready.
    assert app.state.readiness["application_lifecycle"].status == "not_ready"

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    components = body["components"]
    assert set(components.keys()) == {"config", "logging", "application_lifecycle"}
    assert all(item["status"] == "ready" for item in components.values())
    # Must never fabricate GPU/DB/cache/worker readiness in Phase 1.
    for forbidden in ("gpu", "cuda", "database", "postgres", "redis", "worker"):
        assert forbidden not in components

    # After shutdown, application_lifecycle is marked not_ready.
    assert app.state.readiness["application_lifecycle"].status == "not_ready"


@pytest.mark.integration
def test_readiness_returns_503_when_component_not_ready(test_settings: Settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        app.state.readiness["logging"] = ComponentStatus(
            status="not_ready",
            detail="Simulated unavailable component.",
        )
        response = client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["components"]["logging"]["status"] == "not_ready"


@pytest.mark.integration
def test_app_info_endpoint(test_settings: Settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    assert response.json() == {
        "name": "InferGrid Test",
        "version": "0.1.0-test",
        "environment": "testing",
        "debug": False,
        "api_prefix": "/api/v1",
        "log_level": "INFO",
        "log_format": "json",
    }


@pytest.mark.integration
def test_custom_api_prefix_and_openapi(test_settings: Settings) -> None:
    custom_settings = test_settings.model_copy(update={"api_prefix": "/v2"})
    app = create_app(custom_settings)
    with TestClient(app) as client:
        assert client.get("/v2/info").status_code == 200
        assert client.get("/api/v1/info").status_code == 404
        openapi = client.get("/v2/openapi.json")
        assert openapi.status_code == 200
        paths = openapi.json()["paths"]
        assert "/health" in paths
        assert "/ready" in paths
        assert "/v2/info" in paths


@pytest.mark.integration
def test_correlation_id_echoed_and_sanitized(test_settings: Settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        provided = client.get("/health", headers={"X-Request-ID": "client-trace_01.ok"})
        assert provided.headers["x-request-id"] == "client-trace_01.ok"

        # Invalid characters (e.g. spaces/injection attempts) must be replaced.
        rejected = client.get("/health", headers={"X-Request-ID": "bad id; drop table"})
        generated = rejected.headers["x-request-id"]
        assert generated != "bad id; drop table"
        assert len(generated) == 32


@pytest.mark.integration
def test_consistent_error_responses(test_settings: Settings) -> None:
    app = create_app(test_settings)
    _add_test_routes(app)

    with TestClient(app, raise_server_exceptions=False) as client:
        not_found = client.get("/does-not-exist", headers={"X-Request-ID": "err-404"})
        assert not_found.status_code == 404
        assert not_found.json()["error"] == {
            "code": "not_found",
            "message": "Not Found",
            "request_id": "err-404",
        }
        assert not_found.headers["x-request-id"] == "err-404"

        http_err = client.get("/_test/http-error", headers={"X-Request-ID": "err-400"})
        assert http_err.status_code == 400
        assert http_err.json()["error"] == {
            "code": "bad_request",
            "message": "bad test request",
            "request_id": "err-400",
        }

        validation_err = client.post(
            "/_test/validate",
            json={"count": "not-an-int"},
            headers={"X-Request-ID": "err-422"},
        )
        assert validation_err.status_code == 422
        assert validation_err.json()["error"] == {
            "code": "validation_error",
            "message": "Request validation failed.",
            "request_id": "err-422",
        }

        server_err = client.get("/_test/boom", headers={"X-Request-ID": "err-500"})
        assert server_err.status_code == 500
        assert server_err.headers["x-request-id"] == "err-500"
        assert server_err.json()["error"] == {
            "code": "internal_server_error",
            "message": "An unexpected internal error occurred.",
            "request_id": "err-500",
        }
        assert "sensitive internal detail" not in server_err.text


@pytest.mark.integration
async def test_lifespan_startup_shutdown_and_request_logging(test_settings: Settings) -> None:
    buf = io.StringIO()
    app = create_app(test_settings)

    async with app.router.lifespan_context(app):
        # Redirect logging after startup so we deterministically capture request logs.
        configure_logging(level=LogLevel.INFO, log_format=LogFormat.JSON, stream=buf)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health", headers={"X-Request-ID": "async-req-1"})

    assert response.status_code == 200
    events = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    event_names = [e["event"] for e in events]
    assert "http_request_completed" in event_names
    assert "application_shutdown" in event_names

    req_log = next(e for e in events if e["event"] == "http_request_completed")
    assert req_log["method"] == "GET"
    assert req_log["path"] == "/health"
    assert req_log["status_code"] == 200
    assert req_log["request_id"] == "async-req-1"
    assert req_log["duration_ms"] >= 0
