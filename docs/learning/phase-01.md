# Phase 1 Learning Summary — Engineering Foundations

This guide explains the core backend and Python software engineering concepts used in Phase 1.

## 1. Virtual Environments

A **virtual environment** (`.venv/`) is an isolated directory containing its own Python interpreter link and installed packages. It prevents InferGrid's dependencies from colliding with Ubuntu's system Python (`3.14.4`) or other projects. Using `uv`, we also installed Python `3.12.16` strictly in user space (`~/.local/share/uv/python/`), leaving system Python untouched.

## 2. Dependency Locking

`pyproject.toml` declares *compatible version ranges* (e.g., `fastapi>=0.115.0,<1.0.0`). On its own, that allows different machines to install different versions tomorrow. **`uv.lock`** records the exact resolved version and hash of every direct and transitive package. Running `uv sync --locked` ensures your laptop and GitHub Actions CI install the exact same dependency graph.

## 3. FastAPI Application Factories

Instead of creating a global `app = FastAPI()` at import time, we define `create_app(settings: Settings | None = None) -> FastAPI` in `backend/api/app.py`. Why?

- Tests can pass isolated `Settings` instances without mutating global environment state.
- Startup/shutdown logic lives cleanly inside FastAPI's `lifespan` async context manager.
- Uvicorn supports factories directly via `--factory`.

## 4. Configuration Management

In `backend/core/config.py`, `pydantic-settings` reads `INFERGRID_*` environment variables (or `.env`), coerces types (e.g., `"8000"` → `int`), and validates invariants (port range `1–65535`, valid URL prefix, rejecting `debug=True` in production). Failing fast on invalid config prevents subtle runtime bugs later. Freezing the settings object (`frozen=True`) stops accidental mutation during request handling.

## 5. Structured Logging

Plain text logs like `"Request failed for user"` are hard to search and aggregate. **Structured logging** (`structlog`) emits key-value events (JSON in production, readable colored/plain text in development) with UTC ISO-8601 timestamps, severity levels, and correlation IDs. Our pipeline also includes a **redaction processor** that recursively replaces sensitive keys (`password`, `api_key`, `authorization`, `secret`, `token`, etc.) and `Bearer ...` substrings with `"[REDACTED]"` so secrets never leak into logs.

## 6. Pure ASGI Middleware & Correlation IDs

Middleware wraps the HTTP app to run logic around every request. Our `RequestCorrelationMiddleware` implements the low-level **ASGI protocol** (`scope`, `receive`, `send`) directly:

- Reads a validated `X-Request-ID` header (rejecting unsafe characters to prevent log injection) or generates a UUID4 hex ID.
- Stores the ID in a `contextvars.ContextVar` so async code and logs automatically attach the right ID per concurrent request without leaking between requests.
- Injects `X-Request-ID` into every response header and logs request method, path, status code, and latency in milliseconds.

## 7. Automated Testing

- **Unit tests** (`tests/unit/`) verify small pieces in isolation: config validation, env overrides, log formatting, redaction, and exception tracebacks.
- **Integration tests** (`tests/integration/`) exercise the full FastAPI stack (`TestClient` and `httpx.AsyncClient` with `ASGITransport`): HTTP status codes, JSON schemas, middleware headers, readiness lifecycle transitions, and consistent error responses.
- **Coverage** measures executed lines and branches so we know which behavior is actually exercised—never write trivial tests just to chase a number.

## 8. Continuous Integration (CI) Pipelines

`.github/workflows/ci.yml` automates the exact same checks we run locally whenever code is pushed or a PR is opened against `main`:

1. Install locked dependencies (`uv sync --locked`).
2. Lint (`ruff check .`) and verify formatting (`ruff format --check .`).
3. Static type check (`mypy backend engine`).
4. Run automated tests with coverage (`pytest --cov=backend --cov=engine`).

Catching errors in CI protects `main` before broken code is merged.
