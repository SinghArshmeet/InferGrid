# ADR-005: PostgreSQL 16 with SQLAlchemy 2.x Async and Alembic

- **Status:** Accepted (local Docker Compose configured; Docker Desktop prerequisite noted)
- **Date:** 2026-12-21
- **Phase:** Phase 4 — Model Registry & Artifact Management

## Decision

Use **PostgreSQL 16** (`postgres:16.8-alpine` via Docker Compose locally; Supabase PostgreSQL compatible via `INFERGRID_DATABASE_URL`), **SQLAlchemy 2.x async** + **`asyncpg`**, and **Alembic** migrations. Never substitute SQLite for PostgreSQL integration tests.

## Trade-offs

- **Pros:** Strong relational constraints (`UNIQUE`, `CHECK`, `FK ON DELETE RESTRICT`), native `JSONB` for schemas/metrics, timezone-aware `TIMESTAMPTZ`, reliable row-level concurrency, clean migration history.
- **Cons:** Requires Docker Desktop (or PostgreSQL 16) locally for live integration tests.
