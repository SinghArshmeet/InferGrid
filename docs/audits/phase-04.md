# Phase 4 Audit — GitHub Integration, PostgreSQL Registry & Artifact Storage

- **Date:** 2026-12-21
- **Remote URL:** `https://github.com/SinghArshmeet/InferGrid.git` (added as `origin`; confirmed empty via `git ls-remote`)
- **Secret Scan:** 119 text files scanned — zero credentials, private keys, tokens, or Windows user paths detected.
- **Trackable Repo Size (pre-Phase 4 additions):** 188 files, `8.52 MiB`. Largest file: `benchmarks/reports/phase-02-5-audit/charts/03_ref_magnitude_vs_rel_error.svg` (`2.7 MB`).

## External Blockers (Honest Status)

1. **Git Identity Unset (`BLOCKED` for local commits/tags/branch split):**
   - `git config --get user.name` and `user.email` are both unset. Per instructions, no identity was invented and global Git settings were not modified.
   - As a result, the local `main` Day 1 checkpoint commit, `v0.1.0-engine` tag, and `feat/model-registry` branch creation await user Git identity configuration.
2. **GitHub Publishing (`AWAITING AUTHORIZATION`):**
   - Repository is **PUBLIC**, and `gh` CLI / credential helper are not configured. No external push was performed.
3. **Docker Desktop / PostgreSQL 16 (`BLOCKED` for live DB execution):**
   - `docker`, `docker-compose`, `psql`, and `postgres` are not installed inside WSL2 (port `5432` is free).
   - Live PostgreSQL integration tests (`tests/integration/test_registry_postgres.py`), `alembic upgrade head` against a live server, and `scripts/registry_demo.py` execution are honestly reported as **BLOCKED** pending Docker Desktop WSL2 integration. SQLite was **not** substituted for PostgreSQL validation.
   - Offline DDL generation (`alembic upgrade head --sql`) was validated locally.

## Migration DDL Bug Caught

During code review before CI execution, caught and fixed an index column typo in `0001_initial_registry_schema.py` (`["sha256"]` → `["sha256_digest"]`).
