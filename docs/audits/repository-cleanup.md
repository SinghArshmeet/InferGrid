# Repository Cleanup & Hygiene Audit (Phase 5)

- **Workspace size before cache cleanup (excluding `.git`, `.venv`, `artifact_store`):** `75,132 KiB` (~73.4 MiB)
- **Workspace size after cache cleanup:** `9,668 KiB` (~9.4 MiB)
- **Reclaimed storage:** **`65,464 KiB` (~63.9 MiB)**
- **Removed (gitignored local caches only):** `.coverage`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, 19 `__pycache__` directories.
- **Preserved untouched:** `.venv`, `uv.lock`, all Alembic migrations, Docker volumes, `artifact_store/sha256`, cached pretrained weights, all historical benchmark JSON/CSV/Markdown/chart evidence, ADRs, learning guides, audits, tests, `.env`, Git history, and `v0.2.0-registry`.
- **Tracked files removed:** None (zero obsolete tracked files or unused dependencies identified across CPU, GPU, dev, and CI environments). No empty cleanup commit was created.
