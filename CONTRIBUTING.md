# Contributing to InferGrid

## Development Workflow

1. Create a feature branch from `main`.
2. Ensure the local environment matches the lockfile:
   ```bash
   uv sync --locked
   ```
3. Make focused, minimal changes with clear type annotations and docstrings.
4. Run all quality checks before opening a pull request:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy backend engine
   uv run pytest --cov=backend --cov=engine --cov-report=term-missing
   ```
5. Optional: install pre-commit hooks locally:
   ```bash
   uv run pre-commit install
   ```

## Engineering Standards

- **Strict typing:** `backend/` and `engine/` must pass `mypy --strict`.
- **Formatting & linting:** Use `uv run ruff format .` and keep `ruff check .` clean.
- **No secrets in Git:** Never commit `.env`, API keys, tokens, or credentials.
- **Honest status reporting:** Health/readiness checks and documentation must never claim uninitialized components (such as GPU, database, or workers) are ready.
- **Evidence-based changes:** Include real command outputs for tests and checks in reviews.
- **Scope discipline:** Implement only the authorized phase and avoid unnecessary dependencies.

## Commit & PR Expectations

- Use concise imperative commit messages (e.g., `Add request correlation middleware`).
- Keep PRs focused on a single concern.
- Record significant architectural decisions as ADRs under `docs/decisions/`.
