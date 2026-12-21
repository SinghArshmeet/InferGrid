# ADR-002: Project-Local Python 3.12 Environment Managed by `uv`

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 1 — Engineering Foundations

## Context

The Phase 0 audit found that Ubuntu 26.04.1 LTS ships **Python 3.14.4** as `/usr/bin/python3`, with no `pip`, `ensurepip`, `uv`, or `conda`. Upcoming InferGrid phases require binary ML wheels (`torch`, `onnxruntime-gpu`, `tensorrt`, `pybind11`) and reproducible CI builds.

## Decision

1. Install **`uv`** from its official GitHub release tarball with SHA-256 checksum verification (avoiding unverified remote install scripts).
2. Install an isolated **Python 3.12** runtime via `uv` and pin it in `.python-version`.
3. Manage dependencies and the lockfile (`uv.lock`) with `uv` inside a project-local `.venv`, leaving system Python 3.14.4 completely untouched.
4. Set `[tool.uv] package = false` in `pyproject.toml` during Phase 1 because InferGrid is deployed as an application workspace rather than a published PyPI library.

## Alternatives Considered

1. **System Python 3.14.4 + `python3.14-venv` + `pip`:**
   - *Pros:* Uses distro package directly.
   - *Cons:* Python 3.14 binary wheel availability for ML/CUDA packages lags behind 3.12, and `pip` lacks built-in lockfiles and cross-platform reproducibility.
2. **Conda / Miniconda:**
   - *Pros:* Popular in ML communities, manages native libraries.
   - *Cons:* Heavy disk footprint, slower solver, separate ecosystem from standard PyPI/pyproject tooling, and unnecessary when PyTorch/ORT/TRT ship CUDA wheels.
3. **Poetry:**
   - *Pros:* Established lockfile workflow.
   - *Cons:* Slower than `uv` and does not natively install/manage isolated CPython interpreters.

## Trade-offs

- **Benefits:** Deterministic builds (`uv sync --locked`), very fast dependency resolution, broadest binary wheel compatibility on Python 3.12, zero pollution of system Python, and identical workflow in GitHub Actions CI.
- **Costs:** Contributors need `uv` installed and `~/.local/bin` on their `PATH` (or to install `uv` via their preferred verified method).
