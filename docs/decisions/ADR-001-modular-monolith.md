# ADR-001: Modular Monolith with Isolated Inference Worker

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 1 — Engineering Foundations

## Context

InferGrid targets a single-GPU host (NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM) and is built incrementally by a Python-first developer learning systems, C++, and CUDA engineering. We need clean boundaries between HTTP control-plane logic and GPU inference execution without introducing distributed infrastructure overhead.

## Decision

Adopt a **modular monolith** repository layout separating `backend/` (control plane) from `engine/` (data plane), designed so that the inference engine will run in an **isolated worker process** communicating with FastAPI over a bounded queue/IPC boundary in later phases.

## Alternatives Considered

1. **Single monolithic FastAPI process executing inference inline:**
   - *Pros:* Simplest initial code.
   - *Cons:* Blocks or stalls the asyncio event loop, risks GIL contention, leaks GPU memory into the web server, and allows a native CUDA/TensorRT segfault or OOM to kill the API server.
2. **Microservices (separate API, registry, scheduler, and engine services with gRPC/Kafka):**
   - *Pros:* Mirrors multi-node production clusters.
   - *Cons:* High operational complexity, unnecessary network hops, harder debugging, and zero benefit on a single 8 GB GPU laptop.

## Trade-offs

- **Benefits:** Clear module boundaries, single repository and lockfile, fast local testing, simple deployment via Docker Compose later, and clear GPU resource ownership when the worker process is added.
- **Costs:** Requires discipline to avoid importing FastAPI inside `engine/` or putting heavy compute inside `backend/`.
