# ADR-010: Single-Runtime Persistent Deployment Orchestration

- **Status:** Accepted (Phase 6)
- **Context:** InferGrid targets a single machine with one RTX 4060 Laptop GPU (8 GB VRAM), one FastAPI control-plane process, and one isolated inference worker process.
- **Decision:** Implement persistent deployment orchestration directly inside `backend/deployments/` backed by PostgreSQL 16 (`deployments`, `deployment_events`, `model_routing`, `deployment_operations`) and an in-process tracked `asyncio.Task` registry with explicit deadlines, idempotency keys, and graceful shutdown cancellation.
- **Alternatives Considered:**
  - *Celery / RabbitMQ*: adds distributed broker infrastructure with no benefit on a single-GPU host.
  - *Kubernetes / KServe*: violates the single-machine, maintainable architecture goal.
  - *Untracked `asyncio.create_task()`*: leaks tasks on shutdown and loses failure history across restarts.
- **Consequences:** Simple, auditable, restart-recoverable orchestration with zero new infrastructure dependencies. Multi-node scheduling remains out of scope.
