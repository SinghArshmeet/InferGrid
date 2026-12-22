# Phase 5.5 Learning Guide — Startup Lifespan, Eligibility, Transaction Isolation & Streaming Limits

- **Application lifespan & partial cleanup:** Starting DB pools, Redis, and a GPU worker in order requires unwinding everything created so far inside `except Exception:` so a bad config never leaks zombie worker processes.
- **Worker readiness vs model readiness:** A healthy worker process does not mean a model is loaded; `/ready` reports `inference_worker` and `models` separately so clients never confuse an idle worker with a warm model.
- **Deterministic artifact selection:** Database row ordering is never guaranteed without an explicit selector; picking `[0]` silently introduces nondeterminism when multiple artifacts share a version.
- **Short-lived DB checks before GPU work:** Checking eligibility in a brief session closed *before* `await runtime.async_infer()` protects DB connection pools from sitting idle while CUDA executes.
- **Transaction isolation for security events:** Auditing failed logins or revoking replayed refresh-token families must run in a dedicated DB transaction so raising HTTP `401` cannot roll back the security record or accidentally commit unrelated pending writes.
- **Pure ASGI streaming body limits:** Checking `Content-Length` alone fails on chunked transfers; wrapping `receive()` counts actual bytes on the fly and aborts with HTTP `413` before exhausting RAM.
