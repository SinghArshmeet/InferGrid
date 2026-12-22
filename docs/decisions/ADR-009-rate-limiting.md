# ADR-009: Redis Sliding-Window Rate Limiting via Atomic Lua

- **Status:** Accepted (Phase 5)
- **Context:** Concurrent API bursts can defeat naive check-then-increment rate limiters.
- **Decision:** Run Redis 7.4 with a single atomic Lua script operating on a sorted set (`ZREMRANGEBYSCORE`, `ZCARD`, `ZADD`, `PEXPIRE`). Enforce fail-closed (`503`) on `login`, `inference`, and `artifact_upload` when Redis is unavailable.
- **Trade-offs:** Slightly higher memory per active window than fixed counters, traded for exact sliding-window burst accuracy and zero race conditions.
