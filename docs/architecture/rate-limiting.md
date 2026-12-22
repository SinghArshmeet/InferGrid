# Redis-Backed Atomic Rate Limiting

InferGrid uses Redis 7.4 (`redis.asyncio`) with a single atomic Lua script implementing a **sliding-window sorted set**:

1. `ZREMRANGEBYSCORE key 0 (now - window)` prunes expired entries.
2. `ZCARD key` checks current count in the window.
3. If `count >= limit`, returns `{0, count, retry_after_ms}` without adding an entry.
4. Otherwise adds unique member `now:rand`, refreshes `PEXPIRE`, and returns `{1, count + 1, 0}`.

Because Redis executes Lua scripts atomically, concurrent bursts cannot race past the limit.

## Policies & Outage Semantics
| Policy | Default Limit | Redis Outage Behavior |
| --- | --- | --- |
| `login` (also `refresh`) | 5 / min per IP | **Fail-closed (`503`)** |
| `api` | 120 / min per user/key | Fail-open (degraded flag) |
| `inference` | 60 / min per user/key | **Fail-closed (`503`)** |
| `artifact_upload` | 10 / min per user/key | **Fail-closed (`503`)** |

## Trusted Proxy Handling
`X-Forwarded-For` is ignored unless the peer socket IP appears explicitly in `INFERGRID_TRUSTED_PROXY_IPS`. Rate limiting is distinct from worker runtime backpressure (`429` from Redis vs `429 QUEUE_FULL` from the bounded inference worker queue).
