"""Atomic Redis sliding-window rate limiter implemented via a Lua script.

Using a single Lua script guarantees atomicity across concurrent API requests
without TOCTOU races between reading the counter and recording a new request.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, cast

from redis.exceptions import RedisError

from backend.rate_limiting.policies import RateLimitPolicy
from backend.rate_limiting.redis_client import RedisManager

# KEYS[1] = sorted set key
# ARGV[1] = current timestamp (ms)
# ARGV[2] = window duration (ms)
# ARGV[3] = max allowed requests
# ARGV[4] = unique member id
# Returns: {allowed (0|1), current_count, retry_after_ms}
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)

if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry_ms = window
  if #oldest >= 2 then
    retry_ms = math.max(1, (tonumber(oldest[2]) + window) - now)
  end
  redis.call('PEXPIRE', key, window)
  return {0, count, retry_ms}
end

redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
return {1, count + 1, 0}
"""


@dataclass(frozen=True)
class RateLimitResult:
    """Decision metadata returned for every rate-limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int
    policy_name: str
    degraded: bool = False

    def headers(self) -> dict[str, str]:
        hdrs = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Policy": self.policy_name,
        }
        if not self.allowed:
            hdrs["Retry-After"] = str(max(1, self.retry_after_s))
        return hdrs


class RateLimiterUnavailableError(Exception):
    """Raised when a fail-closed rate limit cannot execute due to Redis outage."""


class RedisRateLimiter:
    """Sliding-window atomic limiter backed by Redis Lua scripting."""

    def __init__(self, redis_manager: RedisManager, *, key_prefix: str = "infergrid:rl") -> None:
        self._redis = redis_manager
        self._key_prefix = key_prefix

    async def check(self, policy: RateLimitPolicy, subject: str) -> RateLimitResult:
        """Atomically evaluate and consume one token under ``policy`` for ``subject``."""
        client = self._redis.client
        if client is None:
            if policy.fail_closed:
                raise RateLimiterUnavailableError(
                    f"Rate limiter unavailable for protected policy '{policy.name}'."
                )
            return RateLimitResult(
                allowed=True,
                limit=policy.limit,
                remaining=policy.limit,
                retry_after_s=0,
                policy_name=policy.name,
                degraded=True,
            )

        now_ms = int(time.time() * 1000)
        window_ms = policy.window_seconds * 1000
        key = f"{self._key_prefix}:{policy.name}:{subject}"
        member = f"{now_ms}:{uuid.uuid4().hex[:12]}"

        try:
            raw = await cast(
                Awaitable[Any],
                client.eval(
                    _SLIDING_WINDOW_LUA,
                    1,
                    key,
                    str(now_ms),
                    str(window_ms),
                    str(policy.limit),
                    member,
                ),
            )
            allowed = int(raw[0]) == 1
            count = int(raw[1])
            retry_ms = int(raw[2])
            return RateLimitResult(
                allowed=allowed,
                limit=policy.limit,
                remaining=max(0, policy.limit - count),
                retry_after_s=math.ceil(retry_ms / 1000.0) if not allowed else 0,
                policy_name=policy.name,
            )
        except (RedisError, OSError, TimeoutError) as exc:
            if policy.fail_closed:
                raise RateLimiterUnavailableError(
                    f"Rate limiter unavailable for protected policy '{policy.name}'."
                ) from exc
            return RateLimitResult(
                allowed=True,
                limit=policy.limit,
                remaining=policy.limit,
                retry_after_s=0,
                policy_name=policy.name,
                degraded=True,
            )
