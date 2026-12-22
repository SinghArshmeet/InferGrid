"""Async Redis connection pool lifecycle and health checks."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import cast

import redis.asyncio as aioredis
from redis.exceptions import RedisError


class RedisManager:
    """Owns one pooled async Redis client with explicit timeouts and clean shutdown."""

    def __init__(
        self,
        url: str,
        *,
        socket_timeout_s: float = 2.0,
        max_connections: int = 20,
    ) -> None:
        self._url = url
        self._socket_timeout_s = socket_timeout_s
        self._max_connections = max_connections
        self._client: aioredis.Redis | None = None

    @property
    def client(self) -> aioredis.Redis | None:
        return self._client

    def start(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(
                self._url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=self._socket_timeout_s,
                socket_timeout=self._socket_timeout_s,
                max_connections=self._max_connections,
                health_check_interval=30,
            )
        return self._client

    async def ping(self) -> tuple[bool, str]:
        if self._client is None:
            return False, "Redis client not initialized."
        try:
            pong = await cast(Awaitable[bool], self._client.ping())
            return bool(pong), "Redis reachable." if pong else "Unexpected ping response."
        except (RedisError, OSError, TimeoutError) as exc:
            return False, f"Redis unavailable: {type(exc).__name__}"

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
