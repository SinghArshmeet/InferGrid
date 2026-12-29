"""Bounded, generation-guarded, singleflight cache for immutable inference metadata.

Strict safety boundary:
- Stores ONLY immutable descriptors (``version_id``, ``version``, ``framework``,
  ``input_schema``, ``output_schema``, ``artifact_id``, ``artifact_format``,
  ``sha256_digest``, ``size_bytes``).
- NEVER caches mutable authorization decisions, API key status, user active
  flags/roles, model ownership/visibility/archival, deployment desired/observed
  state, active routing pointers, or failing validation evidence.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class ImmutableArtifactDescriptor:
    """Immutable version + artifact metadata safe to cache across requests."""

    model_id: UUID
    version_id: UUID
    version: str
    framework: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    artifact_id: UUID
    artifact_format: str
    sha256_digest: str
    size_bytes: int
    model_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _CacheEntry:
    value: ImmutableArtifactDescriptor
    expires_at_mono: float
    generation: int


class ImmutableMetadataCache:
    """Process-local bounded LRU+TTL cache with coalescing and stale-write protection."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        ttl_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0")
        self._max_entries = max_entries
        self._ttl_s = ttl_s
        self._clock = clock
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._inflight: dict[
            str, tuple[int, asyncio.Future[ImmutableArtifactDescriptor | None]]
        ] = {}
        self._generation = 0

        # Bounded observability counters
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._evictions = 0
        self._invalidations = 0
        self._stale_writes_rejected = 0

    @staticmethod
    def make_key(version_id: UUID, artifact_id: UUID, artifact_sha256: str) -> str:
        """Build an explicit version- and digest-pinned cache key."""
        return f"imm:{version_id}:{artifact_id}:{artifact_sha256.lower()}"

    def _get_live(self, key: str) -> ImmutableArtifactDescriptor | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._clock() >= entry.expires_at_mono:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry.value

    def get(self, key: str) -> ImmutableArtifactDescriptor | None:
        val = self._get_live(key)
        if val is not None:
            self._hits += 1
        else:
            self._misses += 1
        return val

    def put(
        self,
        key: str,
        value: ImmutableArtifactDescriptor,
        *,
        expected_generation: int | None = None,
    ) -> bool:
        """Insert value unless an invalidation bumped the global generation."""
        cur_gen = self._generation
        if expected_generation is not None and expected_generation < cur_gen:
            self._stale_writes_rejected += 1
            return False
        if key not in self._entries and len(self._entries) >= self._max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1
        self._entries[key] = _CacheEntry(
            value=value,
            expires_at_mono=self._clock() + self._ttl_s,
            generation=cur_gen,
        )
        self._entries.move_to_end(key)
        return True

    async def get_or_load(
        self,
        key: str,
        loader: Callable[[], Awaitable[ImmutableArtifactDescriptor | None]],
    ) -> tuple[ImmutableArtifactDescriptor | None, bool]:
        """Return ``(descriptor, cache_hit)`` with singleflight request coalescing.

        Prevents cache stampedes when many concurrent requests miss the same
        key simultaneously, and rejects stale loader writes if ``invalidate``
        or ``clear`` ran while the loader was executing.
        """
        cached = self._get_live(key)
        if cached is not None:
            self._hits += 1
            return cached, True

        self._misses += 1
        cur_gen = self._generation
        existing = self._inflight.get(key)
        if existing is not None and existing[0] == cur_gen:
            self._coalesced += 1
            val = await asyncio.shield(existing[1])
            # Never claim cache_hit=True if an invalidation bumped generation mid-flight.
            is_still_current = existing[0] == self._generation
            return val, is_still_current

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[ImmutableArtifactDescriptor | None] = loop.create_future()
        entry = (cur_gen, fut)
        self._inflight[key] = entry
        try:
            loaded = await loader()
            if loaded is not None:
                self.put(key, loaded, expected_generation=cur_gen)
            if not fut.done():
                fut.set_result(loaded)
            return loaded, False
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            if self._inflight.get(key) is entry:
                self._inflight.pop(key, None)

    def invalidate_key(self, key: str) -> None:
        self._generation += 1
        self._entries.pop(key, None)
        self._invalidations += 1

    def invalidate_version(self, version_id: UUID) -> int:
        """Invalidate all cached entries belonging to ``version_id``."""
        prefix = f"imm:{version_id}:"
        self._generation += 1
        removed = 0
        for k in [k for k in self._entries if k.startswith(prefix)]:
            self._entries.pop(k, None)
            removed += 1
        self._invalidations += max(1, removed)
        return removed

    def clear(self) -> None:
        self._generation += 1
        self._entries.clear()
        self._invalidations += 1

    def metrics(self) -> dict[str, int | float]:
        total = self._hits + self._misses
        return {
            "entries": len(self._entries),
            "max_entries": self._max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_ratio": round(self._hits / total, 4) if total else 0.0,
            "coalesced": self._coalesced,
            "evictions": self._evictions,
            "invalidations": self._invalidations,
            "stale_writes_rejected": self._stale_writes_rejected,
            "inflight": len(self._inflight),
            "generation": self._generation,
        }
