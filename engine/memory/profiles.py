"""Bounded, provenance-keyed in-memory store for measured model memory profiles."""

from __future__ import annotations

import threading
from collections import OrderedDict

from engine.memory.contracts import ModelMemoryProfile, ModelMemoryProfileKey


class ModelMemoryProfileStore:
    """Thread-safe LRU-bounded store keyed strictly by ``ModelMemoryProfileKey``.

    Never silently falls back to a profile with a different artifact digest,
    backend version, device hardware identity, precision, input shape/dtype,
    batch size, or TF32 setting.
    """

    def __init__(self, max_entries: int = 256) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[ModelMemoryProfileKey, ModelMemoryProfile] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> tuple[int, int, int]:
        """Return ``(entry_count, hits, misses)`` atomically."""
        with self._lock:
            return len(self._entries), self._hits, self._misses

    def put(self, profile: ModelMemoryProfile) -> None:
        """Insert or replace a measured memory profile and evict LRU entries if full."""
        with self._lock:
            key = profile.key
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = profile
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def get(self, key: ModelMemoryProfileKey) -> ModelMemoryProfile | None:
        """Lookup exact provenance match; returns ``None`` on any mismatch."""
        with self._lock:
            found = self._entries.get(key)
            if found is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return found

    def invalidate_artifact(self, artifact_sha256: str) -> int:
        """Remove all profiles bound to ``artifact_sha256``."""
        target = artifact_sha256.strip().lower()
        with self._lock:
            stale = [
                k
                for k in self._entries
                if k.artifact_sha256 is not None and k.artifact_sha256.lower() == target
            ]
            for k in stale:
                del self._entries[k]
            return len(stale)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def list_public_profiles(self, *, limit: int = 100) -> list[dict[str, object]]:
        """Return newest-first safe profile summaries (no local filesystem paths)."""
        with self._lock:
            items = list(reversed(self._entries.values()))[: max(0, limit)]
            return [p.to_public_dict() for p in items]
