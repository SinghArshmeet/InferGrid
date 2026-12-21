"""Thread-safe lightweight runtime counters (Prometheus added in Phase 12)."""

from __future__ import annotations

import threading

from engine.contracts.metadata import RuntimeCountersSnapshot


class RuntimeCounters:
    """Synchronized counter set tracking request outcomes inside the runtime."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._accepted = 0
        self._succeeded = 0
        self._failed = 0
        self._rejected = 0
        self._timed_out = 0
        self._cancelled = 0
        self._pending = 0

    def inc_accepted(self) -> None:
        with self._lock:
            self._accepted += 1
            self._pending += 1

    def rollback_accepted_to_rejected(self) -> None:
        """Atomically reclassify an un-enqueued request from accepted to rejected."""
        with self._lock:
            self._accepted = max(0, self._accepted - 1)
            self._pending = max(0, self._pending - 1)
            self._rejected += 1

    def inc_rejected(self) -> None:
        with self._lock:
            self._rejected += 1

    def mark_succeeded(self) -> None:
        with self._lock:
            self._succeeded += 1
            self._pending = max(0, self._pending - 1)

    def mark_failed(self) -> None:
        with self._lock:
            self._failed += 1
            self._pending = max(0, self._pending - 1)

    def mark_timed_out(self) -> None:
        with self._lock:
            self._timed_out += 1
            self._pending = max(0, self._pending - 1)

    def mark_cancelled(self) -> None:
        with self._lock:
            self._cancelled += 1
            self._pending = max(0, self._pending - 1)

    def snapshot(self, loaded_models: int) -> RuntimeCountersSnapshot:
        with self._lock:
            return RuntimeCountersSnapshot(
                accepted=self._accepted,
                succeeded=self._succeeded,
                failed=self._failed,
                rejected=self._rejected,
                timed_out=self._timed_out,
                cancelled=self._cancelled,
                pending=self._pending,
                loaded_models=loaded_models,
            )
