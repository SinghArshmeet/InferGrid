"""Async SQLAlchemy engine, bounded pool diagnostics, and session lifecycle management."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from weakref import WeakKeyDictionary

from sqlalchemy import event
from sqlalchemy.exc import TimeoutError as SATimeoutError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import AsyncAdaptedQueuePool

from backend.core.profiling import get_active_stage_record
from backend.database.configuration import DatabaseSettings

_DEFAULT_SAMPLE_WINDOW = 4096


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 4)


class PoolDiagnostics:
    """Thread-safe, bounded, credential-free SQLAlchemy connection pool telemetry."""

    def __init__(self, sample_window: int = _DEFAULT_SAMPLE_WINDOW) -> None:
        self._lock = threading.Lock()
        self._sample_window = sample_window
        self._total_checkouts = 0
        self._total_checkins = 0
        self._total_connects = 0
        self._total_timeouts = 0
        self._active_checked_out = 0
        self._peak_checked_out = 0
        self._active_sessions = 0
        self._peak_sessions = 0
        self._checkout_ts: dict[int, float] = {}
        self._acquire_ms: deque[float] = deque(maxlen=sample_window)
        self._hold_ms: deque[float] = deque(maxlen=sample_window)

    def record_connect(self) -> None:
        with self._lock:
            self._total_connects += 1

    def record_acquire(self, latency_ms: float) -> None:
        with self._lock:
            self._acquire_ms.append(max(0.0, latency_ms))

    def record_timeout(self) -> None:
        with self._lock:
            self._total_timeouts += 1

    def record_checkout(self, conn_record_id: int) -> None:
        now = time.perf_counter()
        with self._lock:
            self._total_checkouts += 1
            self._active_checked_out += 1
            if self._active_checked_out > self._peak_checked_out:
                self._peak_checked_out = self._active_checked_out
            self._checkout_ts[conn_record_id] = now

    def record_checkin(self, conn_record_id: int) -> None:
        now = time.perf_counter()
        with self._lock:
            self._total_checkins += 1
            if self._active_checked_out > 0:
                self._active_checked_out -= 1
            start = self._checkout_ts.pop(conn_record_id, None)
            if start is not None:
                self._hold_ms.append(max(0.0, (now - start) * 1000.0))

    def record_invalidate(self, conn_record_id: int) -> None:
        with self._lock:
            self._checkout_ts.pop(conn_record_id, None)

    def enter_session(self) -> None:
        with self._lock:
            self._active_sessions += 1
            if self._active_sessions > self._peak_sessions:
                self._peak_sessions = self._active_sessions

    def exit_session(self) -> None:
        with self._lock:
            if self._active_sessions > 0:
                self._active_sessions -= 1

    def reset(self) -> None:
        with self._lock:
            self._total_checkouts = 0
            self._total_checkins = 0
            self._total_connects = 0
            self._total_timeouts = 0
            # Keep active counters aligned with live checkouts/sessions.
            self._peak_checked_out = self._active_checked_out
            self._peak_sessions = self._active_sessions
            self._acquire_ms.clear()
            self._hold_ms.clear()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            acq = list(self._acquire_ms)
            hold = list(self._hold_ms)
            return {
                "total_checkouts": self._total_checkouts,
                "total_checkins": self._total_checkins,
                "total_connects": self._total_connects,
                "total_timeouts": self._total_timeouts,
                "active_checked_out": self._active_checked_out,
                "peak_checked_out": self._peak_checked_out,
                "active_sessions": self._active_sessions,
                "peak_sessions": self._peak_sessions,
                "acquire_samples": len(acq),
                "acquire_p50_ms": _percentile(acq, 50.0),
                "acquire_p95_ms": _percentile(acq, 95.0),
                "acquire_p99_ms": _percentile(acq, 99.0),
                "acquire_max_ms": round(max(acq), 4) if acq else 0.0,
                "hold_samples": len(hold),
                "hold_p50_ms": _percentile(hold, 50.0),
                "hold_p95_ms": _percentile(hold, 95.0),
                "hold_p99_ms": _percentile(hold, 99.0),
                "hold_max_ms": round(max(hold), 4) if hold else 0.0,
            }


_ENGINE_DIAGNOSTICS: WeakKeyDictionary[AsyncEngine, PoolDiagnostics] = WeakKeyDictionary()
_FACTORY_DIAGNOSTICS: WeakKeyDictionary[async_sessionmaker[AsyncSession], PoolDiagnostics] = (
    WeakKeyDictionary()
)


def _make_instrumented_pool_class(diag: PoolDiagnostics) -> type[AsyncAdaptedQueuePool]:
    class _InstrumentedAsyncQueuePool(AsyncAdaptedQueuePool):
        logger = logging.getLogger("sqlalchemy.pool.impl.AsyncAdaptedQueuePool")

        def _do_get(self) -> Any:
            t0 = time.perf_counter()
            try:
                conn = super()._do_get()
            except SATimeoutError:
                diag.record_timeout()
                diag.record_acquire((time.perf_counter() - t0) * 1000.0)
                raise
            diag.record_acquire((time.perf_counter() - t0) * 1000.0)
            return conn

    return _InstrumentedAsyncQueuePool


def get_pool_diagnostics(
    target: AsyncEngine | async_sessionmaker[AsyncSession] | None,
) -> PoolDiagnostics | None:
    """Return bounded ``PoolDiagnostics`` attached to an engine or session factory."""
    if isinstance(target, AsyncEngine):
        return _ENGINE_DIAGNOSTICS.get(target)
    if target is not None:
        return _FACTORY_DIAGNOSTICS.get(target)
    return None


def create_engine_from_settings(
    settings: DatabaseSettings,
    *,
    enable_sql_profiling: bool = False,
) -> AsyncEngine:
    """Create a pooled async PostgreSQL engine with bounded diagnostic counters."""
    url = settings.database_url
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    diag = PoolDiagnostics()
    engine = create_async_engine(
        url,
        poolclass=_make_instrumented_pool_class(diag),
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_s,
        pool_pre_ping=settings.db_pool_pre_ping,
        pool_recycle=settings.db_pool_recycle_s if settings.db_pool_recycle_s > 0 else -1,
        echo=settings.db_echo,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _on_connect(_dbapi_conn: Any, _conn_record: Any) -> None:
        diag.record_connect()

    @event.listens_for(engine.sync_engine, "checkout")
    def _on_checkout(_dbapi_conn: Any, conn_record: Any, _conn_proxy: Any) -> None:
        diag.record_checkout(id(conn_record))
        if enable_sql_profiling:
            rec = get_active_stage_record()
            if rec is not None:
                rec.db_checkouts += 1

    @event.listens_for(engine.sync_engine, "checkin")
    def _on_checkin(_dbapi_conn: Any, conn_record: Any) -> None:
        diag.record_checkin(id(conn_record))

    @event.listens_for(engine.sync_engine, "invalidate")
    def _on_invalidate(_dbapi_conn: Any, conn_record: Any, _exc: Any) -> None:
        diag.record_invalidate(id(conn_record))

    if enable_sql_profiling:

        @event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _before_cursor_execute(
            conn: Any,
            _cursor: Any,
            _statement: str,
            _parameters: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            conn.info.setdefault("_ig_sql_t0", []).append(time.perf_counter())

        @event.listens_for(engine.sync_engine, "after_cursor_execute")
        def _after_cursor_execute(
            conn: Any,
            _cursor: Any,
            _statement: str,
            _parameters: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            stack: list[float] | None = conn.info.get("_ig_sql_t0")
            if not stack:
                return
            elapsed_ms = (time.perf_counter() - stack.pop()) * 1000.0
            rec = get_active_stage_record()
            if rec is not None:
                rec.record_sql(elapsed_ms)

        @event.listens_for(engine.sync_engine, "handle_error")
        def _on_handle_error(exception_context: Any) -> None:
            conn = exception_context.connection
            if conn is not None:
                stack: list[float] | None = conn.info.get("_ig_sql_t0")
                if stack:
                    stack.pop()

    _ENGINE_DIAGNOSTICS[engine] = diag
    return engine


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session maker with ``expire_on_commit=False``."""
    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    diag = _ENGINE_DIAGNOSTICS.get(engine)
    if diag is not None:
        _FACTORY_DIAGNOSTICS[factory] = diag
    return factory


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession],
    *,
    profile_bucket: str | None = None,
    readonly: bool = False,
) -> AsyncIterator[AsyncSession]:
    """Provide a transactional async session scope (commit on success, rollback on error)."""
    diag = _FACTORY_DIAGNOSTICS.get(factory)
    if diag is not None:
        diag.enter_session()
    rec = get_active_stage_record()
    t_enter = time.perf_counter() if rec is not None else 0.0
    try:
        async with factory() as session:
            try:
                yield session
                if readonly:
                    return
                if rec is not None:
                    t_c0 = time.perf_counter()
                    await session.commit()
                    rec.record_commit((time.perf_counter() - t_c0) * 1000.0, bucket=profile_bucket)
                else:
                    await session.commit()
            except Exception:
                await session.rollback()
                if rec is not None:
                    rec.record_rollback()
                raise
    finally:
        if rec is not None:
            rec.record_db_hold((time.perf_counter() - t_enter) * 1000.0)
        if diag is not None:
            diag.exit_session()
