"""Thread-safe bounded IPC client correlating requests, timeouts, and crashes."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any

from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.workers.protocol import IPCCommand, IPCMessage, recv_ipc_message, send_ipc_message

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _QueuedCommand:
    msg_id: str
    cmd: IPCCommand
    payload: dict[str, Any]
    binary: bytes


class WorkerClient:
    """Bounded async-friendly IPC client over a private duplex pipe.

    Guarantees:
    - Bounded request queue (raises ``QUEUE_FULL`` immediately when saturated).
    - Every accepted request receives a terminal result (success, timeout,
      cancellation, or ``WORKER_UNAVAILABLE`` on crash/shutdown).
    - Late responses for cancelled/timed-out requests are dropped immediately.
    """

    def __init__(
        self,
        conn: Connection,
        max_queue_size: int = 32,
        max_outstanding: int | None = None,
    ) -> None:
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")
        resolved_outstanding = max_outstanding if max_outstanding is not None else max_queue_size
        if resolved_outstanding <= 0:
            raise ValueError("max_outstanding must be positive")
        self._conn = conn
        self._max_queue_size = max_queue_size
        self._max_outstanding = resolved_outstanding
        self._send_queue: queue.Queue[_QueuedCommand | None] = queue.Queue(maxsize=max_queue_size)
        self._pending_lock = threading.Lock()
        self._pending: dict[str, Future[IPCMessage]] = {}
        self._queued_ids: set[str] = set()
        self._dispatched_ids: set[str] = set()
        self._cancelled_before_dispatch: set[str] = set()
        self._completion_hooks: dict[str, Callable[[], None]] = {}
        self._closed = threading.Event()
        self._alive = True

        self._sender = threading.Thread(
            target=self._send_loop, name="infergrid-ipc-send", daemon=True
        )
        self._receiver = threading.Thread(
            target=self._recv_loop, name="infergrid-ipc-recv", daemon=True
        )
        self._sender.start()
        self._receiver.start()

    @property
    def is_alive(self) -> bool:
        return self._alive and not self._closed.is_set()

    @property
    def queue_depth(self) -> int:
        return self._send_queue.qsize()

    @property
    def queue_capacity(self) -> int:
        return self._max_queue_size

    @property
    def max_outstanding(self) -> int:
        return self._max_outstanding

    @property
    def pending_count(self) -> int:
        with self._pending_lock:
            return len(self._pending)

    @property
    def dispatched_count(self) -> int:
        """Number of commands already written to the worker pipe awaiting completion."""
        with self._pending_lock:
            return len(self._dispatched_ids)

    @property
    def active_execution_count(self) -> int:
        """Total commands queued or dispatched whose execution has not finished."""
        with self._pending_lock:
            return len(self._completion_hooks)

    @staticmethod
    def _invoke_hook_safe(hook: Callable[[], None] | None) -> None:
        if hook is None:
            return
        try:
            hook()
        except Exception:
            logger.exception("worker_completion_hook_failed")

    def submit(
        self,
        cmd: IPCCommand,
        payload: dict[str, Any],
        binary: bytes = b"",
        *,
        on_complete: Callable[[], None] | None = None,
    ) -> tuple[str, Future[IPCMessage]]:
        """Enqueue a command non-blockingly under a hard end-to-end admission cap.

        Enforces ``max(len(_pending), len(_completion_hooks)) <= _max_outstanding``
        across sender queue, in-flight IPC pipe, and active worker execution
        (including timed-out callers whose worker execution has not finished).
        """
        if not self.is_alive:
            raise EngineError(
                EngineErrorCode.WORKER_UNAVAILABLE,
                "Inference worker is unavailable.",
                retryable=True,
            )

        msg_id = uuid.uuid4().hex
        fut: Future[IPCMessage] = Future()
        with self._pending_lock:
            if not self.is_alive:
                raise EngineError(
                    EngineErrorCode.WORKER_UNAVAILABLE,
                    "Inference worker is unavailable.",
                    retryable=True,
                )
            outstanding = max(len(self._pending), len(self._completion_hooks))
            if outstanding >= self._max_outstanding:
                raise EngineError(
                    EngineErrorCode.QUEUE_FULL,
                    f"Max outstanding requests reached (limit={self._max_outstanding}).",
                    retryable=True,
                )
            self._pending[msg_id] = fut
            self._queued_ids.add(msg_id)
            if on_complete is not None:
                self._completion_hooks[msg_id] = on_complete

        item = _QueuedCommand(msg_id=msg_id, cmd=cmd, payload=payload, binary=binary)
        try:
            self._send_queue.put_nowait(item)
        except queue.Full as exc:
            with self._pending_lock:
                self._pending.pop(msg_id, None)
                self._queued_ids.discard(msg_id)
                self._completion_hooks.pop(msg_id, None)
            raise EngineError(
                EngineErrorCode.QUEUE_FULL,
                f"Worker request queue is full (capacity={self._max_queue_size}).",
                retryable=True,
            ) from exc

        return msg_id, fut

    def cancel_pending(self, msg_id: str) -> bool:
        """Cancel caller wait immediately while preserving dispatched execution tracking.

        Returns ``True`` if cancelled before pipe dispatch (execution hook fired
        immediately and command will not be sent). Returns ``False`` if already
        dispatched to the worker pipe (execution hook retained until late reply
        or worker termination).
        """
        hook_to_fire: Callable[[], None] | None = None
        cancelled_before_dispatch = False
        with self._pending_lock:
            fut = self._pending.pop(msg_id, None)
            if msg_id in self._queued_ids:
                self._queued_ids.discard(msg_id)
                self._cancelled_before_dispatch.add(msg_id)
                hook_to_fire = self._completion_hooks.pop(msg_id, None)
                cancelled_before_dispatch = True
        if fut is not None and not fut.done():
            fut.cancel()
        self._invoke_hook_safe(hook_to_fire)
        return cancelled_before_dispatch

    def call_sync(
        self,
        cmd: IPCCommand,
        payload: dict[str, Any],
        binary: bytes = b"",
        timeout_s: float = 30.0,
    ) -> IPCMessage:
        """Submit a command and block up to ``timeout_s`` for its reply."""
        msg_id, fut = self.submit(cmd, payload, binary)
        try:
            msg = fut.result(timeout=timeout_s)
        except TimeoutError as exc:
            self.cancel_pending(msg_id)
            raise EngineError(
                EngineErrorCode.REQUEST_TIMEOUT,
                f"Command '{cmd.value}' timed out after {timeout_s:.2f}s.",
                retryable=True,
            ) from exc

        if not msg.header.get("ok", False):
            err = msg.header.get("error") or {}
            code_raw = str(err.get("code", EngineErrorCode.BACKEND_ERROR.value))
            try:
                code = EngineErrorCode(code_raw)
            except ValueError:
                code = EngineErrorCode.BACKEND_ERROR
            raise EngineError(
                code,
                str(err.get("message", "Worker command failed.")),
                retryable=bool(err.get("retryable", False)),
            )
        return msg

    def _fail_all_pending(self, error: EngineError) -> None:
        with self._pending_lock:
            pending_items = list(self._pending.values())
            hooks = list(self._completion_hooks.values())
            self._pending.clear()
            self._queued_ids.clear()
            self._dispatched_ids.clear()
            self._cancelled_before_dispatch.clear()
            self._completion_hooks.clear()
        for fut in pending_items:
            if not fut.done():
                fut.set_exception(error)
        for hook in hooks:
            self._invoke_hook_safe(hook)

    def _send_loop(self) -> None:
        try:
            while True:
                try:
                    item = self._send_queue.get(timeout=0.1)
                except queue.Empty:
                    if self._closed.is_set():
                        break
                    continue

                if item is None:
                    break

                with self._pending_lock:
                    if item.msg_id in self._cancelled_before_dispatch:
                        self._cancelled_before_dispatch.discard(item.msg_id)
                        continue
                    self._queued_ids.discard(item.msg_id)
                    self._dispatched_ids.add(item.msg_id)

                try:
                    send_ipc_message(
                        self._conn,
                        {
                            "msg_id": item.msg_id,
                            "cmd": item.cmd.value,
                            "payload": item.payload,
                        },
                        item.binary,
                    )
                except (BrokenPipeError, OSError, EngineError) as exc:
                    if isinstance(exc, EngineError):
                        with self._pending_lock:
                            fut = self._pending.pop(item.msg_id, None)
                            self._dispatched_ids.discard(item.msg_id)
                            hook = self._completion_hooks.pop(item.msg_id, None)
                        if fut is not None and not fut.done():
                            fut.set_exception(exc)
                        self._invoke_hook_safe(hook)
                        continue
                    self._alive = False
                    self._fail_all_pending(
                        EngineError(
                            EngineErrorCode.WORKER_UNAVAILABLE,
                            "Worker connection broke while sending request.",
                            retryable=True,
                        )
                    )
                    break
        finally:
            self._alive = False

    def _recv_loop(self) -> None:
        try:
            while not self._closed.is_set():
                try:
                    if not self._conn.poll(0.1):
                        continue
                    msg = recv_ipc_message(self._conn)
                except (EOFError, BrokenPipeError, OSError, ValueError):
                    self._alive = False
                    if not self._closed.is_set():
                        self._fail_all_pending(
                            EngineError(
                                EngineErrorCode.WORKER_UNAVAILABLE,
                                "Inference worker terminated unexpectedly.",
                                retryable=True,
                            )
                        )
                    break

                msg_id = str(msg.header.get("msg_id", ""))
                with self._pending_lock:
                    fut = self._pending.pop(msg_id, None)
                    self._dispatched_ids.discard(msg_id)
                    self._queued_ids.discard(msg_id)
                    self._cancelled_before_dispatch.discard(msg_id)
                    hook = self._completion_hooks.pop(msg_id, None)
                if fut is None or fut.done():
                    # Late response for cancelled/timed-out caller: release execution slot now.
                    logger.debug("releasing_late_worker_response msg_id=%s", msg_id)
                    self._invoke_hook_safe(hook)
                    continue
                fut.set_result(msg)
                self._invoke_hook_safe(hook)
        finally:
            self._alive = False

    def close(self, timeout_s: float = 2.0) -> None:
        """Stop IO threads, fail any unresolved futures, and close the pipe."""
        if self._closed.is_set():
            return
        self._closed.set()
        self._alive = False
        with contextlib.suppress(queue.Full):
            self._send_queue.put_nowait(None)

        self._fail_all_pending(
            EngineError(
                EngineErrorCode.WORKER_UNAVAILABLE,
                "Worker client shut down.",
                retryable=False,
            )
        )
        self._sender.join(timeout=timeout_s)
        self._receiver.join(timeout=timeout_s)
        with contextlib.suppress(OSError):
            self._conn.close()
