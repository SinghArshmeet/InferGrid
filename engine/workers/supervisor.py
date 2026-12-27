"""Spawn-based supervisor owning one isolated inference worker process."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.workers.client import WorkerClient
from engine.workers.process import worker_main
from engine.workers.protocol import IPCCommand, recv_ipc_message

logger = logging.getLogger(__name__)


class WorkerSupervisor:
    """Manages lifecycle of one spawn-isolated inference worker (no auto-restart loop)."""

    def __init__(
        self,
        *,
        max_queue_size: int = 32,
        startup_timeout_s: float = 15.0,
        trt_manifest_signing_key: str | None = None,
    ) -> None:
        self._max_queue_size = max_queue_size
        self._startup_timeout_s = startup_timeout_s
        if trt_manifest_signing_key is not None:
            from engine.tensorrt.contracts import resolve_manifest_signing_key

            trt_manifest_signing_key = resolve_manifest_signing_key(trt_manifest_signing_key)
        self._trt_manifest_signing_key = trt_manifest_signing_key
        self._ctx = mp.get_context("spawn")
        self._process: BaseProcess | None = None
        self._client: WorkerClient | None = None
        self._restart_count = 0
        self._generation = 0

    @property
    def client(self) -> WorkerClient | None:
        return self._client

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def generation(self) -> int:
        return self._generation

    def is_alive(self) -> bool:
        return (
            self._process is not None
            and self._process.is_alive()
            and self._client is not None
            and self._client.is_alive
        )

    def start(self) -> None:
        """Spawn the isolated worker process and wait for its READY handshake."""
        if self.is_alive():
            return

        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=worker_main,
            args=(child_conn,),
            kwargs={"trt_manifest_signing_key": self._trt_manifest_signing_key},
            name="infergrid-worker",
            daemon=False,
        )
        proc.start()
        # Close child endpoint inside parent immediately to detect unexpected EOF cleanly.
        child_conn.close()

        try:
            if not parent_conn.poll(self._startup_timeout_s):
                raise EngineError(
                    EngineErrorCode.WORKER_UNAVAILABLE,
                    f"Worker failed to report READY within {self._startup_timeout_s:.1f}s.",
                )
            msg = recv_ipc_message(parent_conn)
            if msg.header.get("cmd") != IPCCommand.READY.value or not msg.header.get("ok"):
                raise EngineError(
                    EngineErrorCode.WORKER_UNAVAILABLE,
                    "Worker sent invalid startup handshake.",
                )
        except Exception:
            self._terminate_process(proc, parent_conn)
            raise

        self._process = proc
        self._client = WorkerClient(parent_conn, max_queue_size=self._max_queue_size)
        self._generation += 1
        logger.info("worker_started pid=%s generation=%s", proc.pid, self._generation)

    def restart(self) -> None:
        """Explicitly stop the current worker (if any) and spawn a fresh one."""
        self.stop()
        self._restart_count += 1
        self.start()

    def stop(self, graceful_timeout_s: float = 5.0) -> None:
        """Gracefully shut down the worker and guarantee no orphaned child process."""
        client = self._client
        proc = self._process
        self._client = None
        self._process = None

        if client is not None:
            if proc is not None and proc.is_alive() and client.is_alive:
                try:
                    client.call_sync(IPCCommand.SHUTDOWN, {}, timeout_s=graceful_timeout_s)
                except EngineError:
                    logger.warning("worker_graceful_shutdown_failed pid=%s", proc.pid)
            client.close()

        if proc is not None:
            proc.join(timeout=graceful_timeout_s)
            if proc.is_alive():
                logger.warning("worker_terminating pid=%s", proc.pid)
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                logger.error("worker_killing pid=%s", proc.pid)
                proc.kill()
                proc.join(timeout=1.0)
            proc.close()

    @staticmethod
    def _terminate_process(proc: BaseProcess, conn: Connection) -> None:
        with contextlib.suppress(OSError):
            conn.close()
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        proc.close()
