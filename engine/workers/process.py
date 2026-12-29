"""Isolated spawned inference worker process owning models and CUDA context."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from engine.backends.base import read_process_rss_mib
from engine.backends.factory import create_backend
from engine.contracts.backend import InferenceBackend
from engine.contracts.configuration import BackendType, DeviceKind, ExecutionMode, ModelSpec
from engine.contracts.metadata import HardwareCapabilities, ModelLifecycleState, ModelStatus
from engine.contracts.native_exec import NativeExecutionConfig
from engine.contracts.responses import MemoryUsage
from engine.memory.telemetry import collect_cuda_memory_snapshot
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.lifecycle import ModelLifecycleController
from engine.runtime.precision import (
    enforce_artifact_batch_eligibility,
    enforce_native_exec_eligibility,
)
from engine.telemetry.timing import elapsed_ms, now_ns
from engine.workers.protocol import (
    PROTOCOL_VERSION,
    IPCCommand,
    gpu_memory_snapshot_to_dict,
    hardware_capabilities_to_dict,
    memory_usage_to_dict,
    model_identity_from_dict,
    model_spec_from_dict,
    model_status_to_dict,
    recv_ipc_message,
    send_ipc_message,
    tensor_header_from_payload,
    tensor_payload_from_parts,
    timing_to_dict,
)

logger = logging.getLogger(__name__)


@dataclass
class _ModelSlot:
    spec: ModelSpec
    backend: InferenceBackend
    lifecycle: ModelLifecycleController
    load_duration_ms: float | None = None
    warmup_duration_ms: float | None = None
    in_flight_requests: int = 0


def _read_linux_meminfo_mib() -> tuple[float | None, float | None]:
    """Return ``(MemTotal_mib, MemAvailable_mib)`` on Linux without external deps."""
    try:
        total_kib: int | None = None
        avail_kib: int | None = None
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kib = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kib = int(line.split()[1])
        return (
            round(total_kib / 1024.0, 2) if total_kib is not None else None,
            round(avail_kib / 1024.0, 2) if avail_kib is not None else None,
        )
    except OSError:
        return None, None


def _read_worker_memory_usage(device_index: int = 0) -> MemoryUsage:
    """Read worker-process RSS and CUDA allocator memory independently of loaded slots.

    Only queries ``torch.cuda`` when CUDA has already been initialized inside
    this worker process so CPU-only workers never trigger CUDA initialization.
    """
    cpu_rss = read_process_rss_mib()
    _, cpu_avail = _read_linux_meminfo_mib()
    try:
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized() and torch.cuda.is_available():
            mib = 1024.0 * 1024.0
            free_b, total_b = torch.cuda.mem_get_info(device_index)
            return MemoryUsage(
                cpu_rss_mib=cpu_rss,
                gpu_allocated_mib=round(torch.cuda.memory_allocated(device_index) / mib, 2),
                gpu_reserved_mib=round(torch.cuda.memory_reserved(device_index) / mib, 2),
                gpu_peak_allocated_mib=round(
                    torch.cuda.max_memory_allocated(device_index) / mib, 2
                ),
                gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved(device_index) / mib, 2),
                gpu_total_mib=round(total_b / mib, 2),
                gpu_free_mib=round(free_b / mib, 2),
                cpu_available_mib=cpu_avail,
            )
    except Exception:  # noqa: S110
        pass
    return MemoryUsage(cpu_rss_mib=cpu_rss, cpu_available_mib=cpu_avail)


def _slot_to_status(slot: _ModelSlot) -> ModelStatus:
    cfg = slot.spec.backend_config
    meta = slot.backend.get_metadata() if slot.backend.is_loaded else None
    mem = slot.backend.get_memory_usage() if slot.backend.is_loaded else None
    return ModelStatus(
        identity=slot.spec.identity,
        state=slot.lifecycle.state,
        backend=cfg.backend.value,
        device=cfg.device.value,
        precision=cfg.precision.requested.value,
        metadata=meta,
        memory=mem,
        last_error=slot.lifecycle.last_error,
        in_flight_requests=slot.in_flight_requests,
        load_duration_ms=slot.load_duration_ms,
        warmup_duration_ms=slot.warmup_duration_ms,
    )


def _ok_response(
    msg_id: str,
    payload: dict[str, Any],
    binary: bytes = b"",
) -> tuple[dict[str, Any], bytes]:
    return (
        {
            "protocol_version": PROTOCOL_VERSION,
            "msg_id": msg_id,
            "ok": True,
            "payload": payload,
            "error": None,
        },
        binary,
    )


def _err_response(
    msg_id: str,
    code: EngineErrorCode,
    message: str,
    *,
    retryable: bool = False,
) -> tuple[dict[str, Any], bytes]:
    return (
        {
            "protocol_version": PROTOCOL_VERSION,
            "msg_id": msg_id,
            "ok": False,
            "payload": {},
            "error": {
                "code": code.value,
                "message": message,
                "retryable": retryable,
            },
        },
        b"",
    )


class _WorkerState:
    def __init__(self) -> None:
        self.slots: dict[str, _ModelSlot] = {}
        self.pid = os.getpid()
        self.oom_count = 0

    def handle_load_model(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        spec = model_spec_from_dict(payload["spec"])
        key = spec.identity.key

        existing = self.slots.get(key)
        if existing is not None:
            if existing.lifecycle.state is ModelLifecycleState.READY:
                raise EngineError(
                    EngineErrorCode.MODEL_ALREADY_LOADED,
                    f"Model '{key}' is already loaded and READY.",
                )
            if existing.lifecycle.state is ModelLifecycleState.FAILED:
                # Explicit recovery path: reuse slot and reload.
                existing.backend.unload()
                slot = existing
                slot.spec = spec
                slot.backend = create_backend(spec.backend_config.backend)
            else:
                raise EngineError(
                    EngineErrorCode.INVALID_STATE_TRANSITION,
                    f"Model '{key}' is currently '{existing.lifecycle.state.value}'.",
                )
        else:
            backend = create_backend(spec.backend_config.backend)
            slot = _ModelSlot(
                spec=spec,
                backend=backend,
                lifecycle=ModelLifecycleController(key),
            )
            self.slots[key] = slot

        is_cuda = spec.backend_config.device is DeviceKind.CUDA
        # Only profile PyTorch CUDA allocations via torch.cuda; ONNX Runtime uses a separate
        # BFC arena that PyTorch's caching allocator cannot observe.
        can_profile = (
            is_cuda
            and spec.backend_config.backend is BackendType.PYTORCH
            and not any(s.in_flight_requests > 0 for s in self.slots.values())
        )
        profile_payload: dict[str, Any] | None = None
        base_alloc: int | None = None
        load_alloc: int | None = None
        load_res: int | None = None
        if can_profile:
            try:
                import torch

                if torch.cuda.is_available():
                    idx = spec.backend_config.device_index
                    cuda_mod: Any = torch.cuda
                    base_alloc = (
                        int(torch.cuda.memory_allocated(idx)) if cuda_mod.is_initialized() else 0
                    )
            except Exception:
                can_profile = False

        try:
            slot.lifecycle.transition(ModelLifecycleState.LOADING)
            load_start = now_ns()
            slot.backend.load(spec)
            slot.load_duration_ms = round(elapsed_ms(load_start), 3)

            if can_profile:
                try:
                    import torch

                    cuda_mod_load: Any = torch.cuda
                    if torch.cuda.is_available() and cuda_mod_load.is_initialized():
                        idx = spec.backend_config.device_index
                        load_alloc = int(torch.cuda.memory_allocated(idx))
                        load_res = int(torch.cuda.memory_reserved(idx))
                        torch.cuda.reset_peak_memory_stats(idx)
                except Exception:
                    can_profile = False

            slot.lifecycle.transition(ModelLifecycleState.WARMING)
            slot.warmup_duration_ms = slot.backend.warmup(spec.backend_config.warmup_iterations)

            if (
                can_profile
                and spec.backend_config.warmup_iterations > 0
                and base_alloc is not None
                and load_alloc is not None
                and load_res is not None
            ):
                try:
                    import torch

                    if torch.cuda.is_available():
                        idx = spec.backend_config.device_index
                        warm_peak_alloc = int(torch.cuda.max_memory_allocated(idx))
                        warm_peak_res = int(torch.cuda.max_memory_reserved(idx))
                        post_alloc = int(torch.cuda.memory_allocated(idx))
                        in_shape = tuple(
                            spec.min_batch_size if int(d) == -1 else int(d)
                            for d in spec.input_spec.shape
                        )
                        dev_name = str(torch.cuda.get_device_name(idx))
                        profile_payload = {
                            "architecture": spec.architecture,
                            "artifact_sha256": spec.backend_config.artifact_sha256,
                            "backend": spec.backend_config.backend.value,
                            "backend_version": str(torch.__version__),
                            "device_type": spec.backend_config.device.value,
                            "device_hardware_identity": dev_name,
                            "gpu_architecture": dev_name,
                            "precision": spec.backend_config.precision.requested.value,
                            "input_shape": list(in_shape),
                            "input_dtype": spec.input_spec.dtype.value,
                            "batch_size": int(spec.min_batch_size),
                            "allow_tf32": bool(spec.backend_config.precision.allow_tf32),
                            "baseline_allocated_bytes": base_alloc,
                            "model_load_allocated_bytes": load_alloc,
                            "model_load_reserved_bytes": load_res,
                            "warmup_peak_allocated_bytes": warm_peak_alloc,
                            "peak_inference_allocated_bytes": warm_peak_alloc,
                            "peak_inference_reserved_bytes": warm_peak_res,
                            "incremental_batch_workspace_bytes": max(
                                0, warm_peak_alloc - load_alloc
                            ),
                            "post_inference_allocated_bytes": post_alloc,
                            # Post-unload memory has NOT been measured yet during load/warmup.
                            "post_unload_allocated_bytes": None,
                            "post_unload_reserved_bytes": None,
                            "measured_at_ns": now_ns(),
                            "source": "worker_load_warmup",
                        }
                except Exception:
                    profile_payload = None

            slot.lifecycle.transition(ModelLifecycleState.READY)
        except EngineError as exc:
            if exc.code is EngineErrorCode.OUT_OF_MEMORY:
                self.oom_count += 1
            slot.backend.unload()
            slot.lifecycle.transition(ModelLifecycleState.FAILED, error=str(exc))
            raise
        except Exception as exc:
            slot.backend.unload()
            slot.lifecycle.transition(ModelLifecycleState.FAILED, error=str(exc))
            raise

        resp: dict[str, Any] = {"status": model_status_to_dict(_slot_to_status(slot))}
        if profile_payload is not None:
            resp["memory_profile"] = profile_payload
        return resp, b""

    def handle_unload_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        identity = model_identity_from_dict(payload["identity"])
        key = identity.key
        slot = self.slots.get(key)
        if slot is None:
            return {"unloaded": False, "model": key, "reason": "not_loaded"}

        state = slot.lifecycle.state
        if state is ModelLifecycleState.READY:
            slot.lifecycle.transition(ModelLifecycleState.DRAINING)
        slot.backend.unload()
        if slot.lifecycle.state is not ModelLifecycleState.UNLOADED:
            slot.lifecycle.transition(ModelLifecycleState.UNLOADED)
        del self.slots[key]
        return {"unloaded": True, "model": key}

    def handle_list_models(self) -> dict[str, Any]:
        return {"models": [model_status_to_dict(_slot_to_status(s)) for s in self.slots.values()]}

    def handle_get_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        identity = model_identity_from_dict(payload["identity"])
        slot = self.slots.get(identity.key)
        if slot is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_FOUND,
                f"Model '{identity.key}' is not loaded in worker.",
            )
        return {"status": model_status_to_dict(_slot_to_status(slot))}

    def handle_infer(
        self,
        payload: dict[str, Any],
        binary: bytes,
    ) -> tuple[dict[str, Any], bytes]:
        identity = model_identity_from_dict(payload["identity"])
        key = identity.key
        slot = self.slots.get(key)
        if slot is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_FOUND,
                f"Model '{key}' is not loaded.",
            )
        if slot.lifecycle.state is not ModelLifecycleState.READY:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                f"Model '{key}' is in state '{slot.lifecycle.state.value}', not READY.",
            )

        admission_ns = int(payload["admission_timestamp_ns"])
        deadline_ms = payload.get("deadline_ms")
        if deadline_ms is not None and elapsed_ms(admission_ns) >= float(deadline_ms):
            raise EngineError(
                EngineErrorCode.REQUEST_TIMEOUT,
                "Request deadline expired before execution started.",
                retryable=True,
            )

        in_payload = tensor_payload_from_parts(payload["tensor"], binary)
        raw_native = payload.get("native_exec")
        req_native = (
            NativeExecutionConfig.from_dict(raw_native)
            if isinstance(raw_native, dict)
            else slot.spec.native_exec
        )

        cfg = slot.spec.backend_config
        req_prec = payload.get("precision")
        if req_prec is not None and req_prec != cfg.precision.requested.value:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_PRECISION,
                f"Requested precision '{req_prec}' does not match loaded model "
                f"precision '{cfg.precision.requested.value}'. No silent precision switch.",
            )

        exec_mode = (
            ExecutionMode(payload["execution_mode"])
            if payload.get("execution_mode") is not None
            else cfg.precision.execution_mode
        )
        enforce_artifact_batch_eligibility(
            snapshot=slot.spec.validation_snapshot,
            architecture=slot.spec.architecture,
            model_id=slot.spec.identity.model_id,
            model_version=slot.spec.identity.version,
            artifact_sha256=cfg.artifact_sha256,
            device=cfg.device,
            precision=cfg.precision.requested,
            batch_size=in_payload.shape[0],
            execution_mode=exec_mode,
        )
        out_shape = slot.spec.output_spec.shape
        out_classes = int(out_shape[-1]) if out_shape and out_shape[-1] > 0 else 0
        enforce_native_exec_eligibility(
            spec_backend=cfg.backend.value,
            device=cfg.device,
            precision=cfg.precision.requested,
            allow_tf32=cfg.precision.allow_tf32,
            normalize_input=slot.spec.normalize_input,
            spec_input_mean=slot.spec.input_mean,
            spec_input_std=slot.spec.input_std,
            spec_output_classes=out_classes,
            native_exec=req_native,
            execution_mode=exec_mode,
        )

        from engine.backends.onnxruntime import ONNXRuntimeBackend
        from engine.backends.pytorch import PyTorchBackend
        from engine.backends.tensorrt import TensorRTBackend

        if isinstance(slot.backend, (PyTorchBackend, ONNXRuntimeBackend, TensorRTBackend)):
            slot.backend.validate(in_payload, native_exec=req_native)
        else:
            slot.backend.validate(in_payload)
        slot.in_flight_requests += 1
        try:
            queue_wait_ms = elapsed_ms(admission_ns)
            compact_out = None
            if isinstance(slot.backend, (PyTorchBackend, ONNXRuntimeBackend, TensorRTBackend)):
                out_payload, timing, compact_out = slot.backend.infer_with_native(
                    in_payload,
                    admission_ns,
                    native_exec=req_native,
                )
            else:
                out_payload, timing = slot.backend.infer(in_payload, admission_ns)
            adjusted_timing = {
                **timing_to_dict(timing),
                "queue_wait_ms": round(queue_wait_ms, 4),
            }
            resp_payload: dict[str, Any] = {
                "request_id": payload["request_id"],
                "model": payload["identity"],
                "backend": cfg.backend.value,
                "device": cfg.device.value,
                "precision": cfg.precision.requested.value,
                "worker_pid": self.pid,
                "tensor": tensor_header_from_payload(out_payload),
                "timing": adjusted_timing,
            }
            resp_binary = out_payload.data
            if compact_out is not None:
                resp_payload["compact_topk"] = {
                    "batch_size": compact_out.batch_size,
                    "k": compact_out.k,
                    "full_classes": compact_out.full_classes,
                    "normalization_mode": compact_out.normalization_mode,
                    "tie_breaking": compact_out.tie_breaking,
                    "probabilities_bytes": len(compact_out.probabilities_data),
                    "indices_bytes": len(compact_out.indices_data),
                }
                # Zero full-logits transfer over IPC: probs_bytes + indices_bytes only!
                resp_binary = compact_out.probabilities_data + compact_out.indices_data
            return resp_payload, resp_binary
        except EngineError as exc:
            if exc.code is EngineErrorCode.OUT_OF_MEMORY:
                self.oom_count += 1
            raise
        finally:
            slot.in_flight_requests = max(0, slot.in_flight_requests - 1)

    def handle_health_check(self) -> dict[str, Any]:
        loaded = len(self.slots)
        ready = sum(
            1 for s in self.slots.values() if s.lifecycle.state is ModelLifecycleState.READY
        )
        memory = _read_worker_memory_usage()
        hw_id: str | None = None
        try:
            import sys

            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized() and torch.cuda.is_available():
                hw_id = str(torch.cuda.get_device_name(0))
        except Exception:  # noqa: S110
            pass
        return {
            "pid": self.pid,
            "loaded_models": loaded,
            "ready_models": ready,
            "memory": memory_usage_to_dict(memory),
            "device_hardware_identity": hw_id,
        }

    def handle_get_hardware_capabilities(self, payload: dict[str, Any]) -> dict[str, Any]:
        device_index = int(payload.get("device_index", 0))
        probe_cuda = bool(payload.get("probe_cuda", False))
        requested_backend = str(payload.get("backend", "pytorch")).strip().lower()
        cpu_total, cpu_avail = _read_linux_meminfo_mib()
        backend_version = "unknown"
        cuda_available = False
        hw_id: str | None = None
        gpu_total: float | None = None
        gpu_free: float | None = None
        gpu_alloc: float | None = None
        gpu_res: float | None = None

        if requested_backend == "onnxruntime":
            try:
                import onnxruntime as ort

                backend_version = str(ort.__version__)
            except Exception:  # noqa: S110
                pass
        elif requested_backend == "tensorrt":
            try:
                import tensorrt as trt

                backend_version = str(trt.__version__)
            except Exception:  # noqa: S110
                pass

        try:
            import sys

            torch = sys.modules.get("torch")
            if torch is None:
                import torch as _torch

                torch = _torch
            if requested_backend not in {"onnxruntime", "tensorrt"}:
                backend_version = str(torch.__version__)
            if (probe_cuda or torch.cuda.is_initialized()) and torch.cuda.is_available():
                cuda_available = True
                mib = 1024.0 * 1024.0
                hw_id = str(torch.cuda.get_device_name(device_index))
                free_b, total_b = torch.cuda.mem_get_info(device_index)
                gpu_total = round(total_b / mib, 2)
                gpu_free = round(free_b / mib, 2)
                # Never attribute PyTorch CUDA allocator stats to ORT or TensorRT.
                if requested_backend not in {"onnxruntime", "tensorrt"}:
                    gpu_alloc = round(torch.cuda.memory_allocated(device_index) / mib, 2)
                    gpu_res = round(torch.cuda.memory_reserved(device_index) / mib, 2)
        except Exception:  # noqa: S110
            pass

        caps = HardwareCapabilities(
            backend_version=backend_version,
            cuda_available=cuda_available,
            device_index=device_index,
            device_hardware_identity=hw_id,
            gpu_total_mib=gpu_total,
            gpu_free_mib=gpu_free,
            gpu_allocated_mib=gpu_alloc,
            gpu_reserved_mib=gpu_res,
            cpu_total_mib=cpu_total,
            cpu_available_mib=cpu_avail,
        )
        return {"capabilities": hardware_capabilities_to_dict(caps)}

    def handle_get_gpu_memory_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        device_index = int(payload.get("device_index", 0))
        probe_cuda = bool(payload.get("probe_cuda", False))
        snap = collect_cuda_memory_snapshot(
            device_index=device_index,
            probe_cuda=probe_cuda,
            extra_oom_count=self.oom_count,
        )
        return {"snapshot": gpu_memory_snapshot_to_dict(snap)}

    def handle_reset_peak_memory(self, payload: dict[str, Any]) -> dict[str, Any]:
        active = sum(s.in_flight_requests for s in self.slots.values())
        if active > 0:
            raise EngineError(
                EngineErrorCode.INVALID_STATE_TRANSITION,
                f"Cannot reset peak GPU memory stats while {active} request(s) are executing.",
                retryable=True,
            )
        device_index = int(payload.get("device_index", 0))
        reset_done = False
        try:
            import sys

            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized() and torch.cuda.is_available():
                torch.cuda.synchronize(device_index)
                torch.cuda.reset_peak_memory_stats(device_index)
                reset_done = True
        except Exception:  # noqa: S110
            pass
        return {"reset": reset_done, "device_index": device_index}

    def shutdown_all(self) -> None:
        for key in list(self.slots.keys()):
            slot = self.slots.pop(key)
            if slot.lifecycle.state is ModelLifecycleState.READY:
                slot.lifecycle.transition(ModelLifecycleState.DRAINING)
            slot.backend.unload()
            if slot.lifecycle.state is not ModelLifecycleState.UNLOADED:
                slot.lifecycle.transition(ModelLifecycleState.UNLOADED)


def worker_main(
    conn: Connection,
    *,
    trt_manifest_signing_key: str | None = None,
) -> None:
    """Entry point executed inside the spawned child worker process."""
    # Ignore SIGINT in worker so parent coordinates graceful shutdown cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=logging.INFO)
    if trt_manifest_signing_key is not None:
        import os

        from engine.tensorrt.contracts import (
            MANIFEST_SIGNING_KEY_ENV,
            resolve_manifest_signing_key,
        )

        os.environ[MANIFEST_SIGNING_KEY_ENV] = resolve_manifest_signing_key(
            trt_manifest_signing_key
        )
    state = _WorkerState()

    try:
        send_ipc_message(
            conn,
            {
                "protocol_version": PROTOCOL_VERSION,
                "cmd": IPCCommand.READY.value,
                "pid": state.pid,
                "ok": True,
            },
        )
    except (BrokenPipeError, OSError):
        return

    try:
        while True:
            try:
                msg = recv_ipc_message(conn)
            except (EOFError, BrokenPipeError, OSError):
                break

            header = msg.header
            msg_id = str(header.get("msg_id", ""))
            cmd_raw = str(header.get("cmd", ""))
            payload = header.get("payload", {})
            if not isinstance(payload, dict):
                resp_hdr, resp_bin = _err_response(
                    msg_id,
                    EngineErrorCode.INVALID_INPUT,
                    "IPC payload must be a JSON object.",
                )
                send_ipc_message(conn, resp_hdr, resp_bin)
                continue

            if not msg_id.strip():
                resp_hdr, resp_bin = _err_response(
                    "",
                    EngineErrorCode.INVALID_INPUT,
                    "IPC message is missing required msg_id.",
                )
                send_ipc_message(conn, resp_hdr, resp_bin)
                continue

            try:
                cmd = IPCCommand(cmd_raw)
            except ValueError:
                resp_hdr, resp_bin = _err_response(
                    msg_id,
                    EngineErrorCode.INVALID_INPUT,
                    f"Unknown IPC command '{cmd_raw}'.",
                )
                send_ipc_message(conn, resp_hdr, resp_bin)
                continue

            if cmd is IPCCommand.SHUTDOWN:
                state.shutdown_all()
                resp_hdr, resp_bin = _ok_response(msg_id, {"shutdown": True})
                with contextlib.suppress(BrokenPipeError, OSError):
                    send_ipc_message(conn, resp_hdr, resp_bin)
                break

            try:
                if cmd is IPCCommand.LOAD_MODEL:
                    res_payload, res_bin = state.handle_load_model(payload)
                elif cmd is IPCCommand.UNLOAD_MODEL:
                    res_payload, res_bin = state.handle_unload_model(payload), b""
                elif cmd is IPCCommand.LIST_MODELS:
                    res_payload, res_bin = state.handle_list_models(), b""
                elif cmd is IPCCommand.GET_MODEL_STATUS:
                    res_payload, res_bin = state.handle_get_status(payload), b""
                elif cmd is IPCCommand.INFER:
                    res_payload, res_bin = state.handle_infer(payload, msg.binary)
                elif cmd is IPCCommand.HEALTH_CHECK:
                    res_payload, res_bin = state.handle_health_check(), b""
                elif cmd is IPCCommand.GET_HARDWARE_CAPABILITIES:
                    res_payload, res_bin = state.handle_get_hardware_capabilities(payload), b""
                elif cmd is IPCCommand.GET_GPU_MEMORY_SNAPSHOT:
                    res_payload, res_bin = state.handle_get_gpu_memory_snapshot(payload), b""
                elif cmd is IPCCommand.RESET_PEAK_MEMORY:
                    res_payload, res_bin = state.handle_reset_peak_memory(payload), b""
                else:
                    raise EngineError(
                        EngineErrorCode.INVALID_INPUT,
                        f"Unsupported command '{cmd.value}'.",
                    )
                resp_hdr, resp_bin = _ok_response(msg_id, res_payload, res_bin)
            except EngineError as exc:
                resp_hdr, resp_bin = _err_response(
                    msg_id,
                    exc.code,
                    exc.message,
                    retryable=exc.retryable,
                )
            except Exception as exc:
                logger.exception("worker_unhandled_error cmd=%s", cmd.value)
                resp_hdr, resp_bin = _err_response(
                    msg_id,
                    EngineErrorCode.BACKEND_ERROR,
                    f"Unexpected worker error ({type(exc).__name__}).",
                )

            try:
                send_ipc_message(conn, resp_hdr, resp_bin)
            except (BrokenPipeError, OSError):
                break
    finally:
        state.shutdown_all()
        with contextlib.suppress(OSError):
            conn.close()
