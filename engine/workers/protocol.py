"""Binary-framed JSON+bytes IPC protocol for the isolated inference worker.

Trust boundary:
- Used strictly over a private local OS pipe (``multiprocessing.Pipe``)
  between the InferGrid parent process and its spawned worker child.
- Uses UTF-8 JSON headers + raw contiguous tensor bytes instead of ``pickle``
  so no arbitrary Python objects are ever deserialized on the IPC channel.
- Never expose this protocol directly to network clients.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.connection import Connection
from typing import Any

from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.metadata import (
    HardwareCapabilities,
    ModelLifecycleState,
    ModelMetadata,
    ModelStatus,
)
from engine.contracts.native_exec import NativeExecutionConfig
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceTiming, MemoryUsage
from engine.memory.contracts import GpuMemorySnapshot, MemoryPressureLevel
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import ArtifactBatchValidationSnapshot

PROTOCOL_VERSION = "v1"
HEADER_PREFIX_STRUCT = struct.Struct("!I")
MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MiB hard frame ceiling


class IPCCommand(StrEnum):
    """Supported control and data-plane commands between parent and worker."""

    READY = "ready"
    LOAD_MODEL = "load_model"
    UNLOAD_MODEL = "unload_model"
    LIST_MODELS = "list_models"
    GET_MODEL_STATUS = "get_model_status"
    INFER = "infer"
    HEALTH_CHECK = "health_check"
    GET_HARDWARE_CAPABILITIES = "get_hardware_capabilities"
    GET_GPU_MEMORY_SNAPSHOT = "get_gpu_memory_snapshot"
    RESET_PEAK_MEMORY = "reset_peak_memory"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class IPCMessage:
    """Decoded protocol frame carrying a JSON header and optional raw bytes."""

    header: dict[str, Any]
    binary: bytes = b""


def encode_frame(header: dict[str, Any], binary: bytes = b"") -> bytes:
    """Serialize a JSON header and optional contiguous tensor payload."""
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    total_len = HEADER_PREFIX_STRUCT.size + len(header_bytes) + len(binary)
    if total_len > MAX_FRAME_BYTES:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"IPC frame size ({total_len} bytes) exceeds maximum ({MAX_FRAME_BYTES} bytes).",
        )
    return HEADER_PREFIX_STRUCT.pack(len(header_bytes)) + header_bytes + binary


def decode_frame(raw: bytes) -> IPCMessage:
    """Parse a binary protocol frame back into header dict and raw bytes."""
    if len(raw) < HEADER_PREFIX_STRUCT.size:
        raise EngineError(EngineErrorCode.BACKEND_ERROR, "Malformed IPC frame: truncated prefix.")
    if len(raw) > MAX_FRAME_BYTES:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"IPC frame size ({len(raw)} bytes) exceeds maximum ({MAX_FRAME_BYTES} bytes).",
        )
    (header_len,) = HEADER_PREFIX_STRUCT.unpack_from(raw, 0)
    header_end = HEADER_PREFIX_STRUCT.size + header_len
    if header_len == 0 or header_end > len(raw):
        raise EngineError(EngineErrorCode.BACKEND_ERROR, "Malformed IPC frame: truncated header.")
    try:
        header = json.loads(raw[HEADER_PREFIX_STRUCT.size : header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EngineError(EngineErrorCode.BACKEND_ERROR, f"Invalid IPC JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise EngineError(EngineErrorCode.BACKEND_ERROR, "IPC header must be a JSON object.")
    return IPCMessage(header=header, binary=raw[header_end:])


def send_ipc_message(conn: Connection, header: dict[str, Any], binary: bytes = b"") -> None:
    """Encode and transmit one IPC frame over ``conn``."""
    conn.send_bytes(encode_frame(header, binary))


def recv_ipc_message(conn: Connection) -> IPCMessage:
    """Receive and decode one IPC frame from ``conn``."""
    try:
        raw = conn.recv_bytes(MAX_FRAME_BYTES)
    except OSError as exc:
        if "message is too large" in str(exc).lower():
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Incoming IPC frame exceeded maximum ({MAX_FRAME_BYTES} bytes).",
            ) from exc
        raise
    return decode_frame(raw)


# --- Pure JSON-safe contract codecs ---


def model_identity_to_dict(identity: ModelIdentity) -> dict[str, str]:
    data: dict[str, str] = {"model_id": identity.model_id, "version": identity.version}
    if identity.instance_id is not None:
        data["instance_id"] = identity.instance_id
    return data


def model_identity_from_dict(data: dict[str, Any]) -> ModelIdentity:
    raw_instance = data.get("instance_id")
    return ModelIdentity(
        model_id=str(data["model_id"]),
        version=str(data["version"]),
        instance_id=str(raw_instance) if raw_instance is not None else None,
    )


def tensor_spec_to_dict(spec: TensorSpec) -> dict[str, Any]:
    return {"name": spec.name, "shape": list(spec.shape), "dtype": spec.dtype.value}


def tensor_spec_from_dict(data: dict[str, Any]) -> TensorSpec:
    return TensorSpec(
        name=str(data["name"]),
        shape=tuple(int(d) for d in data["shape"]),
        dtype=TensorDType(data["dtype"]),
    )


def validation_snapshot_to_dict(
    snapshot: ArtifactBatchValidationSnapshot | None,
) -> dict[str, Any] | None:
    if snapshot is None:
        return None
    return {
        "model_id": snapshot.model_id,
        "model_version": snapshot.model_version,
        "artifact_id": snapshot.artifact_id,
        "artifact_sha256": snapshot.artifact_sha256,
        "backend": snapshot.backend,
        "backend_version": snapshot.backend_version,
        "device_type": snapshot.device_type,
        "device_hardware_identity": snapshot.device_hardware_identity,
        "precision": snapshot.precision,
        "input_signature": snapshot.input_signature,
        "policy_version": snapshot.policy_version,
        "passed_batch_sizes": sorted(snapshot.passed_batch_sizes),
        "failed_batch_sizes": sorted(snapshot.failed_batch_sizes),
    }


def validation_snapshot_from_dict(
    data: dict[str, Any] | None,
) -> ArtifactBatchValidationSnapshot | None:
    if data is None:
        return None
    return ArtifactBatchValidationSnapshot(
        model_id=str(data["model_id"]),
        model_version=str(data["model_version"]),
        artifact_id=str(data["artifact_id"]),
        artifact_sha256=str(data["artifact_sha256"]),
        backend=str(data["backend"]),
        backend_version=str(data["backend_version"]),
        device_type=str(data["device_type"]),
        device_hardware_identity=str(data["device_hardware_identity"]),
        precision=str(data["precision"]),
        input_signature=str(data["input_signature"]),
        policy_version=str(data["policy_version"]),
        passed_batch_sizes=frozenset(int(b) for b in data["passed_batch_sizes"]),
        failed_batch_sizes=frozenset(int(b) for b in data.get("failed_batch_sizes", [])),
    )


def model_spec_to_dict(spec: ModelSpec) -> dict[str, Any]:
    cfg = spec.backend_config
    prec = cfg.precision
    out: dict[str, Any] = {
        "identity": model_identity_to_dict(spec.identity),
        "architecture": spec.architecture,
        "input_spec": tensor_spec_to_dict(spec.input_spec),
        "output_spec": tensor_spec_to_dict(spec.output_spec),
        "min_batch_size": spec.min_batch_size,
        "max_batch_size": spec.max_batch_size,
        "max_input_bytes": spec.max_input_bytes,
        "normalize_input": spec.normalize_input,
        "input_mean": list(spec.input_mean),
        "input_std": list(spec.input_std),
        "backend_config": {
            "backend": cfg.backend.value,
            "device": cfg.device.value,
            "device_index": cfg.device_index,
            "precision": {
                "requested": prec.requested.value,
                "execution_mode": prec.execution_mode.value,
                "allow_tf32": prec.allow_tf32,
                "policy_version": prec.policy_version,
            },
            "warmup_iterations": cfg.warmup_iterations,
            "cpu_threads": cfg.cpu_threads,
            "use_pretrained": cfg.use_pretrained,
            "seed": cfg.seed,
            "artifact_path": cfg.artifact_path,
            "artifact_sha256": cfg.artifact_sha256,
            "onnx_graph_opt_level": cfg.onnx_graph_opt_level,
            "onnx_enable_io_binding": cfg.onnx_enable_io_binding,
            "onnx_cudnn_conv_algo_search": cfg.onnx_cudnn_conv_algo_search,
            "trt_source_onnx_sha256": cfg.trt_source_onnx_sha256,
            "trt_profile_id": cfg.trt_profile_id,
            "trt_builder_opt_level": cfg.trt_builder_opt_level,
            "trt_workspace_limit_bytes": cfg.trt_workspace_limit_bytes,
            "trt_fp16_io": cfg.trt_fp16_io,
        },
    }
    if spec.validation_snapshot is not None:
        out["validation_snapshot"] = validation_snapshot_to_dict(spec.validation_snapshot)
    if spec.native_exec is not None:
        out["native_exec"] = spec.native_exec.to_dict()
    return out


def model_spec_from_dict(data: dict[str, Any]) -> ModelSpec:
    cfg = data["backend_config"]
    prec = cfg["precision"]
    return ModelSpec(
        identity=model_identity_from_dict(data["identity"]),
        architecture=str(data["architecture"]),
        input_spec=tensor_spec_from_dict(data["input_spec"]),
        output_spec=tensor_spec_from_dict(data["output_spec"]),
        min_batch_size=int(data["min_batch_size"]),
        max_batch_size=int(data["max_batch_size"]),
        max_input_bytes=int(data["max_input_bytes"]),
        normalize_input=bool(data["normalize_input"]),
        input_mean=tuple(float(v) for v in data["input_mean"]),
        input_std=tuple(float(v) for v in data["input_std"]),
        backend_config=BackendConfig(
            backend=BackendType(cfg["backend"]),
            device=DeviceKind(cfg["device"]),
            device_index=int(cfg["device_index"]),
            precision=PrecisionPolicy(
                requested=PrecisionKind(prec["requested"]),
                execution_mode=ExecutionMode(prec["execution_mode"]),
                allow_tf32=bool(prec["allow_tf32"]),
                policy_version=str(prec["policy_version"]),
            ),
            warmup_iterations=int(cfg["warmup_iterations"]),
            cpu_threads=int(cfg["cpu_threads"]) if cfg["cpu_threads"] is not None else None,
            use_pretrained=bool(cfg["use_pretrained"]),
            seed=int(cfg["seed"]),
            artifact_path=(
                str(cfg["artifact_path"]) if cfg.get("artifact_path") is not None else None
            ),
            artifact_sha256=(
                str(cfg["artifact_sha256"]) if cfg.get("artifact_sha256") is not None else None
            ),
            onnx_graph_opt_level=str(cfg.get("onnx_graph_opt_level", "all")),
            onnx_enable_io_binding=bool(cfg.get("onnx_enable_io_binding", False)),
            onnx_cudnn_conv_algo_search=str(cfg.get("onnx_cudnn_conv_algo_search", "EXHAUSTIVE")),
            trt_source_onnx_sha256=(
                str(cfg["trt_source_onnx_sha256"])
                if cfg.get("trt_source_onnx_sha256") is not None
                else None
            ),
            trt_profile_id=(
                str(cfg["trt_profile_id"]) if cfg.get("trt_profile_id") is not None else None
            ),
            trt_builder_opt_level=int(cfg.get("trt_builder_opt_level", 3)),
            trt_workspace_limit_bytes=(
                int(cfg["trt_workspace_limit_bytes"])
                if cfg.get("trt_workspace_limit_bytes") is not None
                else None
            ),
            trt_fp16_io=bool(cfg.get("trt_fp16_io", False)),
        ),
        validation_snapshot=validation_snapshot_from_dict(data.get("validation_snapshot")),
        native_exec=(
            NativeExecutionConfig.from_dict(data["native_exec"])
            if data.get("native_exec") is not None
            else None
        ),
    )


def memory_usage_to_dict(mem: MemoryUsage | None) -> dict[str, Any] | None:
    if mem is None:
        return None
    return {
        "cpu_rss_mib": mem.cpu_rss_mib,
        "gpu_allocated_mib": mem.gpu_allocated_mib,
        "gpu_reserved_mib": mem.gpu_reserved_mib,
        "gpu_peak_allocated_mib": mem.gpu_peak_allocated_mib,
        "gpu_peak_reserved_mib": mem.gpu_peak_reserved_mib,
        "gpu_total_mib": mem.gpu_total_mib,
        "gpu_free_mib": mem.gpu_free_mib,
        "cpu_available_mib": mem.cpu_available_mib,
    }


def memory_usage_from_dict(data: dict[str, Any] | None) -> MemoryUsage | None:
    if data is None:
        return None
    return MemoryUsage(
        cpu_rss_mib=data.get("cpu_rss_mib"),
        gpu_allocated_mib=data.get("gpu_allocated_mib"),
        gpu_reserved_mib=data.get("gpu_reserved_mib"),
        gpu_peak_allocated_mib=data.get("gpu_peak_allocated_mib"),
        gpu_peak_reserved_mib=data.get("gpu_peak_reserved_mib"),
        gpu_total_mib=data.get("gpu_total_mib"),
        gpu_free_mib=data.get("gpu_free_mib"),
        cpu_available_mib=data.get("cpu_available_mib"),
    )


def hardware_capabilities_to_dict(caps: HardwareCapabilities) -> dict[str, Any]:
    return {
        "backend_version": caps.backend_version,
        "cuda_available": caps.cuda_available,
        "device_index": caps.device_index,
        "device_hardware_identity": caps.device_hardware_identity,
        "gpu_total_mib": caps.gpu_total_mib,
        "gpu_free_mib": caps.gpu_free_mib,
        "gpu_allocated_mib": caps.gpu_allocated_mib,
        "gpu_reserved_mib": caps.gpu_reserved_mib,
        "cpu_total_mib": caps.cpu_total_mib,
        "cpu_available_mib": caps.cpu_available_mib,
    }


def hardware_capabilities_from_dict(data: dict[str, Any]) -> HardwareCapabilities:
    return HardwareCapabilities(
        backend_version=str(data["backend_version"]),
        cuda_available=bool(data["cuda_available"]),
        device_index=int(data.get("device_index", 0)),
        device_hardware_identity=(
            str(data["device_hardware_identity"])
            if data.get("device_hardware_identity") is not None
            else None
        ),
        gpu_total_mib=data.get("gpu_total_mib"),
        gpu_free_mib=data.get("gpu_free_mib"),
        gpu_allocated_mib=data.get("gpu_allocated_mib"),
        gpu_reserved_mib=data.get("gpu_reserved_mib"),
        cpu_total_mib=data.get("cpu_total_mib"),
        cpu_available_mib=data.get("cpu_available_mib"),
    )


def gpu_memory_snapshot_to_dict(snap: GpuMemorySnapshot) -> dict[str, Any]:
    return {
        "device_index": snap.device_index,
        "device_name": snap.device_name,
        "device_total_bytes": snap.device_total_bytes,
        "device_free_bytes": snap.device_free_bytes,
        "device_used_bytes": snap.device_used_bytes,
        "allocator_allocated_bytes": snap.allocator_allocated_bytes,
        "allocator_reserved_bytes": snap.allocator_reserved_bytes,
        "allocator_peak_allocated_bytes": snap.allocator_peak_allocated_bytes,
        "allocator_peak_reserved_bytes": snap.allocator_peak_reserved_bytes,
        "inactive_split_bytes": snap.inactive_split_bytes,
        "allocation_retries": snap.allocation_retries,
        "allocator_oom_count": snap.allocator_oom_count,
        "external_used_bytes": snap.external_used_bytes,
        "pending_load_reserved_bytes": snap.pending_load_reserved_bytes,
        "pending_workspace_reserved_bytes": snap.pending_workspace_reserved_bytes,
        "nvml_available": snap.nvml_available,
        "cuda_initialized": snap.cuda_initialized,
        "worker_generation": snap.worker_generation,
        "monotonic_ns": snap.monotonic_ns,
        "pressure_level": snap.pressure_level.value,
        "source": snap.source,
        "notes": snap.notes,
    }


def gpu_memory_snapshot_from_dict(data: dict[str, Any]) -> GpuMemorySnapshot:
    return GpuMemorySnapshot(
        device_index=int(data.get("device_index", 0)),
        device_name=data.get("device_name"),
        device_total_bytes=data.get("device_total_bytes"),
        device_free_bytes=data.get("device_free_bytes"),
        device_used_bytes=data.get("device_used_bytes"),
        allocator_allocated_bytes=data.get("allocator_allocated_bytes"),
        allocator_reserved_bytes=data.get("allocator_reserved_bytes"),
        allocator_peak_allocated_bytes=data.get("allocator_peak_allocated_bytes"),
        allocator_peak_reserved_bytes=data.get("allocator_peak_reserved_bytes"),
        inactive_split_bytes=data.get("inactive_split_bytes"),
        allocation_retries=data.get("allocation_retries"),
        allocator_oom_count=data.get("allocator_oom_count"),
        external_used_bytes=data.get("external_used_bytes"),
        pending_load_reserved_bytes=int(data.get("pending_load_reserved_bytes", 0)),
        pending_workspace_reserved_bytes=int(data.get("pending_workspace_reserved_bytes", 0)),
        nvml_available=bool(data.get("nvml_available", False)),
        cuda_initialized=bool(data.get("cuda_initialized", False)),
        worker_generation=int(data.get("worker_generation", 0)),
        monotonic_ns=int(data.get("monotonic_ns", 0)),
        pressure_level=MemoryPressureLevel(data.get("pressure_level", "unknown")),
        source=str(data.get("source", "unavailable")),
        notes=data.get("notes"),
    )


def model_metadata_to_dict(meta: ModelMetadata | None) -> dict[str, Any] | None:
    if meta is None:
        return None
    return {
        "identity": model_identity_to_dict(meta.identity),
        "architecture": meta.architecture,
        "backend": meta.backend.value,
        "device": meta.device.value,
        "device_index": meta.device_index,
        "precision": meta.precision.value,
        "weights_id": meta.weights_id,
        "pretrained_loaded": meta.pretrained_loaded,
        "parameter_count": meta.parameter_count,
        "weight_size_mib": meta.weight_size_mib,
        "input_spec": tensor_spec_to_dict(meta.input_spec),
        "output_spec": tensor_spec_to_dict(meta.output_spec),
        "min_batch_size": meta.min_batch_size,
        "max_batch_size": meta.max_batch_size,
        "allow_tf32": meta.allow_tf32,
    }


def model_metadata_from_dict(data: dict[str, Any] | None) -> ModelMetadata | None:
    if data is None:
        return None
    return ModelMetadata(
        identity=model_identity_from_dict(data["identity"]),
        architecture=str(data["architecture"]),
        backend=BackendType(data["backend"]),
        device=DeviceKind(data["device"]),
        device_index=int(data["device_index"]),
        precision=PrecisionKind(data["precision"]),
        weights_id=str(data["weights_id"]),
        pretrained_loaded=bool(data["pretrained_loaded"]),
        parameter_count=int(data["parameter_count"]),
        weight_size_mib=float(data["weight_size_mib"]),
        input_spec=tensor_spec_from_dict(data["input_spec"]),
        output_spec=tensor_spec_from_dict(data["output_spec"]),
        min_batch_size=int(data["min_batch_size"]),
        max_batch_size=int(data["max_batch_size"]),
        allow_tf32=bool(data["allow_tf32"]),
    )


def model_status_to_dict(status: ModelStatus) -> dict[str, Any]:
    return {
        "identity": model_identity_to_dict(status.identity),
        "state": status.state.value,
        "backend": status.backend,
        "device": status.device,
        "precision": status.precision,
        "metadata": model_metadata_to_dict(status.metadata),
        "memory": memory_usage_to_dict(status.memory),
        "last_error": status.last_error,
        "in_flight_requests": status.in_flight_requests,
        "load_duration_ms": status.load_duration_ms,
        "warmup_duration_ms": status.warmup_duration_ms,
    }


def model_status_from_dict(data: dict[str, Any]) -> ModelStatus:
    return ModelStatus(
        identity=model_identity_from_dict(data["identity"]),
        state=ModelLifecycleState(data["state"]),
        backend=str(data["backend"]),
        device=str(data["device"]),
        precision=str(data["precision"]),
        metadata=model_metadata_from_dict(data.get("metadata")),
        memory=memory_usage_from_dict(data.get("memory")),
        last_error=data.get("last_error"),
        in_flight_requests=int(data.get("in_flight_requests", 0)),
        load_duration_ms=data.get("load_duration_ms"),
        warmup_duration_ms=data.get("warmup_duration_ms"),
    )


def timing_to_dict(timing: InferenceTiming) -> dict[str, Any]:
    return {
        "admission_timestamp_ns": timing.admission_timestamp_ns,
        "queue_wait_ms": timing.queue_wait_ms,
        "input_prep_ms": timing.input_prep_ms,
        "h2d_transfer_ms": timing.h2d_transfer_ms,
        "model_exec_ms": timing.model_exec_ms,
        "d2h_transfer_ms": timing.d2h_transfer_ms,
        "output_prep_ms": timing.output_prep_ms,
        "worker_total_ms": timing.worker_total_ms,
        "ipc_overhead_ms": timing.ipc_overhead_ms,
        "total_ms": timing.total_ms,
        "preprocess_ms": timing.preprocess_ms,
        "postprocess_ms": timing.postprocess_ms,
        "input_bytes": timing.input_bytes,
        "output_bytes": timing.output_bytes,
        "native_mode": timing.native_mode,
        "workspace_reused": timing.workspace_reused,
    }


def timing_from_dict(data: dict[str, Any]) -> InferenceTiming:
    return InferenceTiming(
        admission_timestamp_ns=int(data["admission_timestamp_ns"]),
        queue_wait_ms=float(data["queue_wait_ms"]),
        input_prep_ms=float(data["input_prep_ms"]),
        h2d_transfer_ms=float(data["h2d_transfer_ms"]),
        model_exec_ms=float(data["model_exec_ms"]),
        d2h_transfer_ms=float(data["d2h_transfer_ms"]),
        output_prep_ms=float(data["output_prep_ms"]),
        worker_total_ms=float(data["worker_total_ms"]),
        ipc_overhead_ms=float(data["ipc_overhead_ms"]),
        total_ms=float(data["total_ms"]),
        preprocess_ms=float(data.get("preprocess_ms", 0.0)),
        postprocess_ms=float(data.get("postprocess_ms", 0.0)),
        input_bytes=int(data.get("input_bytes", 0)),
        output_bytes=int(data.get("output_bytes", 0)),
        native_mode=str(data.get("native_mode", "standard")),
        workspace_reused=bool(data.get("workspace_reused", False)),
    )


def tensor_header_from_payload(payload: TensorPayload) -> dict[str, Any]:
    return {"name": payload.name, "shape": list(payload.shape), "dtype": payload.dtype.value}


def tensor_payload_from_parts(meta: dict[str, Any], raw: bytes) -> TensorPayload:
    return TensorPayload(
        name=str(meta["name"]),
        shape=tuple(int(d) for d in meta["shape"]),
        dtype=TensorDType(meta["dtype"]),
        data=raw,
    )
