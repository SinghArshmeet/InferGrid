"""Native NVIDIA TensorRT 11 inference backend (CUDA-only, strongly typed).

Design guarantees:
- Lazy optional imports: ``tensorrt`` and ``torch`` are imported only on
  ``load()`` so CPU-only CI environments never require TensorRT or NVIDIA libs.
- Trust boundary: verifies the adjacent trusted ``.manifest.json`` (builder ID,
  SHA-256 integrity, size, zero custom plugins, exact TensorRT version, GPU
  compute capability, precision, TF32, and tensor bindings) *before* calling
  ``runtime.deserialize_cuda_engine(...)``.
- Zero silent fallback: never falls back to PyTorch, ONNX Runtime, CPU, or a
  different numerical precision.
- Explicit CUDA stream synchronization and safe buffer ownership: outputs are
  synchronized on the backend's dedicated CUDA stream and copied to contiguous
  host bytes *before* returning or reusing any device buffer.
- Accurate memory accounting: tracks TensorRT engine device memory, execution
  context device memory, and I/O buffer bytes explicitly instead of attributing
  them to PyTorch's caching allocator.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from engine.backends.base import read_process_rss_mib
from engine.contracts.backend import InferenceBackend
from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ModelSpec,
    TensorDType,
)
from engine.contracts.metadata import ModelMetadata
from engine.contracts.native_exec import CompactTopKOutput, NativeExecutionConfig
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceTiming, MemoryUsage
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import enforce_native_exec_eligibility
from engine.runtime.validation import validate_input_payload, validate_output_payload
from engine.telemetry.timing import elapsed_ms, now_ns
from engine.tensorrt.contracts import (
    TensorRTEngineManifest,
    TensorRTOptimizationProfile,
    manifest_path_for,
)

logger = logging.getLogger(__name__)


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cudaerroroutofmemory" in msg
        or "cuda_error_out_of_memory" in msg
        or "failed to allocate" in msg
    )


def _trt_dtype_from_tensor_dtype(dtype: TensorDType) -> str:
    return "float32" if dtype is TensorDType.FLOAT32 else "float16"


def _np_dtype_from_tensor_dtype(dtype: TensorDType) -> type[np.floating[Any]]:
    return np.float32 if dtype is TensorDType.FLOAT32 else np.float16


def _torch_dtype_from_tensor_dtype(dtype: TensorDType, torch_mod: Any) -> Any:
    return torch_mod.float32 if dtype is TensorDType.FLOAT32 else torch_mod.float16


class _RuntimeLogger:
    """Minimal TensorRT runtime logger capturing warnings/errors."""

    def __new__(cls, trt_mod: Any) -> Any:
        warnings_list: list[str] = []

        class _Logger(trt_mod.ILogger):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.warnings: list[str] = warnings_list

            def log(self, severity: Any, msg: str) -> None:
                if severity <= trt_mod.ILogger.Severity.WARNING:
                    text = str(msg).strip()
                    if text and len(self.warnings) < 64:
                        self.warnings.append(text)

        return _Logger()


class TensorRTBackend(InferenceBackend):
    """Native TensorRT 11 execution backend using ``execute_async_v3``."""

    def __init__(self) -> None:
        self._loaded = False
        self._healthy = False
        self._spec: ModelSpec | None = None
        self._metadata: ModelMetadata | None = None
        self._manifest: TensorRTEngineManifest | None = None
        self._profile: TensorRTOptimizationProfile | None = None
        self._trt_logger: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._input_buf: Any = None
        self._output_buf: Any = None
        self._norm_mean: np.ndarray[Any, Any] | None = None
        self._norm_std: np.ndarray[Any, Any] | None = None
        self._exec_lock = threading.Lock()
        self._oom_count = 0
        self._tensorrt_version: str | None = None
        self._engine_device_memory_bytes: int | None = None
        self._context_device_memory_bytes: int | None = None
        self._io_buffer_bytes: int = 0
        self._last_device_total_mib: float | None = None
        self._last_device_free_mib: float | None = None
        self._device_hw_identity: str | None = None
        self._native_holder: Any = None

    @property
    def name(self) -> str:
        return BackendType.TENSORRT.value

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def manifest(self) -> TensorRTEngineManifest | None:
        return self._manifest

    @property
    def tensorrt_version(self) -> str | None:
        return self._tensorrt_version

    @property
    def device_hardware_identity(self) -> str | None:
        return self._device_hw_identity

    @property
    def engine_device_memory_bytes(self) -> int | None:
        return self._engine_device_memory_bytes

    @property
    def context_device_memory_bytes(self) -> int | None:
        return self._context_device_memory_bytes

    @property
    def io_buffer_bytes(self) -> int:
        return self._io_buffer_bytes

    @property
    def native_workspace_bytes(self) -> int:
        if self._native_holder is None:
            return 0
        return int(self._native_holder.memory_breakdown().total_native_cuda_bytes)

    def _sample_cuda_mem_info(self, torch_mod: Any, device_index: int) -> None:
        try:
            free_b, total_b = torch_mod.cuda.mem_get_info(device_index)
            self._last_device_free_mib = round(free_b / (1024.0 * 1024.0), 2)
            self._last_device_total_mib = round(total_b / (1024.0 * 1024.0), 2)
        except Exception as exc:
            logger.debug("tensorrt_mem_get_info_failed", exc_info=exc)

    def load(self, spec: ModelSpec) -> ModelMetadata:
        if self._loaded:
            self.unload()

        cfg = spec.backend_config
        if cfg.backend is not BackendType.TENSORRT:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_BACKEND,
                f"TensorRTBackend cannot load backend '{cfg.backend.value}'.",
            )
        if cfg.device is not DeviceKind.CUDA:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "TensorRTBackend supports CUDA execution only. Refusing CPU fallback.",
            )
        if not cfg.artifact_path:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "TensorRTBackend requires an explicit compiled engine artifact_path.",
            )

        engine_path = Path(cfg.artifact_path)
        man_path = manifest_path_for(engine_path)

        # Verify manifest exists & is structurally valid BEFORE touching TensorRT or CUDA!
        manifest = TensorRTEngineManifest.from_json_file(man_path)

        # Import TensorRT and PyTorch CUDA lazily.
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_BACKEND,
                "NVIDIA TensorRT Python package ('tensorrt-cu13') is not installed.",
            ) from exc

        try:
            import torch
        except ImportError as exc:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_BACKEND,
                "PyTorch CUDA runtime is required for TensorRT device buffer management.",
            ) from exc

        if not torch.cuda.is_available():
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "CUDA GPU is unavailable for TensorRTBackend. Refusing silent CPU fallback.",
            )

        props = torch.cuda.get_device_properties(cfg.device_index)
        current_cc = f"{props.major}.{props.minor}"
        current_trt_ver = str(trt.__version__)

        # Read the engine file ONCE (O_NOFOLLOW, bounded size) and verify trust,
        # server HMAC signature, SHA-256, runtime version, CC, precision, TF32, and
        # bindings against those EXACT in-memory bytes before deserialize_cuda_engine().
        engine_bytes = manifest.verify_before_deserialize(
            engine_path,
            require_signature=True,
            expected_engine_sha256=cfg.artifact_sha256,
            expected_source_onnx_sha256=cfg.trt_source_onnx_sha256,
            current_tensorrt_version=current_trt_ver,
            current_compute_capability=current_cc,
            expected_precision=cfg.precision.requested.value,
            expected_allow_tf32=cfg.precision.allow_tf32,
            expected_input_name=spec.input_spec.name,
            expected_input_dtype=_trt_dtype_from_tensor_dtype(spec.input_spec.dtype),
            expected_output_name=spec.output_spec.name,
            expected_output_dtype=_trt_dtype_from_tensor_dtype(spec.output_spec.dtype),
        )

        # Ensure requested max_batch_size fits within the compiled optimization profile.
        if (
            spec.min_batch_size < manifest.profile.min_batch
            or spec.max_batch_size > manifest.profile.max_batch
        ):
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"ModelSpec batch range [{spec.min_batch_size}, {spec.max_batch_size}] exceeds "
                f"TensorRT engine optimization profile "
                f"[{manifest.profile.min_batch}, {manifest.profile.max_batch}].",
            )

        try:
            self._trt_logger = _RuntimeLogger(trt)
            self._runtime = trt.Runtime(self._trt_logger)
            self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
            if self._engine is None:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "TensorRT deserialize_cuda_engine returned None "
                    f"(warnings={self._trt_logger.warnings[-5:]}).",
                )

            # Verify live deserialized I/O bindings match the trusted manifest.
            io_names = [
                str(self._engine.get_tensor_name(i)) for i in range(self._engine.num_io_tensors)
            ]
            if manifest.input_name not in io_names or manifest.output_name not in io_names:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"Deserialized TensorRT engine bindings {io_names} do not match manifest "
                    f"({manifest.input_name}, {manifest.output_name}).",
                )
            if len(io_names) != 2:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"Expected exactly 2 I/O bindings on TensorRT engine, got {io_names}.",
                )

            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    "TensorRT create_execution_context returned None (possible VRAM exhaustion).",
                    retryable=True,
                )

            # Select optimization profile 0 on dedicated stream.
            dev = torch.device(f"cuda:{cfg.device_index}")
            cuda_stream_cls: Any = torch.cuda.Stream
            self._stream = cuda_stream_cls(device=dev)
            if hasattr(self._context, "set_optimization_profile_async"):
                self._context.set_optimization_profile_async(0, self._stream.cuda_stream)
                self._stream.synchronize()

            # Pre-allocate bounded reusable CUDA I/O buffers sized to spec.max_batch_size.
            max_bs = int(manifest.profile.max_batch)
            in_shape = (max_bs, *manifest.profile.non_batch_shape)
            out_shape = tuple(max_bs if d == -1 else int(d) for d in spec.output_spec.shape)
            t_in_dt = _torch_dtype_from_tensor_dtype(spec.input_spec.dtype, torch)
            t_out_dt = _torch_dtype_from_tensor_dtype(spec.output_spec.dtype, torch)
            self._input_buf = torch.empty(in_shape, dtype=t_in_dt, device=dev)
            self._output_buf = torch.empty(out_shape, dtype=t_out_dt, device=dev)
            self._io_buffer_bytes = int(
                self._input_buf.numel() * self._input_buf.element_size()
                + self._output_buf.numel() * self._output_buf.element_size()
            )

            # Record TensorRT-owned memory separately from PyTorch caching allocator.
            eng_mem = getattr(self._engine, "device_memory_size_v2", None)
            if eng_mem is None:
                eng_mem = getattr(self._engine, "device_memory_size", None)
            ctx_mem = getattr(self._context, "device_memory_size_v2", None)
            if ctx_mem is None:
                ctx_mem = getattr(self._context, "device_memory_size", None)
            self._engine_device_memory_bytes = int(eng_mem) if eng_mem is not None else None
            self._context_device_memory_bytes = int(ctx_mem) if ctx_mem is not None else None

            if spec.normalize_input:
                mean_arr = np.asarray(spec.input_mean, dtype=np.float32).reshape(1, -1, 1, 1)
                std_arr = np.asarray(spec.input_std, dtype=np.float32).reshape(1, -1, 1, 1)
                self._norm_mean = mean_arr
                self._norm_std = std_arr
            else:
                self._norm_mean = None
                self._norm_std = None

            self._spec = spec
            self._manifest = manifest
            self._profile = manifest.profile
            self._tensorrt_version = current_trt_ver
            self._device_hw_identity = f"{props.name} (sm_{current_cc})"
            self._sample_cuda_mem_info(torch, cfg.device_index)

            self._metadata = ModelMetadata(
                identity=spec.identity,
                architecture=spec.architecture,
                backend=BackendType.TENSORRT,
                device=DeviceKind.CUDA,
                device_index=cfg.device_index,
                precision=cfg.precision.requested,
                weights_id=manifest.engine_sha256,
                pretrained_loaded=True,
                parameter_count=0,
                weight_size_mib=round(manifest.engine_size_bytes / (1024.0 * 1024.0), 2),
                input_spec=spec.input_spec,
                output_spec=spec.output_spec,
                min_batch_size=max(spec.min_batch_size, manifest.profile.min_batch),
                max_batch_size=min(spec.max_batch_size, manifest.profile.max_batch),
                allow_tf32=manifest.allow_tf32,
            )
            self._loaded = True
            self._healthy = True
            return self._metadata
        except EngineError:
            self.unload()
            raise
        except Exception as exc:
            self.unload()
            if _is_oom_error(exc):
                self._oom_count += 1
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    f"CUDA out of memory loading TensorRT engine: {exc}",
                    retryable=True,
                ) from exc
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Failed to load TensorRT engine: {exc}",
            ) from exc

    def validate(
        self,
        payload: TensorPayload,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> None:
        if not self._loaded or self._spec is None or self._profile is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot validate: TensorRT backend has no loaded model.",
            )
        eff_native = native_exec if native_exec is not None else self._spec.native_exec
        validate_input_payload(self._spec, payload, native_exec=eff_native)
        if eff_native is not None and eff_native.uses_native_preprocess:
            bs, h, w, ch = payload.shape
            self._profile.validate_shape((bs, ch, h, w))
        else:
            self._profile.validate_shape(payload.shape)

    def _execute_array(
        self, arr: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], float, float, float]:
        """Copy host array to CUDA, run ``execute_async_v3``, sync, and copy output back.

        Caller MUST hold ``self._exec_lock`` so the execution context and reusable
        device buffers are never shared concurrently across operations.
        """
        import torch

        assert self._spec is not None and self._manifest is not None  # noqa: S101
        assert self._context is not None and self._stream is not None  # noqa: S101
        assert self._input_buf is not None and self._output_buf is not None  # noqa: S101

        bs = int(arr.shape[0])
        in_shape = tuple(int(d) for d in arr.shape)
        out_shape = tuple(bs if d == -1 else int(d) for d in self._spec.output_spec.shape)
        np_out_dt = _np_dtype_from_tensor_dtype(self._spec.output_spec.dtype)
        dev_idx = self._spec.backend_config.device_index

        in_view = self._input_buf[:bs]
        out_view = self._output_buf[:bs]

        # H2D transfer on dedicated stream (CUDA events for accurate GPU-side timing).
        cuda_event_cls: Any = torch.cuda.Event
        ev_h2d_0 = cuda_event_cls(enable_timing=True)
        ev_h2d_1 = cuda_event_cls(enable_timing=True)
        ev_exec_1 = cuda_event_cls(enable_timing=True)
        ev_d2h_1 = cuda_event_cls(enable_timing=True)

        with torch.cuda.stream(self._stream):
            ev_h2d_0.record(self._stream)
            host_in_t = torch.from_numpy(arr)
            in_view.copy_(host_in_t, non_blocking=False)
            ev_h2d_1.record(self._stream)

            if not self._context.set_input_shape(self._manifest.input_name, in_shape):
                raise EngineError(
                    EngineErrorCode.INVALID_SHAPE,
                    f"TensorRT set_input_shape failed for {in_shape}.",
                )
            if not self._context.set_tensor_address(
                self._manifest.input_name, int(in_view.data_ptr())
            ):
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"TensorRT set_tensor_address failed for input '{self._manifest.input_name}'.",
                )
            if not self._context.set_tensor_address(
                self._manifest.output_name, int(out_view.data_ptr())
            ):
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "TensorRT set_tensor_address failed for output "
                    f"'{self._manifest.output_name}'.",
                )

            ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
            if not ok:
                self._healthy = False
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "TensorRT execute_async_v3 returned False.",
                )
            ev_exec_1.record(self._stream)

            host_out_t = torch.empty(out_shape, dtype=out_view.dtype, device="cpu")
            host_out_t.copy_(out_view, non_blocking=False)
            ev_d2h_1.record(self._stream)

        # Strict stream sync BEFORE returning or allowing buffer reuse!
        self._stream.synchronize()
        h2d_ms = float(ev_h2d_0.elapsed_time(ev_h2d_1))
        exec_ms = float(ev_h2d_1.elapsed_time(ev_exec_1))
        d2h_ms = float(ev_exec_1.elapsed_time(ev_d2h_1))
        out_np = np.ascontiguousarray(host_out_t.numpy(), dtype=np_out_dt)
        self._sample_cuda_mem_info(torch, dev_idx)
        return out_np, h2d_ms, exec_ms, d2h_ms

    def warmup(self, iterations: int) -> float:
        if not self._loaded or self._spec is None or self._profile is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot warm up: TensorRT backend has no loaded model.",
            )
        if iterations <= 0:
            return 0.0
        np_dt = _np_dtype_from_tensor_dtype(self._spec.input_spec.dtype)
        bs = int(self._profile.min_batch)
        dummy = np.zeros((bs, *self._profile.non_batch_shape), dtype=np_dt)
        t0 = now_ns()
        with self._exec_lock:
            try:
                for _ in range(iterations):
                    _ = self._execute_array(dummy)
            except EngineError:
                raise
            except Exception as exc:
                if _is_oom_error(exc):
                    self._oom_count += 1
                    raise EngineError(
                        EngineErrorCode.OUT_OF_MEMORY,
                        f"TensorRT CUDA out of memory during warm-up: {exc}",
                        retryable=True,
                    ) from exc
                self._healthy = False
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"TensorRT warm-up failed: {exc}",
                ) from exc
        return round(elapsed_ms(t0), 3)

    def _get_native_holder(self) -> Any:
        if self._native_holder is None:
            from engine.native.backend_helpers import NativeWorkspaceHolder

            self._native_holder = NativeWorkspaceHolder()
        return self._native_holder

    def infer(
        self, payload: TensorPayload, admission_timestamp_ns: int
    ) -> tuple[TensorPayload, InferenceTiming]:
        out_payload, timing, _compact = self.infer_with_native(
            payload,
            admission_timestamp_ns,
            native_exec=self._spec.native_exec if self._spec is not None else None,
        )
        return out_payload, timing

    def infer_with_native(
        self,
        payload: TensorPayload,
        admission_timestamp_ns: int,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> tuple[TensorPayload, InferenceTiming, CompactTopKOutput | None]:
        if not self._loaded or self._spec is None or self._profile is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot infer: TensorRT backend has no loaded model.",
            )
        if not self._healthy:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT execution context is unhealthy after a prior failure; reload required.",
            )

        cfg = self._spec.backend_config
        eff_native = native_exec if native_exec is not None else self._spec.native_exec
        use_pre = eff_native is not None and eff_native.uses_native_preprocess
        use_post = eff_native is not None and eff_native.uses_native_postprocess
        if eff_native is not None and eff_native.is_accelerated:
            out_shape = self._spec.output_spec.shape
            out_classes = int(out_shape[-1]) if out_shape and out_shape[-1] > 0 else 0
            enforce_native_exec_eligibility(
                spec_backend=cfg.backend.value,
                device=cfg.device,
                precision=cfg.precision.requested,
                allow_tf32=cfg.precision.allow_tf32,
                normalize_input=self._spec.normalize_input,
                spec_input_mean=self._spec.input_mean,
                spec_input_std=self._spec.input_std,
                spec_output_classes=out_classes,
                native_exec=eff_native,
                execution_mode=cfg.precision.execution_mode,
            )

        self.validate(payload, native_exec=eff_native)
        worker_start = now_ns()
        native_mode = eff_native.mode.value if eff_native is not None else "standard"
        preprocess_ms = 0.0
        postprocess_ms = 0.0
        workspace_reused = False
        compact_out: CompactTopKOutput | None = None

        try:
            if (use_pre or use_post) and eff_native is not None:
                import torch

                assert self._manifest is not None  # noqa: S101
                assert self._context is not None and self._stream is not None  # noqa: S101
                assert self._input_buf is not None and self._output_buf is not None  # noqa: S101

                bs = int(payload.shape[0])
                dev_idx = cfg.device_index
                holder = self._get_native_holder()
                in_view = self._input_buf[:bs]
                out_view = self._output_buf[:bs]
                in_shape = (bs, *self._profile.non_batch_shape)
                out_shape_rt = tuple(
                    bs if d == -1 else int(d) for d in self._spec.output_spec.shape
                )

                with self._exec_lock:
                    if use_pre:
                        _, prep_ms, h2d_ms, preprocess_ms, pre_reused = holder.run_preprocess(
                            payload=payload,
                            native_exec=eff_native,
                            max_batch_size=self._spec.max_batch_size,
                            dev_idx=dev_idx,
                            external_dst_view=in_view,
                        )
                        workspace_reused = pre_reused
                    else:
                        prep_start = now_ns()
                        np_in_dt = _np_dtype_from_tensor_dtype(payload.dtype)
                        arr = np.frombuffer(payload.data, dtype=np_in_dt).reshape(payload.shape)
                        if self._norm_mean is not None and self._norm_std is not None:
                            arr = (
                                (arr.astype(np.float32) - self._norm_mean) / self._norm_std
                            ).astype(np_in_dt)
                        arr = np.ascontiguousarray(arr, dtype=np_in_dt)
                        prep_ms = elapsed_ms(prep_start)
                        h2d_start = now_ns()
                        with torch.cuda.stream(self._stream):
                            in_view.copy_(torch.from_numpy(arr), non_blocking=False)
                        self._stream.synchronize()
                        h2d_ms = elapsed_ms(h2d_start)

                    # Execute TensorRT directly on GPU-resident in_view -> out_view.
                    cuda_event_cls: Any = torch.cuda.Event
                    ev0 = cuda_event_cls(enable_timing=True)
                    ev1 = cuda_event_cls(enable_timing=True)
                    with torch.cuda.stream(self._stream):
                        ev0.record(self._stream)
                        if not self._context.set_input_shape(self._manifest.input_name, in_shape):
                            raise EngineError(
                                EngineErrorCode.INVALID_SHAPE,
                                f"TensorRT set_input_shape failed for {in_shape}.",
                            )
                        if not self._context.set_tensor_address(
                            self._manifest.input_name, int(in_view.data_ptr())
                        ) or not self._context.set_tensor_address(
                            self._manifest.output_name, int(out_view.data_ptr())
                        ):
                            raise EngineError(
                                EngineErrorCode.BACKEND_ERROR,
                                "TensorRT set_tensor_address failed for I/O buffers.",
                            )
                        if not self._context.execute_async_v3(int(self._stream.cuda_stream)):
                            self._healthy = False
                            raise EngineError(
                                EngineErrorCode.BACKEND_ERROR,
                                "TensorRT execute_async_v3 returned False.",
                            )
                        ev1.record(self._stream)
                    self._stream.synchronize()
                    exec_ms = float(ev0.elapsed_time(ev1))

                    if use_post:
                        (
                            out_payload,
                            compact_out,
                            d2h_ms,
                            postprocess_ms,
                            out_prep_ms,
                            post_reused,
                        ) = holder.run_postprocess(
                            logits_gpu=out_view,
                            native_exec=eff_native,
                            max_batch_size=self._spec.max_batch_size,
                            dev_idx=dev_idx,
                            output_name=self._spec.output_spec.name,
                        )
                        workspace_reused = (
                            (workspace_reused and post_reused) if use_pre else post_reused
                        )
                        output_bytes = compact_out.total_bytes
                    else:
                        d2h_start = now_ns()
                        host_out_t = torch.empty(out_shape_rt, dtype=out_view.dtype, device="cpu")
                        with torch.cuda.stream(self._stream):
                            host_out_t.copy_(out_view, non_blocking=False)
                        self._stream.synchronize()
                        d2h_ms = elapsed_ms(d2h_start)
                        out_prep_start = now_ns()
                        out_np = np.ascontiguousarray(host_out_t.numpy(), dtype=np.float32)
                        out_payload = TensorPayload(
                            name=self._spec.output_spec.name,
                            shape=tuple(int(d) for d in out_np.shape),
                            dtype=self._spec.output_spec.dtype,
                            data=out_np.tobytes(),
                        )
                        validate_output_payload(self._spec.output_spec, bs, out_payload)
                        out_prep_ms = elapsed_ms(out_prep_start)
                        output_bytes = out_payload.byte_size
                    self._sample_cuda_mem_info(torch, dev_idx)
            else:
                prep_start = now_ns()
                np_in_dt = _np_dtype_from_tensor_dtype(payload.dtype)
                arr = np.frombuffer(payload.data, dtype=np_in_dt).reshape(payload.shape)
                if self._norm_mean is not None and self._norm_std is not None:
                    arr = ((arr.astype(np.float32) - self._norm_mean) / self._norm_std).astype(
                        np_in_dt
                    )
                if not arr.flags["C_CONTIGUOUS"]:
                    arr = np.ascontiguousarray(arr, dtype=np_in_dt)
                else:
                    arr = arr.copy()
                prep_ms = elapsed_ms(prep_start)

                with self._exec_lock:
                    out_np, h2d_ms, exec_ms, d2h_ms = self._execute_array(arr)

                out_prep_start = now_ns()
                out_payload = TensorPayload(
                    name=self._spec.output_spec.name,
                    shape=tuple(int(d) for d in out_np.shape),
                    dtype=self._spec.output_spec.dtype,
                    data=out_np.tobytes(),
                )
                validate_output_payload(self._spec.output_spec, payload.shape[0], out_payload)
                out_prep_ms = elapsed_ms(out_prep_start)
                output_bytes = out_payload.byte_size

            worker_total_ms = elapsed_ms(worker_start)
            timing = InferenceTiming(
                admission_timestamp_ns=admission_timestamp_ns,
                input_prep_ms=round(prep_ms, 4),
                h2d_transfer_ms=round(h2d_ms, 4),
                model_exec_ms=round(exec_ms, 4),
                d2h_transfer_ms=round(d2h_ms, 4),
                output_prep_ms=round(out_prep_ms, 4),
                worker_total_ms=round(worker_total_ms, 4),
                preprocess_ms=round(preprocess_ms, 4),
                postprocess_ms=round(postprocess_ms, 4),
                input_bytes=payload.byte_size,
                output_bytes=output_bytes,
                native_mode=native_mode,
                workspace_reused=workspace_reused,
            )
            return out_payload, timing, compact_out
        except EngineError:
            raise
        except Exception as exc:
            if _is_oom_error(exc):
                self._oom_count += 1
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    f"TensorRT CUDA out of memory during inference: {exc}",
                    retryable=True,
                ) from exc
            self._healthy = False
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"TensorRT inference failed: {exc}",
            ) from exc

    def get_metadata(self) -> ModelMetadata:
        if self._metadata is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "TensorRT backend has no loaded model metadata.",
            )
        return self._metadata

    def get_memory_usage(self) -> MemoryUsage:
        # Deliberately report TensorRT engine/context memory separately from PyTorch
        # allocator fields (gpu_allocated_mib reflects ONLY our PyTorch-owned I/O buffers!).
        io_mib = (
            round(self._io_buffer_bytes / (1024.0 * 1024.0), 2) if self._io_buffer_bytes else 0.0
        )
        return MemoryUsage(
            cpu_rss_mib=read_process_rss_mib(),
            gpu_allocated_mib=io_mib if self._loaded else 0.0,
            gpu_reserved_mib=None,
            gpu_peak_allocated_mib=None,
            gpu_peak_reserved_mib=None,
            gpu_total_mib=self._last_device_total_mib,
            gpu_free_mib=self._last_device_free_mib,
        )

    def health_check(self) -> bool:
        return (
            self._loaded
            and self._healthy
            and self._context is not None
            and self._engine is not None
        )

    def unload(self) -> None:
        with self._exec_lock:
            stream = self._stream
            if stream is not None:
                try:
                    stream.synchronize()
                except Exception as exc:
                    logger.debug("tensorrt_stream_sync_during_unload_failed", exc_info=exc)
            self._loaded = False
            self._healthy = False
            if self._native_holder is not None:
                self._native_holder.release()
                self._native_holder = None
            self._input_buf = None
            self._output_buf = None
            self._io_buffer_bytes = 0
            self._context = None
            self._engine = None
            self._runtime = None
            self._trt_logger = None
            self._stream = None
            self._norm_mean = None
            self._norm_std = None
            self._spec = None
            self._metadata = None
            self._manifest = None
            self._profile = None
            self._engine_device_memory_bytes = None
            self._context_device_memory_bytes = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception as exc:
                logger.debug("tensorrt_cuda_sync_during_unload_failed", exc_info=exc)
