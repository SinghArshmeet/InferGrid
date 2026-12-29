"""ONNX Runtime inference backend (CPUExecutionProvider & CUDAExecutionProvider, FP32)."""

from __future__ import annotations

import contextlib
import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np

from engine.backends.base import read_process_rss_mib
from engine.contracts.backend import InferenceBackend
from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ModelSpec,
    PrecisionKind,
    TensorDType,
)
from engine.contracts.metadata import ModelMetadata
from engine.contracts.native_exec import CompactTopKOutput, NativeExecutionConfig
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceTiming, MemoryUsage
from engine.onnx.validation import OnnxArtifactInspection, inspect_and_validate_onnx_artifact
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import enforce_native_exec_eligibility
from engine.runtime.validation import validate_input_payload, validate_output_payload
from engine.telemetry.timing import elapsed_ms, now_ns

logger = logging.getLogger(__name__)

_OPT_LEVEL_MAP: dict[str, str] = {
    "disabled": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
}

# Legitimate shape/metadata operators ORT may place on CPUExecutionProvider
# without transferring compute tensors off the GPU.
_ALLOWED_CPU_METADATA_OPS: frozenset[str] = frozenset(
    {"Shape", "Constant", "ConstantOfShape", "Identity"}
)


def _check_graph_assignment_no_cpu_compute(assignments: Any) -> None:
    """Reject CUDA sessions where compute operators were partitioned onto CPU."""
    offending: list[str] = []
    for subgraph in assignments or ():
        ep_name = str(getattr(subgraph, "ep_name", ""))
        if ep_name != "CPUExecutionProvider":
            continue
        get_nodes = getattr(subgraph, "get_nodes", None)
        nodes = get_nodes() if callable(get_nodes) else ()
        for node in nodes:
            op_type = str(getattr(node, "op_type", "unknown"))
            if op_type not in _ALLOWED_CPU_METADATA_OPS:
                node_name = str(getattr(node, "name", ""))
                offending.append(f"{op_type}({node_name})" if node_name else op_type)
    if offending:
        sample = ", ".join(offending[:5])
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DEVICE,
            "ONNX Runtime partitioned compute operator(s) onto CPUExecutionProvider "
            f"for a CUDA-requested session ({len(offending)} op(s): {sample}). "
            "Refusing silent partial CPU execution.",
        )


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cudaerroroutofmemory" in msg
        or "cuda_error_out_of_memory" in msg
        or "failed to allocate memory" in msg
        or ("bfcarena" in msg and "available memory" in msg)
    )


def _check_provider_placement(
    *,
    requested_device: DeviceKind,
    available_providers: list[str],
    active_providers: list[str],
) -> None:
    """Strictly verify requested execution provider without allowing silent CPU fallback."""
    if requested_device is DeviceKind.CUDA:
        if "CUDAExecutionProvider" not in available_providers:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "CUDAExecutionProvider is unavailable in this ONNX Runtime build. "
                f"Available providers: {available_providers}. Refusing hidden CPU fallback.",
            )
        if not active_providers or active_providers[0] != "CUDAExecutionProvider":
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "ONNX Runtime failed to activate CUDAExecutionProvider as primary provider "
                f"(active={active_providers}). Refusing hidden CPU fallback.",
            )
    elif "CPUExecutionProvider" not in active_providers:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DEVICE,
            f"CPUExecutionProvider not active (active={active_providers}).",
        )


def _dtype_from_ort_str(ort_type: str) -> TensorDType:
    norm = ort_type.lower()
    if "float16" in norm:
        return TensorDType.FLOAT16
    if "float" in norm:
        return TensorDType.FLOAT32
    raise EngineError(
        EngineErrorCode.UNSUPPORTED_DTYPE,
        f"Unsupported ONNX tensor element type '{ort_type}'.",
    )


def _shape_compatible(expected: tuple[int | str, ...], spec_shape: tuple[int, ...]) -> bool:
    if len(expected) != len(spec_shape):
        return False
    for exp_d, spec_d in zip(expected, spec_shape, strict=True):
        if isinstance(exp_d, str) or exp_d == -1:
            continue
        if spec_d == -1:
            return False
        if int(exp_d) != int(spec_d):
            return False
    return True


class ONNXRuntimeBackend(InferenceBackend):
    """ONNX Runtime execution adapter preserving InferGrid's worker-isolation contract.

    Design guarantees:
    - Validates artifact integrity, external-data safety, opsets, and untrusted custom
      operator domains before creating an ``InferenceSession``.
    - Strictly rejects silent ``CUDAExecutionProvider -> CPUExecutionProvider`` fallback.
    - Supports configurable graph optimization levels (``disabled``, ``basic``,
      ``extended``, ``all``) and optional CUDA I/O binding.
    - Never reports PyTorch CUDA allocator statistics as ONNX Runtime GPU memory;
      device-level GPU telemetry is gathered separately via NVML/CUDA device queries.
    """

    def __init__(self, *, enable_profiling: bool = False) -> None:
        self._enable_profiling = enable_profiling
        self._session: Any = None
        self._spec: ModelSpec | None = None
        self._metadata: ModelMetadata | None = None
        self._inspection: OnnxArtifactInspection | None = None
        self._input_name: str = ""
        self._output_name: str = ""
        self._active_providers: tuple[str, ...] = ()
        self._ort_version: str = "unknown"
        self._graph_opt_level: str = "all"
        self._enable_io_binding: bool = False
        self._norm_mean: np.ndarray[Any, Any] | None = None
        self._norm_std: np.ndarray[Any, Any] | None = None
        self._loaded: bool = False
        self._provider_failed: bool = False
        self._fallback_disabled: bool = False
        self._oom_count: int = 0
        self._session_init_ms: float = 0.0
        self._last_profile_file: str | None = None
        self._native_holder: Any = None

    @property
    def name(self) -> str:
        return BackendType.ONNXRUNTIME.value

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._session is not None

    @property
    def fallback_disabled(self) -> bool:
        return self._fallback_disabled

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._active_providers

    @property
    def ort_version(self) -> str:
        return self._ort_version

    @property
    def session_init_ms(self) -> float:
        return self._session_init_ms

    @property
    def last_profile_file(self) -> str | None:
        return self._last_profile_file

    @property
    def native_workspace_bytes(self) -> int:
        if self._native_holder is None:
            return 0
        return int(self._native_holder.memory_breakdown().total_native_cuda_bytes)

    def load(self, spec: ModelSpec) -> ModelMetadata:
        """Validate ONNX artifact, build InferenceSession, and verify active providers."""
        if self._loaded:
            raise EngineError(
                EngineErrorCode.MODEL_ALREADY_LOADED,
                "Backend already holds loaded model "
                f"'{self._spec.identity.key if self._spec else ''}'.",
            )

        cfg = spec.backend_config
        if cfg.backend is not BackendType.ONNXRUNTIME:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"ONNXRuntimeBackend received spec targeting '{cfg.backend.value}'.",
            )
        if cfg.device is DeviceKind.CPU and cfg.precision.requested is PrecisionKind.FP16:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_PRECISION,
                "Precision 'fp16' is unsupported on ONNX Runtime CPUExecutionProvider.",
            )
        if cfg.artifact_path is None:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "ONNXRuntimeBackend requires BackendConfig.artifact_path "
                "pointing to an .onnx file.",
            )

        import onnxruntime as ort

        if cfg.device is DeviceKind.CUDA:
            # Ensure pip-installed NVIDIA CUDA 13 / cuDNN 9 / cuRAND shared libraries are visible
            # to libonnxruntime_providers_cuda.so without requiring manual LD_LIBRARY_PATH edits.
            import ctypes
            import site

            for sp in site.getsitepackages():
                for subdir in ("nvidia/curand/lib", "nvidia/cu13/lib", "nvidia/cudnn/lib"):
                    lib_dir = Path(sp) / subdir
                    if lib_dir.is_dir():
                        for so_path in sorted(lib_dir.glob("*.so.*")):
                            with contextlib.suppress(OSError):
                                ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
            if hasattr(ort, "preload_dlls"):
                with contextlib.suppress(Exception):
                    ort.preload_dlls(cuda=True, cudnn=True, msvc=False, directory=None)

        self._ort_version = str(ort.__version__)
        available_providers = [str(p) for p in ort.get_available_providers()]
        if cfg.device is DeviceKind.CUDA and "CUDAExecutionProvider" not in available_providers:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "CUDAExecutionProvider is unavailable in this ONNX Runtime installation. "
                f"Available: {available_providers}. Refusing hidden CPU fallback.",
            )

        # 1. Integrity, external-data boundary, custom-op policy, and ONNX checker.
        inspection = inspect_and_validate_onnx_artifact(
            cfg.artifact_path,
            expected_sha256=cfg.artifact_sha256,
            run_checker=True,
            allow_custom_domains=False,
        )

        # 2. Verify I/O contract compatibility with ModelSpec.
        in_info = inspection.inputs[0]
        out_info = inspection.outputs[0]
        in_dtype = _dtype_from_ort_str(in_info.dtype)
        out_dtype = _dtype_from_ort_str(out_info.dtype)
        if in_dtype is not spec.input_spec.dtype:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                f"ONNX input dtype '{in_dtype.value}' does not match spec "
                f"'{spec.input_spec.dtype.value}'.",
            )
        if not _shape_compatible(in_info.shape, spec.input_spec.shape):
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"ONNX input shape {in_info.shape} is incompatible with spec "
                f"{spec.input_spec.shape}.",
            )
        if out_dtype is not spec.output_spec.dtype:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                f"ONNX output dtype '{out_dtype.value}' does not match spec "
                f"'{spec.output_spec.dtype.value}'.",
            )

        # 3. Configure session options & explicit provider list (no custom ops allowed).
        opt_name = _OPT_LEVEL_MAP[cfg.onnx_graph_opt_level]
        so = ort.SessionOptions()
        so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, opt_name)
        so.enable_profiling = self._enable_profiling
        # Suppress per-batch WARNING floods (e.g. cuDNN fallback UpdateState spam under DEFAULT)
        # while preserving all ERROR/FATAL diagnostics.
        so.log_severity_level = 3
        if cfg.cpu_threads is not None:
            so.intra_op_num_threads = cfg.cpu_threads
            so.inter_op_num_threads = 1

        if cfg.device is DeviceKind.CUDA:
            # Prevent ORT from silently partitioning compute onto CPU during session creation
            # and record EP graph assignments so we can verify zero unexpected CPU compute ops.
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            so.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
            # Do NOT explicitly list CPUExecutionProvider as a fallback provider.
            # (ORT 1.32 still appends CPU internally for legitimate metadata/shape ops only.)
            providers: list[Any] = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": cfg.device_index,
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": cfg.onnx_cudnn_conv_algo_search,
                        # Honor strict PrecisionPolicy.allow_tf32 (ORT defaults use_tf32=1 on Ada!).
                        "use_tf32": 1 if cfg.precision.allow_tf32 else 0,
                    },
                ),
            ]
        else:
            providers = ["CPUExecutionProvider"]

        t0 = now_ns()
        try:
            session = ort.InferenceSession(
                inspection.path,
                sess_options=so,
                providers=providers,
            )
        except Exception as exc:
            self.unload()
            if _is_oom_error(exc):
                self._oom_count += 1
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    f"ONNX Runtime ran out of memory while loading session: {exc}",
                    retryable=True,
                ) from exc
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Failed to create ONNX Runtime session: {exc}",
            ) from exc

        self._session_init_ms = round(elapsed_ms(t0), 3)
        fallback_disabled = False
        if cfg.device is DeviceKind.CUDA and hasattr(session, "disable_fallback"):
            session.disable_fallback()
            fallback_disabled = True
        active = [str(p) for p in session.get_providers()]
        try:
            _check_provider_placement(
                requested_device=cfg.device,
                available_providers=available_providers,
                active_providers=active,
            )
            if cfg.device is DeviceKind.CUDA and hasattr(
                session, "get_provider_graph_assignment_info"
            ):
                _check_graph_assignment_no_cpu_compute(session.get_provider_graph_assignment_info())
        except EngineError:
            self.unload()
            raise

        # Prepare optional host-side normalization arrays if requested.
        norm_mean: np.ndarray[Any, Any] | None = None
        norm_std: np.ndarray[Any, Any] | None = None
        if spec.normalize_input:
            num_c = len(spec.input_mean)
            np_dt = np.float16 if cfg.precision.requested is PrecisionKind.FP16 else np.float32
            norm_mean = np.asarray(spec.input_mean, dtype=np_dt).reshape(1, num_c, 1, 1)
            norm_std = np.asarray(spec.input_std, dtype=np_dt).reshape(1, num_c, 1, 1)

        size_mib = round(inspection.size_bytes / (1024.0 * 1024.0), 3)
        metadata = ModelMetadata(
            identity=spec.identity,
            architecture=spec.architecture,
            backend=BackendType.ONNXRUNTIME,
            device=cfg.device,
            device_index=cfg.device_index,
            precision=cfg.precision.requested,
            weights_id=f"onnx:{inspection.sha256[:12]}:opset{inspection.opset_version}",
            pretrained_loaded=True,
            parameter_count=0,  # Not directly summed without decoding all initializers
            weight_size_mib=size_mib,
            input_spec=spec.input_spec,
            output_spec=spec.output_spec,
            min_batch_size=spec.min_batch_size,
            max_batch_size=spec.max_batch_size,
            allow_tf32=cfg.precision.allow_tf32,
        )

        self._session = session
        self._spec = spec
        self._metadata = metadata
        self._inspection = inspection
        self._input_name = in_info.name
        self._output_name = out_info.name
        self._active_providers = tuple(active)
        self._graph_opt_level = cfg.onnx_graph_opt_level
        self._enable_io_binding = bool(cfg.onnx_enable_io_binding and cfg.device is DeviceKind.CUDA)
        self._norm_mean = norm_mean
        self._norm_std = norm_std
        self._provider_failed = False
        self._fallback_disabled = fallback_disabled
        self._loaded = True
        return metadata

    def validate(
        self,
        payload: TensorPayload,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> None:
        if not self._loaded or self._spec is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot validate input: ONNX Runtime backend has no loaded model.",
            )
        eff_native = native_exec if native_exec is not None else self._spec.native_exec
        validate_input_payload(self._spec, payload, native_exec=eff_native)

    def warmup(self, iterations: int) -> float:
        if not self._loaded or self._spec is None or self._session is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot warm up: ONNX Runtime backend has no loaded model.",
            )
        if iterations <= 0:
            return 0.0

        in_shape = tuple(
            self._spec.min_batch_size if dim == -1 else dim for dim in self._spec.input_spec.shape
        )
        np_dt = np.float16 if self._spec.input_spec.dtype is TensorDType.FLOAT16 else np.float32
        dummy = np.zeros(in_shape, dtype=np_dt)
        t0 = now_ns()
        try:
            for _ in range(iterations):
                if self._enable_io_binding:
                    _ = self._run_with_io_binding(dummy)
                else:
                    _ = self._session.run([self._output_name], {self._input_name: dummy})
        except Exception as exc:
            if _is_oom_error(exc):
                self._oom_count += 1
                gc.collect()
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    f"ONNX Runtime ran out of memory during warm-up: {exc}",
                    retryable=True,
                ) from exc
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"ONNX Runtime warm-up failed: {exc}",
            ) from exc
        return round(elapsed_ms(t0), 3)

    def _run_with_io_binding(
        self, arr: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], float, float, float]:
        """Run one forward pass via ORT CUDA I/O binding, separating H2D, exec, and D2H."""
        import onnxruntime as ort

        if self._spec is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot execute I/O binding: backend has no loaded model spec.",
            )
        dev_idx = self._spec.backend_config.device_index
        out_shape = tuple(
            int(arr.shape[0]) if d == -1 else int(d) for d in self._spec.output_spec.shape
        )
        np_out_dt = (
            np.float16 if self._spec.output_spec.dtype is TensorDType.FLOAT16 else np.float32
        )

        # H2D transfer into ORT-allocated CUDA buffer.
        h2d_start = now_ns()
        ort_in = ort.OrtValue.ortvalue_from_numpy(arr, "cuda", dev_idx)
        binding = self._session.io_binding()
        binding.bind_ortvalue_input(self._input_name, ort_in)
        binding.bind_output(
            name=self._output_name,
            device_type="cuda",
            device_id=dev_idx,
            element_type=np_out_dt,
            shape=list(out_shape),
        )
        h2d_ms = elapsed_ms(h2d_start)

        # Device-resident execution.
        exec_start = now_ns()
        self._session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        exec_ms = elapsed_ms(exec_start)

        # D2H copy back to contiguous host NumPy array.
        d2h_start = now_ns()
        out_np = np.ascontiguousarray(binding.copy_outputs_to_cpu()[0], dtype=np_out_dt)
        d2h_ms = elapsed_ms(d2h_start)
        return out_np, h2d_ms, exec_ms, d2h_ms

    def _verify_runtime_provider(self) -> None:
        """Fail closed if a CUDA session ever loses CUDAExecutionProvider at runtime."""
        if self._spec is None or self._session is None:
            return
        if self._spec.backend_config.device is not DeviceKind.CUDA:
            return
        active = [str(p) for p in self._session.get_providers()]
        if not active or active[0] != "CUDAExecutionProvider":
            self._provider_failed = True
            self._active_providers = tuple(active)
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "ONNX Runtime switched away from CUDAExecutionProvider at runtime "
                f"(active={active}). Refusing silent CPU execution.",
            )

    def infer(
        self,
        payload: TensorPayload,
        admission_timestamp_ns: int,
    ) -> tuple[TensorPayload, InferenceTiming]:
        out_payload, timing, _compact = self.infer_with_native(
            payload,
            admission_timestamp_ns,
            native_exec=self._spec.native_exec if self._spec is not None else None,
        )
        return out_payload, timing

    def _get_native_holder(self) -> Any:
        if self._native_holder is None:
            from engine.native.backend_helpers import NativeWorkspaceHolder

            self._native_holder = NativeWorkspaceHolder()
        return self._native_holder

    def _run_native_io_binding(
        self,
        *,
        in_tensor: Any,
        out_tensor: Any,
    ) -> float:
        """Execute ORT CUDA session using zero-copy DLPack-bound PyTorch GPU tensors."""
        import onnxruntime as ort

        assert self._session is not None  # noqa: S101
        ort_in = ort.OrtValue.from_dlpack(in_tensor)
        ort_out = ort.OrtValue.from_dlpack(out_tensor)
        binding = self._session.io_binding()
        binding.bind_ortvalue_input(self._input_name, ort_in)
        binding.bind_ortvalue_output(self._output_name, ort_out)
        exec_start = now_ns()
        self._session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return elapsed_ms(exec_start)

    def infer_with_native(
        self,
        payload: TensorPayload,
        admission_timestamp_ns: int,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> tuple[TensorPayload, InferenceTiming, CompactTopKOutput | None]:
        if not self._loaded or self._spec is None or self._session is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot infer: ONNX Runtime backend has no loaded model.",
            )
        if self._provider_failed:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "ONNX Runtime CUDA session is unhealthy after an execution-provider failure; "
                "reload required.",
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

        worker_start = now_ns()
        native_mode = eff_native.mode.value if eff_native is not None else "standard"
        preprocess_ms = 0.0
        postprocess_ms = 0.0
        workspace_reused = False
        compact_out: CompactTopKOutput | None = None

        try:
            self._verify_runtime_provider()

            if (use_pre or use_post) and eff_native is not None:
                import torch

                dev_idx = cfg.device_index
                holder = self._get_native_holder()
                bs = int(payload.shape[0])
                out_classes = (
                    int(self._spec.output_spec.shape[-1])
                    if self._spec.output_spec.shape[-1] > 0
                    else 1000
                )

                if use_pre:
                    gpu_in, prep_ms, h2d_ms, preprocess_ms, pre_reused = holder.run_preprocess(
                        payload=payload,
                        native_exec=eff_native,
                        max_batch_size=self._spec.max_batch_size,
                        dev_idx=dev_idx,
                    )
                    workspace_reused = pre_reused
                else:
                    prep_start = now_ns()
                    np_in_dt = np.float32 if payload.dtype is TensorDType.FLOAT32 else np.float16
                    arr = np.frombuffer(payload.data, dtype=np_in_dt).reshape(payload.shape).copy()
                    if self._norm_mean is not None and self._norm_std is not None:
                        arr = (arr - self._norm_mean) / self._norm_std
                    host_t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np_in_dt))
                    prep_ms = elapsed_ms(prep_start)
                    h2d_start = now_ns()
                    gpu_in = host_t.to(device=f"cuda:{dev_idx}", dtype=torch.float32).contiguous()
                    torch.cuda.synchronize(dev_idx)
                    h2d_ms = elapsed_ms(h2d_start)

                gpu_out = holder.ensure_out_buf(
                    batch=bs,
                    classes=out_classes,
                    max_batch_size=self._spec.max_batch_size,
                    dev_idx=dev_idx,
                )
                exec_ms = self._run_native_io_binding(in_tensor=gpu_in, out_tensor=gpu_out)
                self._verify_runtime_provider()

                if use_post:
                    (
                        out_payload,
                        compact_out,
                        d2h_ms,
                        postprocess_ms,
                        out_prep_ms,
                        post_reused,
                    ) = holder.run_postprocess(
                        logits_gpu=gpu_out,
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
                    out_np = np.ascontiguousarray(
                        gpu_out.detach().to(device="cpu", dtype=torch.float32).numpy(),
                        dtype=np.float32,
                    )
                    d2h_ms = elapsed_ms(d2h_start)
                    out_prep_start = now_ns()
                    out_payload = TensorPayload(
                        name=self._spec.output_spec.name,
                        shape=tuple(int(d) for d in out_np.shape),
                        dtype=TensorDType.FLOAT32,
                        data=out_np.tobytes(),
                    )
                    validate_output_payload(self._spec.output_spec, bs, out_payload)
                    out_prep_ms = elapsed_ms(out_prep_start)
                    output_bytes = out_payload.byte_size
            else:
                # Existing STANDARD execution path (unchanged).
                prep_start = now_ns()
                np_in_dtype = np.float32 if payload.dtype is TensorDType.FLOAT32 else np.float16
                arr = np.frombuffer(payload.data, dtype=np_in_dtype).reshape(payload.shape).copy()
                if self._norm_mean is not None and self._norm_std is not None:
                    arr = (arr - self._norm_mean) / self._norm_std
                arr = np.ascontiguousarray(arr, dtype=np_in_dtype)
                prep_ms = elapsed_ms(prep_start)

                if self._enable_io_binding:
                    out_np, h2d_ms, exec_ms, d2h_ms = self._run_with_io_binding(arr)
                else:
                    h2d_ms = 0.0
                    d2h_ms = 0.0
                    exec_start = now_ns()
                    raw_outs = self._session.run([self._output_name], {self._input_name: arr})
                    exec_ms = elapsed_ms(exec_start)
                    out_np = np.ascontiguousarray(raw_outs[0], dtype=np.float32)

                self._verify_runtime_provider()

                out_prep_start = now_ns()
                out_payload = TensorPayload(
                    name=self._spec.output_spec.name,
                    shape=tuple(int(d) for d in out_np.shape),
                    dtype=TensorDType.FLOAT32,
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
                gc.collect()
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    f"ONNX Runtime ran out of memory during inference: {exc}",
                    retryable=True,
                ) from exc
            msg = str(exc).lower()
            if self._spec.backend_config.device is DeviceKind.CUDA and (
                "cuda" in msg or "cudnn" in msg or "execution provider" in msg or "ep " in msg
            ):
                self._provider_failed = True
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"ONNX Runtime inference failed: {exc}",
            ) from exc

    def end_profiling(self) -> str | None:
        """Finalize ORT profiling (if enabled) and return the generated JSON file path."""
        if self._session is None or not self._enable_profiling:
            return None
        self._last_profile_file = str(self._session.end_profiling())
        return self._last_profile_file

    def get_metadata(self) -> ModelMetadata:
        if not self._loaded or self._metadata is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot read metadata: ONNX Runtime backend has no loaded model.",
            )
        return self._metadata

    def get_memory_usage(self) -> MemoryUsage:
        # Deliberately omit PyTorch CUDA allocator stats (gpu_allocated_mib / gpu_reserved_mib
        # remain None) because PyTorch does not observe ONNX Runtime's BFC arena allocations.
        return MemoryUsage(cpu_rss_mib=read_process_rss_mib())

    def health_check(self) -> bool:
        return self._loaded and not self._provider_failed and self._session is not None

    def unload(self) -> None:
        if self._native_holder is not None:
            self._native_holder.release()
            self._native_holder = None
        self._session = None
        self._spec = None
        self._metadata = None
        self._inspection = None
        self._active_providers = ()
        self._norm_mean = None
        self._norm_std = None
        self._loaded = False
        self._provider_failed = False
        self._fallback_disabled = False
        gc.collect()
