"""PyTorch inference backend implementation (CPU FP32, CUDA FP32, CUDA FP16)."""

from __future__ import annotations

import gc
import hashlib
import hmac
import logging
from pathlib import Path
from typing import Any, Protocol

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
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import enforce_native_exec_eligibility
from engine.runtime.validation import validate_input_payload, validate_output_payload
from engine.telemetry.timing import elapsed_ms, now_ns

logger = logging.getLogger(__name__)

SUPPORTED_ARCHITECTURES: frozenset[str] = frozenset({"tiny_conv", "resnet18", "resnet50"})


class _CudaEventProtocol(Protocol):
    def record(self) -> None: ...
    def elapsed_time(self, end_event: Any) -> float: ...


class _CudaEventFactory(Protocol):
    def __call__(self, *, enable_timing: bool = ...) -> _CudaEventProtocol: ...


def _build_tiny_conv_net(seed: int = 42, num_classes: int = 10) -> tuple[Any, str, bool]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(inplace=False),
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=False),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, num_classes),
    )
    model.eval()
    return model, f"deterministic_init_seed_{seed}", False


def _instantiate_architecture(
    architecture: str,
    use_pretrained: bool,
    seed: int,
) -> tuple[Any, str, bool]:
    """Instantiate an approved architecture without arbitrary code or pickle loads."""
    import torch

    arch = architecture.lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Unsupported PyTorch architecture '{architecture}'. "
            f"Allowed: {sorted(SUPPORTED_ARCHITECTURES)}.",
        )

    if arch == "tiny_conv":
        return _build_tiny_conv_net(seed=seed)

    import torchvision.models as tv_models

    if arch == "resnet18":
        weights_enum = tv_models.ResNet18_Weights.DEFAULT
        builder = tv_models.resnet18
    else:
        weights_enum = tv_models.ResNet50_Weights.DEFAULT
        builder = tv_models.resnet50

    if use_pretrained:
        try:
            model = builder(weights=weights_enum)
            model.eval()
            return model, str(weights_enum), True
        except Exception as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Failed to load official pretrained weights '{weights_enum}': {exc}",
            ) from exc

    torch.manual_seed(seed)
    model = builder(weights=None)
    model.eval()
    return model, f"random_init_seed_{seed}", False


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_verified_artifact_weights(
    architecture: str,
    artifact_path: str,
    expected_sha256: str | None,
    seed: int,
) -> tuple[Any, str, bool]:
    """Load and strictly validate a registered ``weights_only=True`` state dict.

    Never falls back to torchvision DEFAULT weights when loading a registered
    artifact. Rejects missing files, checksum mismatches, unknown keys, missing
    keys, shape mismatches, and dtype mismatches before execution.
    """
    import torch

    resolved = Path(artifact_path)
    if not resolved.is_file():
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "Registered model artifact file is missing or not a regular file.",
        )

    actual_sha = _compute_file_sha256(resolved)
    if expected_sha256 is not None and not hmac.compare_digest(
        actual_sha.lower(), expected_sha256.strip().lower()
    ):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "Registered model artifact failed SHA-256 integrity verification.",
        )

    # Always instantiate clean architecture skeleton (weights=None) — never defaults.
    model, _unused_id, _ = _instantiate_architecture(architecture, use_pretrained=False, seed=seed)

    try:
        raw_state = torch.load(str(resolved), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Restricted weights_only load failed for registered artifact: {exc}",
        ) from exc

    if not isinstance(raw_state, dict):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "Artifact payload must be a state_dict mapping tensor names to tensors.",
        )

    expected_state = model.state_dict()
    expected_keys = set(expected_state.keys())
    actual_keys = set(raw_state.keys())
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"State dict key mismatch (missing={len(missing)}, unexpected={len(unexpected)}).",
        )

    for key, exp_tensor in expected_state.items():
        got_tensor = raw_state[key]
        if not isinstance(got_tensor, torch.Tensor):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"State dict entry '{key}' is not a tensor.",
            )
        if tuple(got_tensor.shape) != tuple(exp_tensor.shape):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"State dict shape mismatch for '{key}': "
                f"expected {tuple(exp_tensor.shape)}, got {tuple(got_tensor.shape)}.",
            )
        if got_tensor.dtype != exp_tensor.dtype:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"State dict dtype mismatch for '{key}': "
                f"expected {exp_tensor.dtype}, got {got_tensor.dtype}.",
            )

    model.load_state_dict(raw_state, strict=True)
    model.eval()
    return model, f"artifact_sha256:{actual_sha}", False


class PyTorchBackend(InferenceBackend):
    """Single-model PyTorch execution backend owned by one worker process.

    Guarantees:
    - Model weights and device buffers reside strictly inside this backend.
    - No hidden CPU fallback when CUDA is requested.
    - No silent precision downgrade or change.
    - ``eval()`` and ``torch.inference_mode()`` enforced on every forward pass.
    """

    def __init__(self) -> None:
        self._spec: ModelSpec | None = None
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None
        self._metadata: ModelMetadata | None = None
        self._norm_mean: Any = None
        self._norm_std: Any = None
        self._loaded = False
        self._oom_count = 0
        # Phase 11.4.1: lazily allocated, model-owned persistent native CUDA workspaces.
        self._native_pre_ws: Any = None
        self._native_pre_cap: int = 0
        self._native_in_buf: Any = None
        self._native_in_shape: tuple[int, ...] | None = None
        self._native_post_ws: Any = None
        self._native_post_cap: tuple[int, int, int] | None = None

    @property
    def name(self) -> str:
        return BackendType.PYTORCH.value

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def native_workspace_bytes(self) -> int:
        """Exact native cudaMalloc bytes tracked separately from PyTorch allocator."""
        pre_b = self._native_pre_cap * 5 if self._native_pre_ws is not None else 0
        post_b = 0
        if self._native_post_ws is not None and self._native_post_cap is not None:
            mb, mc, mk = self._native_post_cap
            post_b = (2 * mb * mc * 4) + (mb * mk * 12)
        return pre_b + post_b

    def load(self, spec: ModelSpec) -> ModelMetadata:
        if self._loaded:
            raise EngineError(
                EngineErrorCode.MODEL_ALREADY_LOADED,
                f"Backend already holds model '{spec.identity.key}'.",
            )

        cfg = spec.backend_config
        if cfg.device is DeviceKind.CPU and cfg.precision.requested is PrecisionKind.FP16:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_PRECISION,
                "CPU FP16 execution is not supported by PyTorchBackend; use FP32.",
            )

        try:
            import torch
        except ImportError as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "PyTorch is not installed in this environment.",
            ) from exc

        if cfg.device is DeviceKind.CUDA:
            if not torch.cuda.is_available():
                raise EngineError(
                    EngineErrorCode.UNSUPPORTED_DEVICE,
                    "CUDA device requested but torch.cuda.is_available() is False. "
                    "Refusing hidden CPU fallback.",
                )
            if cfg.device_index >= torch.cuda.device_count():
                raise EngineError(
                    EngineErrorCode.UNSUPPORTED_DEVICE,
                    f"CUDA device index {cfg.device_index} unavailable "
                    f"(count={torch.cuda.device_count()}).",
                )
            device = torch.device(f"cuda:{cfg.device_index}")
            torch.backends.cuda.matmul.allow_tf32 = cfg.precision.allow_tf32
            torch.backends.cudnn.allow_tf32 = cfg.precision.allow_tf32
            torch.backends.cudnn.benchmark = False
        else:
            device = torch.device("cpu")
            if cfg.cpu_threads is not None:
                torch.set_num_threads(cfg.cpu_threads)

        dtype = torch.float16 if cfg.precision.requested is PrecisionKind.FP16 else torch.float32

        try:
            if cfg.artifact_path is not None:
                model, weights_id, pretrained_loaded = _load_verified_artifact_weights(
                    spec.architecture,
                    artifact_path=cfg.artifact_path,
                    expected_sha256=cfg.artifact_sha256,
                    seed=cfg.seed,
                )
            else:
                model, weights_id, pretrained_loaded = _instantiate_architecture(
                    spec.architecture,
                    use_pretrained=cfg.use_pretrained,
                    seed=cfg.seed,
                )
            model = model.to(device=device, dtype=dtype)
            model.eval()
            if cfg.device is DeviceKind.CUDA:
                torch.cuda.synchronize(device)

            norm_mean = None
            norm_std = None
            if spec.normalize_input:
                num_c = len(spec.input_mean)
                norm_mean = torch.tensor(spec.input_mean, dtype=dtype, device=device).view(
                    1, num_c, 1, 1
                )
                norm_std = torch.tensor(spec.input_std, dtype=dtype, device=device).view(
                    1, num_c, 1, 1
                )

            param_count = sum(int(p.numel()) for p in model.parameters())
            param_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
            buffer_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
            size_mib = round((param_bytes + buffer_bytes) / (1024.0 * 1024.0), 3)

            metadata = ModelMetadata(
                identity=spec.identity,
                architecture=spec.architecture,
                backend=BackendType.PYTORCH,
                device=cfg.device,
                device_index=cfg.device_index,
                precision=cfg.precision.requested,
                weights_id=weights_id,
                pretrained_loaded=pretrained_loaded,
                parameter_count=param_count,
                weight_size_mib=size_mib,
                input_spec=spec.input_spec,
                output_spec=spec.output_spec,
                min_batch_size=spec.min_batch_size,
                max_batch_size=spec.max_batch_size,
                allow_tf32=cfg.precision.allow_tf32,
            )

            self._spec = spec
            self._model = model
            self._device = device
            self._dtype = dtype
            self._norm_mean = norm_mean
            self._norm_std = norm_std
            self._metadata = metadata
            self._loaded = True
            return metadata
        except EngineError:
            self.unload()
            raise
        except torch.OutOfMemoryError as exc:
            self._oom_count += 1
            self.unload()
            if cfg.device is DeviceKind.CUDA and torch.cuda.is_available():
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            raise EngineError(
                EngineErrorCode.OUT_OF_MEMORY,
                "GPU ran out of memory while loading model.",
                retryable=True,
            ) from exc
        except Exception as exc:
            self.unload()
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Failed to load PyTorch model: {exc}",
            ) from exc

    def validate(
        self,
        payload: TensorPayload,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> None:
        if not self._loaded or self._spec is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot validate input: backend has no loaded model.",
            )
        eff_native = native_exec if native_exec is not None else self._spec.native_exec
        validate_input_payload(self._spec, payload, native_exec=eff_native)

    def _ensure_native_pre_workspace(
        self, batch: int, height: int, width: int
    ) -> tuple[Any, Any, bool]:
        """Lazily allocate or grow reusable PreprocessWorkspace + D2D GPU tensor."""
        import torch

        from engine.native.preprocess import PreprocessWorkspace

        needed_elems = batch * height * width * 3
        dev_idx = self._spec.backend_config.device_index if self._spec is not None else 0
        reused = True
        if self._native_pre_ws is None or needed_elems > self._native_pre_cap:
            cap = needed_elems
            if self._spec is not None and self._spec.max_batch_size > batch:
                cap = max(cap, self._spec.max_batch_size * height * width * 3)
            self._native_pre_ws = PreprocessWorkspace(
                cap, device_index=dev_idx, allocate_pinned_host=True
            )
            self._native_pre_cap = cap
            reused = False

        target_shape = (batch, 3, height, width)
        if (
            self._native_in_buf is None
            or self._native_in_shape is None
            or self._native_in_shape[0] < batch
            or self._native_in_shape[1:] != target_shape[1:]
        ):
            alloc_b = max(batch, self._spec.max_batch_size) if self._spec is not None else batch
            self._native_in_buf = torch.empty(
                (alloc_b, 3, height, width), dtype=torch.float32, device=self._device
            )
            self._native_in_shape = (alloc_b, 3, height, width)
            reused = False
        return self._native_pre_ws, self._native_in_buf[:batch], reused

    def _ensure_native_post_workspace(self, batch: int, classes: int, k: int) -> tuple[Any, bool]:
        """Lazily allocate or grow reusable PostprocessWorkspace."""
        from engine.native.postprocess import PostprocessWorkspace

        dev_idx = self._spec.backend_config.device_index if self._spec is not None else 0
        if (
            self._native_post_ws is not None
            and self._native_post_cap is not None
            and self._native_post_cap[0] >= batch
            and self._native_post_cap[1] >= classes
            and self._native_post_cap[2] >= k
        ):
            return self._native_post_ws, True

        alloc_b = max(batch, self._spec.max_batch_size) if self._spec is not None else batch
        alloc_k = max(k, 16)
        alloc_k = min(alloc_k, 64)
        self._native_post_ws = PostprocessWorkspace(
            alloc_b, classes, max_k=alloc_k, device_index=dev_idx
        )
        self._native_post_cap = (alloc_b, classes, alloc_k)
        return self._native_post_ws, False

    def warmup(self, iterations: int) -> float:
        if not self._loaded or self._spec is None or self._model is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot warm up: backend has no loaded model.",
            )
        if iterations <= 0:
            return 0.0

        import torch

        in_shape = tuple(
            self._spec.min_batch_size if dim == -1 else dim for dim in self._spec.input_spec.shape
        )
        start = now_ns()
        try:
            dummy = torch.zeros(in_shape, dtype=self._dtype, device=self._device)
            with torch.inference_mode():
                for _ in range(iterations):
                    _ = self._model(dummy)
            if self._spec.backend_config.device is DeviceKind.CUDA:
                torch.cuda.synchronize(self._device)
            del dummy
        except torch.OutOfMemoryError as exc:
            self._oom_count += 1
            is_cuda = self._spec.backend_config.device is DeviceKind.CUDA
            gc.collect()
            if is_cuda and torch.cuda.is_available():
                torch.cuda.synchronize(self._device)
                torch.cuda.empty_cache()
            raise EngineError(
                EngineErrorCode.OUT_OF_MEMORY,
                "GPU ran out of memory during warm-up.",
                retryable=True,
            ) from exc
        except Exception as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Model warm-up failed: {exc}",
            ) from exc

        return round(elapsed_ms(start), 3)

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

    def infer_with_native(
        self,
        payload: TensorPayload,
        admission_timestamp_ns: int,
        *,
        native_exec: NativeExecutionConfig | None = None,
    ) -> tuple[TensorPayload, InferenceTiming, CompactTopKOutput | None]:
        """Execute standard or explicitly opted-in native CUDA pre/postprocessing inference."""
        if not self._loaded or self._spec is None or self._model is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot infer: backend has no loaded model.",
            )

        import numpy as np
        import torch

        worker_start = now_ns()
        cfg = self._spec.backend_config
        is_cuda = cfg.device is DeviceKind.CUDA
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

        native_mode = eff_native.mode.value if eff_native is not None else "standard"
        workspace_reused = False
        preprocess_ms = 0.0
        postprocess_ms = 0.0

        try:
            # 1 & 2. Input preparation + H2D transfer (+ optional fused CUDA preprocess)
            if use_pre and eff_native is not None:
                prep_start = now_ns()
                b, h, w, ch = payload.shape
                if payload.dtype is not TensorDType.UINT8 or ch != 3:
                    raise EngineError(
                        EngineErrorCode.UNSUPPORTED_DTYPE,
                        "Native preprocessing requires contiguous RGB uint8 NHWC input.",
                    )
                nhwc_u8 = np.frombuffer(payload.data, dtype=np.uint8).reshape((b, h, w, ch))
                pre_ws, gpu_in_view, pre_reused = self._ensure_native_pre_workspace(b, h, w)
                workspace_reused = pre_reused
                prep_ms = elapsed_ms(prep_start)

                h2d_start = now_ns()
                mean_t = (
                    float(eff_native.input_mean[0]),
                    float(eff_native.input_mean[1]),
                    float(eff_native.input_mean[2]),
                )
                std_t = (
                    float(eff_native.input_std[0]),
                    float(eff_native.input_std[1]),
                    float(eff_native.input_std[2]),
                )
                pt = pre_ws.run_fused_to_torch_tensor(
                    nhwc_u8,
                    gpu_in_view,
                    mean=mean_t,
                    std=std_t,
                    block_size=eff_native.block_size,
                    use_pinned_staging=True,
                    sync_transfers=False,
                )
                dev_tensor = gpu_in_view
                h2d_ms = pt.stage_ms + pt.h2d_ms
                preprocess_ms = elapsed_ms(h2d_start)
            else:
                prep_start = now_ns()
                np_in_dtype = np.float32 if payload.dtype is TensorDType.FLOAT32 else np.float16
                arr = np.frombuffer(payload.data, dtype=np_in_dtype).reshape(payload.shape).copy()
                host_tensor = torch.from_numpy(arr)
                prep_ms = elapsed_ms(prep_start)

                h2d_start = now_ns()
                dev_tensor = host_tensor.to(device=self._device, dtype=self._dtype)
                if self._norm_mean is not None and self._norm_std is not None:
                    dev_tensor = (dev_tensor - self._norm_mean) / self._norm_std
                if is_cuda:
                    torch.cuda.synchronize(self._device)
                h2d_ms = elapsed_ms(h2d_start)

            # 3. Model forward execution
            if is_cuda:
                cuda_event_cls: _CudaEventFactory = torch.cuda.Event
                start_evt = cuda_event_cls(enable_timing=True)
                end_evt = cuda_event_cls(enable_timing=True)
                start_evt.record()
                with torch.inference_mode():
                    dev_out = self._model(dev_tensor)
                end_evt.record()
                torch.cuda.synchronize(self._device)
                exec_ms = float(start_evt.elapsed_time(end_evt))
            else:
                exec_start = now_ns()
                with torch.inference_mode():
                    dev_out = self._model(dev_tensor)
                exec_ms = elapsed_ms(exec_start)

            # 4 & 5. Output postprocessing + D2H transfer
            compact_out: CompactTopKOutput | None = None
            if use_post and eff_native is not None:
                from engine.native.postprocess import validate_topk_outputs

                post_start = now_ns()
                logits_gpu = dev_out.detach().contiguous()
                if logits_gpu.ndim != 2:
                    raise EngineError(
                        EngineErrorCode.INVALID_SHAPE,
                        f"Native classification postprocessing expects 2D [B, C] logits, "
                        f"got {tuple(logits_gpu.shape)}.",
                    )
                batch_sz, num_cls = int(logits_gpu.shape[0]), int(logits_gpu.shape[1])
                top_k = int(eff_native.top_k or 0)
                if top_k < 1 or top_k > num_cls:
                    raise EngineError(
                        EngineErrorCode.INVALID_INPUT,
                        f"Requested top_k={top_k} invalid for {num_cls} output classes.",
                    )

                # Fail-closed check across the COMPLETE logit row (including unselected -Inf!).
                if eff_native.fail_closed_nonfinite and not bool(
                    torch.isfinite(logits_gpu).all().item()
                ):
                    raise EngineError(
                        EngineErrorCode.BACKEND_ERROR,
                        "Non-finite logit (NaN/Inf) detected across model output row.",
                    )

                post_ws, post_reused = self._ensure_native_post_workspace(batch_sz, num_cls, top_k)
                workspace_reused = (workspace_reused and post_reused) if use_pre else post_reused
                post_ws.copy_logits_from_torch_tensor(logits_gpu)
                pt_post = post_ws.run_fused_resident(
                    batch_sz,
                    num_cls,
                    top_k,
                    compute_probs=True,
                    block_size=eff_native.block_size,
                )
                d2h_start = now_ns()
                vals_np, idx_np = post_ws.download_topk(
                    batch_sz,
                    top_k,
                    expected_generation=pt_post.output_generation,
                )
                d2h_ms = elapsed_ms(d2h_start)

                validate_topk_outputs(
                    vals_np,
                    idx_np,
                    batch=batch_sz,
                    k=top_k,
                    classes=num_cls,
                    are_probabilities=True,
                    fail_closed_nonfinite=eff_native.fail_closed_nonfinite,
                )
                probs_bytes = np.ascontiguousarray(vals_np, dtype=np.float32).tobytes()
                idx_bytes = np.ascontiguousarray(idx_np, dtype=np.int64).tobytes()
                compact_out = CompactTopKOutput(
                    batch_size=batch_sz,
                    k=top_k,
                    full_classes=num_cls,
                    probabilities_data=probs_bytes,
                    indices_data=idx_bytes,
                )
                out_payload = TensorPayload(
                    name=f"{self._spec.output_spec.name}_topk_probs",
                    shape=(batch_sz, top_k),
                    dtype=TensorDType.FLOAT32,
                    data=probs_bytes,
                )
                postprocess_ms = elapsed_ms(post_start)
                out_prep_ms = max(0.0, postprocess_ms - d2h_ms - pt_post.kernel_ms)
                output_bytes = compact_out.total_bytes
            else:
                d2h_start = now_ns()
                out_cpu = (
                    dev_out.detach().to(device="cpu", dtype=torch.float32) if is_cuda else dev_out
                )
                d2h_ms = elapsed_ms(d2h_start)

                out_prep_start = now_ns()
                out_np = np.ascontiguousarray(out_cpu.detach().numpy(), dtype=np.float32)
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
        except torch.OutOfMemoryError as exc:
            self._oom_count += 1
            # Explicit cache cleanup strictly during OOM recovery (never per normal request).
            gc.collect()
            if is_cuda and torch.cuda.is_available():
                torch.cuda.synchronize(self._device)
                torch.cuda.empty_cache()
            raise EngineError(
                EngineErrorCode.OUT_OF_MEMORY,
                "GPU ran out of memory during inference execution.",
                retryable=True,
            ) from exc
        except Exception as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Inference execution failed: {exc}",
            ) from exc

    def get_metadata(self) -> ModelMetadata:
        if not self._loaded or self._metadata is None:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_READY,
                "Cannot read metadata: backend has no loaded model.",
            )
        return self._metadata

    def get_memory_usage(self) -> MemoryUsage:
        cpu_rss = read_process_rss_mib()
        if (
            self._spec is not None
            and self._spec.backend_config.device is DeviceKind.CUDA
            and self._device is not None
        ):
            try:
                import torch

                if torch.cuda.is_available():
                    mib = 1024.0 * 1024.0
                    idx = self._spec.backend_config.device_index
                    return MemoryUsage(
                        cpu_rss_mib=cpu_rss,
                        gpu_allocated_mib=round(torch.cuda.memory_allocated(idx) / mib, 2),
                        gpu_reserved_mib=round(torch.cuda.memory_reserved(idx) / mib, 2),
                        gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated(idx) / mib, 2),
                        gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved(idx) / mib, 2),
                    )
            except ImportError:
                pass
        return MemoryUsage(cpu_rss_mib=cpu_rss)

    def health_check(self) -> bool:
        return self._loaded and self._model is not None

    def unload(self) -> None:
        was_cuda = self._spec is not None and self._spec.backend_config.device is DeviceKind.CUDA
        self._model = None
        self._spec = None
        self._metadata = None
        self._norm_mean = None
        self._norm_std = None
        self._device = None
        self._dtype = None
        self._native_pre_ws = None
        self._native_pre_cap = 0
        self._native_in_buf = None
        self._native_in_shape = None
        self._native_post_ws = None
        self._native_post_cap = None
        self._loaded = False
        gc.collect()
        if was_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except ImportError:
                pass
