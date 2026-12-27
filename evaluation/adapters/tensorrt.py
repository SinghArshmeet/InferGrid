"""Native TensorRT 11 evaluation adapter compatible with Phase 6.5 ImageNetV2 runner."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from evaluation.adapters.base import BatchExecResult, EvaluationBackendAdapter
from evaluation.adapters.pytorch import extract_preprocessing_config
from evaluation.contracts import PreprocessingConfig


class TensorRTEvaluationAdapter(EvaluationBackendAdapter):
    """Runs identical torchvision preprocessing and executes via ``TensorRTBackend``."""

    def __init__(
        self,
        *,
        model_name: str,
        engine_path: str,
        precision: str = "fp32",
        allow_tf32: bool = False,
        fp16_io: bool = False,
        artifact_sha256: str | None = None,
        source_onnx_sha256: str | None = None,
        max_batch_size: int = 32,
        profile_id: str | None = None,
        builder_opt_level: int = 3,
    ) -> None:
        self._model_name = model_name
        self._engine_path = engine_path
        self._precision = precision
        self._allow_tf32 = allow_tf32
        self._fp16_io = fp16_io
        self._artifact_sha256 = artifact_sha256
        self._source_onnx_sha256 = source_onnx_sha256
        self._max_batch_size = max_batch_size
        self._profile_id = profile_id
        self._builder_opt_level = builder_opt_level
        self._backend: Any = None
        self._transform: Any = None
        self._load_time_s = 0.0
        self._backend_version = "unknown"
        self._preprocessing = extract_preprocessing_config(model_name, precision=precision)

    @property
    def backend_name(self) -> str:
        return "tensorrt"

    @property
    def backend_version(self) -> str:
        return self._backend_version

    @property
    def device(self) -> str:
        return "cuda"

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def timing_method(self) -> str:
        return "trt_cuda_events_execute_async_v3"

    @property
    def preprocessing(self) -> PreprocessingConfig:
        return self._preprocessing

    @property
    def model_load_time_s(self) -> float:
        return self._load_time_s

    def load(self) -> None:
        import torchvision.models as tv_models
        from engine.backends.tensorrt import TensorRTBackend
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
        from torchvision import transforms

        if self._model_name == "resnet18":
            self._transform = tv_models.ResNet18_Weights.DEFAULT.transforms()
            in_shape: tuple[int, ...] = (-1, 3, 224, 224)
            out_shape: tuple[int, ...] = (-1, 1000)
        elif self._model_name == "resnet50":
            self._transform = tv_models.ResNet50_Weights.DEFAULT.transforms()
            in_shape = (-1, 3, 224, 224)
            out_shape = (-1, 1000)
        else:
            self._transform = transforms.Compose(
                [transforms.Resize((16, 16)), transforms.ToTensor()]
            )
            in_shape = (-1, 3, 16, 16)
            out_shape = (-1, 10)

        io_dtype = TensorDType.FLOAT16 if self._fp16_io else TensorDType.FLOAT32
        spec = ModelSpec(
            identity=ModelIdentity(model_id=f"eval-trt-{self._model_name}", version="1.0.0"),
            architecture=self._model_name,
            input_spec=TensorSpec(name="input", shape=in_shape, dtype=io_dtype),
            output_spec=TensorSpec(name="logits", shape=out_shape, dtype=io_dtype),
            normalize_input=False,  # torchvision transform already normalizes!
            backend_config=BackendConfig(
                backend=BackendType.TENSORRT,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(
                    requested=PrecisionKind(self._precision),
                    execution_mode=ExecutionMode.EXPERIMENTAL,
                    allow_tf32=self._allow_tf32,
                ),
                warmup_iterations=2,
                artifact_path=self._engine_path,
                artifact_sha256=self._artifact_sha256,
                trt_source_onnx_sha256=self._source_onnx_sha256,
                trt_profile_id=self._profile_id,
                trt_builder_opt_level=self._builder_opt_level,
                trt_fp16_io=self._fp16_io,
            ),
            min_batch_size=1,
            max_batch_size=self._max_batch_size,
        )

        t0 = time.perf_counter()
        backend = TensorRTBackend()
        backend.load(spec)
        backend.warmup(2)
        self._load_time_s = round(time.perf_counter() - t0, 4)
        self._backend = backend
        self._backend_version = str(backend.tensorrt_version or "unknown")

    def preprocess_image(self, image: Any) -> Any:
        return self._transform(image.convert("RGB"))

    def execute_batch(
        self,
        batch_tensor: Any,
        *,
        data_load_ms: float = 0.0,
        preprocess_ms: float = 0.0,
    ) -> BatchExecResult:
        from engine.contracts.configuration import TensorDType
        from engine.contracts.requests import TensorPayload

        np_dt = np.float16 if self._fp16_io else np.float32
        t_dt = TensorDType.FLOAT16 if self._fp16_io else TensorDType.FLOAT32
        arr = np.ascontiguousarray(np.asarray(batch_tensor, dtype=np_dt), dtype=np_dt)
        payload = TensorPayload(
            name="input",
            shape=tuple(int(d) for d in arr.shape),
            dtype=t_dt,
            data=arr.tobytes(),
        )
        t0 = time.perf_counter_ns()
        out_payload, timing = self._backend.infer(payload, t0)
        e2e_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        # Always promote logits to FP32 for exact evaluation metrics.
        logits = (
            np.frombuffer(out_payload.data, dtype=np_dt)
            .reshape(out_payload.shape)
            .astype(np.float32, copy=True)
        )
        return BatchExecResult(
            logits=logits,
            model_only_ms=float(timing.model_exec_ms),
            end_to_end_ms=e2e_ms + data_load_ms + preprocess_ms,
            h2d_ms=float(timing.h2d_transfer_ms),
            d2h_ms=float(timing.d2h_transfer_ms),
        )

    def get_peak_memory_mib(self) -> tuple[float | None, float | None]:
        # TensorRT engine/context memory lives outside PyTorch's caching allocator.
        return None, None

    def unload(self) -> None:
        if self._backend is not None:
            self._backend.unload()
            self._backend = None
