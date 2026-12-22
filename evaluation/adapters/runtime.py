"""InferGrid isolated ``RuntimeManager`` adapter preventing duplicate normalization."""

from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

import numpy as np

from evaluation.adapters.base import BatchExecResult, EvaluationBackendAdapter
from evaluation.adapters.pytorch import extract_preprocessing_config
from evaluation.contracts import PreprocessingConfig


class InferGridRuntimeAdapter(EvaluationBackendAdapter):
    """Executes already-normalized tensors through InferGrid's isolated worker runtime.

    Guarantees ``normalize_input=False`` on the runtime ``ModelSpec`` whenever
    this adapter applies official torchvision preprocessing, preventing silent
    double normalization.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        model_id: str,
        version: str,
        model_name: str,
        device: str = "cpu",
        precision: str = "fp32",
        instance_id: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._runtime = runtime
        self._model_id = model_id
        self._version = version
        self._model_name = model_name
        self._device = device
        self._precision = precision
        self._instance_id = instance_id
        self._timeout_s = timeout_s
        self._transform: Any = None
        self._load_time_s = 0.0
        self._preprocessing = extract_preprocessing_config(model_name, precision=precision)
        self._backend_version = "infergrid_worker"

    @property
    def backend_name(self) -> str:
        return "infergrid_runtime"

    @property
    def backend_version(self) -> str:
        return self._backend_version

    @property
    def device(self) -> str:
        return self._device

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def timing_method(self) -> str:
        return "worker_ipc_perf_counter_ns"

    @property
    def preprocessing(self) -> PreprocessingConfig:
        return self._preprocessing

    @property
    def model_load_time_s(self) -> float:
        return self._load_time_s

    def load(self) -> None:
        import torchvision.models as tv_models
        from torchvision import transforms

        t0 = time.perf_counter_ns()
        if self._model_name == "resnet18":
            self._transform = tv_models.ResNet18_Weights.DEFAULT.transforms()
        elif self._model_name == "resnet50":
            self._transform = tv_models.ResNet50_Weights.DEFAULT.transforms()
        else:
            self._transform = transforms.Compose([transforms.Resize((8, 8)), transforms.ToTensor()])
        caps = self._runtime.get_hardware_capabilities()
        self._backend_version = str(caps.backend_version)
        self._load_time_s = (time.perf_counter_ns() - t0) / 1_000_000_000.0

    def preprocess_image(self, image: Any) -> Any:
        return self._transform(image.convert("RGB"))

    def execute_batch(
        self,
        batch_tensor: Any,
        *,
        data_load_ms: float = 0.0,
        preprocess_ms: float = 0.0,
    ) -> BatchExecResult:
        from engine.contracts.configuration import ModelIdentity, PrecisionKind, TensorDType
        from engine.contracts.requests import InferenceRequest, TensorPayload

        arr = np.asarray(batch_tensor, dtype=np.float32)
        req = InferenceRequest(
            request_id=f"eval-{uuid4().hex}",
            model=ModelIdentity(
                model_id=self._model_id,
                version=self._version,
                instance_id=self._instance_id,
            ),
            tensor=TensorPayload(
                name="input",
                shape=tuple(int(d) for d in arr.shape),
                dtype=TensorDType.FLOAT32,
                data=arr.tobytes(),
            ),
            precision=PrecisionKind(self._precision),
            deadline_ms=self._timeout_s * 1000.0,
        )
        t0 = time.perf_counter_ns()
        resp = self._runtime.infer(req)
        e2e_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        logits = np.frombuffer(resp.output.data, dtype=np.float32).reshape(resp.output.shape)
        return BatchExecResult(
            logits=logits.copy(),
            model_only_ms=float(resp.timing.model_exec_ms),
            end_to_end_ms=e2e_ms + data_load_ms + preprocess_ms,
            h2d_ms=float(resp.timing.h2d_transfer_ms),
            d2h_ms=float(resp.timing.d2h_transfer_ms),
        )

    def get_peak_memory_mib(self) -> tuple[float | None, float | None]:
        return None, None

    def unload(self) -> None:
        return None
