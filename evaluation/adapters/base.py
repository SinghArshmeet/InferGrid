"""Backend-neutral adapter interface for real-world evaluation backends.

Future adapters (ONNX Runtime, TensorRT, quantized models, custom CUDA
preprocessing) implement this ABC without modifying evaluation metrics,
datasets, reporting, or charting code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from evaluation.contracts import PreprocessingConfig


@dataclass(frozen=True)
class BatchExecResult:
    """Outputs and fine-grained timing for one executed evaluation batch."""

    logits: np.ndarray[Any, Any]
    model_only_ms: float
    end_to_end_ms: float
    h2d_ms: float = 0.0
    d2h_ms: float = 0.0


class EvaluationBackendAdapter(ABC):
    """Abstract interface separating model execution from evaluation orchestration."""

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abstractmethod
    def backend_version(self) -> str: ...

    @property
    @abstractmethod
    def device(self) -> str: ...

    @property
    @abstractmethod
    def precision(self) -> str: ...

    @property
    @abstractmethod
    def timing_method(self) -> str: ...

    @property
    @abstractmethod
    def preprocessing(self) -> PreprocessingConfig: ...

    @property
    @abstractmethod
    def model_load_time_s(self) -> float: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def preprocess_image(self, image: Any) -> Any: ...

    @abstractmethod
    def execute_batch(
        self,
        batch_tensor: Any,
        *,
        data_load_ms: float = 0.0,
        preprocess_ms: float = 0.0,
    ) -> BatchExecResult: ...

    @abstractmethod
    def get_peak_memory_mib(self) -> tuple[float | None, float | None]: ...

    @abstractmethod
    def unload(self) -> None: ...
