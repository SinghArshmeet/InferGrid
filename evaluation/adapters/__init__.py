"""Backend-neutral evaluation adapters for PyTorch, RuntimeManager, and HTTP parity."""

from evaluation.adapters.base import BatchExecResult, EvaluationBackendAdapter
from evaluation.adapters.pytorch import PyTorchEvaluationAdapter, extract_preprocessing_config
from evaluation.adapters.runtime import InferGridRuntimeAdapter

__all__ = [
    "BatchExecResult",
    "EvaluationBackendAdapter",
    "InferGridRuntimeAdapter",
    "PyTorchEvaluationAdapter",
    "extract_preprocessing_config",
]
