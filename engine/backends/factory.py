"""Backend registry and factory supporting clean future backend extensions."""

from __future__ import annotations

from collections.abc import Callable

from engine.contracts.backend import InferenceBackend
from engine.contracts.configuration import BackendType
from engine.runtime.exceptions import EngineError, EngineErrorCode

BackendConstructor = Callable[[], InferenceBackend]


def _make_pytorch_backend() -> InferenceBackend:
    from engine.backends.pytorch import PyTorchBackend

    return PyTorchBackend()


def _make_onnxruntime_backend() -> InferenceBackend:
    from engine.backends.onnxruntime import ONNXRuntimeBackend

    return ONNXRuntimeBackend()


def _make_tensorrt_backend() -> InferenceBackend:
    from engine.backends.tensorrt import TensorRTBackend

    return TensorRTBackend()


_BACKEND_REGISTRY: dict[BackendType, BackendConstructor] = {
    BackendType.PYTORCH: _make_pytorch_backend,
    BackendType.ONNXRUNTIME: _make_onnxruntime_backend,
    BackendType.TENSORRT: _make_tensorrt_backend,
}


def register_backend(backend_type: BackendType, constructor: BackendConstructor) -> None:
    """Register a backend constructor for future extensions (e.g., ORT, TensorRT)."""
    _BACKEND_REGISTRY[backend_type] = constructor


def supported_backends() -> tuple[BackendType, ...]:
    """Return backends that currently have real registered implementations."""
    return tuple(_BACKEND_REGISTRY.keys())


def create_backend(backend_type: BackendType) -> InferenceBackend:
    """Instantiate a registered backend adapter or raise ``UNSUPPORTED_BACKEND``."""
    constructor = _BACKEND_REGISTRY.get(backend_type)
    if constructor is None:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            f"Backend '{backend_type.value}' is not implemented in this build. "
            f"Available: {[b.value for b in _BACKEND_REGISTRY]}.",
        )
    return constructor()
