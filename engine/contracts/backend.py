"""Abstract backend contract for all InferGrid inference execution adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from engine.contracts.configuration import ModelSpec
from engine.contracts.metadata import ModelMetadata
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceTiming, MemoryUsage


class InferenceBackend(ABC):
    """Common interface implemented by inference execution backends.

    Contract & ownership:
    - Each backend instance owns exactly one loaded model instance and any
      associated device buffers or runtime handles inside the owning worker
      process.
    - ``load()`` must execute once per active instance before ``warmup()`` or
      ``infer()``.
    - Implementations must never silently fall back from a requested GPU device
      to CPU, nor silently alter the requested numerical precision.
    - ``unload()`` must be idempotent and safe to call on an already unloaded
      or partially loaded backend.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable backend identifier (e.g., ``'pytorch'``)."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return ``True`` when the model weights and handles are initialized."""

    @abstractmethod
    def load(self, spec: ModelSpec) -> ModelMetadata:
        """Load model weights onto the configured device and precision.

        Preconditions:
            Backend is unloaded (or previously failed/unloaded cleanly).
        Postconditions:
            Model is initialized in evaluation mode and ``is_loaded`` is True.
        Raises:
            EngineError on invalid configuration, unsupported device/precision,
            missing weights, or GPU OOM (cleaning up any partial allocations).
        """

    @abstractmethod
    def validate(self, payload: TensorPayload) -> None:
        """Validate input payload against backend and loaded model constraints.

        Raises:
            EngineError with code ``MODEL_NOT_READY``, ``INVALID_INPUT``,
            ``INVALID_SHAPE``, or ``UNSUPPORTED_DTYPE``.
        """

    @abstractmethod
    def warmup(self, iterations: int) -> float:
        """Execute ``iterations`` warm-up forward passes and return elapsed ms.

        Preconditions:
            ``load()`` succeeded.
        Raises:
            EngineError if warm-up fails (preventing transition to READY).
        """

    @abstractmethod
    def infer(
        self, payload: TensorPayload, admission_timestamp_ns: int
    ) -> tuple[
        TensorPayload,
        InferenceTiming,
    ]:
        """Run one synchronous forward pass and return output payload and timings.

        Preconditions:
            Model is loaded and warmed up.
        Raises:
            EngineError (including ``OUT_OF_MEMORY`` or ``BACKEND_ERROR``).
        """

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        """Return immutable metadata for the loaded model."""

    @abstractmethod
    def get_memory_usage(self) -> MemoryUsage:
        """Return process-local CPU/GPU memory observations."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return ``True`` if the backend instance is healthy and usable."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights, handles, and temporary buffers idempotently."""
