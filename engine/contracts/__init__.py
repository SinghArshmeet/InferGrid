"""Backend-neutral typed contracts for the InferGrid inference engine."""

from engine.contracts.backend import InferenceBackend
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
    ModelLifecycleState,
    ModelMetadata,
    ModelStatus,
    RuntimeCountersSnapshot,
    RuntimeHealth,
)
from engine.contracts.native_exec import (
    NATIVE_EXEC_CONTRACT_VERSION,
    CompactTopKOutput,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
    estimate_native_workspace_bytes,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming, MemoryUsage

__all__ = [
    "NATIVE_EXEC_CONTRACT_VERSION",
    "BackendConfig",
    "BackendType",
    "CompactTopKOutput",
    "DeviceKind",
    "ExecutionMode",
    "InferenceBackend",
    "InferenceRequest",
    "InferenceResponse",
    "InferenceTiming",
    "InputLayout",
    "MemoryUsage",
    "ModelIdentity",
    "ModelLifecycleState",
    "ModelMetadata",
    "ModelSpec",
    "ModelStatus",
    "NativeAccelerationMode",
    "NativeExecutionConfig",
    "OutputMode",
    "PrecisionKind",
    "PrecisionPolicy",
    "RuntimeCountersSnapshot",
    "RuntimeHealth",
    "TensorDType",
    "TensorPayload",
    "TensorSpec",
    "estimate_native_workspace_bytes",
]
