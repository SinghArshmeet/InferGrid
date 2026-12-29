"""Backend-neutral model, device, tensor, and precision configuration contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from engine.contracts.native_exec import NativeExecutionConfig
    from engine.runtime.precision import ArtifactBatchValidationSnapshot


class BackendType(StrEnum):
    """Supported (and reserved extension point) inference backend identifiers."""

    PYTORCH = "pytorch"
    # Extension points for future phases (no placeholder implementations registered):
    ONNXRUNTIME = "onnxruntime"
    TENSORRT = "tensorrt"


class DeviceKind(StrEnum):
    """Target execution device categories."""

    CPU = "cpu"
    CUDA = "cuda"


class PrecisionKind(StrEnum):
    """Numerical precision identifiers."""

    FP32 = "fp32"
    FP16 = "fp16"


class ExecutionMode(StrEnum):
    """Policy enforcement mode for inference eligibility."""

    STANDARD = "standard"
    EXPERIMENTAL = "experimental"


class TensorDType(StrEnum):
    """Backend-neutral contiguous tensor element data types."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    UINT8 = "uint8"

    @property
    def itemsize(self) -> int:
        """Byte width of a single scalar element."""
        if self is TensorDType.FLOAT32:
            return 4
        if self is TensorDType.FLOAT16:
            return 2
        return 1

    @property
    def struct_format(self) -> str:
        """Python ``struct`` format code for single scalar unpacking."""
        if self is TensorDType.FLOAT32:
            return "f"
        if self is TensorDType.FLOAT16:
            return "e"
        return "B"


@dataclass(frozen=True)
class ModelIdentity:
    """Immutable logical identifier, version, and optional deployment instance key."""

    model_id: str
    version: str
    instance_id: str | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        if not self.version.strip():
            raise ValueError("version must not be empty")
        if self.instance_id is not None:
            cleaned = self.instance_id.strip()
            if not cleaned or any(ch.isspace() for ch in cleaned):
                raise ValueError("instance_id must be non-empty without whitespace when specified")
            object.__setattr__(self, "instance_id", cleaned)

    @property
    def key(self) -> str:
        """Canonical runtime slot key.

        Returns ``model_id:version`` when ``instance_id`` is omitted (preserving
        backward compatibility) and ``model_id:version#instance_id`` for isolated
        deployment instances so identical versions with distinct artifacts or
        precision configurations never collide.
        """
        if self.instance_id is not None:
            return f"{self.model_id}:{self.version}#{self.instance_id}"
        return f"{self.model_id}:{self.version}"


@dataclass(frozen=True)
class TensorSpec:
    """Expected shape and dtype specification for an input or output tensor.

    A dimension value of ``-1`` marks a dynamic batch axis (typically index 0).
    """

    name: str
    shape: tuple[int, ...]
    dtype: TensorDType

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("tensor name must not be empty")
        if not self.shape:
            raise ValueError("tensor shape must not be empty")
        for dim in self.shape:
            if dim == 0 or dim < -1:
                raise ValueError(f"invalid tensor dimension {dim}; use positive ints or -1")


@dataclass(frozen=True)
class PrecisionPolicy:
    """Explicit precision selection and validation policy metadata."""

    requested: PrecisionKind = PrecisionKind.FP32
    execution_mode: ExecutionMode = ExecutionMode.STANDARD
    allow_tf32: bool = False
    policy_version: str = "combined_v1"


@dataclass(frozen=True)
class BackendConfig:
    """Backend execution configuration independent of persistence or HTTP layers."""

    backend: BackendType = BackendType.PYTORCH
    device: DeviceKind = DeviceKind.CPU
    device_index: int = 0
    precision: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    warmup_iterations: int = 2
    cpu_threads: int | None = None
    use_pretrained: bool = True
    seed: int = 42
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    onnx_graph_opt_level: str = "all"
    onnx_enable_io_binding: bool = False
    onnx_cudnn_conv_algo_search: str = "EXHAUSTIVE"
    trt_source_onnx_sha256: str | None = None
    trt_profile_id: str | None = None
    trt_builder_opt_level: int = 3
    trt_workspace_limit_bytes: int | None = None
    trt_fp16_io: bool = False

    def __post_init__(self) -> None:
        if self.device_index < 0:
            raise ValueError("device_index must be non-negative")
        if self.warmup_iterations < 0:
            raise ValueError("warmup_iterations must be non-negative")
        if self.cpu_threads is not None and self.cpu_threads <= 0:
            raise ValueError("cpu_threads must be positive when specified")
        if self.onnx_graph_opt_level not in {"disabled", "basic", "extended", "all"}:
            raise ValueError(
                f"invalid onnx_graph_opt_level '{self.onnx_graph_opt_level}'; "
                "use disabled|basic|extended|all"
            )
        if self.onnx_cudnn_conv_algo_search not in {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"}:
            raise ValueError(
                f"invalid onnx_cudnn_conv_algo_search '{self.onnx_cudnn_conv_algo_search}'; "
                "use EXHAUSTIVE|HEURISTIC|DEFAULT"
            )
        if not (0 <= self.trt_builder_opt_level <= 5):
            raise ValueError("trt_builder_opt_level must be in [0, 5]")
        if self.trt_workspace_limit_bytes is not None and self.trt_workspace_limit_bytes <= 0:
            raise ValueError("trt_workspace_limit_bytes must be positive when specified")
        if self.trt_source_onnx_sha256 is not None:
            src_digest = self.trt_source_onnx_sha256.strip().lower()
            if len(src_digest) != 64 or any(ch not in "0123456789abcdef" for ch in src_digest):
                raise ValueError("trt_source_onnx_sha256 must be a 64-character hex string")
            object.__setattr__(self, "trt_source_onnx_sha256", src_digest)
        if self.artifact_sha256 is not None:
            digest = self.artifact_sha256.strip().lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("artifact_sha256 must be a 64-character hex string")
            object.__setattr__(self, "artifact_sha256", digest)
        if self.artifact_path is not None and not self.artifact_path.strip():
            raise ValueError("artifact_path must not be empty when specified")


@dataclass(frozen=True)
class ModelSpec:
    """Complete immutable specification used to load and validate a model instance."""

    identity: ModelIdentity
    architecture: str
    input_spec: TensorSpec
    output_spec: TensorSpec
    min_batch_size: int = 1
    max_batch_size: int = 32
    max_input_bytes: int = 64 * 1024 * 1024  # 64 MiB default safety cap
    normalize_input: bool = False
    input_mean: tuple[float, ...] = ()
    input_std: tuple[float, ...] = ()
    backend_config: BackendConfig = field(default_factory=BackendConfig)
    validation_snapshot: ArtifactBatchValidationSnapshot | None = None
    native_exec: NativeExecutionConfig | None = None

    def __post_init__(self) -> None:
        if not self.architecture.strip():
            raise ValueError("architecture must not be empty")
        if self.min_batch_size <= 0 or self.max_batch_size < self.min_batch_size:
            raise ValueError("invalid batch size bounds")
        if self.max_input_bytes <= 0:
            raise ValueError("max_input_bytes must be positive")
        if self.normalize_input:
            if not self.input_mean or not self.input_std:
                raise ValueError("input_mean and input_std are required when normalize_input=True")
            if len(self.input_mean) != len(self.input_std):
                raise ValueError("input_mean and input_std must have the same length")
            if any(s <= 0.0 for s in self.input_std):
                raise ValueError("all input_std values must be strictly positive")
