"""Typed benchmark configuration and execution profiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ExecutionProfile(StrEnum):
    """Predefined iteration profiles for benchmark execution."""

    SMOKE = "smoke"
    STANDARD = "standard"
    EXTENDED = "extended"


class BenchmarkMode(StrEnum):
    """Timing scope for an inference benchmark."""

    MODEL_ONLY = "model_only"
    END_TO_END = "end_to_end"


class DeviceType(StrEnum):
    """Target execution device."""

    CPU = "cpu"
    CUDA = "cuda"


class Precision(StrEnum):
    """Numerical precision for model weights and activations."""

    FP32 = "fp32"
    FP16 = "fp16"


class ModelName(StrEnum):
    """Supported benchmark model architectures."""

    TINY_CONV = "tiny_conv"
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"


class ExperimentStatus(StrEnum):
    """Lifecycle outcome of a single benchmark matrix configuration."""

    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    OOM = "oom"


@dataclass(frozen=True)
class ProfileSpec:
    """Warm-up, measured iteration, and repetition counts for a profile."""

    warmup_iterations: int
    measured_iterations: int
    repetitions: int


PROFILE_DEFAULTS: dict[ExecutionProfile, ProfileSpec] = {
    ExecutionProfile.SMOKE: ProfileSpec(
        warmup_iterations=3,
        measured_iterations=10,
        repetitions=1,
    ),
    ExecutionProfile.STANDARD: ProfileSpec(
        warmup_iterations=10,
        measured_iterations=50,
        repetitions=3,
    ),
    ExecutionProfile.EXTENDED: ProfileSpec(
        warmup_iterations=30,
        measured_iterations=200,
        repetitions=5,
    ),
}


def validate_device_precision(device: DeviceType, precision: Precision) -> None:
    """Validate that a device and precision pair is supported by this suite."""
    if device is DeviceType.CPU and precision is Precision.FP16:
        raise ValueError(
            "Precision 'fp16' is not supported for CPU benchmarks in this suite; use 'fp32'."
        )


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated, immutable configuration for a benchmark run."""

    models: tuple[ModelName, ...] = (ModelName.RESNET18, ModelName.RESNET50)
    devices: tuple[DeviceType, ...] = (DeviceType.CPU, DeviceType.CUDA)
    precisions: tuple[Precision, ...] = (Precision.FP32, Precision.FP16)
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    modes: tuple[BenchmarkMode, ...] = (BenchmarkMode.MODEL_ONLY, BenchmarkMode.END_TO_END)
    profile: ExecutionProfile = ExecutionProfile.STANDARD
    warmup_iterations: int | None = None
    measured_iterations: int | None = None
    repetitions: int | None = None
    seed: int = 42
    input_shape: tuple[int, int, int] = (3, 224, 224)
    allow_tf32: bool = False
    cpu_threads: int | None = None
    vram_safety_headroom_mib: int = 768
    use_pretrained: bool = True
    output_dir: str = "benchmarks/results"
    reports_dir: str = "benchmarks/reports"

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("models must not be empty")
        if not self.devices:
            raise ValueError("devices must not be empty")
        if not self.precisions:
            raise ValueError("precisions must not be empty")
        if not self.batch_sizes:
            raise ValueError("batch_sizes must not be empty")
        if not self.modes:
            raise ValueError("modes must not be empty")
        if any(b <= 0 for b in self.batch_sizes):
            raise ValueError("all batch_sizes must be positive integers")
        if len(self.input_shape) != 3 or any(d <= 0 for d in self.input_shape):
            raise ValueError("input_shape must be a 3-tuple of positive ints (C, H, W)")
        if self.vram_safety_headroom_mib < 0:
            raise ValueError("vram_safety_headroom_mib must be non-negative")
        if self.cpu_threads is not None and self.cpu_threads <= 0:
            raise ValueError("cpu_threads must be positive when specified")

        spec = PROFILE_DEFAULTS[self.profile]
        warmup = (
            self.warmup_iterations if self.warmup_iterations is not None else spec.warmup_iterations
        )
        measured = (
            self.measured_iterations
            if self.measured_iterations is not None
            else spec.measured_iterations
        )
        reps = self.repetitions if self.repetitions is not None else spec.repetitions

        if warmup < 0:
            raise ValueError("warmup_iterations must be non-negative")
        if measured <= 0:
            raise ValueError("measured_iterations must be positive")
        if reps <= 0:
            raise ValueError("repetitions must be positive")

        object.__setattr__(self, "warmup_iterations", warmup)
        object.__setattr__(self, "measured_iterations", measured)
        object.__setattr__(self, "repetitions", reps)

    @property
    def resolved_warmup(self) -> int:
        assert self.warmup_iterations is not None  # noqa: S101
        return self.warmup_iterations

    @property
    def resolved_iterations(self) -> int:
        assert self.measured_iterations is not None  # noqa: S101
        return self.measured_iterations

    @property
    def resolved_repetitions(self) -> int:
        assert self.repetitions is not None  # noqa: S101
        return self.repetitions
