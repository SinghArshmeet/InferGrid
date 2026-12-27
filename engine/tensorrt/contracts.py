"""Pure-Python contracts, cache keys, and manifest verification for TensorRT 11 engines.

Zero imports of ``tensorrt``, ``torch``, ``numpy``, or CUDA so lightweight CPU-only
CI environments can validate manifests, cache identity, trust boundaries, and
optimization-profile bounds directly.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from engine.runtime.exceptions import EngineError, EngineErrorCode

MANIFEST_SCHEMA_VERSION = "trt_manifest_v2"
TRUSTED_BUILDER_ID = "infergrid.engine.tensorrt.builder"
MANIFEST_SIGNING_KEY_ENV = "INFERGRID_TRT_MANIFEST_SIGNING_KEY"
MIN_MANIFEST_SIGNING_KEY_LEN = 32
MAX_ENGINE_ARTIFACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap
DEFAULT_WORKSPACE_LIMIT_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB conservative default
MAX_SAFE_WORKSPACE_LIMIT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap on 8 GB GPU
DEFAULT_BUILDER_OPT_LEVEL = 3


def resolve_manifest_signing_key(explicit_key: str | None = None) -> str:
    """Resolve the server-controlled HMAC-SHA256 signing key (fail closed if unset/weak)."""
    raw = explicit_key if explicit_key is not None else os.environ.get(MANIFEST_SIGNING_KEY_ENV)
    key = raw.strip() if isinstance(raw, str) else ""
    if not key:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"TensorRT manifest signing key is not configured ({MANIFEST_SIGNING_KEY_ENV}). "
            "Refusing to sign or trust unauthenticated engine manifests.",
        )
    if len(key) < MIN_MANIFEST_SIGNING_KEY_LEN:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"TensorRT manifest signing key must be at least {MIN_MANIFEST_SIGNING_KEY_LEN} "
            "characters.",
        )
    return key


def read_regular_file_bytes_no_follow(
    path: Path,
    *,
    max_bytes: int = MAX_ENGINE_ARTIFACT_BYTES,
    label: str = "TensorRT artifact",
) -> bytes:
    """Read a regular file once with ``O_NOFOLLOW`` so verification and use share exact bytes."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Unable to safely open {label} '{path.name}' (symlinks disallowed): {exc}",
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"{label} '{path.name}' must be a regular file.",
            )
        if st.st_size <= 0 or st.st_size > max_bytes:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"{label} '{path.name}' size {st.st_size} is outside (0, {max_bytes}].",
            )
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # owned by fh now
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise EngineError(
                        EngineErrorCode.BACKEND_ERROR,
                        f"{label} '{path.name}' exceeded maximum allowed size {max_bytes}.",
                    )
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


def read_engine_bytes_verified(
    engine_path: Path,
    *,
    max_bytes: int = MAX_ENGINE_ARTIFACT_BYTES,
) -> bytes:
    """Read a serialized TensorRT engine file once without following symlinks."""
    return read_regular_file_bytes_no_follow(
        engine_path, max_bytes=max_bytes, label="TensorRT engine"
    )


class TensorRTPrecisionMode(StrEnum):
    """Explicit TensorRT 11 strongly typed precision semantics (never ambiguous)."""

    FP32_STRICT = "fp32_strict"  # FP32 weights, activations, I/O; allow_tf32=False
    FP32_TF32 = "fp32_tf32"  # FP32 storage/I/O; Tensor Core TF32 compute allowed
    FP16_MIXED_FP32_IO = "fp16_mixed_fp32_io"  # FP16 weights/compute, explicit FP32 I/O Casts
    FP16_PURE = "fp16_pure"  # FP16 weights, compute, and I/O


def resolve_precision_mode(
    *, precision: str, allow_tf32: bool, fp16_io: bool
) -> TensorRTPrecisionMode:
    """Resolve canonical explicit precision mode from build configuration."""
    norm = precision.strip().lower()
    if norm == "fp32":
        return TensorRTPrecisionMode.FP32_TF32 if allow_tf32 else TensorRTPrecisionMode.FP32_STRICT
    if norm == "fp16":
        return (
            TensorRTPrecisionMode.FP16_PURE if fp16_io else TensorRTPrecisionMode.FP16_MIXED_FP32_IO
        )
    raise ValueError(f"Unsupported TensorRT precision '{precision}'; use 'fp32' or 'fp16'.")


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a file with SHA-256 (lowercase hex)."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def manifest_path_for(engine_path: Path) -> Path:
    """Return canonical adjacent manifest JSON path for a serialized engine file."""
    return engine_path.with_suffix(".manifest.json")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


@dataclass(frozen=True)
class TensorRTOptimizationProfile:
    """Dynamic batch optimization profile bounds for a single input tensor."""

    input_name: str
    non_batch_shape: tuple[int, ...]
    min_batch: int = 1
    opt_batch: int = 16
    max_batch: int = 32

    def __post_init__(self) -> None:
        if not self.input_name.strip():
            raise ValueError("input_name must not be empty")
        if not self.non_batch_shape or any(d <= 0 for d in self.non_batch_shape):
            raise ValueError(
                f"non_batch_shape must contain positive dims, got {self.non_batch_shape}"
            )
        if (
            self.min_batch <= 0
            or self.opt_batch < self.min_batch
            or self.max_batch < self.opt_batch
        ):
            raise ValueError(
                f"invalid optimization profile bounds: "
                f"min={self.min_batch}, opt={self.opt_batch}, max={self.max_batch}"
            )

    @property
    def min_shape(self) -> tuple[int, ...]:
        return (self.min_batch, *self.non_batch_shape)

    @property
    def opt_shape(self) -> tuple[int, ...]:
        return (self.opt_batch, *self.non_batch_shape)

    @property
    def max_shape(self) -> tuple[int, ...]:
        return (self.max_batch, *self.non_batch_shape)

    @property
    def profile_id(self) -> str:
        return f"{self.min_batch}-{self.opt_batch}-{self.max_batch}"

    @property
    def is_fixed_batch(self) -> bool:
        return self.min_batch == self.opt_batch == self.max_batch

    def validate_shape(self, shape: tuple[int, ...]) -> None:
        """Raise ``INVALID_INPUT`` if ``shape`` violates profile bounds."""
        if len(shape) != 1 + len(self.non_batch_shape):
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"Tensor rank {len(shape)} does not match TensorRT profile rank "
                f"{1 + len(self.non_batch_shape)}.",
            )
        if tuple(shape[1:]) != self.non_batch_shape:
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"Non-batch shape {tuple(shape[1:])} does not match TensorRT profile "
                f"{self.non_batch_shape}.",
            )
        batch = int(shape[0])
        if batch < self.min_batch or batch > self.max_batch:
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"Batch size {batch} is outside TensorRT optimization profile "
                f"[{self.min_batch}, {self.max_batch}] (opt={self.opt_batch}).",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_name": self.input_name,
            "non_batch_shape": list(self.non_batch_shape),
            "min_batch": self.min_batch,
            "opt_batch": self.opt_batch,
            "max_batch": self.max_batch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorRTOptimizationProfile:
        return cls(
            input_name=str(data["input_name"]),
            non_batch_shape=tuple(int(d) for d in data["non_batch_shape"]),
            min_batch=int(data["min_batch"]),
            opt_batch=int(data["opt_batch"]),
            max_batch=int(data["max_batch"]),
        )


@dataclass(frozen=True)
class TensorRTBuildConfig:
    """Validated offline TensorRT 11 engine compilation configuration."""

    profile: TensorRTOptimizationProfile
    precision: str = "fp32"
    allow_tf32: bool = False
    fp16_io: bool = False
    workspace_limit_bytes: int = DEFAULT_WORKSPACE_LIMIT_BYTES
    builder_opt_level: int = DEFAULT_BUILDER_OPT_LEVEL
    avg_timing_iterations: int = 1
    use_timing_cache: bool = True

    def __post_init__(self) -> None:
        norm = self.precision.strip().lower()
        if norm not in {"fp32", "fp16"}:
            raise ValueError(f"Unsupported TensorRT precision '{self.precision}'; use fp32|fp16")
        object.__setattr__(self, "precision", norm)
        if norm == "fp32" and self.fp16_io:
            raise ValueError("fp16_io=True is only valid when precision='fp16'")
        if self.workspace_limit_bytes <= 0:
            raise ValueError("workspace_limit_bytes must be positive")
        if self.workspace_limit_bytes > MAX_SAFE_WORKSPACE_LIMIT_BYTES:
            raise ValueError(
                f"workspace_limit_bytes ({self.workspace_limit_bytes}) exceeds safe 8 GB GPU cap "
                f"({MAX_SAFE_WORKSPACE_LIMIT_BYTES})."
            )
        if not (0 <= self.builder_opt_level <= 5):
            raise ValueError("builder_opt_level must be in [0, 5]")
        if self.avg_timing_iterations < 1 or self.avg_timing_iterations > 16:
            raise ValueError("avg_timing_iterations must be in [1, 16]")

    @property
    def precision_mode(self) -> TensorRTPrecisionMode:
        return resolve_precision_mode(
            precision=self.precision,
            allow_tf32=self.allow_tf32,
            fp16_io=self.fp16_io,
        )


def compute_engine_cache_key(
    *,
    source_onnx_sha256: str,
    build_config: TensorRTBuildConfig,
    tensorrt_version: str,
    cuda_runtime_version: str,
    gpu_compute_capability: str,
) -> str:
    """Compute collision-resistant SHA-256 cache key for a unique engine configuration."""
    payload = {
        "schema": MANIFEST_SCHEMA_VERSION,
        "source_onnx_sha256": source_onnx_sha256.strip().lower(),
        "precision": build_config.precision,
        "precision_mode": build_config.precision_mode.value,
        "allow_tf32": bool(build_config.allow_tf32),
        "fp16_io": bool(build_config.fp16_io),
        "tensorrt_version": tensorrt_version.strip(),
        "cuda_runtime_version": cuda_runtime_version.strip(),
        "gpu_compute_capability": gpu_compute_capability.strip(),
        "profile": build_config.profile.to_dict(),
        "workspace_limit_bytes": int(build_config.workspace_limit_bytes),
        "builder_opt_level": int(build_config.builder_opt_level),
        "avg_timing_iterations": int(build_config.avg_timing_iterations),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class TensorRTEngineManifest:
    """Immutable provenance manifest required before deserializing any TensorRT engine."""

    schema_version: str
    trusted_builder: str
    cache_key: str
    model_architecture: str
    source_onnx_sha256: str
    source_weights_sha256: str
    engine_sha256: str
    engine_size_bytes: int
    tensorrt_version: str
    cuda_runtime_version: str
    driver_version: str
    cudnn_version: str
    gpu_name: str
    gpu_compute_capability: str
    input_name: str
    input_shape_pattern: tuple[int, ...]
    input_dtype: str
    output_name: str
    output_shape_pattern: tuple[int, ...]
    output_dtype: str
    precision: str
    precision_mode: str
    weight_precision: str
    intermediate_precision: str
    allow_tf32: bool
    strongly_typed: bool
    profile: TensorRTOptimizationProfile
    workspace_limit_bytes: int
    builder_opt_level: int
    avg_timing_iterations: int
    build_duration_s: float
    peak_build_vram_mib: float | None
    num_layers: int
    timing_cache_used: bool
    timing_cache_hit: bool
    created_at_utc: str
    has_custom_plugins: bool = False
    build_warnings: tuple[str, ...] = field(default_factory=tuple)
    manifest_hmac_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["input_shape_pattern"] = list(self.input_shape_pattern)
        raw["output_shape_pattern"] = list(self.output_shape_pattern)
        raw["profile"] = self.profile.to_dict()
        raw["build_warnings"] = list(self.build_warnings)
        return raw

    def canonical_signing_bytes(self) -> bytes:
        """Canonical JSON payload excluding ``manifest_hmac_sha256`` for HMAC authentication."""
        payload = self.to_dict()
        payload.pop("manifest_hmac_sha256", None)
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def compute_hmac_sha256(self, signing_key: str) -> str:
        """Compute HMAC-SHA256 hex digest over canonical manifest fields."""
        key = resolve_manifest_signing_key(signing_key)
        return hmac.new(
            key.encode("utf-8"),
            self.canonical_signing_bytes(),
            hashlib.sha256,
        ).hexdigest()

    def signed(self, signing_key: str) -> TensorRTEngineManifest:
        """Return a new manifest authenticated with ``signing_key``."""
        digest = self.compute_hmac_sha256(signing_key)
        return replace(self, manifest_hmac_sha256=digest)

    def verify_signature(self, signing_key: str | None = None) -> None:
        """Verify server-authenticated HMAC-SHA256 signature (fail closed)."""
        key = resolve_manifest_signing_key(signing_key)
        if not self.manifest_hmac_sha256 or not _is_sha256(self.manifest_hmac_sha256):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine manifest is unsigned or has a malformed HMAC signature. "
                "Refusing to trust self-declared manifest metadata.",
            )
        expected = self.compute_hmac_sha256(key)
        if not hmac.compare_digest(self.manifest_hmac_sha256, expected):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine manifest HMAC signature verification failed. "
                "Manifest may be forged or modified.",
            )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorRTEngineManifest:
        required_keys = (
            "schema_version",
            "trusted_builder",
            "cache_key",
            "model_architecture",
            "source_onnx_sha256",
            "source_weights_sha256",
            "engine_sha256",
            "engine_size_bytes",
            "tensorrt_version",
            "cuda_runtime_version",
            "driver_version",
            "cudnn_version",
            "gpu_name",
            "gpu_compute_capability",
            "input_name",
            "input_shape_pattern",
            "input_dtype",
            "output_name",
            "output_shape_pattern",
            "output_dtype",
            "precision",
            "precision_mode",
            "weight_precision",
            "intermediate_precision",
            "allow_tf32",
            "strongly_typed",
            "profile",
            "workspace_limit_bytes",
            "builder_opt_level",
            "avg_timing_iterations",
            "build_duration_s",
            "num_layers",
            "timing_cache_used",
            "timing_cache_hit",
            "created_at_utc",
        )
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"TensorRT engine manifest is missing required fields: {missing}.",
            )
        return cls(
            schema_version=str(data["schema_version"]),
            trusted_builder=str(data["trusted_builder"]),
            cache_key=str(data["cache_key"]).lower(),
            model_architecture=str(data["model_architecture"]),
            source_onnx_sha256=str(data["source_onnx_sha256"]).lower(),
            source_weights_sha256=str(data["source_weights_sha256"]).lower(),
            engine_sha256=str(data["engine_sha256"]).lower(),
            engine_size_bytes=int(data["engine_size_bytes"]),
            tensorrt_version=str(data["tensorrt_version"]),
            cuda_runtime_version=str(data["cuda_runtime_version"]),
            driver_version=str(data["driver_version"]),
            cudnn_version=str(data["cudnn_version"]),
            gpu_name=str(data["gpu_name"]),
            gpu_compute_capability=str(data["gpu_compute_capability"]),
            input_name=str(data["input_name"]),
            input_shape_pattern=tuple(int(d) for d in data["input_shape_pattern"]),
            input_dtype=str(data["input_dtype"]),
            output_name=str(data["output_name"]),
            output_shape_pattern=tuple(int(d) for d in data["output_shape_pattern"]),
            output_dtype=str(data["output_dtype"]),
            precision=str(data["precision"]),
            precision_mode=str(data["precision_mode"]),
            weight_precision=str(data["weight_precision"]),
            intermediate_precision=str(data["intermediate_precision"]),
            allow_tf32=bool(data["allow_tf32"]),
            strongly_typed=bool(data["strongly_typed"]),
            profile=TensorRTOptimizationProfile.from_dict(dict(data["profile"])),
            workspace_limit_bytes=int(data["workspace_limit_bytes"]),
            builder_opt_level=int(data["builder_opt_level"]),
            avg_timing_iterations=int(data["avg_timing_iterations"]),
            build_duration_s=float(data["build_duration_s"]),
            peak_build_vram_mib=(
                float(data["peak_build_vram_mib"])
                if data.get("peak_build_vram_mib") is not None
                else None
            ),
            num_layers=int(data["num_layers"]),
            timing_cache_used=bool(data["timing_cache_used"]),
            timing_cache_hit=bool(data["timing_cache_hit"]),
            created_at_utc=str(data["created_at_utc"]),
            has_custom_plugins=bool(data.get("has_custom_plugins", False)),
            build_warnings=tuple(str(w) for w in data.get("build_warnings", ())),
            manifest_hmac_sha256=(
                str(data["manifest_hmac_sha256"]).lower()
                if data.get("manifest_hmac_sha256") is not None
                else None
            ),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> TensorRTEngineManifest:
        if not path.exists() and not path.is_symlink():
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Trusted TensorRT provenance manifest missing: '{path.name}'. "
                "Refusing to deserialize untrusted engine binary.",
            )
        try:
            raw_bytes = read_regular_file_bytes_no_follow(
                path, max_bytes=1024 * 1024, label="TensorRT engine manifest"
            )
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Invalid TensorRT engine manifest JSON: {exc}",
            ) from exc
        if not isinstance(raw, dict):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine manifest must be a JSON object.",
            )
        return cls.from_dict(raw)

    def verify_bytes_before_deserialize(
        self,
        engine_bytes: bytes,
        *,
        signing_key: str | None = None,
        require_signature: bool = True,
        expected_engine_sha256: str | None = None,
        expected_source_onnx_sha256: str | None = None,
        current_tensorrt_version: str | None = None,
        current_compute_capability: str | None = None,
        expected_precision: str | None = None,
        expected_allow_tf32: bool | None = None,
        expected_input_name: str | None = None,
        expected_input_dtype: str | None = None,
        expected_output_name: str | None = None,
        expected_output_dtype: str | None = None,
    ) -> None:
        """Strictly validate trust, HMAC signature, exact bytes, and compatibility.

        Verifies the exact in-memory ``engine_bytes`` buffer that will be passed to
        ``deserialize_cuda_engine()``, eliminating any TOCTOU window between file
        verification and engine loading.
        """
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Unsupported TensorRT manifest schema '{self.schema_version}' "
                f"(expected '{MANIFEST_SCHEMA_VERSION}').",
            )
        if self.trusted_builder != TRUSTED_BUILDER_ID:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Untrusted TensorRT engine builder '{self.trusted_builder}'. "
                "Only InferGrid offline-compiled engines may be deserialized.",
            )
        if require_signature:
            self.verify_signature(signing_key)
        if self.has_custom_plugins:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engines containing custom plugins are rejected by security policy.",
            )
        if not (
            _is_sha256(self.engine_sha256)
            and _is_sha256(self.source_onnx_sha256)
            and _is_sha256(self.cache_key)
        ):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine manifest contains malformed SHA-256 digest metadata.",
            )

        actual_size = len(engine_bytes)
        if actual_size <= 0 or actual_size != self.engine_size_bytes:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"TensorRT engine size mismatch (actual={actual_size}, "
                f"manifest={self.engine_size_bytes}).",
            )

        actual_sha = hashlib.sha256(engine_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha, self.engine_sha256):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine SHA-256 mismatch against trusted manifest.",
            )
        if expected_engine_sha256 is not None and not hmac.compare_digest(
            actual_sha, expected_engine_sha256.strip().lower()
        ):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine SHA-256 mismatch against expected artifact digest.",
            )
        if expected_source_onnx_sha256 is not None and not hmac.compare_digest(
            self.source_onnx_sha256, expected_source_onnx_sha256.strip().lower()
        ):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "TensorRT engine source ONNX provenance mismatch.",
            )
        if current_tensorrt_version is not None and (
            self.tensorrt_version != current_tensorrt_version
        ):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"TensorRT version mismatch: engine built for {self.tensorrt_version}, "
                f"runtime is {current_tensorrt_version}.",
            )
        if current_compute_capability is not None and (
            self.gpu_compute_capability != current_compute_capability
        ):
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                f"GPU compute capability mismatch: engine built for "
                f"sm_{self.gpu_compute_capability}, runtime is sm_{current_compute_capability}.",
            )
        if expected_precision is not None and self.precision != expected_precision.strip().lower():
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_PRECISION,
                f"Engine precision '{self.precision}' does not match requested "
                f"'{expected_precision}'.",
            )
        if expected_allow_tf32 is not None and self.allow_tf32 != bool(expected_allow_tf32):
            raise EngineError(
                EngineErrorCode.PRECISION_NOT_VALIDATED,
                f"Engine TF32 setting ({self.allow_tf32}) does not match requested "
                f"({bool(expected_allow_tf32)}).",
            )
        if expected_input_name is not None and self.input_name != expected_input_name:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Engine input binding '{self.input_name}' does not match "
                f"expected '{expected_input_name}'.",
            )
        if expected_input_dtype is not None and self.input_dtype != expected_input_dtype:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                f"Engine input dtype '{self.input_dtype}' does not match "
                f"expected '{expected_input_dtype}'.",
            )
        if expected_output_name is not None and self.output_name != expected_output_name:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Engine output binding '{self.output_name}' does not match "
                f"expected '{expected_output_name}'.",
            )
        if expected_output_dtype is not None and self.output_dtype != expected_output_dtype:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                f"Engine output dtype '{self.output_dtype}' does not match "
                f"expected '{expected_output_dtype}'.",
            )

    def verify_before_deserialize(
        self,
        engine_path: Path,
        *,
        signing_key: str | None = None,
        require_signature: bool = True,
        expected_engine_sha256: str | None = None,
        expected_source_onnx_sha256: str | None = None,
        current_tensorrt_version: str | None = None,
        current_compute_capability: str | None = None,
        expected_precision: str | None = None,
        expected_allow_tf32: bool | None = None,
        expected_input_name: str | None = None,
        expected_input_dtype: str | None = None,
        expected_output_name: str | None = None,
        expected_output_dtype: str | None = None,
    ) -> bytes:
        """Read ``engine_path`` once (no symlinks), verify exact bytes + HMAC, and return them."""
        if not engine_path.exists() and not engine_path.is_symlink():
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"TensorRT engine file not found: '{engine_path.name}'.",
            )
        engine_bytes = read_engine_bytes_verified(engine_path)
        self.verify_bytes_before_deserialize(
            engine_bytes,
            signing_key=signing_key,
            require_signature=require_signature,
            expected_engine_sha256=expected_engine_sha256,
            expected_source_onnx_sha256=expected_source_onnx_sha256,
            current_tensorrt_version=current_tensorrt_version,
            current_compute_capability=current_compute_capability,
            expected_precision=expected_precision,
            expected_allow_tf32=expected_allow_tf32,
            expected_input_name=expected_input_name,
            expected_input_dtype=expected_input_dtype,
            expected_output_name=expected_output_name,
            expected_output_dtype=expected_output_dtype,
        )
        return engine_bytes
