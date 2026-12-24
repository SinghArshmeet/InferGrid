"""Structural validation, provenance inspection, and safe external-data boundary checks."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from engine.runtime.exceptions import EngineError, EngineErrorCode

_SUPPORTED_ONNX_ELEM_TYPES: dict[int, str] = {
    1: "float32",
    10: "float16",
}


@dataclass(frozen=True)
class OnnxTensorInfo:
    """Validated tensor metadata extracted from an ONNX graph value info."""

    name: str
    shape: tuple[int | str, ...]
    dtype: str


@dataclass(frozen=True)
class OnnxArtifactInspection:
    """Immutable metadata returned after validating an ONNX artifact file."""

    path: str
    sha256: str
    size_bytes: int
    opset_version: int
    ir_version: int
    producer_name: str
    producer_version: str
    inputs: tuple[OnnxTensorInfo, ...]
    outputs: tuple[OnnxTensorInfo, ...]
    node_count: int
    external_data_files: tuple[str, ...]
    has_custom_domains: bool


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_value_info(value_info: Any) -> OnnxTensorInfo:
    tt = value_info.type.tensor_type
    elem_type = int(tt.elem_type)
    dtype_str = _SUPPORTED_ONNX_ELEM_TYPES.get(elem_type, f"onnx_type_{elem_type}")
    dims: list[int | str] = []
    for dim in tt.shape.dim:
        if dim.HasField("dim_value") and int(dim.dim_value) > 0:
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append(-1)
    return OnnxTensorInfo(name=str(value_info.name), shape=tuple(dims), dtype=dtype_str)


def validate_external_data_safety(model_proto: Any, artifact_path: Path) -> tuple[str, ...]:
    """Ensure any ONNX external-data tensor references stay strictly within artifact directory.

    Rejects:
    - absolute paths
    - parent directory traversal (``..``)
    - missing referenced files
    - symlinks escaping the artifact parent directory
    """
    import onnx

    base_dir = artifact_path.resolve().parent
    external_files: list[str] = []
    seen: set[str] = set()

    for initializer in model_proto.graph.initializer:
        if initializer.data_location != onnx.TensorProto.EXTERNAL:
            continue
        loc: str | None = None
        for entry in initializer.external_data:
            if entry.key == "location":
                loc = str(entry.value)
                break
        if not loc or not loc.strip():
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "ONNX external-data initializer is missing a location reference.",
            )
        normalized = loc.replace("\\", "/")
        posix = PurePosixPath(normalized)
        if posix.is_absolute() or ".." in posix.parts or normalized.startswith("~"):
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Unsafe ONNX external-data reference rejected: '{loc}'.",
            )
        candidate = base_dir.joinpath(*posix.parts)
        if candidate.is_symlink():
            resolved = candidate.resolve()
            if base_dir not in resolved.parents:
                raise EngineError(
                    EngineErrorCode.INVALID_INPUT,
                    f"ONNX external-data symlink escapes artifact directory: '{loc}'.",
                )
        resolved = candidate.resolve()
        if base_dir not in resolved.parents or not resolved.is_file():
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Referenced ONNX external-data file is missing or invalid: '{loc}'.",
            )
        if normalized not in seen:
            seen.add(normalized)
            external_files.append(normalized)

    return tuple(sorted(external_files))


def inspect_and_validate_onnx_artifact(
    artifact_path: str | Path,
    *,
    expected_sha256: str | None = None,
    run_checker: bool = True,
    allow_custom_domains: bool = False,
) -> OnnxArtifactInspection:
    """Verify file integrity, external-data safety, ONNX checker, and graph metadata."""
    import onnx

    resolved = Path(artifact_path)
    if not resolved.is_file():
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "ONNX artifact file is missing or not a regular file.",
        )

    actual_sha = compute_sha256(resolved)
    if expected_sha256 is not None and not hmac.compare_digest(
        actual_sha.lower(), expected_sha256.strip().lower()
    ):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "ONNX artifact failed SHA-256 integrity verification.",
        )

    try:
        # Load header/graph without loading external data into RAM before safety validation.
        model_proto = onnx.load(str(resolved), load_external_data=False)
    except Exception as exc:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Malformed or unreadable ONNX artifact: {exc}",
        ) from exc

    external_files = validate_external_data_safety(model_proto, resolved)

    # Disallow untrusted custom operator domains by default.
    has_custom_domains = False
    opset_version = 0
    for opset in model_proto.opset_import:
        domain = str(opset.domain or "")
        if domain in {"", "ai.onnx"}:
            opset_version = max(opset_version, int(opset.version))
        elif domain == "ai.onnx.ml":
            continue
        else:
            has_custom_domains = True

    if has_custom_domains and not allow_custom_domains:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "ONNX artifact references untrusted custom operator domain(s); rejected by policy.",
        )

    if run_checker:
        try:
            if external_files:
                onnx.checker.check_model(str(resolved))
            else:
                onnx.checker.check_model(model_proto)
        except Exception as exc:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"ONNX graph validation failed: {exc}",
            ) from exc

    # Filter out initializers that some older exporters duplicate in graph.input.
    init_names = {str(i.name) for i in model_proto.graph.initializer}
    inputs = tuple(
        _extract_value_info(vi) for vi in model_proto.graph.input if str(vi.name) not in init_names
    )
    outputs = tuple(_extract_value_info(vi) for vi in model_proto.graph.output)
    if not inputs or not outputs:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "ONNX graph must declare at least one input and one output tensor.",
        )

    return OnnxArtifactInspection(
        path=str(resolved),
        sha256=actual_sha,
        size_bytes=resolved.stat().st_size,
        opset_version=opset_version,
        ir_version=int(model_proto.ir_version),
        producer_name=str(model_proto.producer_name or ""),
        producer_version=str(model_proto.producer_version or ""),
        inputs=inputs,
        outputs=outputs,
        node_count=len(model_proto.graph.node),
        external_data_files=external_files,
        has_custom_domains=has_custom_domains,
    )
