"""Reproducible PyTorch -> ONNX export pipeline for approved InferGrid architectures."""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.backends.pytorch import SUPPORTED_ARCHITECTURES, _instantiate_architecture
from engine.onnx.validation import inspect_and_validate_onnx_artifact
from engine.runtime.exceptions import EngineError, EngineErrorCode


@dataclass(frozen=True)
class ExportManifest:
    """Immutable provenance manifest generated alongside an exported ONNX artifact."""

    architecture: str
    weights_id: str
    pretrained_loaded: bool
    source_weight_sha256: str
    artifact_path: str
    artifact_sha256: str
    artifact_size_bytes: int
    opset_version: int
    exporter: str
    exporter_version: str
    torch_version: str
    onnx_version: str
    input_name: str
    input_shape: list[int | str]
    input_dtype: str
    output_name: str
    output_shape: list[int | str]
    output_dtype: str
    dynamic_axes: dict[str, dict[int, str]]
    node_count: int
    export_duration_s: float
    exported_at_utc: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_input_shape(architecture: str) -> tuple[int, int, int, int]:
    if architecture == "tiny_conv":
        return (1, 3, 16, 16)
    return (1, 3, 224, 224)


def _hash_state_dict(model: Any) -> str:
    """Compute a deterministic SHA-256 digest over model parameter/buffer values."""
    import torch

    buf = io.BytesIO()
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(state, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def export_pytorch_model_to_onnx(
    architecture: str,
    output_path: str | Path,
    *,
    use_pretrained: bool = True,
    seed: int = 42,
    opset_version: int = 18,
    input_shape: tuple[int, int, int, int] | None = None,
    manifest_path: str | Path | None = None,
    write_manifest: bool = True,
) -> ExportManifest:
    """Export an approved PyTorch model in eval mode with dynamic batch axis to ONNX.

    Validates the generated graph with ``onnx.checker``, infers output shapes,
    checks external-data safety, and records full provenance.
    """
    import torch

    import onnx

    arch = architecture.lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Unsupported architecture '{architecture}' for ONNX export. "
            f"Allowed: {sorted(SUPPORTED_ARCHITECTURES)}.",
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eff_shape = input_shape if input_shape is not None else _default_input_shape(arch)

    model, weights_id, pretrained_loaded = _instantiate_architecture(
        arch, use_pretrained=use_pretrained, seed=seed
    )
    model.eval()
    model = model.to(device="cpu", dtype=torch.float32)

    source_weight_sha = _hash_state_dict(model)
    gen = torch.Generator().manual_seed(seed)
    dummy = torch.randn(eff_shape, generator=gen, dtype=torch.float32)
    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}

    t0 = time.perf_counter()
    try:
        # Try torch.onnx.export with legacy TorchScript tracer if dynamo hits dynamic-axis
        # constraints, or dynamo=False explicitly for maximum deterministic compatibility.
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
            dynamo=False,
        )
        exporter = "torch.onnx.export(dynamo=False)"
    except TypeError:
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
        )
        exporter = "torch.onnx.export"
    except Exception as exc:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"ONNX export failed for '{arch}': {exc}",
        ) from exc

    # Run shape inference on single-file models to guarantee complete static/dynamic metadata.
    try:
        proto = onnx.load(str(out_path), load_external_data=False)
        inferred = onnx.shape_inference.infer_shapes(proto)
        onnx.save(inferred, str(out_path))
    except Exception as exc:
        # Preserve exported graph if shape inference raises on non-critical nodes;
        # inspect_and_validate_onnx_artifact below still validates via onnx.checker.
        _ = exc

    duration_s = round(time.perf_counter() - t0, 4)
    inspection = inspect_and_validate_onnx_artifact(out_path, run_checker=True)

    in_info = inspection.inputs[0]
    out_info = inspection.outputs[0]
    manifest = ExportManifest(
        architecture=arch,
        weights_id=weights_id,
        pretrained_loaded=pretrained_loaded,
        source_weight_sha256=source_weight_sha,
        artifact_path=str(out_path),
        artifact_sha256=inspection.sha256,
        artifact_size_bytes=inspection.size_bytes,
        opset_version=inspection.opset_version,
        exporter=exporter,
        exporter_version=str(torch.__version__),
        torch_version=str(torch.__version__),
        onnx_version=str(onnx.__version__),
        input_name=in_info.name,
        input_shape=list(in_info.shape),
        input_dtype=in_info.dtype,
        output_name=out_info.name,
        output_shape=list(out_info.shape),
        output_dtype=out_info.dtype,
        dynamic_axes=dynamic_axes,
        node_count=inspection.node_count,
        export_duration_s=duration_s,
        exported_at_utc=datetime.now(tz=UTC).isoformat(),
        seed=seed,
    )

    if write_manifest:
        m_path = (
            Path(manifest_path)
            if manifest_path is not None
            else out_path.with_suffix(".manifest.json")
        )
        m_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

    return manifest
