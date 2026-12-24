"""Export tiny_conv, ResNet-18, and ResNet-50 to ONNX with provenance manifests.

Outputs stay strictly outside Git under ``artifacts/onnx/``.
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.onnx import export_pytorch_model_to_onnx

OUT_DIR = Path("artifacts/onnx")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = (
        ("tiny_conv", False, 42, (1, 3, 16, 16)),
        ("resnet18", True, 42, (1, 3, 224, 224)),
        ("resnet50", True, 42, (1, 3, 224, 224)),
    )
    manifests = []
    for arch, use_pretrained, seed, shape in jobs:
        onnx_path = OUT_DIR / f"{arch}_fp32.onnx"
        print(f"Exporting {arch} (pretrained={use_pretrained}) -> {onnx_path} ...", flush=True)
        m = export_pytorch_model_to_onnx(
            arch,
            onnx_path,
            use_pretrained=use_pretrained,
            seed=seed,
            opset_version=18,
            input_shape=shape,
        )
        manifests.append(m.to_dict())
        print(
            f"  OK sha256={m.artifact_sha256[:12]}... "
            f"size={m.artifact_size_bytes / 1048576:.2f} MiB "
            f"opset={m.opset_version} nodes={m.node_count} in={m.input_shape} out={m.output_shape} "
            f"dur={m.export_duration_s:.2f}s",
            flush=True,
        )
    summary_path = OUT_DIR / "export_summary.json"
    summary_path.write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
