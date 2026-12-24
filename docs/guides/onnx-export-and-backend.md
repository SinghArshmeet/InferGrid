# ONNX Model Export & Backend Integration Guide

## 1. Exporting Approved Models

Generated `.onnx` binaries stay strictly outside Git under `artifacts/onnx/` (gitignored).

```bash
PYTHONPATH=. uv run --group gpu python -u scripts/export_phase9_onnx.py
```

Outputs:
- `artifacts/onnx/tiny_conv_fp32.onnx` (`0.01 MiB`, `opset=18`, `7` nodes, `['batch', 3, 16, 16]` → `['batch', 10]`)
- `artifacts/onnx/resnet18_fp32.onnx` (`44.59 MiB`, `opset=18`, `49` nodes, `['batch', 3, 224, 224]` → `['batch', 1000]`, exact `IMAGENET1K_V1` weights)
- `artifacts/onnx/resnet50_fp32.onnx` (`97.42 MiB`, `opset=18`, `122` nodes, `['batch', 3, 224, 224]` → `['batch', 1000]`, exact `IMAGENET1K_V2` weights)
- Matching `.manifest.json` sidecars recording source weight SHA-256, exported artifact SHA-256, opset, exporter version, dtypes, dynamic axes, node count, export duration, and UTC timestamp.

## 2. Dependency Groups (No Co-Installation)

| Group | Packages Added | Notes |
|---|---|---|
| `cpu` | `onnx>=1.20.0`, `onnxruntime>=1.24.0`, `onnxscript>=0.5.0` | Used in CPU-only CI; runs real `CPUExecutionProvider` tests |
| `gpu` | `onnx>=1.20.0`, `onnxruntime-gpu>=1.24.0`, `onnxscript>=0.5.0`, `nvidia-curand>=10.0.0` | Matches PyTorch `2.15.0+cu132` / CUDA 13.2 / cuDNN 9.26.0 |

`cpu` and `gpu` remain mutually exclusive in `pyproject.toml` (`[tool.uv] conflicts`), preventing conflicting `onnxruntime` wheels in the same environment.

## 3. Running ONNX Models Through InferGrid

- **Engine/Worker (`ModelSpec`):** Set `backend=BackendType.ONNXRUNTIME`, `artifact_path=...`, `artifact_sha256=...`, optional `onnx_graph_opt_level` (`disabled|basic|extended|all`), optional `onnx_enable_io_binding` (`True|False` on CUDA), and optional `onnx_cudnn_conv_algo_search` (`EXHAUSTIVE` default, `HEURISTIC`, or `DEFAULT`).
- **ResNet-50 CUDA FP32 Eligibility:** Under default `EXHAUSTIVE` (and `HEURISTIC`) with strict `use_tf32=0`, cuDNN 9.26 frontend fails plan selection at `BS=1, 2` (`combined_v1` `FAIL`; diagnostic-only). Opt into `onnx_cudnn_conv_algo_search="DEFAULT"` if strict FP32 `combined_v1` parity at `BS=1, 2` is required (adds ~9–64% latency overhead via ORT Conv fallback kernels).
- **Registry/Deployment & HTTP:** Upload the `.onnx` artifact with `artifact_format=ArtifactFormat.ONNX` and record matching validation evidence with `backend="onnxruntime"`, `backend_version="1.32.0"`, and canonical execution-config `input_signature` from `format_execution_config_signature()` (e.g., `(-1,3,224,224):float32|tf32=0|opt=all|algo=EXHAUSTIVE|iobind=0`). Legacy ORT records lacking config identity fail closed under `STANDARD` mode; PyTorch signatures are unchanged. `DeploymentService`, `DeploymentController`, `backend/services/startup.py`, and both `/api/v1/inference/{model_id}` and `/binary` resolve the backend, version, and execution-config signature automatically.
- **Mixed-Format Versions:** If one model version stores both a `.pth` state dict and an `.onnx` graph, callers must pass explicit `artifact_id`, `artifact_sha256`, or `artifact_format` — InferGrid never picks arbitrarily.
