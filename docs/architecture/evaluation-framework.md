# Evaluation Framework Architecture

## 1. Purpose & Separation of Concerns

InferGrid's `evaluation/` package provides reproducible, labeled-dataset evaluation for:
- Real-world classification accuracy (Top-1, Top-5, precision, recall, F1, balanced accuracy).
- Accuracy preservation vs. a paired reference (percentage-point deltas, flips, agreement).
- Statistical uncertainty (95% Wilson CI, paired stratified bootstrap, McNemar test).
- Confidence calibration (NLL, ECE, Brier score, reliability diagrams).
- End-to-end vs. model-only performance and efficiency (throughput, correct predictions/sec, VRAM).

**Architectural boundary:** `engine/` never imports `evaluation/`. The production inference worker remains lean and free of dataset, PIL, or matplotlib dependencies.

## 2. Package Layout

```text
evaluation/
  contracts.py           # Immutable dataclasses & enums (no arbitrary composite score)
  config.py              # Versioned threshold policy (accuracy_eval_v1) & HF dataset metadata
  scorecard.py           # Unmerged category scorecard interface for future dashboards
  datasets/
    base.py              # Numeric label validation, manifest hashing, deterministic sampling
    imagenet_v2.py       # Official HF resumable download, LFS SHA-256 verify, safe tar extract
    fixtures.py          # Synthetic on-disk CI fixtures (never used for real accuracy claims)
  metrics/
    classification.py    # Streaming confusion matrix & multiclass metrics (mergesort ties)
    agreement.py         # Paired ID alignment, C->I / I->C / I->I' breakdown, logit errors
    statistics.py        # Wilson CI, stratified paired bootstrap, exact/chi2 McNemar
    calibration.py       # FP64 stable softmax/log-softmax, NLL, ECE, Brier score
    efficiency.py        # P50/P95/P99 latency, throughput, speedup, VRAM reduction
  adapters/
    base.py              # Backend-neutral EvaluationBackendAdapter ABC
    pytorch.py           # Direct PyTorch evaluator reusing benchmarks.models.build_model
    runtime.py           # Isolated RuntimeManager adapter (normalize_input=False guard)
  runner.py              # Streaming runner with checkpoint.jsonl resume & immutable run dirs
  reporting.py           # Evidence-based Markdown summary report generator
  visualization.py       # 14 publication-quality PNG & SVG charts
  cli.py                 # CLI: download | run | charts
```

## 3. Future Backend Extension Points

Future backends implement `EvaluationBackendAdapter`:
- **ONNX Runtime** (`onnxruntime` / `onnxruntime-gpu`)
- **TensorRT** (FP32 / FP16 / INT8 engines)
- **Quantized inference** (PTQ / QAT)
- **Custom CUDA preprocessing** (measuring elimination of CPU PIL decode/resize bottleneck)

Datasets, metrics, statistical tests, reporting, and charting require **zero modifications** when new backends are added.

## 4. Eligibility Separation

Phase 6.5 enforces a strict policy wall:
- **Numerical Eligibility (`engine/runtime/precision.py`, Phase 2.5):** Authoritative gate for production `STANDARD` deployment.
- **Accuracy Evaluation (`accuracy_eval_v1`, Phase 6.5):** Research and diagnostic quality comparison. Passing classification accuracy NEVER promotes a configuration that failed Phase 2.5 numerical validation.

## 5. Immutable Experiment Records

Every run writes a non-overwriting directory under `evaluation/results/<run_id>/` (excluded from Git):
- `manifest.json`, `configuration.json`, `preprocessing.json`, `hardware.json`
- `metrics.json`, `predictions.csv`, `per_class_metrics.csv`, `confusion_matrix.npz`
- `comparison.json` (when paired against a reference run)
- `scorecard.json`, `report.md`, `checkpoint.jsonl`
