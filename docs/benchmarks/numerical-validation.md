# InferGrid Numerical Validation Methodology

## Dual-Policy Design (No Silent Overrides)

InferGrid maintains **two separate, non-overwriting numerical validation policies** evaluated against the CPU FP32 reference (`model.eval()`, `torch.inference_mode()`, `allow_tf32=False`, `cudnn.benchmark=False`, fixed seed `42`):

### 1. Original Strict Policy (`benchmarks/correctness.py` — preserved untouched)

| Precision | Max Abs | Mean Abs | Max Rel (`eps=1e-6`) | Min Cosine Sim | Min Top-1 | Min Top-5 |
| --- | --- | --- | --- | --- | --- | --- |
| `cuda_fp32` vs `cpu_fp32` | `1e-4` | `1e-5` | `1e-2` | `0.99999` | `1.00` | `1.00` |
| `cuda_fp16` vs `cpu_fp32` | `5e-2` | `5e-3` | `1e-1` | `0.99900` | `0.95` | `0.90` |

**Known limitation:** Standalone `max_rel_error = max(|cand - ref| / max(|ref|, 1e-6))` amplifies tiny rounding differences whenever an unnormalized logit crosses near zero (`|ref| < 1e-2`). Similarly, exact `top5_overlap = 1.0` fails when two logits are tied to float32 rounding precision.

### 2. Versioned Diagnostic Policy (`combined_v1` in `benchmarks/validation_audit.py`)

Uses the standard element-wise combined tolerance condition (cross-checked directly against `torch.testing.assert_close`):

$$\lvert \text{actual} - \text{reference} \rvert \le \text{atol} + \text{rtol} \cdot \lvert \text{reference} \rvert$$

| Precision | `atol` | `rtol` | Independent Justification (pre-declared, not tuned to data) |
| --- | --- | --- | --- |
| `cuda_fp32` vs `cpu_fp32` | `1e-5` | `1.3e-6` | Exact PyTorch canonical default for `torch.float32` in `torch.testing.assert_close`. |
| `cuda_fp16` vs `cpu_fp32` | `1e-2` | `1e-2` | IEEE-754 binary16 machine epsilon is $2^{-10} \approx 9.77\times10^{-4}$; `1e-2` (~10× single-op epsilon) bounds forward rounding accumulation across 18–50 residual layers. |

## Required Reporting Fields

Every dual-policy audit records both verdicts side by side, plus:
- Exact failing element count and percentage (`failing_elements / total_elements`)
- Failing sample indices and top worst violating elements (index, `ref`, `cand`, `abs_err`, `rel_err`, `allowed_err`, `excess_ratio`)
- Error magnitude histograms across 7 `|reference|` buckets (`[0, 1e-6)` through `[1, inf)`)
- Median, P90, P95, P99, and P99.9 absolute and relative error percentiles
- RMSE, normalized L2 error (`||cand - ref||_2 / max(||ref||_2, 1e-6)`), cosine similarity, Top-1 agreement, Top-5 overlap
- NaN and Inf counts (always treated as failures)

## Scope Note

All numerical checks operate on **seeded synthetic NCHW inputs** (`seed=42`). They verify **numerical equivalence/stability** between execution backends and precisions — **not** classification accuracy on a labeled dataset such as ImageNet.
