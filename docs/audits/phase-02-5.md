# Phase 2.5 Audit — Numerical Correctness & Benchmark Validation

- **Date:** 2026-12-21
- **Policy Preserved:** Original strict `DEFAULT_TOLERANCES` in [correctness.py](../../benchmarks/correctness.py) untouched; all Phase 2 result directories preserved intact.
- **Diagnostic Policy Added:** `combined_v1` in [validation_audit.py](../../benchmarks/validation_audit.py) (`fp32`: `atol=1e-5, rtol=1.3e-6`; `fp16`: `atol=1e-2, rtol=1e-2`), cross-checked with `torch.testing.assert_close`.

## Reproducibility Verification Checklist

| Criterion | Status | Evidence |
| --- | --- | --- |
| Identical pretrained weights | **PASS** | `ResNet18_Weights.IMAGENET1K_V1` (`R18`); `ResNet50_Weights.IMAGENET1K_V2` (`R50-A/B/C`), cloned from CPU `state_dict` |
| Identical source inputs & seed | **PASS** | `generate_input_batch(..., seed=42)` NCHW FP32 CPU tensor shared across devices |
| `model.eval()` and `torch.inference_mode()` | **PASS** | Enforced in `runner.py` and `run_phase25_audit.py` |
| CUDA sync & timing boundaries | **PASS** | `torch.cuda.Event` pairs synced once post-loop (`model_only`); synchronized `perf_counter_ns()` (`end_to_end`) |
| Strict FP32 (`allow_tf32=False`) | **PASS** | `allow_tf32=False`, `cudnn.benchmark=False` recorded in all 4 `STANDARD` JSON files |
| FP16 input & model dtype | **PASS** | Cast identically via `.to(device="cuda", dtype=torch.float16)` |
| CPU thread configuration | **PASS** | `cpu_threads=8` (`interop=16`) recorded in all runs |
| Warm-up excluded & raw samples saved | **PASS** | `warmup=10` excluded; `len(raw_latencies_ms) == 150` verified for every completed `STANDARD` experiment |
| Throughput arithmetic verified | **PASS** | Recomputed vs recorded max delta: `0.0008 img/s` (`R18`), `0.0005` (`R50-A`), `0.0004` (`R50-C`) |
| GPU peak memory reset between configs | **PASS** | `torch.cuda.reset_peak_memory_stats()` invoked before measured region; `empty_cache()` only between configs |
| Sequential execution (no contention) | **PASS** | All runs and audit scripts executed strictly sequentially — zero concurrent benchmark processes |
| Machine config unchanged across runs | **PASS** | Driver `617.80`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600` identical across all runs |

## Key Numerical Findings

1. **FP16 strict `max_rel_error` failures (`6.49–46.60`)** are **100% caused by near-zero reference logits** (`|ref| < 1e-3`, only `0.037%–0.200%` of elements). In `[1, inf)`, median relative error is `0.00080–0.00102` and max relative error is `0.01036–0.01329`.
2. **ResNet-50 `bs=16/32` `cuda_fp32` strict failures** (`max_rel_error = 7.37e-2 / 8.04e-2`) are likewise caused by a single near-zero logit (`s=9, c=967`, `ref = -8.896e-6`, `abs_err = 6.56e-7–7.15e-7`); both pass `combined_v1` with `0` failing elements and `top5 = 1.0000`.
3. **One genuine `combined_v1` violation preserved honestly:** `resnet50 bs=32 cuda_fp16`, **`1 / 32,000` elements (`0.003125%`)**: sample `13`, class `591`, `ref = -0.030818`, `cand = -0.020447`, `abs_err = 0.010372` vs `allowed = 0.010308` (`excess_ratio = 1.00615`).
4. **ResNet-18 `bs=32` `cuda_fp32` Top-5 mismatch:** sample `18` had an **exact zero-margin CPU tie** (`cpu_rank5_rank6_margin = 0.000e+00`) between class `65` (`4.5987358`) and class `4` (`4.5987358`). CUDA returned `class 65 = 4.5987358` (`diff = 0.0`) and `class 4 = 4.5987377` (`diff = +1.907e-6`), swapping rank 5 and 6.

## Remaining Limitations

- Numerical checks verify consistency on synthetic inputs (`seed=42`), not dataset accuracy.
- Performance root-cause hypotheses (WSL2 launch overhead, Tensor Core utilization, compute/power saturation) still require `nsys`/`ncu` profiling in future phases.
- Single outlier tail latency observed on ResNet-50 `bs=32` `end_to_end` CUDA FP16 in Run C (`std=30.182 ms`, `p99=54.693 ms`, `tput=919.5` vs Run B's `1005.6 img/s` while medians matched: `31.790` vs `31.709 ms`).
