# Phase 6.5 Audit Report — Real-World Accuracy & Performance Evaluation

- **Status:** Complete (all 6 `FULL` 10,000-image configs, `SMOKE`, `QUICK`, CUDA runtime/HTTP parity, 14 PNG+SVG charts, resume compatibility guard).
- **Branch:** `feat/accuracy-evaluation` (branched from `5456911`, tag `v0.4.0-deployments`).

## Verified Evidence

1. **Dataset integrity:** Official ImageNetV2 `MatchedFrequency` from Hugging Face `vaishaal/ImageNetV2` (`d626240be2538720e83103a0e1178d24aca8b12c`); local SHA-256 matched Git LFS OID bit-for-bit (`f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`); `10,000` images, `1,000` numeric classes (`0`–`999`), `10` images/class, `0` corrupted. Stored outside Git at `~/.cache/infergrid/datasets/imagenetv2/`.
2. **Preprocessing & pairing exactness:** Verified `ResNet18_Weights.IMAGENET1K_V1` uses `resize_size=256` and `ResNet50_Weights.IMAGENET1K_V2` uses `resize_size=232`. All 6 `FULL` runs processed exactly `10,000` unique samples (including final partial batch `bs=16`) with verified identical `sample_id` ordering, labels, `manifest_sha256`, `weight_sha256`, and preprocessing parameters within each architecture.
3. **Full matrix completed (60,000 real inferences, sequential, TF32 off, BS=32):**
   - R18: CPU FP32 `57.28%`, CUDA FP32 `57.28%` (`100.00%` agree, `18.83×` model-only P50 / `3.34×` pipeline throughput), CUDA FP16* `57.27%` (`99.81%` agree, `-0.010 pp`, `ECE=0.0667`, `33.24×` model-only P50 / `3.51×` pipeline throughput, `-44.3%` peak allocated VRAM vs CUDA FP32).
   - R50 V2: CPU FP32 `69.89%`, CUDA FP32 `69.89%` (`100.00%` agree, `29.26×` model-only P50 / `7.79×` pipeline throughput), CUDA FP16* `69.94%` (`99.81%` agree, observed `+0.050 pp` **statistically inconclusive**: exact McNemar `p=0.125`, bootstrap 95% CI `[+0.000, +0.100] pp`; `ECE=0.3471`, `30.17×` model-only P50 / `7.92×` pipeline throughput, `-46.7%` peak allocated VRAM vs CUDA FP32).
   - Mean stage share `(load + prep) / end_to_end_mean_ms`: R18 CUDA FP32 `84.5%`, R18 CUDA FP16 `89.0%`, R50 CUDA FP32 `74.0%`, R50 CUDA FP16 `74.5%`.
   - Observed calibration finding: R50 V2 shows underconfidence (`mean_conf=0.3521` vs `69.89%` accuracy, `ECE=0.3468`); label smoothing, MixUp, and CutMix are possible explanations, not experimentally proven causes here.
4. **Runtime & HTTP parity (50 real ImageNetV2 images, ResNet-18 CUDA FP32, BS=1):**
   - Direct PyTorch CPU ref: `64.00%` Top-1, `P50=25.10 ms`.
   - Isolated Worker (`RuntimeManager`, `normalize_input=False`): `64.00%`, `100.00%` agreement, `max_abs_err=1.91e-5`, `P50=9.42 ms`.
   - Authenticated HTTP API: `64.00%`, `100.00%` agreement, bit-identical error vs worker, `P50=196.34 ms` (`186.92 ms` total observed P50 overhead over worker IPC; individual components not yet separately profiled).
5. **Resume integrity guard:** Added `_validate_resume_compatibility()` in `evaluation/runner.py` rejecting resume on mismatched `configuration.json`, `manifest.json` (`manifest_sha256`), or `preprocessing.json` (`weight_sha256`, resize/crop/mean/std/interp).
6. **Known limitations & open engineering notes:**
   - Torchvision's legacy `resnet18-f37072fd.pth` omits 20 BatchNorm `num_batches_tracked` buffers; InferGrid's strict state-dict loader properly rejects mismatches without silent fallback.
   - Authenticated HTTP latency includes `186.92 ms` total observed P50 overhead vs. worker IPC without per-component breakdown (auth, rate limit, DB/routing, JSON serialization).
   - ImageNetV2 contains only 10 samples/class, limiting individual per-class precision estimates.
   - CUDA FP16 results remain research/diagnostic only and do not override Phase 2.5 production eligibility.
   - `evaluation/results/` holds raw run outputs locally and is excluded from Git; curated summaries and 28 chart files (`1.7 MB`) are committed under `docs/benchmarks/`.
   - Hugging Face LFS metadata is repository-published rather than independently PGP-signed.
   - `scikit-learn`/`scipy` were not added as dependencies; all metrics are pure NumPy and cross-checked against closed-form unit fixtures.
