# Phase 6.5 Audit Report — Real-World Accuracy & Performance Evaluation

- **Status:** Complete (all 6 `FULL` 10,000-image configs, `SMOKE`, `QUICK`, CUDA runtime/HTTP parity, 14 PNG+SVG charts).
- **Branch:** `feat/accuracy-evaluation` (branched from `5456911`, tag `v0.4.0-deployments`).

## Verified Evidence

1. **Dataset integrity:** Official ImageNetV2 `MatchedFrequency` from Hugging Face `vaishaal/ImageNetV2` (`d626240be2538720e83103a0e1178d24aca8b12c`); local SHA-256 matched Git LFS OID bit-for-bit (`f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`); `10,000` images, `1,000` numeric classes (`0`–`999`), `10` images/class, `0` corrupted. Stored outside Git at `~/.cache/infergrid/datasets/imagenetv2/`.
2. **Preprocessing exactness:** Verified `ResNet18_Weights.IMAGENET1K_V1` uses `resize_size=256`, while `ResNet50_Weights.IMAGENET1K_V2` uses `resize_size=232`.
3. **Full matrix completed (60,000 real inferences, sequential, TF32 off):**
   - R18: CPU FP32 `57.28%`, CUDA FP32 `57.28%` (`100.00%` agree), CUDA FP16* `57.27%` (`99.81%` agree, `-0.010 pp`, `ECE=0.0667`, `33.24×` model-only speedup, `-44.3%` peak allocated VRAM vs CUDA FP32).
   - R50 V2: CPU FP32 `69.89%`, CUDA FP32 `69.89%` (`100.00%` agree), CUDA FP16* `69.94%` (`99.81%` agree, `+0.050 pp`, `ECE=0.3471`, `30.17×` model-only speedup, `-46.7%` peak allocated VRAM vs CUDA FP32).
4. **Runtime & HTTP parity (50 real ImageNetV2 images, ResNet-18 CUDA FP32):**
   - Direct PyTorch CPU ref: `64.00%` Top-1, `P50=25.10 ms`.
   - Isolated Worker (`RuntimeManager`, `normalize_input=False`): `64.00%`, `100.00%` agreement, `max_abs_err=1.91e-5`, `P50=9.42 ms`.
   - Authenticated HTTP API: `64.00%`, `100.00%` agreement, bit-identical error vs worker, `P50=196.34 ms` (JSON float-array overhead).
5. **Known limitations & open engineering notes:**
   - Torchvision's legacy `resnet18-f37072fd.pth` omits 20 BatchNorm `num_batches_tracked` buffers; InferGrid's strict state-dict loader properly rejects mismatches without silent fallback.
   - HTTP JSON encoding of `150,528` floats adds ~`187 ms` P50 overhead over worker IPC; binary/multipart payloads are deferred to future API optimization.
   - ImageNetV2 contains only 10 samples/class, limiting individual per-class precision estimates.
   - CUDA FP16 results remain research/diagnostic only and do not override Phase 2.5 production eligibility.
   - `evaluation/results/` holds raw run outputs locally and is excluded from Git; curated summaries and 28 chart files (`1.7 MB`) are committed under `docs/benchmarks/`.
   - Note: Hugging Face LFS metadata is repository-published rather than independently PGP-signed.
   - Note: `scikit-learn`/`scipy` were not added as dependencies; all metrics are pure NumPy and cross-checked against closed-form unit fixtures.
