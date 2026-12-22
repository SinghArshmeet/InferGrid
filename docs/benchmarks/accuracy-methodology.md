# Real-World Accuracy & Efficiency Methodology

## 1. Dataset Provenance

- **Primary dataset:** ImageNetV2 — `MatchedFrequency` (10,000 images, 1,000 classes, 10/class).
- **Official source:** Hugging Face `vaishaal/ImageNetV2` (recommended by `modestyachts/ImageNetV2`), revision `d626240be2538720e83103a0e1178d24aca8b12c`.
- **Archive integrity:** Local SHA-256 verified bit-for-bit against the Hugging Face Git LFS `oid` (`f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`). Note that Hugging Face LFS metadata is repository-published rather than independently PGP-signed.
- **Format note:** Although named `imagenetv2-matched-frequency.tar.gz`, the official archive is an uncompressed POSIX tar stream; `extract_tar_safely()` opens with `mode="r:*"` while blocking absolute paths, `..` traversal, symlinks, hardlinks, and device nodes.
- **License note:** Code is MIT-licensed; images originate from Flickr under individual creator licenses for non-commercial research use comparable to ImageNet guidelines. Datasets remain strictly outside Git (`~/.cache/infergrid/datasets/imagenetv2/`).

## 2. Label Mapping & Preprocessing Integrity

- Directory names (`"0"` … `"999"`) are parsed strictly as integers (`int(name)`) and verified contiguous across `[0, 999]`, preventing the lexicographic sorting bug (`"10"` before `"2"`).
- Official `torchvision` weight enums and exact preprocessing transforms are extracted directly from the weight object:
  - **`ResNet18_Weights.IMAGENET1K_V1`:** `resize_size=[256]`, `crop_size=[224]`, `BILINEAR`, RGB, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
  - **`ResNet50_Weights.IMAGENET1K_V2`:** `resize_size=[232]`, `crop_size=[224]`, `BILINEAR`, RGB, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- When evaluating through InferGrid's isolated worker runtime, `normalize_input=False` is mandatory whenever the evaluation adapter applies official transforms, preventing silent duplicate normalization.

## 3. Evaluation Profiles

| Profile | Sample Count | Sampling Strategy | Purpose |
| --- | ---: | --- | --- |
| `SMOKE` | 100 | 1 deterministic sample across 100 evenly spaced classes | Sanity-check label mapping & preprocessing |
| `QUICK` | 1,000 | 1 deterministic sample per class | Fast paired screening across all 6 configs |
| `FULL` | 10,000 | Complete MatchedFrequency set | Reference accuracy, calibration & statistical power |

## 4. Metric Definitions & Edge-Case Policies

- **Tie-breaking:** Negated FP64 logits sorted with stable `mergesort` guarantee lowest-class-index deterministic ties.
- **Zero division:** `zero_as_0.0` (classes with zero support or zero predictions contribute `0.0` instead of `NaN`).
- **Absent classes in macro averages:** Default `include_absent_in_macro=False` averages macro P/R/F1 over classes with ground-truth support and records both `num_classes_present` and `num_classes_total`.
- **Calibration:** Softmax and log-softmax computed in FP64 with max-shift subtraction to prevent overflow/underflow; 15 equal-width Top-1 confidence bins `[0, 1/15], ..., (14/15, 1]`.
- **Numerical safety:** Any `NaN` or `Inf` in logits raises `ValueError` immediately.

## 5. Statistical Validity & Caveats

- **95% Wilson CI** quantifies uncertainty in measured Top-1 and Top-5 accuracy without normal-approximation boundary violations.
- **Paired stratified bootstrap CI** (1,000 iterations, fixed seed `42`) preserves the balanced per-class design of ImageNetV2 MatchedFrequency (10/class) while capturing paired prediction correlation.
- **McNemar's test** uses exact two-sided binomial p-values when discordant pairs `b + c < 25` and Edwards' continuity-corrected chi-square otherwise.
- **Important limitations:**
  1. Failure to reject McNemar's null hypothesis does **not** prove formal equivalence or non-inferiority.
  2. With only 10 samples per class on `FULL` (1/class on `QUICK`), individual per-class accuracy has wide confidence intervals; avoid strong per-class claims.
  3. ImageNetV2 exhibits known distribution shift relative to ImageNet-1K validation (typically ~10–12 pp lower Top-1 across standard CNNs).

## 6. Provisional Quality Policy (`accuracy_eval_v1`)

| Threshold | Provisional Limit |
| --- | --- |
| Max Top-1 degradation | `<= 1.0 pp` |
| Max Top-5 degradation | `<= 0.5 pp` |
| Min Top-1 prediction agreement | `>= 99.0%` |
| Min samples for PASS/FAIL verdict | `100` (otherwise `INCONCLUSIVE`) |

Thresholds are versioned, fixed prior to running experiments, and never auto-tuned. They remain strictly separate from InferGrid's production deployment precision policy.

## 7. Performance Measurement Boundaries

- CPU and GPU runs execute **sequentially**, never concurrently.
- Downloads and model loading are excluded from steady-state throughput.
- Warmup batches execute before timing starts.
- GPU `model_only_ms` measures device-resident forward execution via `torch.cuda.Event` (H2D and D2H reported separately); `end_to_end_ms` includes disk image decoding, PIL RGB conversion, official preprocessing, H2D, forward pass, and D2H.
- Direct synthetic benchmark latency (Phase 2) is **not** directly comparable to real image pipeline latency because CPU image decoding and preprocessing dominate GPU inference on an RTX 4060.
