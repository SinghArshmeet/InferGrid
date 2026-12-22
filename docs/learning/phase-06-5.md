# Phase 6.5 Learning Guide — Real-World Accuracy Evaluation

This guide explains every ML evaluation concept implemented in Phase 6.5 using **real numbers measured on our RTX 4060 Laptop GPU**.

## 1. Classification Metrics (Worked Example: ResNet-18 vs ResNet-50 on ImageNetV2)

- **Top-1 accuracy:** fraction of images where the single highest logit matches the true class (`5,728 / 10,000 = 57.28%` for ResNet-18; `6,989 / 10,000 = 69.89%` for ResNet-50 V2).
- **Top-5 accuracy:** fraction where the true class appears in the top 5 logits (`79.89%` vs `88.86%`).
- **Confusion matrix (`C × C`):** entry `(true, pred)` counts predictions. Its diagonal holds correct predictions (`TP`).
- **Precision vs. Recall vs. F1:**
  - Precision = `TP / (TP + FP)` ("when the model predicts class *c*, how often is it right?").
  - Recall = `TP / (TP + FN)` ("of all true class *c* images, how many did it catch?").
  - F1 = harmonic mean `2 · P · R / (P + R)`.
- **Micro vs. Macro vs. Weighted averaging:**
  - *Micro* pools all `TP`/`FP`/`FN` globally (equals Top-1 accuracy for single-label multiclass).
  - *Macro* averages equally across classes (`0.5681` F1 for R18; `0.6952` for R50).
  - *Weighted* weights by class support — identical to macro on ImageNetV2 `FULL` because every class has exactly 10 images.

## 2. Numerical Agreement vs. Classification Accuracy

Phase 2.5 checked whether FP16 logits stayed close to FP32 logits element-by-element — even near zero where relative error blows up! Phase 6.5 asks a *different* question: **did optimization change actual class decisions on real labeled photos?**

On ResNet-50 CUDA FP16 (`10,000` real images):
- Max absolute logit error was `0.1144` (would fail a strict element-wise check!).
- Yet **Top-1 prediction agreement was `99.81%`** (`9,981 / 10,000` identical predictions), with an observed `+0.050 pp` Top-1 difference (`1 C→I`, `6 I→C`, `12 I→I'`) that is **statistically inconclusive** (exact McNemar `p=0.125`, paired bootstrap 95% CI `[+0.000, +0.100] pp`).
- **Key rule:** We still keep Phase 2.5 numerical policy separate from Phase 6.5 diagnostic accuracy so research findings never bypass production safety gates.

## 3. Confidence Calibration (Surprise Discovery!)

- **Expected Calibration Error (ECE):** weighted gap between predicted confidence and empirical accuracy across bins.
- **Negative Log-Likelihood (NLL):** penalizes confident wrong predictions severely.
- **Multiclass Brier Score:** mean squared error between probability vector and one-hot label.

Look at our **real measured surprise**:
- ResNet-18 (`IMAGENET1K_V1`): accuracy `57.28%`, mean confidence **`63.93%`**, **ECE = `0.0665`**.
- ResNet-50 (`IMAGENET1K_V2`): accuracy `69.89%`, mean confidence **`35.21%`**, **ECE = `0.3468`**!

Why is ResNet-50 V2 *more accurate* by **+12.61 pp** yet **5× worse ECE**? That is an **observed finding** in this evaluation; modern regularization choices used in `V2` training recipes (such as label smoothing, MixUp, and CutMix) are *possible explanations*, not experimentally proven causes here. Temperature scaling can calibrate probabilities post-hoc without changing Top-1 accuracy.

## 4. Statistical Uncertainty

- **95% Wilson CI:** avoids broken normal-approximation bounds near 0% or 100%. For R18 (`5,728/10,000`), `[56.31%, 58.25%]` (~±0.97 pp).
- **Paired stratified bootstrap:** resamples *paired* `(ref_correct, cand_correct)` outcomes within each class (1,000 replicates, fixed seed). Because both models see the *same* images, variance cancels out — giving a razor-tight `[-0.070 pp, +0.050 pp]` 95% CI for R18 FP16 vs FP32!
- **McNemar's test:** looks only at discordant pairs `b` (ref right, cand wrong) and `c` (ref wrong, cand right). For R18 FP16, `b=5, c=4` → exact binomial `p = 1.0`. Remember: a non-significant p-value does **not** prove formal equivalence — it shows no strong evidence of net flip bias at this sample size.

## 5. Distribution Shift & Bottlenecks

- **ImageNetV2 shift:** Standard CNNs typically drop ~10–12 pp Top-1 moving from ImageNet-1K val to ImageNetV2 MatchedFrequency (ours: R18 `57.28%` vs ~69.8% on ILSVRC val; R50 V2 `69.89%` vs ~80.9% on ILSVRC val).
- **End-to-end bottleneck (Amdahl's Law in action):** Using matched **per-batch means**, ResNet-18 CUDA FP16 spends `24.1 ms/batch` in forward execution vs. `235.0 ms/batch` in disk load + CPU PIL preprocessing (**`89.0%` of mean batch latency**; `84.5%` for ResNet-18 CUDA FP32). On ResNet-50, load + preprocessing account for **`74.0%`** (FP32) and **`74.5%`** (FP16) of mean batch latency. Optimizing GPU kernels alone yields much smaller pipeline throughput gains (`3.51×` on R18 FP16 vs. `33.24×` model-only P50 speedup) until data loading/preprocessing moves to batched pipelines or CUDA!

## 6. Quick Interview Q&A

1. **Why use `mergesort` for Top-K?** Standard quicksort isn't stable; equal logits could flip class indices across runs/hardware. Negating logits + stable `mergesort` breaks ties deterministically by lowest class index.
2. **Why parse ImageNetV2 directory names as integers?** Lexicographic sorting puts `"10"` and `"100"` before `"2"`, silently scrambling every label and cratering Top-1 to ~0.1%.
3. **Why did R50 FP16 match R50 FP32's end-to-end throughput (~100 img/s)?** Using matched per-batch means, CPU image loading and preprocessing (`~228 ms/batch`, `74.5%` of mean E2E) dominate GPU compute (`73.5 ms/batch`), capping total pipeline throughput.
4. **Does code coverage tell you model accuracy?** No! Code coverage measures executed Python branches during tests; model accuracy measures correct predictions on real labeled data.
5. **Can a model be more accurate *and* worse calibrated?** Yes — our own ResNet-50 V2 run (`69.89%` Top-1, `0.3468` ECE) vs ResNet-18 V1 (`57.28%` Top-1, `0.0665` ECE) proves it directly!
