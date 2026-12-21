# Phase 2.5 Learning Guide — Floating-Point Precision & Numerical Validation

This guide explains why the Phase 2 numerical checks behaved the way they did, using **real numbers** measured on the RTX 4060 Laptop GPU.

## 1. Floating-Point Representation (IEEE-754)

Computers approximate real numbers as $x = (-1)^s \cdot m \cdot 2^e$:
- **FP32 (`binary32`):** 1 sign bit, 8 exponent bits, 23 mantissa bits → machine epsilon $\varepsilon_{\text{fp32}} = 2^{-23} \approx 1.19\times 10^{-7}$ (~7 decimal digits).
- **FP16 (`binary16`):** 1 sign bit, 5 exponent bits, 10 mantissa bits → machine epsilon $\varepsilon_{\text{fp16}} = 2^{-10} \approx 9.77\times 10^{-4}$ (~3 decimal digits), max finite value `65504`.

Because FP16 has **2,048× coarser** relative precision than FP32, small rounding errors accumulate as signals pass through 18–50 convolution and residual-addition layers.

## 2. Absolute Error vs. Relative Error (and Near-Zero Instability)

- **Absolute error:** $|a - r|$
- **Relative error:** $|a - r| / |r|$

Relative error works well when $|r|$ is large, but **explodes near zero**! Look at actual measured worst-case FP16 elements from our Phase 2.5 audit:
- **ResNet-50 `bs=16`, sample 9, class 967:**
  - `ref = -8.896e-06`, `cand = -4.234e-04`, `abs_err = 4.145e-04` (tiny!)
  - `rel_err = 4.145e-04 / 8.896e-06 = 46.60` (**4,660% relative error!**)
- **ResNet-18 `bs=32`, sample 16, class 24:**
  - `ref = -1.207e-04`, `cand = -3.687e-03`, `abs_err = 3.566e-03`
  - `rel_err = 29.54` (**2,954% relative error!**)

Meanwhile, for logits with $|r| \ge 1.0$ (`51.57%` of ResNet-18 `bs=32` outputs):
- **Median relative error = `0.00102` (0.10%)**, **max relative error = `0.01036` (1.04%)**!

## 3. Catastrophic Cancellation & Parallel Reductions

Subtracting two nearly equal floating-point numbers cancels leading significant digits, leaving mostly rounding noise behind. In deep CNNs, each convolution sums thousands of multiply-adds. Because GPU kernels execute reductions in a **different summation order** than CPU SIMD loops, even **strict FP32 (`allow_tf32=False`)** produces tiny differences of order $10^{-6}$–$10^{-5}$ (e.g., ResNet-18 `bs=32` `cuda_fp32`: `max_abs_err = 8.583e-6`).

## 4. Combined Tolerances (`atol + rtol * |ref|`)

The industry-standard fix (used by `numpy.allclose` and `torch.testing.assert_close`) blends both error modes:

$$|a - r| \le \text{atol} + \text{rtol} \cdot |r|$$

- Near zero ($|r| \approx 0$), **`atol`** dominates so harmless noise does not cause division-by-near-zero blowups.
- At large magnitudes ($|r| \gg 1$), **`rtol * |r|`** dominates so floating-point precision scales naturally with magnitude.

And in our Phase 2.5 audit, `combined_v1` **still caught a real borderline element** in ResNet-50 `bs=32` FP16 (sample 13, class 591: `abs_err = 0.010372` vs `allowed = 0.010308`, excess `0.62%`). We kept the threshold unchanged rather than hiding it!

## 5. Cosine Similarity vs. Classification Ranking Sensitivity

- **Cosine similarity** measures the angle between logit vectors (`0.999998–1.000000` in every Phase 2.5 test!). It confirms overall vector direction is preserved, though it can miss a constant scale error.
- **Top-K ranking** is discontinuous: an infinitesimally small perturbation can swap two nearly tied classes! In **ResNet-18 `bs=32` `cuda_fp32`, sample 18**:
  - CPU FP32 **tied bit-for-bit** at rank 5/6: class `65 = 4.5987358`, class `4 = 4.5987358` (**margin = `0.0000000`!**).
  - CUDA FP32 gave class `65 = 4.5987358` (`diff = 0.0`) and class `4 = 4.5987377` (`diff = +1.907e-6`).
  - That single `+1.907e-6` bump flipped rank 5 and rank 6 (`top5_overlap = 159/160 = 0.99375`). That is **ranking instability at an exact tie**, not a numerical bug!

## 6. Numerical Equivalence vs. Model Accuracy

Passing numerical validation on random synthetic inputs proves **backend consistency** (CUDA matches CPU within precision bounds). It says **nothing** about real-world ImageNet Top-1/Top-5 classification accuracy, which requires evaluating on a labeled validation dataset (e.g., ImageNet-1K val).
