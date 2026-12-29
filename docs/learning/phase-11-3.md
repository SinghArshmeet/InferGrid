# Phase 11.3 Learning Guide — Advanced CUDA Kernels from First Principles

This guide derives and connects every kernel built in Phase 11.3: **parallel reductions**, **GEMM optimization**, **empirical roofline analysis**, **numerically stable online softmax**, **deterministic Top-K**, and **kernel fusion**.

---

## 1. Parallel Reductions (Sum & Max)

A reduction collapses `N` elements into `1` scalar using an associative operator (`+` or `max`). On a GPU, **DRAM bandwidth**, not ALU speed, governs performance (`AI = 1 FLOP / 4 bytes = 0.25 FLOP/B`).

```mermaid
flowchart LR
    A["Naive: modulo tid%(2s)<br/>Warp divergence + bank conflicts"] --> B["SharedTree: tid < s<br/>Sequential addressing, no divergence"]
    B --> C["WarpShuffle: __shfl_down_sync<br/>Register-to-register, 0 shared sync inside warp"]
    C --> D["Hierarchical: grid-stride cap (8×SM)<br/>Amortizes launch + stage-2 reduction"]
```

### Worked Example — Warp Shuffle (`8` lanes illustrated)
Suppose lanes `0..7` hold `[3, 1, 4, 1, 5, 9, 2, 6]`:
- `offset = 4`: lane `0 += lane 4 (8)`, lane `1 += lane 5 (10)`, lane `2 += lane 6 (6)`, lane `3 += lane 7 (7)`
- `offset = 2`: lane `0 += lane 2 (14)`, lane `1 += lane 3 (17)`
- `offset = 1`: lane `0 += lane 1 (31)`

Exact sum `31` in `log2(32) = 5` register instructions for a full warp — no shared-memory bank traffic and no `__syncthreads()`!

### Why Phase 11.3 Measured `423 GB/s` at `N=4M` vs `224 GB/s` at `N=25M`
The RTX 4060 Laptop GPU has a **`24 MB` L2 cache** (`6M` FP32 values) and ~`256 GB/s` GDDR6 DRAM:
- `N = 4.19M` (`16 MB`) **fits inside L2**, so repeated benchmark launches read from L2 cache (`423.4 GB/s`).
- `N = 25M` (`100 MB`) **spills L2 completely**, exposing true DRAM bandwidth (`223.6 GB/s` at `bs=256`, **`243.1 GB/s`** at `bs=512`, `95%` of datasheet DRAM).

---

## 2. Shared-Memory Reuse, Bank Conflicts & The WAR Hazard

Shared memory is split into **32 banks** of 4 bytes each (`bank = (addr / 4) % 32`).
- Two threads accessing **different addresses in the same bank** serialize (**bank conflict**).
- In `gemm.cu`, padding tiles as `As[TILE][TILE + 1]` shifts each row by 1 word, eliminating column-stride 32-way conflicts.
- **Classic WAR (Write-After-Read) Bug caught by `racecheck` in Phase 11.3:**
  ```cpp
  // BUG: warp 1 can finish the next loop and overwrite smem[1]
  // while warp 0 is still reading smem[0]!
  __syncthreads();
  return smem[0];

  // FIX: capture into a thread-local register, then barrier!
  __syncthreads();
  float out = smem[0];
  __syncthreads();
  return out;
  ```
  Always run `compute-sanitizer --tool racecheck` when reusing shared memory across two reductions!

---

## 3. Matrix Multiplication (GEMM) — From Naive to Register Blocking

Computing `C[M,N] = A[M,K] × B[K,N]` requires `2·M·N·K` FLOPs and minimum memory traffic `4·(M·K + K·N + M·N)` bytes.

| Variant | Per-Thread Reuse | Measured `2048³` (GF/s) | Key Lesson |
|---|---:|---:|---|
| Naive | `1` output | `984.3` | Ada L1/L2 already caches tiles decently |
| SharedTiled `16×16` | `1` output | `860.7` | **Shared mem + barriers WITHOUT register reuse can be slower than naive!** |
| **RegisterBlocked (`64×64×16`, `4×4`/thr)** | **`16` outputs in registers** | **`4,753.8` (`4.83×` naive)** | Each shared-mem load feeds **4 FMAs** (`2×` load reduction per dimension) |
| cuBLAS Pedantic FP32 | Tensor/warp tuned | `9,365.4` | Double buffering (`cp.async`), vectorized `float4`, tuned warp tiles |

### Why Register Blocking Failed on `1×1000×2048` (GEMV)
A `64×64` block tile launched on `M = 1` leaves `63/64` (**98.4%!**) of its row threads idle! Arithmetic intensity drops to `0.50 FLOP/B` — completely memory-bound.

---

## 4. Empirical Roofline Model

$$\text{Perf}_{\max}(\text{AI}) = \min\!\left(\text{Peak Compute},\; \text{Memory BW} \times \text{AI}\right)$$

For RTX 4060 Laptop (datasheet theoretical FP32): `Peak ≈ 14,746 GFLOP/s`, `BW ≈ 256 GB/s`, so the **ridge point** is:
$$\text{AI}_{\text{ridge}} = \frac{14{,}746}{256} \approx 57.6 \text{ FLOP/byte}$$

- **Reduction (`AI = 0.25`)**: `230×` left of the ridge -> strictly **memory-bound**.
- **GEMV `1×1000×2048` (`AI = 0.50`)**: strictly **memory-bound**.
- **GEMM `2048³` (`AI = 341.3`)**: `6×` right of the ridge -> strictly **compute-bound** (so cuBLAS reaches `9.4 TFLOP/s`, ~64% of datasheet boost peak under laptop TDP).

---

## 5. Numerically Stable & Online Softmax

Naive softmax `exp(x_i) / sum(exp(x_j))` overflows FP32 at `x > 88.7` (`exp(89) = +inf`). Subtracting the row maximum `m` keeps every exponent in `(-inf, 0]`:
$$p_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$$

**Online Softmax (1-pass statistics `(m, d)`)** maintains running max `m` and rescaled denominator `d`:
When observing a new value `x` (or combining two summaries `(m1, d1)` and `(m2, d2)`):
$$m_{\text{new}} = \max(m_1, m_2), \qquad d_{\text{new}} = d_1 e^{m_1 - m_{\text{new}}} + d_2 e^{m_2 - m_{\text{new}}}$$

**Worked Example:** `[2, 5, 4]`
1. See `2`: `m = 2, d = 1.0`
2. See `5 > 2`: `d = 1.0 · e^(2-5) + 1 = e^-3 + 1 ≈ 1.0498`, `m = 5`
3. See `4 <= 5`: `d = 1.0498 + e^(4-5) ≈ 1.4177`, `m = 5`
Final probs: `[e^-3/d, e^0/d, e^-1/d] = [0.0351, 0.7054, 0.2595]` (sum = `1.0000`).

Result: `MultiStage` needs **3 kernel launches + global `exp_buf`**, while `FusedOnline` uses **1 launch and 0 extra VRAM**, cutting `B=32, C=1000` latency from `0.0402 ms → 0.0143 ms` (`2.8×`).

---

## 6. Deterministic Top-K & Kernel Fusion

In our fused kernel (`softmax_topk_fused_cuda`):
1. Load row logits once into shared memory (if `C ≤ 4096`).
2. Compute exact full-distribution online `(m, d)` across all `C` classes.
3. Select deterministic Top-K directly on logits (**lower index wins ties**, **non-NaN beats NaN**).
4. Materialize `exp(x - m) / d` **only for the `K` winners**!
5. Transfer only `B · K · 12` bytes (`float32` prob + `int64` index) instead of `B · C · 4` bytes (**`66.7×` smaller D2H** for ImageNet `C=1000, K=5`!).

**Subtle Edge Case (`NaN`, `±Inf`, and FP32 Underflow Ranking):**
- **Fused** selects Top-K on raw logits → preserves exact logit order even when `exp(x - m)` flushes to `0.0` in FP32 (e.g., `[1000, 999, -1000, 998, 0]` returns `[0, 1, 3, 4, 2]`, and `[0, -104, -105, -106, -104.5, -200]` returns `[0, 1, 4, 2, 3]`). On a `NaN` row, non-NaN indices win with `NaN` probs.
- **Separate** runs softmax first → `NaN` poisons *all* `C` probs (`[0..K-1]`), and FP32 underflow ties distinct negative logits at `0.0` (returning `[0, 1, 3, 2, 4]` and `[0, 1, 2, 3, 4]`).
- **Production rule:** Wrap future serving callers with `validate_topk_outputs(..., fail_closed_nonfinite=True)` so any `NaN`/`±Inf`/out-of-bounds output fails closed instead of silently returning corrupt predictions.

**Amdahl's Law Takeaway:** Fused CUDA postprocessing crushed PyTorch (`3.59×` R18 / `6.15×` R50 kernel speedup) and crushed full-softmax+CPU-Top-5 (`8.43×` / `9.44×` total), while preserving **`100.00%` exact Top-1/Top-5 agreement** on 1,000 ImageNetV2 samples.

---

## 7. Interview Q&A

1. **Q:** Why was your `16×16` tiled GEMM *slower* than naive GEMM at `2048³`?
   **A:** On Ada Lovelace, L1/L2 caches already absorb spatial locality for naive coalesced reads, while `__syncthreads()` inside the K-loop stalls warps without enough arithmetic reuse (`1` output/thread). Register blocking (`4×4`/thread) multiplies arithmetic per shared load by `4×`, jumping from `861` to `4,754 GFLOP/s`.
2. **Q:** Why can a reduction benchmark report `423 GB/s` on a `256 GB/s` GPU?
   **A:** `16 MB` (`N=4.19M` FP32) fits inside the RTX 4060's `24 MB` L2 cache, so repeated timing measures L2 hit bandwidth, not GDDR6 DRAM. Above L2 (`N=25M`, `100 MB`), bandwidth drops to `224–245 GB/s`.
3. **Q:** What happens when two `block_reduce` calls share a buffer without a barrier after reading `smem[0]`?
   **A:** A WAR hazard: a fast warp writes the next reduction's `smem[wid]` before a slow warp finishes reading the previous `smem[0]`. `compute-sanitizer --tool racecheck` catches this immediately.
4. **Q:** Why didn't you let cuBLAS use TF32 when comparing against your FP32 GEMM?
   **A:** TF32 truncates mantissas from 23 bits to 10 bits and uses Tensor Cores (~`2×`–`4×` higher throughput). `CUBLAS_PEDANTIC_MATH` forces strict IEEE FP32 CUDA-core execution for an apples-to-apples algorithmic comparison.

## 8. Hands-On Exercises

1. Replace the `O(K²)` `s_picked` array in `topk_or_fused_kernel` with a warp-level insertion-sorted top-K or bitonic merge and re-measure `K=10` and `K=64`.
2. Add double-buffering (software pipelining) to `gemm_reg_blocked_kernel` and measure the gap closed toward `cublas_pedantic_fp32` at `2048³`.
3. Modify `reduce_grid_stride_kernel` to use `float4` vectorized global loads and see if it matches PyTorch's `244.8 GB/s` at `N=25M` with `block_size=256`.
