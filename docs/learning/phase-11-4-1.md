# Phase 11.4.1 Learning Guide — Integrating Custom CUDA Kernels into a Real Worker

Building a fast standalone CUDA kernel is only half the engineering problem. Phase 11.4.1 shows how to integrate custom kernels **safely, deterministically, and without leaks or silent fallbacks** into a multi-process inference server.

---

## 1. Why GPU-Resident Execution Matters

In a naive server:
```
JPEG → CPU Resize/Crop → CPU Float32/Norm (4× bloat) → H2D → Model → D2H Full Logits (66.7× bloat) → CPU Softmax/Top-K
```
In InferGrid's combined native worker path:
```
JPEG → CPU Resize/Crop → UINT8 NHWC → IPC (150 KB) → H2D UINT8 → Fused CUDA Pre → [GPU Tensor] → Model → [GPU Logits] → Fused CUDA Softmax+Top-K → D2H (60 B) → IPC (60 B)
```
Intermediate FP32 normalized tensors and `[B, C]` probability buffers **never leave GPU memory** and **never cross the OS pipe**.

## 2. Stream Dependencies & Tensor Ownership

When two different CUDA libraries/modules touch the same GPU buffer (PyTorch's caching allocator + our C++ workspace stream), ordering bugs cause silent corruption:
- **Rule 1 (Stream sync before cross-stream handoff):** Before copying into/out of a PyTorch tensor on our private workspace stream, call `torch.cuda.current_stream(dev_idx).synchronize()` so any pending work on PyTorch's default or non-default stream finishes first.
- **Rule 2 (Generation-bound ownership):** Every workspace mutation increments a monotonic `uint64_t output_generation`. Callers must pass `expected_generation >= 1` to retrieve output — enforced in **both Python and C++**. A stale request can never silently read another request's tensor.
- **Rule 3 (Keep destination alive):** Pass a live PyTorch tensor object (never a bare `int` pointer in public APIs) so Python GC cannot free the backing CUDA memory mid-copy.

## 3. Fail-Closed Non-Finite Checking (The `-Inf` Subtlety!)

In `softmax_topk_fused_cuda`, `NaN` poisons the entire row's denominator `d`, so `validate_topk_outputs` immediately catches `NaN`.
**Subtle trap:** What if an *unselected* class has logit `-Inf` (`[5.0, 1.0, ..., -Inf]`)?
`exp(-Inf - 5.0) == 0.0` cleanly, so Top-3 probabilities are completely finite (`[0.98, 0.01, ...]`) — meaning output-only validation would **miss** the corrupted model logit!
Running `torch.isfinite(logits_gpu).all()` on GPU catches `NaN`, `+Inf`, AND unselected `-Inf` across the **entire `[B, C]` row** before returning compact output.

## 4. Dynamic Batching Compatibility

If Request A asks for `COMBINED` (`UINT8 NHWC` in, `top_k=5` out) and Request B asks for `STANDARD` (`FP32 NCHW` in, full logits out), merging them would corrupt memory layouts and shapes.
Adding every native contract field (`native_mode`, `input_layout`, `preprocessing_id`, `mean/std`, `output_mode`, `top_k`, `validation_profile_id`) to `BatchCompatibilityKey` guarantees incompatible requests wait in separate FIFO queues and execute cleanly in parallel.

## 5. Compact IPC Framing vs Raw Logits

Instead of sending `B * 1,000 * 4` bytes of logits over the OS pipe, `handle_infer()` packs:
```
[ probabilities_data (B * K * 4 bytes) ][ indices_data (B * K * 8 bytes) ]
```
The scheduler slices each caller's `[start:end]` offset from **both** segments, so every caller receives an isolated `CompactTopKOutput`.

## 6. Avoiding Reservation Double Counting

`RuntimeManager` uses the **same** reservation key (`batch-{batch_id}`) in both `DynamicBatchScheduler`'s pre-dispatch check and `_prepare_infer()`. Checking `if request_id not in self._workspace_reservations` guarantees native workspace bytes are counted **strictly once** per in-flight batch — never twice, and never leaked on error or crash.

## 7. Key Interview Takeaways

1. **Why keep native acceleration opt-in (`STANDARD` default)?** Production systems never silently change preprocessing, tie-breaking, or output schemas. Explicit versioned contracts let operators canary, compare, and roll back cleanly.
2. **Why distinguish transfer savings from compute savings?** Cutting `4.0 MB → 60 KB` shrinks PCIe + IPC serialization dramatically, while model forward execution (`ResNet-50: ~2.2 s / 1,000 images`) dominates total GPU time under Amdahl's Law.
3. **Why reject `allow_tf32=True` under `STANDARD` mode?** TF32 changes mantissa precision from 23 bits to 10 bits; mixing it silently invalidates FP32 parity evidence.
