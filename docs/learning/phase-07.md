# Phase 7 Learning Guide: Dynamic Batching & Workload Scheduling

## 1. Static vs Dynamic Batching
- **Static (pre-batched):** the client must already own `B` images in one request (`BS=16`). Great for offline throughput, unusable for independent live API callers.
- **Dynamic batching:** the server collects independent `BS=1` (or variable `BS`) requests arriving close in time, merges compatible tensors along axis 0, runs **one** GPU forward pass, and splits outputs back to each caller.

## 2. Throughput vs Latency (and Why `c=1` Gets Slower)
Batching amortizes Python, IPC, and CUDA kernel launch overhead across multiple samples. At `concurrency=1` on our RTX 4060, there is no second request to merge with—so waiting `max_queue_delay_ms=2ms` simply adds dead wait time (`7.60 ms -> 11.58 ms`, `126.6 -> 79.3 sps`).

## 3. Little's Law in Practice
$$L = \lambda \cdot W$$
In our ResNet-18 sequential baseline at `c=32`: $\lambda \approx 133.7\text{ rps}$ and $W \approx 0.226\text{ s}$ → $L \approx 30.2 \approx 32$.
With dynamic batching at `c=32`: $\lambda \approx 559.9\text{ rps}$ and $W \approx 0.0485\text{ s}$ → $L \approx 27.2$. Same concurrency, **4.19×** more work completed per second and **4.67×** lower P50 latency!

## 4. Head-of-Line Blocking & Queue Fairness
- Incompatible models/versions never share a queue (via `BatchCompatibilityKey`), preventing one slow model from corrupting or blocking another.
- If a queued head request becomes ineligible (e.g., revoked validation snapshot), the scheduler rejects **only that poison-pill item** immediately so subsequent valid requests keep flowing.
- Across compatible queues, a starvation skip limit (`4` skipped ready rounds) + round-robin prevents busy traffic on model A from starving quiet traffic on model B.

## 5. Backpressure & Bounded Memory
Unbounded queues hide overload until OOM kills the worker. InferGrid enforces **both** `max_queue_requests=256` (`QUEUE_FULL` → HTTP 429) and `max_queue_tensor_bytes=256 MiB` (`QUEUE_MEMORY_EXCEEDED` → HTTP 429), plus `max_in_flight_batches=4` and worker-slot checks.

## 6. GPU Occupancy vs Utilization
Even at `559.9 sps`, NVML reported only `27.7%` GPU utilization on ResNet-18 FP32. NVML utilization measures *any* kernel activity during a sample window, not SM compute saturation or memory bandwidth. Small ResNet-18 FP32 kernels finish fast while host IPC/pipe copying spends wall time between batches.

## 7. Batch-Dependent Numerical Differences
Different batch sizes can select different cuDNN convolution / GEMM algorithms and reduction orders. On 64 real ImageNetV2 images, FP32 dynamic batching agreed `100.0%` on Top-1 and Top-5 with max abs logit error `3.815e-06` (ResNet-18) and `1.907e-06` (ResNet-50), with `0` `combined_v1` violations. For FP16, Phase 2.5 showed ResNet-50 `BS=32` can fail `combined_v1` even when `BS=16` passes—which is why InferGrid validates the **final aggregate batch size** before dispatch.
