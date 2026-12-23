# Phase 8 Learning Guide: GPU Memory Management From First Principles

1. **System RAM vs GPU VRAM:** System RAM (24 GB DDR5 on Ryzen 7 7435HS) holds Python objects, FastAPI buffers, and CPU tensors. GPU VRAM (8 GB GDDR6 on RTX 4060 Laptop GPU) sits on the GPU package with much higher bandwidth and holds CUDA contexts, cuDNN workspaces, model weights, and layer activations.
2. **CUDA Memory Hierarchy:** From fastest/smallest to largest/slowest:
   - **Registers:** private per-thread storage inside an SM (~tens of KB per SM, single-cycle latency).
   - **Shared Memory / L1:** fast on-chip scratchpad shared within a thread block (typically 48–228 KB/SM).
   - **L2 Cache:** chip-wide cache shared across SMs (tens of MB on Ada Lovelace).
   - **Global Memory (VRAM):** 8 GB off-chip GDDR6 shared by all kernels (hundreds of cycles latency).
3. **PyTorch Caching Allocator:** Calling raw `cudaMalloc`/`cudaFree` per tensor is slow and synchronizes. PyTorch keeps a caching pool of blocks so freed tensor buffers can be reused immediately without returning pages to the CUDA driver.
4. **Allocated vs Reserved Memory:**
   - **Allocated:** bytes currently held by live tensors (`torch.cuda.memory_allocated()`).
   - **Reserved:** bytes currently held by PyTorch's caching allocator pool (`torch.cuda.memory_reserved()`). Always `allocated <= reserved`.
   - **Worked example:** ResNet-50 FP32 weights occupy `~98 MiB`. During BS=16 forward pass, live tensors peak at `~300+ MiB` (allocated). After the pass finishes, allocated drops back near `~98 MiB`, while reserved stays high (`~400–500+ MiB`) so the next request reuses memory instantly.
5. **Memory Fragmentation:** `reserved - allocated` is **not** equal to fragmentation — it also includes healthy reusable free blocks! True fragmentation shows up as `inactive_split_bytes` (free chunks stranded inside split segments that cannot merge into a contiguous large allocation) and rising `num_alloc_retries`.
6. **Model Weights vs Activations:** Weights scale with parameter count (`resnet18 ~11.7M params ≈ 44.6 MiB FP32`, `resnet50 ~25.6M params ≈ 97.7 MiB FP32`). Activations and cuDNN workspaces scale roughly linearly with **batch size**, so doubling batch size changes peak VRAM far more than weights alone.
7. **Peak Usage & Isolated Profiling Windows:** Process-wide peak counters (`max_memory_allocated`) measure the highest watermark since the last reset. Resetting peaks while another request runs corrupts measurements — so InferGrid's worker refuses `RESET_PEAK_MEMORY` whenever `in_flight_requests > 0`.
8. **Memory Pressure & Resource Reservations:** Admission compares `effective_free = device_free - pending_un_reflected_reservations` against `required + headroom`. Worked example: with `2,000 MiB` free and `512 MiB` headroom, two concurrent `700 MiB` loads see `2000 - 0 >= 1212` (first admitted, reserves `700`), then `2000 - 700 = 1300` — if required+headroom is `1212`, only loads fitting inside remaining budget proceed. Once the first load reflects in `device_free`, its logical reservation is marked reflected so it is never subtracted twice.
9. **Memory-Dependent Batch Sizing:** Under tight VRAM, dispatching BS=16 can trigger OOM while reducing the candidate batch to BS=4 or BS=2 succeeds safely without failing callers or starving small queues.
10. **LRU Eviction:** Least-Recently-Used evicts the oldest idle **eligible** model first. Active serving models, required-READY deployments, pinned models, and anything with queued/in-flight work are never evicted.
11. **Why `torch.cuda.empty_cache()` Is Not a Universal OOM Solution:** `empty_cache()` only releases **unallocated** cached blocks back to the CUDA driver — it cannot free live tensors, cannot fix true live-tensor OOM, and calling it per request destroys allocator reuse and forces expensive `cudaMalloc`/`cudaFree` synchronization. InferGrid invokes it strictly on model unload and structured OOM recovery.
