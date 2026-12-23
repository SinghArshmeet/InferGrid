# Phase 7.3 Learning Guide: Binary Tensor Transport & GPU Utilization

## 1. Why JSON Hurts Tensor Serving
A single FP32 value occupies **4 bytes** in IEEE-754 binary, but typically **10–20 ASCII characters** (plus commas) in JSON text. A `(1, 3, 224, 224)` tensor explodes from `602,112` bytes to `2,954,796` bytes (`4.9×` larger), forcing the Python server to parse `150,528` decimal strings into Python `float` objects (`~28 bytes` each on the heap!) before packing them right back into `602,112` bytes.

## 2. Memory Layout & Endianness
- **Contiguous C-order (row-major):** elements along the innermost axis sit adjacent in memory, matching PyTorch, NumPy, and InferGrid's IPC buffer layout.
- **Little-endian (`<f4` / `<f2`):** native byte order on x86_64 and ARM64 hosts. Declaring `X-Tensor-Byte-Order: little` prevents silent garbage values if a big-endian client ever connects.

## 3. Buffer Ownership & Honest Copy Accounting
`np.frombuffer(raw_bytes, dtype="<f4")` creates a zero-copy NumPy view over Python's immutable `bytes` object so `np.isfinite()` scans memory at C speed (`0.134 ms`). However, HTTP chunk reading (`bytearray -> bytes`), batch concatenation (`b"".join`), and pipe IPC each copy the buffer—so honest engineering describes this as **buffer-based low-copy transport**, not end-to-end zero-copy.

## 4. Transport Bottlenecks Starve the GPU
Even the fastest GPU scheduler cannot batch requests that arrive one every `95 ms`! Eliminating the `61 ms` server JSON decode ceiling restores high arrival rates at `DynamicBatchScheduler`, allowing multi-request batches to form naturally and pushing real GPU utilization upward.
