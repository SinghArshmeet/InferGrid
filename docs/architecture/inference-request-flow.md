# End-to-End Inference Request Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI Route
    participant RL as Redis Limiter
    participant DB as PostgreSQL
    participant GW as InferenceGatewayService
    participant W as Spawn Worker (PyTorchBackend)

    C->>API: POST /api/v1/inference/{model_id}
    API->>DB: Verify JWT or API key live & load model
    API->>RL: Atomic Lua check (api + inference)
    API->>API: Validate shape, byte limit, dtype packing
    API->>GW: execute_inference()
    GW->>W: async_infer() via zero-pickle binary IPC
    W->>W: Execute loaded verified artifact weights
    W-->>GW: Output tensor bytes + stage timings
    GW-->>API: InferenceResponse + artifact_sha256 provenance
    API-->>C: 200 OK JSON (+ X-Request-ID, X-RateLimit-*)
```

## Artifact-to-Inference Integrity
`PyTorchBackend.load()` supports `artifact_path` + `artifact_sha256`: it verifies the file's SHA-256 digest, instantiates the architecture skeleton with `weights=None` (never silently loading torchvision `DEFAULT` weights), loads using `torch.load(..., weights_only=True)`, and validates exact state-dict keys, shapes, and dtypes before calling `load_state_dict(..., strict=True)`.
