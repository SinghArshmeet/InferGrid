"""Real isolated-worker tests for Phase 6 deployment instance isolation & capabilities."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import pytest
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager

pytestmark = pytest.mark.integration


def test_same_version_distinct_artifacts_isolated_in_worker() -> None:
    """Two deployments of the same model version must never overwrite or unload each other."""
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import _build_tiny_conv_net

    with tempfile.TemporaryDirectory() as tmpdir:
        p1 = Path(tmpdir) / "art1.pt"
        p2 = Path(tmpdir) / "art2.pt"
        m1, _, _ = _build_tiny_conv_net(seed=101)
        m2, _, _ = _build_tiny_conv_net(seed=202)
        torch.save(m1.state_dict(), p1)
        torch.save(m2.state_dict(), p2)

        rt = RuntimeManager()
        rt.start()
        try:
            caps = rt.get_hardware_capabilities(probe_cuda=False)
            assert caps.backend_version == str(torch.__version__)
            assert caps.cpu_available_mib is not None and caps.cpu_available_mib > 0

            id_a = ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id="dep-a")
            id_b = ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id="dep-b")
            for ident, path in ((id_a, p1), (id_b, p2)):
                spec = ModelSpec(
                    identity=ident,
                    architecture="tiny_conv",
                    input_spec=TensorSpec("input", (-1, 3, 8, 8), TensorDType.FLOAT32),
                    output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
                    backend_config=BackendConfig(
                        backend=BackendType.PYTORCH,
                        device=DeviceKind.CPU,
                        precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                        warmup_iterations=0,
                        use_pretrained=False,
                        artifact_path=str(path),
                    ),
                )
                rt.load_model(spec)

            raw = struct.pack(f"<{3 * 8 * 8}f", *([0.15] * (3 * 8 * 8)))
            payload = TensorPayload("input", (1, 3, 8, 8), TensorDType.FLOAT32, raw)
            ra = rt.infer(InferenceRequest("req-a", id_a, payload))
            rb = rt.infer(InferenceRequest("req-b", id_b, payload))
            assert ra.output.data != rb.output.data
            assert rt.get_in_flight_count(id_a) == 0
            assert rt.get_in_flight_count(id_b) == 0

            # Unloading dep-a must leave dep-b untouched and serving identical output
            assert rt.unload_model(id_a) is True
            assert rt.is_loaded(id_a) is False
            assert rt.is_loaded(id_b) is True
            rb2 = rt.infer(InferenceRequest("req-b2", id_b, payload))
            assert rb2.output.data == rb.output.data
            with pytest.raises(EngineError) as exc_info:
                rt.infer(InferenceRequest("req-a2", id_a, payload))
            assert exc_info.value.code is EngineErrorCode.MODEL_NOT_FOUND
        finally:
            rt.shutdown()


def test_worker_hardware_capabilities_cuda() -> None:
    """Verify isolated worker probes CUDA hardware identity without parent CUDA init."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    rt = RuntimeManager()
    rt.start()
    try:
        caps = rt.get_hardware_capabilities(probe_cuda=True)
        assert caps.cuda_available is True
        assert caps.device_hardware_identity is not None
        assert len(caps.device_hardware_identity) > 0
        assert caps.gpu_total_mib is not None and caps.gpu_total_mib > 0
        assert caps.gpu_free_mib is not None and caps.gpu_free_mib > 0
    finally:
        rt.shutdown()
