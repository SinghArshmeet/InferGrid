"""GPU integration tests for PyTorch CUDA benchmarking (auto-skip without GPU)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available"),
]


def test_cuda_tensor_computation_and_timing() -> None:
    from benchmarks.config import ModelName, Precision
    from benchmarks.correctness import compare_outputs
    from benchmarks.hardware import capture_nvml_snapshot, capture_process_gpu_memory
    from benchmarks.models import build_model, generate_input_batch
    from benchmarks.timing import measure_cuda_end_to_end, measure_cuda_model_only

    spec = build_model(ModelName.TINY_CONV, use_pretrained=False, seed=42)
    cpu_model = spec.model.to(device="cpu", dtype=torch.float32).eval()
    host_in = generate_input_batch(2, (3, 32, 32), seed=42)

    with torch.inference_mode():
        cpu_ref = cpu_model(host_in)

    # CUDA FP32 model-only & correctness
    gpu_model_fp32 = build_model(ModelName.TINY_CONV, use_pretrained=False, seed=42).model
    gpu_model_fp32.load_state_dict(cpu_model.state_dict())
    gpu_model_fp32 = gpu_model_fp32.to(device="cuda", dtype=torch.float32).eval()
    dev_in_fp32 = host_in.to(device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        cuda_out_fp32 = gpu_model_fp32(dev_in_fp32)

    corr_fp32 = compare_outputs(
        cpu_ref,
        cuda_out_fp32,
        model_name="tiny_conv",
        batch_size=2,
        candidate_precision=Precision.FP32,
        candidate_label="cuda_fp32",
    )
    assert corr_fp32.passed is True, f"CUDA FP32 failed: {corr_fp32.failure_reasons}"

    mo_res = measure_cuda_model_only(
        lambda: gpu_model_fp32(dev_in_fp32),
        warmup_iterations=2,
        measured_iterations=5,
    )
    assert mo_res.method == "cuda_event"
    assert len(mo_res.latencies_ms) == 5
    assert all(x > 0.0 for x in mo_res.latencies_ms)

    def run_e2e() -> torch.Tensor:
        with torch.inference_mode():
            x = host_in.to(device="cuda", dtype=torch.float32)
            return gpu_model_fp32(x).cpu()

    e2e_res = measure_cuda_end_to_end(run_e2e, warmup_iterations=2, measured_iterations=5)
    assert e2e_res.method == "synchronized_wall_clock"
    assert len(e2e_res.latencies_ms) == 5

    proc_mem = capture_process_gpu_memory()
    assert proc_mem is not None
    assert proc_mem.peak_allocated_mib > 0.0

    nvml = capture_nvml_snapshot()
    assert nvml.available is True
    assert nvml.total_mib is not None and nvml.total_mib > 0.0

    # CUDA FP16 correctness
    gpu_model_fp16 = build_model(ModelName.TINY_CONV, use_pretrained=False, seed=42).model
    gpu_model_fp16.load_state_dict(cpu_model.state_dict())
    gpu_model_fp16 = gpu_model_fp16.to(device="cuda", dtype=torch.float16).eval()
    dev_in_fp16 = host_in.to(device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        cuda_out_fp16 = gpu_model_fp16(dev_in_fp16)

    corr_fp16 = compare_outputs(
        cpu_ref,
        cuda_out_fp16,
        model_name="tiny_conv",
        batch_size=2,
        candidate_precision=Precision.FP16,
        candidate_label="cuda_fp16",
    )
    assert corr_fp16.passed is True, f"CUDA FP16 failed: {corr_fp16.failure_reasons}"


def test_end_to_end_cli_suite_and_charts(tmp_path: object) -> None:
    from pathlib import Path

    from benchmarks.cli import main
    from benchmarks.hardware import collect_hardware_environment

    assert isinstance(tmp_path, Path)
    hw = collect_hardware_environment()
    assert hw.gpu_name is not None
    assert hw.torch_version is not None
    assert hw.driver_version is not None

    rc = main(
        [
            "--profile",
            "smoke",
            "--models",
            "tiny_conv",
            "--devices",
            "cpu",
            "cuda",
            "--precisions",
            "fp32",
            "fp16",
            "--batch-sizes",
            "1",
            "2",
            "--modes",
            "model_only",
            "end_to_end",
            "--no-pretrained",
            "--output-dir",
            str(tmp_path / "results"),
            "--reports-dir",
            str(tmp_path / "reports"),
        ]
    )
    assert rc == 0
    result_files = list((tmp_path / "results").rglob("results.json"))
    assert len(result_files) == 1
    assert len(list((tmp_path / "reports").rglob("report.md"))) == 1
    assert len(list((tmp_path / "reports").rglob("*.png"))) >= 6
    assert len(list((tmp_path / "reports").rglob("*.svg"))) >= 6
