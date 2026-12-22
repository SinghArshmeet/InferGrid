"""Unit tests for the InferGrid benchmark framework (CPU & CI-safe)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from benchmarks.cli import build_parser
from benchmarks.config import (
    PROFILE_DEFAULTS,
    BenchmarkConfig,
    BenchmarkMode,
    DeviceType,
    ExecutionProfile,
    ExperimentStatus,
    ModelName,
    Precision,
    validate_device_precision,
)
from benchmarks.metrics import (
    compute_latency_stats,
    compute_speedup,
    compute_throughput,
    percentile,
)
from benchmarks.reporting import (
    render_markdown_report,
    save_suite_outputs,
)
from benchmarks.runner import ExperimentRecord, SuiteResult, _run_single_experiment


@pytest.mark.unit
def test_profile_defaults_and_config_validation() -> None:
    cfg = BenchmarkConfig(profile=ExecutionProfile.STANDARD)
    assert cfg.resolved_warmup == PROFILE_DEFAULTS[ExecutionProfile.STANDARD].warmup_iterations
    assert (
        cfg.resolved_iterations == PROFILE_DEFAULTS[ExecutionProfile.STANDARD].measured_iterations
    )
    assert cfg.resolved_repetitions == PROFILE_DEFAULTS[ExecutionProfile.STANDARD].repetitions
    assert cfg.allow_tf32 is False

    with pytest.raises(ValueError, match="batch_sizes"):
        BenchmarkConfig(batch_sizes=(1, 0))
    with pytest.raises(ValueError, match="input_shape"):
        BenchmarkConfig(input_shape=(3, 224))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vram_safety_headroom_mib"):
        BenchmarkConfig(vram_safety_headroom_mib=-1)
    with pytest.raises(ValueError, match="cpu_threads"):
        BenchmarkConfig(cpu_threads=0)
    with pytest.raises(ValueError, match="measured_iterations"):
        BenchmarkConfig(measured_iterations=0)
    with pytest.raises(ValueError, match="warmup_iterations"):
        BenchmarkConfig(warmup_iterations=-1)
    with pytest.raises(ValueError, match="repetitions"):
        BenchmarkConfig(repetitions=0)
    with pytest.raises(ValueError, match="models must not be empty"):
        BenchmarkConfig(models=())


@pytest.mark.unit
def test_unsupported_device_precision_rejected() -> None:
    validate_device_precision(DeviceType.CPU, Precision.FP32)
    validate_device_precision(DeviceType.CUDA, Precision.FP32)
    validate_device_precision(DeviceType.CUDA, Precision.FP16)
    with pytest.raises(ValueError, match="fp16"):
        validate_device_precision(DeviceType.CPU, Precision.FP16)


@pytest.mark.unit
def test_cli_parser_smoke() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--profile",
            "smoke",
            "--models",
            "tiny_conv",
            "resnet18",
            "--devices",
            "cpu",
            "--precisions",
            "fp32",
            "--batch-sizes",
            "1",
            "2",
            "--modes",
            "model_only",
            "--no-pretrained",
            "--no-plots",
        ]
    )
    assert args.profile is ExecutionProfile.SMOKE
    assert args.models == [ModelName.TINY_CONV, ModelName.RESNET18]
    assert args.devices == [DeviceType.CPU]
    assert args.batch_sizes == [1, 2]
    assert args.no_pretrained is True
    assert args.no_plots is True


@pytest.mark.unit
def test_cli_rejects_invalid_device_and_precision() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--devices", "tpu"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--precisions", "int4"])


@pytest.mark.unit
def test_percentile_and_latency_stats() -> None:
    assert percentile([10.0], 50.0) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100.0) == 4.0
    assert percentile([0.0, 10.0, 20.0, 30.0, 40.0], 90.0) == pytest.approx(36.0)

    with pytest.raises(ValueError, match="empty"):
        percentile([], 50.0)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0, 2.0], 101.0)

    small = compute_latency_stats([10.0, 12.0, 14.0, 16.0])
    assert small.count == 4
    assert small.min_ms == 10.0
    assert small.max_ms == 16.0
    assert small.mean_ms == pytest.approx(13.0)
    assert small.median_ms == pytest.approx(13.0)
    assert small.std_ms > 0
    assert small.cv == pytest.approx(small.std_ms / small.mean_ms)
    assert small.p99_exploratory is True

    large = compute_latency_stats([float(i) for i in range(1, 151)])
    assert large.p99_exploratory is False

    with pytest.raises(ValueError, match="empty"):
        compute_latency_stats([])
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_latency_stats([1.0, -0.5])


@pytest.mark.unit
def test_throughput_and_speedup_calculations() -> None:
    sps, bps = compute_throughput(total_samples=160, total_batches=20, total_elapsed_s=2.0)
    assert sps == pytest.approx(80.0)
    assert bps == pytest.approx(10.0)
    assert compute_speedup(20.0, 4.0) == pytest.approx(5.0)

    with pytest.raises(ValueError):
        compute_throughput(total_samples=10, total_batches=1, total_elapsed_s=0.0)
    with pytest.raises(ValueError):
        compute_throughput(total_samples=-1, total_batches=1, total_elapsed_s=1.0)
    with pytest.raises(ValueError):
        compute_speedup(10.0, 0.0)
    with pytest.raises(ValueError):
        compute_speedup(-1.0, 1.0)


@pytest.mark.unit
def test_reporting_json_csv_markdown_and_non_overwrite(tmp_path: Path) -> None:
    rec = ExperimentRecord(
        model="tiny_conv",
        weights_id="deterministic_init_seed_42",
        pretrained_loaded=False,
        model_warning=None,
        parameter_count=1234,
        weight_size_mib=0.005,
        device="cpu",
        precision="fp32",
        mode="model_only",
        batch_size=2,
        input_shape=[2, 3, 32, 32],
        seed=42,
        status=ExperimentStatus.COMPLETED.value,
        timing_method="perf_counter_ns",
        warmup_iterations=3,
        measured_iterations=10,
        repetitions=1,
        cpu_threads=4,
        latency_stats={
            "count": 10,
            "min_ms": 1.0,
            "max_ms": 2.0,
            "mean_ms": 1.5,
            "median_ms": 1.5,
            "p90_ms": 1.9,
            "p95_ms": 1.95,
            "p99_ms": 1.99,
            "std_ms": 0.3,
            "cv": 0.2,
            "p99_exploratory": True,
        },
        samples_per_second=1333.3,
        batches_per_second=666.7,
        total_elapsed_s=0.015,
        raw_latencies_ms=[1.0, 2.0],
    )
    suite = SuiteResult(
        run_id="test_run_001",
        timestamp_utc="2026-12-21T22:00:00+00:00",
        completed=True,
        interrupted=False,
        config={
            "profile": "smoke",
            "warmup_iterations": 3,
            "measured_iterations": 10,
            "repetitions": 1,
            "allow_tf32": False,
            "cpu_threads": 4,
            "interop_threads": 4,
            "seed": 42,
            "input_shape": [3, 32, 32],
        },
        hardware={
            "gpu_name": None,
            "gpu_compute_capability": None,
            "driver_version": None,
            "python_version": "3.12.16",
            "torch_version": None,
            "cuda_version": None,
            "cudnn_version": None,
            "numpy_version": None,
            "os_release": "Ubuntu 26.04.1 LTS",
            "kernel": "test",
            "is_wsl": True,
        },
        experiments=[rec],
        warnings=["Sample warning"],
    )

    out1 = save_suite_outputs(suite, tmp_path / "results", tmp_path / "reports")
    out2 = save_suite_outputs(suite, tmp_path / "results", tmp_path / "reports")
    assert out1["results_dir"] != out2["results_dir"]

    loaded = json.loads(out1["json"].read_text(encoding="utf-8"))
    assert loaded["run_id"] == "test_run_001"
    assert loaded["experiments"][0]["samples_per_second"] == pytest.approx(1333.3)

    with out1["summary_csv"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model"] == "tiny_conv"
    assert rows[0]["timing_method"] == "perf_counter_ns"

    md = render_markdown_report(suite)
    assert "tiny_conv" in md
    assert "Sample warning" in md
    assert "1.990*" in md


@pytest.mark.unit
def test_torch_model_inputs_timing_and_correctness_cpu() -> None:
    torch = pytest.importorskip("torch")
    from benchmarks.correctness import compare_outputs
    from benchmarks.models import build_model, generate_input_batch
    from benchmarks.timing import measure_cpu

    spec = build_model(ModelName.TINY_CONV, use_pretrained=False, seed=7)
    assert spec.parameter_count > 0
    assert spec.weight_size_mib > 0

    inp1 = generate_input_batch(2, (3, 32, 32), seed=99)
    inp2 = generate_input_batch(2, (3, 32, 32), seed=99)
    assert torch.equal(inp1, inp2)
    assert inp1.shape == (2, 3, 32, 32)
    assert inp1.dtype == torch.float32

    with torch.inference_mode():
        ref = spec.model(inp1)

    timing = measure_cpu(lambda: spec.model(inp1), warmup_iterations=2, measured_iterations=5)
    assert timing.method == "perf_counter_ns"
    assert len(timing.latencies_ms) == 5
    assert all(x >= 0.0 for x in timing.latencies_ms)
    assert timing.total_elapsed_s > 0.0

    same = compare_outputs(
        ref,
        ref.clone(),
        model_name="tiny_conv",
        batch_size=2,
        candidate_precision=Precision.FP32,
        candidate_label="cpu_fp32_copy",
    )
    assert same.passed is True
    assert same.max_abs_error == 0.0
    assert same.cosine_similarity == pytest.approx(1.0)
    assert same.top1_agreement == 1.0

    bad = ref.clone()
    bad[0, 0] = float("nan")
    failed = compare_outputs(
        ref,
        bad,
        model_name="tiny_conv",
        batch_size=2,
        candidate_precision=Precision.FP32,
        candidate_label="bad_nan",
    )
    assert failed.passed is False
    assert failed.has_nan is True


@pytest.mark.unit
def test_oom_recovery_simulation() -> None:
    torch = pytest.importorskip("torch")
    from benchmarks.hardware import DeviceNvmlSnapshot
    from benchmarks.models import build_model

    spec = build_model(ModelName.TINY_CONV, use_pretrained=False, seed=42)
    state = {k: v.detach().cpu().clone() for k, v in spec.model.state_dict().items()}
    cfg = BenchmarkConfig(
        models=(ModelName.TINY_CONV,),
        devices=(DeviceType.CUDA,),
        precisions=(Precision.FP32,),
        batch_sizes=(1,),
        modes=(BenchmarkMode.MODEL_ONLY,),
        profile=ExecutionProfile.SMOKE,
        input_shape=(3, 32, 32),
        use_pretrained=False,
    )

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("benchmarks.runner.check_vram_available", return_value=(True, 6000.0, "ok")),
        patch(
            "benchmarks.runner.capture_nvml_snapshot",
            return_value=DeviceNvmlSnapshot(available=False, reason="mocked"),
        ),
        patch(
            "benchmarks.runner.build_model",
            side_effect=torch.OutOfMemoryError("simulated CUDA OOM"),
        ),
        patch("benchmarks.runner._cleanup_gpu") as mock_cleanup,
    ):
        rec = _run_single_experiment(
            model_name=ModelName.TINY_CONV,
            model_spec_params={
                "weights_id": spec.weights_id,
                "pretrained_loaded": False,
                "warning": None,
                "parameter_count": spec.parameter_count,
                "weight_size_mib": spec.weight_size_mib,
            },
            base_state_dict=state,
            device_type=DeviceType.CUDA,
            precision=Precision.FP32,
            mode=BenchmarkMode.MODEL_ONLY,
            batch_size=1,
            config=cfg,
            cpu_threads=4,
            interop_threads=4,
            cpu_ref_outputs={},
            correctness_results=[],
            correctness_seen=set(),
        )

    assert rec.status == ExperimentStatus.OOM.value
    assert rec.reason is not None and "simulated CUDA OOM" in rec.reason
    mock_cleanup.assert_called_once()


@pytest.mark.unit
def test_cpu_end_to_end_cli_suite_and_charts(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from benchmarks.cli import main
    from benchmarks.hardware import collect_hardware_environment

    hw = collect_hardware_environment()
    assert hw.cpu_model
    assert hw.torch_version is not None

    rc = main(
        [
            "--profile",
            "smoke",
            "--models",
            "tiny_conv",
            "--devices",
            "cpu",
            "--precisions",
            "fp32",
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
    assert len(list((tmp_path / "results").rglob("results.json"))) == 1
    assert len(list((tmp_path / "results").rglob("summary.csv"))) == 1
    assert len(list((tmp_path / "reports").rglob("report.md"))) == 1
    assert len(list((tmp_path / "reports").rglob("*.png"))) >= 4
    assert len(list((tmp_path / "reports").rglob("*.svg"))) >= 4


@pytest.mark.unit
def test_generate_charts_covers_cpu_and_cuda_series(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from benchmarks.plotting import generate_charts
    from benchmarks.runner import ExperimentRecord, SuiteResult

    def _rec(
        device: str,
        precision: str,
        mode: str,
        batch_size: int,
        median_ms: float,
    ) -> ExperimentRecord:
        sps = (batch_size / (median_ms / 1000.0)) if median_ms > 0 else 0.0
        mem = (
            {"peak_allocated_mib": 120.0 + batch_size * 4.0, "peak_reserved_mib": 160.0}
            if device == "cuda"
            else None
        )
        return ExperimentRecord(
            model="tiny_conv",
            weights_id="det",
            pretrained_loaded=False,
            model_warning=None,
            parameter_count=1000,
            weight_size_mib=0.1,
            device=device,
            precision=precision,
            mode=mode,
            batch_size=batch_size,
            input_shape=[3, 32, 32],
            seed=42,
            status=ExperimentStatus.COMPLETED.value,
            timing_method="cuda_event" if device == "cuda" else "perf_counter_ns",
            latency_stats={"median_ms": median_ms},
            samples_per_second=sps,
            raw_latencies_ms=[median_ms * 0.95, median_ms, median_ms * 1.05],
            process_gpu_memory=mem,
        )

    suite = SuiteResult(
        run_id="unit-charts",
        timestamp_utc="2026-12-22T00:00:00Z",
        completed=True,
        interrupted=False,
        config={},
        hardware={},
        experiments=[
            _rec("cpu", "fp32", "model_only", 1, 10.0),
            _rec("cpu", "fp32", "model_only", 2, 18.0),
            _rec("cuda", "fp32", "model_only", 1, 3.0),
            _rec("cuda", "fp32", "model_only", 2, 4.0),
            _rec("cuda", "fp16", "model_only", 1, 2.5),
            _rec("cuda", "fp16", "model_only", 2, 3.0),
            _rec("cuda", "fp32", "end_to_end", 1, 4.5),
            _rec("cuda", "fp32", "end_to_end", 2, 5.5),
            _rec("cuda", "fp16", "end_to_end", 1, 3.8),
            _rec("cuda", "fp16", "end_to_end", 2, 4.2),
        ],
        comparisons=[
            {
                "model": "tiny_conv",
                "mode": "model_only",
                "batch_size": 1,
                "speedup_cuda_fp32_vs_cpu": 3.33,
                "speedup_cuda_fp16_vs_cpu": 4.0,
            },
            {
                "model": "tiny_conv",
                "mode": "model_only",
                "batch_size": 2,
                "speedup_cuda_fp32_vs_cpu": 4.5,
                "speedup_cuda_fp16_vs_cpu": 6.0,
            },
        ],
    )
    out_files = generate_charts(suite, tmp_path / "charts")
    names = {p.name for p in out_files}
    for prefix in ("01_", "02_", "03_", "04_", "05_", "06_", "07_"):
        assert any(n.startswith(prefix) and n.endswith(".png") for n in names)
        assert any(n.startswith(prefix) and n.endswith(".svg") for n in names)


@pytest.mark.unit
def test_hardware_telemetry_fallbacks_and_nvml_error_handling() -> None:
    import builtins
    import sys
    import types
    from types import SimpleNamespace

    from benchmarks.hardware import (
        capture_nvml_snapshot,
        check_vram_available,
        get_git_revision,
        read_system_memory,
    )

    # 1. git revision failure returns None gracefully
    with patch("benchmarks.hardware.subprocess.run", side_effect=OSError("no git")):
        assert get_git_revision() is None
    with patch(
        "benchmarks.hardware.subprocess.run",
        return_value=SimpleNamespace(returncode=128, stdout=""),
    ):
        assert get_git_revision() is None

    # 2. /proc/meminfo OSError & missing keys return None fields
    with patch("builtins.open", side_effect=OSError("unreadable")):
        mem = read_system_memory()
        assert mem.total_mib is None and mem.available_mib is None
    from io import StringIO

    with patch("builtins.open", return_value=StringIO("SwapTotal: 1024 kB\n")):
        mem_missing = read_system_memory()
        assert mem_missing.total_mib is None

    # 3. NVML ImportError (e.g., stripped environment without nvidia-ml-py)
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "pynvml":
            raise ImportError("no pynvml")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    with patch.dict(sys.modules, {"pynvml": None}), patch("builtins.__import__", fake_import):
        snap_missing = capture_nvml_snapshot()
        assert snap_missing.available is False
        assert snap_missing.reason == "nvidia-ml-py not installed"

    # 4. NVML initialization failure (mirrors CPU-only CI runner with no NVIDIA driver)
    fake_init_fail = types.SimpleNamespace(
        nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("Driver Not Loaded"))
    )
    with patch.dict(sys.modules, {"pynvml": fake_init_fail}):
        snap_init_err = capture_nvml_snapshot()
        assert snap_init_err.available is False
        assert snap_init_err.reason is not None and "nvmlInit failed" in snap_init_err.reason

    # 5. NVML query failure still calls nvmlShutdown safely
    shutdown_called = {"count": 0}

    def _shutdown() -> None:
        shutdown_called["count"] += 1

    fake_query_fail = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlSystemGetDriverVersion=lambda: (_ for _ in ()).throw(RuntimeError("query boom")),
        nvmlShutdown=_shutdown,
    )
    with patch.dict(sys.modules, {"pynvml": fake_query_fail}):
        snap_q_err = capture_nvml_snapshot()
        assert snap_q_err.available is False
        assert snap_q_err.reason is not None and "NVML query failed" in snap_q_err.reason
        assert shutdown_called["count"] == 1

    # 6. NVML partial metric failures (util/temp/power unavailable -> None fields)
    fake_partial = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlSystemGetDriverVersion=lambda: b"570.00",
        nvmlDeviceGetHandleByIndex=lambda _i: object(),
        nvmlDeviceGetMemoryInfo=lambda _h: SimpleNamespace(
            total=8192 * 1024 * 1024,
            used=1024 * 1024 * 1024,
            free=7168 * 1024 * 1024,
        ),
        nvmlDeviceGetUtilizationRates=lambda _h: (_ for _ in ()).throw(RuntimeError("unsupported")),
        nvmlDeviceGetTemperature=lambda _h, _s: (_ for _ in ()).throw(RuntimeError("unsupported")),
        nvmlDeviceGetPowerUsage=lambda _h: (_ for _ in ()).throw(RuntimeError("unsupported")),
        nvmlShutdown=lambda: None,
    )
    with patch.dict(sys.modules, {"pynvml": fake_partial}):
        snap_partial = capture_nvml_snapshot()
        assert snap_partial.available is True
        assert snap_partial.driver_version == "570.00"
        assert snap_partial.free_mib == pytest.approx(7168.0)
        assert snap_partial.gpu_util_pct is None
        assert snap_partial.temperature_c is None
        assert snap_partial.power_w is None

    # 7. check_vram_available with mocked NVML + fallback torch.cuda.mem_get_info
    with patch.dict(sys.modules, {"pynvml": fake_partial}):
        ok, free, msg = check_vram_available(estimated_required_mib=500.0, headroom_mib=512)
        assert ok is True and free == pytest.approx(7168.0) and "free" in msg
        ok_low, free_low, msg_low = check_vram_available(
            estimated_required_mib=7000.0, headroom_mib=1024
        )
        assert ok_low is False and free_low == pytest.approx(7168.0)
        assert "Insufficient" in msg_low

    with (
        patch.dict(sys.modules, {"pynvml": fake_init_fail}),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(2048 * 1024 * 1024, 8192 * 1024 * 1024)),
    ):
        ok_fb, free_fb, _ = check_vram_available(estimated_required_mib=512.0, headroom_mib=512)
        assert ok_fb is True and free_fb == pytest.approx(2048.0)

    with (
        patch.dict(sys.modules, {"pynvml": fake_init_fail}),
        patch("torch.cuda.is_available", return_value=False),
    ):
        ok_none, free_none, msg_none = check_vram_available(
            estimated_required_mib=512.0, headroom_mib=512
        )
        assert ok_none is False and free_none is None and "Unable" in msg_none
