"""Benchmark suite orchestrator with resource safety and partial-result preservation."""

from __future__ import annotations

import gc
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from benchmarks.config import (
    BenchmarkConfig,
    BenchmarkMode,
    DeviceType,
    ExperimentStatus,
    ModelName,
    Precision,
    validate_device_precision,
)
from benchmarks.correctness import CorrectnessResult, compare_outputs
from benchmarks.hardware import (
    capture_nvml_snapshot,
    capture_process_gpu_memory,
    check_vram_available,
    collect_hardware_environment,
    read_system_memory,
)
from benchmarks.metrics import compute_latency_stats, compute_speedup, compute_throughput
from benchmarks.models import build_model, estimate_activation_memory_mib, generate_input_batch
from benchmarks.timing import measure_cpu, measure_cuda_end_to_end, measure_cuda_model_only


@dataclass
class ExperimentRecord:
    """Measured outcome (or skip/failure record) for one benchmark configuration."""

    model: str
    weights_id: str
    pretrained_loaded: bool
    model_warning: str | None
    parameter_count: int
    weight_size_mib: float
    device: str
    precision: str
    mode: str
    batch_size: int
    input_shape: list[int]
    seed: int
    status: str
    reason: str | None = None
    timing_method: str | None = None
    throughput_type: str = "sequential"
    warmup_iterations: int = 0
    measured_iterations: int = 0
    repetitions: int = 0
    allow_tf32: bool = False
    cpu_threads: int | None = None
    interop_threads: int | None = None
    cold_start_load_ms: float | None = None
    cold_start_first_inference_ms: float | None = None
    latency_stats: dict[str, Any] | None = None
    samples_per_second: float | None = None
    batches_per_second: float | None = None
    total_elapsed_s: float | None = None
    raw_latencies_ms: list[float] = field(default_factory=list)
    repetition_medians_ms: list[float] = field(default_factory=list)
    process_gpu_memory: dict[str, Any] | None = None
    nvml_before: dict[str, Any] | None = None
    nvml_after: dict[str, Any] | None = None
    system_memory_after: dict[str, Any] | None = None


@dataclass
class SuiteResult:
    """Top-level result artifact for a complete (or interrupted) benchmark run."""

    run_id: str
    timestamp_utc: str
    completed: bool
    interrupted: bool
    config: dict[str, Any]
    hardware: dict[str, Any]
    experiments: list[ExperimentRecord] = field(default_factory=list)
    correctness: list[CorrectnessResult] = field(default_factory=list)
    comparisons: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _generate_run_id(profile: str) -> str:
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    return f"{stamp}_{profile}_{suffix}"


def _configure_torch_runtime(config: BenchmarkConfig) -> tuple[int, int]:
    import torch

    if config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
        torch.backends.cudnn.allow_tf32 = config.allow_tf32
        torch.backends.cudnn.benchmark = False
    return int(torch.get_num_threads()), int(torch.get_num_interop_threads())


def _cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _build_comparisons(experiments: list[ExperimentRecord]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int, str, str], ExperimentRecord] = {}
    for rec in experiments:
        if rec.status == ExperimentStatus.COMPLETED.value and rec.latency_stats is not None:
            by_key[(rec.model, rec.mode, rec.batch_size, rec.device, rec.precision)] = rec

    comparisons: list[dict[str, Any]] = []
    seen_keys = sorted({(k[0], k[1], k[2]) for k in by_key})
    for model, mode, batch_size in seen_keys:
        cpu_fp32 = by_key.get((model, mode, batch_size, "cpu", "fp32"))
        gpu_fp32 = by_key.get((model, mode, batch_size, "cuda", "fp32"))
        gpu_fp16 = by_key.get((model, mode, batch_size, "cuda", "fp16"))

        entry: dict[str, Any] = {
            "model": model,
            "mode": mode,
            "batch_size": batch_size,
            "cpu_fp32_median_ms": (
                cpu_fp32.latency_stats["median_ms"] if cpu_fp32 and cpu_fp32.latency_stats else None
            ),
            "cuda_fp32_median_ms": (
                gpu_fp32.latency_stats["median_ms"] if gpu_fp32 and gpu_fp32.latency_stats else None
            ),
            "cuda_fp16_median_ms": (
                gpu_fp16.latency_stats["median_ms"] if gpu_fp16 and gpu_fp16.latency_stats else None
            ),
            "speedup_cuda_fp32_vs_cpu": None,
            "speedup_cuda_fp16_vs_cpu": None,
            "speedup_cuda_fp16_vs_fp32": None,
            "throughput_ratio_fp16_vs_fp32": None,
        }

        if cpu_fp32 and gpu_fp32 and cpu_fp32.latency_stats and gpu_fp32.latency_stats:
            entry["speedup_cuda_fp32_vs_cpu"] = round(
                compute_speedup(
                    cpu_fp32.latency_stats["median_ms"],
                    gpu_fp32.latency_stats["median_ms"],
                ),
                4,
            )
        if cpu_fp32 and gpu_fp16 and cpu_fp32.latency_stats and gpu_fp16.latency_stats:
            entry["speedup_cuda_fp16_vs_cpu"] = round(
                compute_speedup(
                    cpu_fp32.latency_stats["median_ms"],
                    gpu_fp16.latency_stats["median_ms"],
                ),
                4,
            )
        if gpu_fp32 and gpu_fp16 and gpu_fp32.latency_stats and gpu_fp16.latency_stats:
            entry["speedup_cuda_fp16_vs_fp32"] = round(
                compute_speedup(
                    gpu_fp32.latency_stats["median_ms"],
                    gpu_fp16.latency_stats["median_ms"],
                ),
                4,
            )
            if gpu_fp32.samples_per_second and gpu_fp16.samples_per_second:
                entry["throughput_ratio_fp16_vs_fp32"] = round(
                    gpu_fp16.samples_per_second / gpu_fp32.samples_per_second,
                    4,
                )

        comparisons.append(entry)
    return comparisons


def _run_single_experiment(
    *,
    model_name: ModelName,
    model_spec_params: dict[str, Any],
    base_state_dict: dict[str, Any],
    device_type: DeviceType,
    precision: Precision,
    mode: BenchmarkMode,
    batch_size: int,
    config: BenchmarkConfig,
    cpu_threads: int,
    interop_threads: int,
    cpu_ref_outputs: dict[tuple[str, int], Any],
    correctness_results: list[CorrectnessResult],
    correctness_seen: set[tuple[str, int, str]],
) -> ExperimentRecord:
    import torch

    base_record = ExperimentRecord(
        model=model_name.value,
        weights_id=model_spec_params["weights_id"],
        pretrained_loaded=model_spec_params["pretrained_loaded"],
        model_warning=model_spec_params["warning"],
        parameter_count=model_spec_params["parameter_count"],
        weight_size_mib=model_spec_params["weight_size_mib"],
        device=device_type.value,
        precision=precision.value,
        mode=mode.value,
        batch_size=batch_size,
        input_shape=[batch_size, *config.input_shape],
        seed=config.seed,
        status=ExperimentStatus.SKIPPED.value,
        warmup_iterations=config.resolved_warmup,
        measured_iterations=config.resolved_iterations,
        repetitions=config.resolved_repetitions,
        allow_tf32=config.allow_tf32,
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
    )

    try:
        validate_device_precision(device_type, precision)
    except ValueError as exc:
        base_record.status = ExperimentStatus.SKIPPED.value
        base_record.reason = str(exc)
        return base_record

    if device_type is DeviceType.CUDA and not torch.cuda.is_available():
        base_record.status = ExperimentStatus.SKIPPED.value
        base_record.reason = "CUDA requested but torch.cuda.is_available() is False."
        return base_record

    dtype = torch.float16 if precision is Precision.FP16 else torch.float32
    dtype_bytes = 2 if precision is Precision.FP16 else 4
    device = torch.device(device_type.value)

    if device_type is DeviceType.CUDA:
        est_mib = estimate_activation_memory_mib(
            model_name=model_name,
            batch_size=batch_size,
            weight_size_mib=model_spec_params["weight_size_mib"],
            dtype_bytes=dtype_bytes,
        )
        ok, _free_mib, msg = check_vram_available(est_mib, config.vram_safety_headroom_mib)
        if not ok:
            base_record.status = ExperimentStatus.SKIPPED.value
            base_record.reason = msg
            return base_record

    nvml_before = asdict(capture_nvml_snapshot()) if device_type is DeviceType.CUDA else None
    model: Any = None
    host_input: Any = None
    device_input: Any = None
    last_output: Any = None

    try:
        load_start = time.perf_counter_ns()
        spec = build_model(model_name, use_pretrained=False, seed=config.seed)
        model = spec.model
        model.load_state_dict(base_state_dict)
        model = model.to(device=device, dtype=dtype)
        model.eval()
        if device_type is DeviceType.CUDA:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        load_ms = (time.perf_counter_ns() - load_start) / 1_000_000.0

        host_input = generate_input_batch(batch_size, config.input_shape, seed=config.seed)

        # Measure cold-start first inference separately (never part of steady state).
        with torch.inference_mode():
            if device_type is DeviceType.CUDA:
                torch.cuda.synchronize()
            first_start = time.perf_counter_ns()
            dev_in_cold = host_input.to(device=device, dtype=dtype)
            cold_out = model(dev_in_cold)
            if device_type is DeviceType.CUDA:
                torch.cuda.synchronize()
            first_ms = (time.perf_counter_ns() - first_start) / 1_000_000.0
            last_output = cold_out.detach().to(device="cpu", dtype=torch.float32)
            del dev_in_cold, cold_out

        # Record numerical correctness once per (model, batch_size, device+precision).
        ref_key = (model_name.value, batch_size)
        if device_type is DeviceType.CPU and precision is Precision.FP32:
            cpu_ref_outputs[ref_key] = last_output
        elif ref_key in cpu_ref_outputs:
            corr_label = f"{device_type.value}_{precision.value}"
            corr_key = (model_name.value, batch_size, corr_label)
            if corr_key not in correctness_seen:
                correctness_seen.add(corr_key)
                correctness_results.append(
                    compare_outputs(
                        cpu_ref_outputs[ref_key],
                        last_output,
                        model_name=model_name.value,
                        batch_size=batch_size,
                        candidate_precision=precision,
                        candidate_label=corr_label,
                    )
                )

        if device_type is DeviceType.CUDA:
            torch.cuda.reset_peak_memory_stats()

        all_latencies_ms: list[float] = []
        rep_medians_ms: list[float] = []
        total_elapsed_s = 0.0
        timing_method = ""

        if mode is BenchmarkMode.MODEL_ONLY:
            device_input = host_input.to(device=device, dtype=dtype)
            if device_type is DeviceType.CUDA:
                torch.cuda.synchronize()
            active_model = model
            active_dev_in = device_input

            def run_model_only() -> Any:
                with torch.inference_mode():
                    return active_model(active_dev_in)

            for _rep in range(config.resolved_repetitions):
                if device_type is DeviceType.CPU:
                    res = measure_cpu(
                        run_model_only,
                        config.resolved_warmup,
                        config.resolved_iterations,
                    )
                else:
                    res = measure_cuda_model_only(
                        run_model_only,
                        config.resolved_warmup,
                        config.resolved_iterations,
                    )
                all_latencies_ms.extend(res.latencies_ms)
                rep_medians_ms.append(compute_latency_stats(res.latencies_ms).median_ms)
                total_elapsed_s += res.total_elapsed_s
                timing_method = res.method
        else:
            active_model = model
            active_host_in = host_input

            def run_end_to_end() -> Any:
                with torch.inference_mode():
                    inp = active_host_in.to(device=device, dtype=dtype)
                    out = active_model(inp)
                    return out.cpu() if device_type is DeviceType.CUDA else out

            for _rep in range(config.resolved_repetitions):
                if device_type is DeviceType.CPU:
                    res = measure_cpu(
                        run_end_to_end,
                        config.resolved_warmup,
                        config.resolved_iterations,
                    )
                else:
                    res = measure_cuda_end_to_end(
                        run_end_to_end,
                        config.resolved_warmup,
                        config.resolved_iterations,
                    )
                all_latencies_ms.extend(res.latencies_ms)
                rep_medians_ms.append(compute_latency_stats(res.latencies_ms).median_ms)
                total_elapsed_s += res.total_elapsed_s
                timing_method = res.method

        stats = compute_latency_stats(all_latencies_ms)
        total_batches = config.resolved_iterations * config.resolved_repetitions
        total_samples = total_batches * batch_size
        samples_per_s, batches_per_s = compute_throughput(
            total_samples=total_samples,
            total_batches=total_batches,
            total_elapsed_s=total_elapsed_s,
        )

        proc_mem = (
            asdict(mem)
            if device_type is DeviceType.CUDA and (mem := capture_process_gpu_memory()) is not None
            else None
        )
        nvml_after = asdict(capture_nvml_snapshot()) if device_type is DeviceType.CUDA else None

        base_record.status = ExperimentStatus.COMPLETED.value
        base_record.timing_method = timing_method
        base_record.cold_start_load_ms = round(load_ms, 3)
        base_record.cold_start_first_inference_ms = round(first_ms, 3)
        base_record.latency_stats = asdict(stats)
        base_record.samples_per_second = round(samples_per_s, 3)
        base_record.batches_per_second = round(batches_per_s, 3)
        base_record.total_elapsed_s = round(total_elapsed_s, 6)
        base_record.raw_latencies_ms = [round(v, 4) for v in all_latencies_ms]
        base_record.repetition_medians_ms = [round(v, 4) for v in rep_medians_ms]
        base_record.process_gpu_memory = proc_mem
        base_record.nvml_before = nvml_before
        base_record.nvml_after = nvml_after
        base_record.system_memory_after = asdict(read_system_memory())
        return base_record

    except torch.OutOfMemoryError as exc:
        base_record.status = ExperimentStatus.OOM.value
        base_record.reason = f"CUDA OOM: {exc}"
        return base_record
    except Exception as exc:
        base_record.status = ExperimentStatus.FAILED.value
        base_record.reason = f"{type(exc).__name__}: {exc}"
        return base_record
    finally:
        del model, host_input, device_input, last_output
        if device_type is DeviceType.CUDA:
            _cleanup_gpu()


def run_benchmark_suite(config: BenchmarkConfig) -> SuiteResult:
    """Execute the configured CPU/GPU benchmark matrix safely and reproducibly."""
    run_id = _generate_run_id(config.profile.value)
    hw = collect_hardware_environment()
    cpu_threads, interop_threads = _configure_torch_runtime(config)

    result = SuiteResult(
        run_id=run_id,
        timestamp_utc=datetime.now(tz=UTC).isoformat(),
        completed=False,
        interrupted=False,
        config={
            "models": [m.value for m in config.models],
            "devices": [d.value for d in config.devices],
            "precisions": [p.value for p in config.precisions],
            "batch_sizes": list(config.batch_sizes),
            "modes": [m.value for m in config.modes],
            "profile": config.profile.value,
            "warmup_iterations": config.resolved_warmup,
            "measured_iterations": config.resolved_iterations,
            "repetitions": config.resolved_repetitions,
            "seed": config.seed,
            "input_shape": list(config.input_shape),
            "allow_tf32": config.allow_tf32,
            "cpu_threads": cpu_threads,
            "interop_threads": interop_threads,
            "vram_safety_headroom_mib": config.vram_safety_headroom_mib,
            "use_pretrained": config.use_pretrained,
        },
        hardware=asdict(hw),
    )

    cpu_ref_outputs: dict[tuple[str, int], Any] = {}
    correctness_seen: set[tuple[str, int, str]] = set()

    try:
        for model_name in config.models:
            spec = build_model(model_name, use_pretrained=config.use_pretrained, seed=config.seed)
            if spec.warning:
                result.warnings.append(f"{model_name.value}: {spec.warning}")
            base_state = {k: v.detach().cpu().clone() for k, v in spec.model.state_dict().items()}
            spec_params = {
                "weights_id": spec.weights_id,
                "pretrained_loaded": spec.pretrained_loaded,
                "warning": spec.warning,
                "parameter_count": spec.parameter_count,
                "weight_size_mib": spec.weight_size_mib,
            }
            del spec
            gc.collect()

            for batch_size in config.batch_sizes:
                for mode in config.modes:
                    for device_type in config.devices:
                        for precision in config.precisions:
                            if device_type is DeviceType.CPU and precision is Precision.FP16:
                                continue
                            print(
                                f"[{run_id}] {model_name.value} | bs={batch_size:>2} | "
                                f"{mode.value:<10} | {device_type.value:<4} {precision.value}",
                                flush=True,
                            )
                            record = _run_single_experiment(
                                model_name=model_name,
                                model_spec_params=spec_params,
                                base_state_dict=base_state,
                                device_type=device_type,
                                precision=precision,
                                mode=mode,
                                batch_size=batch_size,
                                config=config,
                                cpu_threads=cpu_threads,
                                interop_threads=interop_threads,
                                cpu_ref_outputs=cpu_ref_outputs,
                                correctness_results=result.correctness,
                                correctness_seen=correctness_seen,
                            )
                            result.experiments.append(record)
                            if (
                                record.status == ExperimentStatus.COMPLETED.value
                                and record.latency_stats
                            ):
                                print(
                                    f"  -> OK median={record.latency_stats['median_ms']:.3f} ms | "
                                    f"p95={record.latency_stats['p95_ms']:.3f} ms | "
                                    f"tput={record.samples_per_second:.1f} img/s",
                                    flush=True,
                                )
                            else:
                                print(f"  -> {record.status.upper()}: {record.reason}", flush=True)

            # Release per-model reference tensors before moving to the next model.
            for k in list(cpu_ref_outputs.keys()):
                if k[0] == model_name.value:
                    del cpu_ref_outputs[k]
            del base_state
            _cleanup_gpu()

        result.completed = True
    except KeyboardInterrupt:
        result.interrupted = True
        result.warnings.append("Benchmark interrupted by user; partial results preserved.")
    finally:
        result.comparisons = _build_comparisons(result.experiments)

    return result
