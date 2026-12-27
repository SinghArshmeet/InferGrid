"""Trusted offline TensorRT 11 engine builder (runs in an isolated subprocess).

Design guarantees:
- Never executes inside the FastAPI control-plane process.
- Verifies source ONNX artifact SHA-256, graph validity, external-data safety,
  and absence of unauthorized custom operator domains before parsing.
- Uses TensorRT 11 strongly typed networks (``builder.create_network()``) with
  NO deprecated ``BuilderFlag.FP16``/``INT8``/``BF16`` flags.
- Controls ``BuilderFlag.TF32`` explicitly (disabled by default for strict FP32).
- Uses deterministic ONNX FP32 -> FP16 conversion for FP16 engines without
  mutating original FP32 ONNX artifacts or source weights.
- Samples peak build VRAM via NVML/CUDA independently of PyTorch allocator.
- Publishes ``.engine`` + ``.manifest.json`` atomically through
  ``TensorRTEngineCache`` under a per-key POSIX ``flock``.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.onnx.validation import inspect_and_validate_onnx_artifact
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.tensorrt.cache import TensorRTEngineCache
from engine.tensorrt.contracts import (
    DEFAULT_BUILDER_OPT_LEVEL,
    DEFAULT_WORKSPACE_LIMIT_BYTES,
    MANIFEST_SCHEMA_VERSION,
    TRUSTED_BUILDER_ID,
    TensorRTBuildConfig,
    TensorRTEngineManifest,
    TensorRTOptimizationProfile,
    TensorRTPrecisionMode,
    compute_engine_cache_key,
    compute_file_sha256,
    resolve_manifest_signing_key,
)
from engine.tensorrt.precision_convert import convert_onnx_fp32_to_fp16

logger = logging.getLogger(__name__)


def _bytes_to_mib(val: int | None) -> float | None:
    if val is None:
        return None
    return round(val / (1024.0 * 1024.0), 2)


def _trt_dtype_to_str(dtype: Any, trt_mod: Any) -> str:
    if dtype == trt_mod.float32:
        return "float32"
    if dtype == trt_mod.float16:
        return "float16"
    raise EngineError(
        EngineErrorCode.UNSUPPORTED_DTYPE,
        f"Unsupported TensorRT tensor dtype: {dtype!r}.",
    )


def _probe_gpu_env() -> dict[str, str]:
    """Read exact GPU, driver, CUDA runtime, cuDNN, and TensorRT versions."""
    import torch

    import tensorrt as trt

    if not torch.cuda.is_available():
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DEVICE,
            "CUDA GPU is required to build TensorRT engines.",
        )
    props = torch.cuda.get_device_properties(0)
    cc = f"{props.major}.{props.minor}"
    cuda_rt = str(torch.version.cuda or "unknown")
    cudnn_ver_fn: Any = torch.backends.cudnn.version
    cudnn_v = str(cudnn_ver_fn() or "unknown")
    driver = "unknown"
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            driver = str(pynvml.nvmlSystemGetDriverVersion())
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        logger.debug("nvml_driver_probe_failed", exc_info=exc)
    return {
        "tensorrt_version": str(trt.__version__),
        "cuda_runtime_version": cuda_rt,
        "driver_version": driver,
        "cudnn_version": cudnn_v,
        "gpu_name": str(props.name),
        "gpu_compute_capability": cc,
    }


def _read_nvml_used_bytes() -> int | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).used)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


class _WarningCollectorLogger:
    """Thin TensorRT logger capturing warnings and errors deterministically."""

    warnings: list[str]

    def __new__(cls, trt_mod: Any) -> Any:
        warnings_list: list[str] = []

        class _Logger(trt_mod.ILogger):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.warnings: list[str] = warnings_list

            def log(self, severity: Any, msg: str) -> None:
                if severity <= trt_mod.ILogger.Severity.WARNING:
                    text = str(msg).strip()
                    if text and len(self.warnings) < 64:
                        self.warnings.append(text)

        return _Logger()


def _build_engine_in_current_process(
    *,
    source_onnx: Path,
    expected_onnx_sha256: str,
    source_weights_sha256: str,
    model_architecture: str,
    build_config: TensorRTBuildConfig,
    cache: TensorRTEngineCache,
    force_rebuild: bool = False,
) -> tuple[Path, Path, TensorRTEngineManifest, bool]:
    """Compile and cache a TensorRT 11 engine inside this dedicated builder process.

    Returns ``(engine_path, manifest_path, manifest, cache_hit)``.
    """
    import tensorrt as trt

    # Fail closed before compiling if server signing key is not configured.
    signing_key = resolve_manifest_signing_key()

    # 1. Verify source ONNX integrity and security (no custom domains, safe external data).
    inspection = inspect_and_validate_onnx_artifact(
        source_onnx,
        expected_sha256=expected_onnx_sha256,
        allow_custom_domains=False,
    )
    if len(inspection.inputs) != 1 or len(inspection.outputs) != 1:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"Expected single-input/single-output ONNX model, got "
            f"{len(inspection.inputs)} inputs / {len(inspection.outputs)} outputs.",
        )

    env = _probe_gpu_env()
    cache_key = compute_engine_cache_key(
        source_onnx_sha256=inspection.sha256,
        build_config=build_config,
        tensorrt_version=env["tensorrt_version"],
        cuda_runtime_version=env["cuda_runtime_version"],
        gpu_compute_capability=env["gpu_compute_capability"],
    )

    cache.cleanup_stale_temps()
    with cache.build_lock(cache_key):
        if not force_rebuild:
            cached = cache.get_verified(
                cache_key,
                signing_key=signing_key,
                require_signature=True,
                current_tensorrt_version=env["tensorrt_version"],
                current_compute_capability=env["gpu_compute_capability"],
                expected_source_onnx_sha256=inspection.sha256,
            )
            if cached is not None:
                eng_path, manifest = cached
                return eng_path, cache.manifest_path(cache_key), manifest, True

        # 2. Prepare ONNX bytes (original FP32 or deterministic FP16 strongly typed graph).
        conv_warnings: tuple[str, ...] = ()
        if build_config.precision == "fp16":
            onnx_bytes, conv_warnings = convert_onnx_fp32_to_fp16(
                source_onnx,
                fp16_io=build_config.fp16_io,
            )
        else:
            onnx_bytes = source_onnx.read_bytes()

        # 3. Monitor peak device-wide VRAM while compiling.
        stop_evt = threading.Event()
        peak_used_bytes: list[int] = []
        base_used = _read_nvml_used_bytes()
        if base_used is not None:
            peak_used_bytes.append(base_used)

        def _poll_vram() -> None:
            while not stop_evt.wait(0.1):
                cur = _read_nvml_used_bytes()
                if cur is not None:
                    peak_used_bytes.append(cur)

        poll_thread = threading.Thread(target=_poll_vram, daemon=True)
        poll_thread.start()

        t_build0 = time.perf_counter()
        trt_logger = _WarningCollectorLogger(trt)
        builder = None
        network = None
        parser = None
        config = None
        serialized = None
        timing_cache_hit = False
        timing_cache_obj = None
        try:
            builder = trt.Builder(trt_logger)
            # TensorRT 11: strongly typed by default (no redundant STRONGLY_TYPED flag).
            network = builder.create_network()
            parser = trt.OnnxParser(network, trt_logger)
            if not parser.parse(onnx_bytes):
                errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"TensorRT ONNX parser failed ({len(errs)} error(s)): {errs[:5]}",
                )

            # Reject unexpected custom plugin layers.
            has_plugins = False
            plugin_types = {trt.LayerType.PLUGIN, trt.LayerType.PLUGIN_V2}
            plugin_v3 = getattr(trt.LayerType, "PLUGIN_V3", None)
            if plugin_v3 is not None:
                plugin_types.add(plugin_v3)
            for idx in range(network.num_layers):
                layer = network.get_layer(idx)
                if layer.type in plugin_types:
                    has_plugins = True
                    break
            if has_plugins:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "Parsed ONNX graph requires unauthorized TensorRT plugin layer(s).",
                )

            config = builder.create_builder_config()
            config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE, int(build_config.workspace_limit_bytes)
            )
            if hasattr(config, "builder_optimization_level"):
                config.builder_optimization_level = int(build_config.builder_opt_level)
            if hasattr(config, "avg_timing_iterations"):
                config.avg_timing_iterations = int(build_config.avg_timing_iterations)

            # Explicit TF32 control (TF32 is hardware compute permission, distinct from FP16).
            if hasattr(trt.BuilderFlag, "TF32"):
                if build_config.allow_tf32:
                    config.set_flag(trt.BuilderFlag.TF32)
                else:
                    config.clear_flag(trt.BuilderFlag.TF32)

            # Optimization profile for dynamic batch axis.
            inp_tensor = network.get_input(0)
            out_tensor = network.get_output(0)
            if str(inp_tensor.name) != build_config.profile.input_name:
                raise EngineError(
                    EngineErrorCode.INVALID_INPUT,
                    f"Profile input_name '{build_config.profile.input_name}' does not match "
                    f"parsed ONNX input '{inp_tensor.name}'.",
                )
            opt_profile = builder.create_optimization_profile()
            opt_profile.set_shape(
                build_config.profile.input_name,
                build_config.profile.min_shape,
                build_config.profile.opt_shape,
                build_config.profile.max_shape,
            )
            config.add_optimization_profile(opt_profile)

            # Separate TensorRT timing cache (NOT mixed with engine cache).
            if build_config.use_timing_cache and hasattr(config, "create_timing_cache"):
                tc_path = cache.timing_cache_path(
                    tensorrt_version=env["tensorrt_version"],
                    compute_capability=env["gpu_compute_capability"],
                )
                tc_data = tc_path.read_bytes() if tc_path.is_file() else b""
                timing_cache_hit = bool(tc_data)
                timing_cache_obj = config.create_timing_cache(tc_data)
                config.set_timing_cache(timing_cache_obj, ignore_mismatch=False)

            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "TensorRT build_serialized_network returned None "
                    f"(warnings={trt_logger.warnings[-5:]}).",
                )
            engine_bytes = bytes(serialized)
            num_layers = int(network.num_layers)
            inp_dtype = _trt_dtype_to_str(inp_tensor.dtype, trt)
            out_dtype = _trt_dtype_to_str(out_tensor.dtype, trt)
            inp_pattern = tuple(int(d) for d in inp_tensor.shape)
            out_pattern = tuple(int(d) for d in out_tensor.shape)
            out_name = str(out_tensor.name)

            if build_config.use_timing_cache and timing_cache_obj is not None:
                cache.save_timing_cache_atomic(
                    tensorrt_version=env["tensorrt_version"],
                    compute_capability=env["gpu_compute_capability"],
                    cache_bytes=bytes(timing_cache_obj.serialize()),
                )
        finally:
            stop_evt.set()
            poll_thread.join(timeout=2.0)
            build_duration_s = round(time.perf_counter() - t_build0, 4)
            all_warnings = tuple(dict.fromkeys([*conv_warnings, *trt_logger.warnings]))
            del serialized, parser, config, network, builder
            gc.collect()

        # Verify engine SHA-256 and persist manifest atomically.
        import hashlib

        engine_sha = hashlib.sha256(engine_bytes).hexdigest()
        pmode = build_config.precision_mode
        weight_prec = "fp16" if build_config.precision == "fp16" else "fp32"
        inter_prec = (
            "fp16"
            if pmode in {TensorRTPrecisionMode.FP16_PURE, TensorRTPrecisionMode.FP16_MIXED_FP32_IO}
            else ("fp32_tf32" if build_config.allow_tf32 else "fp32")
        )
        peak_vram_mib = _bytes_to_mib(max(peak_used_bytes)) if peak_used_bytes else None

        manifest = TensorRTEngineManifest(
            schema_version=MANIFEST_SCHEMA_VERSION,
            trusted_builder=TRUSTED_BUILDER_ID,
            cache_key=cache_key,
            model_architecture=model_architecture,
            source_onnx_sha256=inspection.sha256,
            source_weights_sha256=source_weights_sha256.strip().lower(),
            engine_sha256=engine_sha,
            engine_size_bytes=len(engine_bytes),
            tensorrt_version=env["tensorrt_version"],
            cuda_runtime_version=env["cuda_runtime_version"],
            driver_version=env["driver_version"],
            cudnn_version=env["cudnn_version"],
            gpu_name=env["gpu_name"],
            gpu_compute_capability=env["gpu_compute_capability"],
            input_name=build_config.profile.input_name,
            input_shape_pattern=inp_pattern,
            input_dtype=inp_dtype,
            output_name=out_name,
            output_shape_pattern=out_pattern,
            output_dtype=out_dtype,
            precision=build_config.precision,
            precision_mode=pmode.value,
            weight_precision=weight_prec,
            intermediate_precision=inter_prec,
            allow_tf32=bool(build_config.allow_tf32),
            strongly_typed=True,
            profile=build_config.profile,
            workspace_limit_bytes=int(build_config.workspace_limit_bytes),
            builder_opt_level=int(build_config.builder_opt_level),
            avg_timing_iterations=int(build_config.avg_timing_iterations),
            build_duration_s=build_duration_s,
            peak_build_vram_mib=peak_vram_mib,
            num_layers=num_layers,
            timing_cache_used=bool(build_config.use_timing_cache),
            timing_cache_hit=timing_cache_hit,
            created_at_utc=datetime.now(tz=UTC).isoformat(),
            has_custom_plugins=False,
            build_warnings=all_warnings,
        ).signed(signing_key)
        eng_dest, man_dest = cache.put_atomic(
            cache_key, engine_bytes=engine_bytes, manifest=manifest
        )
        return eng_dest, man_dest, manifest, False


def build_engine_subprocess(
    *,
    source_onnx: Path,
    expected_onnx_sha256: str,
    source_weights_sha256: str,
    model_architecture: str,
    build_config: TensorRTBuildConfig,
    cache_dir: Path,
    force_rebuild: bool = False,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Compile a TensorRT engine strictly in an isolated child subprocess.

    Prevents CUDA builder contexts or transient builder peak VRAM from ever
    contaminating the FastAPI control plane or active serving worker.
    """
    cmd = [
        sys.executable,
        "-m",
        "engine.tensorrt.builder",
        "--onnx",
        str(source_onnx),
        "--onnx-sha256",
        expected_onnx_sha256,
        "--weights-sha256",
        source_weights_sha256,
        "--arch",
        model_architecture,
        "--input-name",
        build_config.profile.input_name,
        "--shape",
        ",".join(str(d) for d in build_config.profile.non_batch_shape),
        "--min-batch",
        str(build_config.profile.min_batch),
        "--opt-batch",
        str(build_config.profile.opt_batch),
        "--max-batch",
        str(build_config.profile.max_batch),
        "--precision",
        build_config.precision,
        "--workspace-bytes",
        str(build_config.workspace_limit_bytes),
        "--opt-level",
        str(build_config.builder_opt_level),
        "--avg-timing-iters",
        str(build_config.avg_timing_iterations),
        "--cache-dir",
        str(cache_dir),
    ]
    if build_config.allow_tf32:
        cmd.append("--allow-tf32")
    if build_config.fp16_io:
        cmd.append("--fp16-io")
    if not build_config.use_timing_cache:
        cmd.append("--no-timing-cache")
    if force_rebuild:
        cmd.append("--force-rebuild")

    proc = subprocess.run(  # noqa: S603 — fixed internal python -m argv, shell=False
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Isolated TensorRT build subprocess failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[-1000:]}",
        )
    last_line = proc.stdout.strip().splitlines()[-1]
    result = json.loads(last_line)
    if not isinstance(result, dict):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "TensorRT build subprocess returned malformed JSON summary.",
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferGrid trusted offline TensorRT 11 builder")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--onnx-sha256", required=True)
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--input-name", default="input")
    parser.add_argument(
        "--shape", required=True, help="Comma-separated non-batch dims e.g. 3,224,224"
    )
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=16)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--fp16-io", action="store_true")
    parser.add_argument("--workspace-bytes", type=int, default=DEFAULT_WORKSPACE_LIMIT_BYTES)
    parser.add_argument("--opt-level", type=int, default=DEFAULT_BUILDER_OPT_LEVEL)
    parser.add_argument("--avg-timing-iters", type=int, default=1)
    parser.add_argument("--no-timing-cache", action="store_true")
    parser.add_argument("--cache-dir", default="artifacts/tensorrt")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    non_batch = tuple(int(x) for x in args.shape.split(",") if x.strip())
    profile = TensorRTOptimizationProfile(
        input_name=args.input_name,
        non_batch_shape=non_batch,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
    )
    bcfg = TensorRTBuildConfig(
        profile=profile,
        precision=args.precision,
        allow_tf32=args.allow_tf32,
        fp16_io=args.fp16_io,
        workspace_limit_bytes=args.workspace_bytes,
        builder_opt_level=args.opt_level,
        avg_timing_iterations=args.avg_timing_iters,
        use_timing_cache=not args.no_timing_cache,
    )
    cache = TensorRTEngineCache(Path(args.cache_dir))
    eng_path, man_path, manifest, cache_hit = _build_engine_in_current_process(
        source_onnx=Path(args.onnx),
        expected_onnx_sha256=args.onnx_sha256,
        source_weights_sha256=args.weights_sha256,
        model_architecture=args.arch,
        build_config=bcfg,
        cache=cache,
        force_rebuild=args.force_rebuild,
    )
    # Also refresh actual file sha check on returned engine for caller convenience.
    assert compute_file_sha256(eng_path) == manifest.engine_sha256  # noqa: S101
    print(
        json.dumps(
            {
                "engine_path": str(eng_path),
                "manifest_path": str(man_path),
                "cache_key": manifest.cache_key,
                "cache_hit": cache_hit,
                "engine_sha256": manifest.engine_sha256,
                "engine_size_bytes": manifest.engine_size_bytes,
                "build_duration_s": manifest.build_duration_s,
                "peak_build_vram_mib": manifest.peak_build_vram_mib,
                "precision_mode": manifest.precision_mode,
                "allow_tf32": manifest.allow_tf32,
                "profile": manifest.profile.profile_id,
                "timing_cache_hit": manifest.timing_cache_hit,
                "num_layers": manifest.num_layers,
                "warnings": list(manifest.build_warnings),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
