"""Direct PyTorch evaluation adapter reusing ``benchmarks.models.build_model``."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
from benchmarks.config import ModelName
from benchmarks.models import build_model

from evaluation.adapters.base import BatchExecResult, EvaluationBackendAdapter
from evaluation.contracts import PreprocessingConfig


def _find_cached_weight_sha256(weight_url: str) -> str | None:
    """Return SHA-256 of the matching cached torchvision checkpoint if present."""
    filename = weight_url.rsplit("/", 1)[-1]
    candidate = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / filename
    if not candidate.is_file():
        return None
    h = hashlib.sha256()
    with candidate.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def extract_preprocessing_config(
    model_name: str,
    *,
    precision: str,
) -> PreprocessingConfig:
    """Inspect official torchvision weight enum and its exact preprocessing transform."""
    import torchvision.models as tv_models

    if model_name == "resnet18":
        w = tv_models.ResNet18_Weights.DEFAULT
    elif model_name == "resnet50":
        w = tv_models.ResNet50_Weights.DEFAULT
    elif model_name == "tiny_conv":
        return PreprocessingConfig(
            weight_enum="deterministic_init_seed_42",
            weight_url="local://tiny_conv",
            weight_sha256=None,
            resize_size=(8, 8),
            crop_size=(8, 8),
            rgb_conversion=True,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            interpolation="bilinear",
            input_resolution=(8, 8),
            tensor_dtype=precision,
            tensor_layout="NCHW",
            normalize_in_adapter=False,
        )
    else:
        raise ValueError(f"Unsupported model for evaluation: '{model_name}'")

    tf = w.transforms()
    resize = tuple(int(x) for x in tf.resize_size)
    crop = tuple(int(x) for x in tf.crop_size)
    mean = tuple(float(x) for x in tf.mean)
    std = tuple(float(x) for x in tf.std)
    interp = str(tf.interpolation.name).lower()
    url = str(w.url)
    return PreprocessingConfig(
        weight_enum=str(w),
        weight_url=url,
        weight_sha256=_find_cached_weight_sha256(url),
        resize_size=resize,
        crop_size=crop,
        rgb_conversion=True,
        mean=mean,
        std=std,
        interpolation=interp,
        input_resolution=(crop[0], crop[0] if len(crop) == 1 else crop[1]),
        tensor_dtype=precision,
        tensor_layout="NCHW",
        normalize_in_adapter=True,
    )


def get_torchvision_categories(model_name: str) -> list[str] | None:
    """Return official 1,000-class ImageNet category labels for pretrained models."""
    import torchvision.models as tv_models

    if model_name == "resnet18":
        return list(tv_models.ResNet18_Weights.DEFAULT.meta["categories"])
    if model_name == "resnet50":
        return list(tv_models.ResNet50_Weights.DEFAULT.meta["categories"])
    return None


class PyTorchEvaluationAdapter(EvaluationBackendAdapter):
    """Direct PyTorch evaluator with strict FP32 (TF32 disabled) or explicit FP16."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        precision: str = "fp32",
        allow_tf32: bool = False,
        seed: int = 42,
    ) -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device '{device}'; expected 'cpu' or 'cuda'")
        if precision not in {"fp32", "fp16"}:
            raise ValueError(f"Unsupported precision '{precision}'; expected 'fp32' or 'fp16'")
        if device == "cpu" and precision == "fp16":
            raise ValueError("CPU FP16 evaluation is not supported; use CUDA FP16 or CPU FP32")
        self._model_name = model_name
        self._device = device
        self._precision = precision
        self._allow_tf32 = allow_tf32
        self._seed = seed
        self._model: Any = None
        self._transform: Any = None
        self._torch_version = "unknown"
        self._load_time_s = 0.0
        self._dtype: Any = None
        self._preprocessing = extract_preprocessing_config(model_name, precision=precision)

    @property
    def backend_name(self) -> str:
        return "pytorch"

    @property
    def backend_version(self) -> str:
        return self._torch_version

    @property
    def device(self) -> str:
        return self._device

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def timing_method(self) -> str:
        return "cuda_event" if self._device == "cuda" else "perf_counter_ns"

    @property
    def preprocessing(self) -> PreprocessingConfig:
        return self._preprocessing

    @property
    def model_load_time_s(self) -> float:
        return self._load_time_s

    def load(self) -> None:
        import torch
        import torchvision.models as tv_models
        from torchvision import transforms

        self._torch_version = str(torch.__version__)
        if self._device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested for evaluation, but torch.cuda.is_available() is False"
                )
            torch.backends.cuda.matmul.allow_tf32 = self._allow_tf32
            torch.backends.cudnn.allow_tf32 = self._allow_tf32
            torch.backends.cudnn.benchmark = False

        t0 = time.perf_counter_ns()
        spec = build_model(
            ModelName(self._model_name),
            use_pretrained=(self._model_name != "tiny_conv"),
            seed=self._seed,
        )
        self._dtype = torch.float16 if self._precision == "fp16" else torch.float32
        model = spec.model.to(device=self._device, dtype=self._dtype)
        model.eval()
        self._model = model

        if self._model_name == "resnet18":
            self._transform = tv_models.ResNet18_Weights.DEFAULT.transforms()
        elif self._model_name == "resnet50":
            self._transform = tv_models.ResNet50_Weights.DEFAULT.transforms()
        else:
            self._transform = transforms.Compose([transforms.Resize((8, 8)), transforms.ToTensor()])

        if self._device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._load_time_s = (time.perf_counter_ns() - t0) / 1_000_000_000.0

    def preprocess_image(self, image: Any) -> Any:
        """Convert PIL image to RGB and apply the exact official torchvision transform."""
        rgb = image.convert("RGB")
        return self._transform(rgb)

    def execute_batch(
        self,
        batch_tensor: Any,
        *,
        data_load_ms: float = 0.0,
        preprocess_ms: float = 0.0,
    ) -> BatchExecResult:
        import torch

        if self._model is None:
            raise RuntimeError("Adapter must be loaded before calling execute_batch()")

        with torch.inference_mode():
            if self._device == "cuda":
                e2e_start = time.perf_counter_ns()
                h2d_start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                h2d_end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                kern_end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                d2h_end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]

                h2d_start.record()
                x = batch_tensor.to(device="cuda", dtype=self._dtype, non_blocking=False)
                h2d_end.record()
                out = self._model(x)
                kern_end.record()
                out_cpu = out.to(device="cpu", dtype=torch.float32)
                d2h_end.record()
                torch.cuda.synchronize()
                e2e_ms = (time.perf_counter_ns() - e2e_start) / 1_000_000.0

                return BatchExecResult(
                    logits=out_cpu.numpy(),
                    model_only_ms=float(h2d_end.elapsed_time(kern_end)),
                    end_to_end_ms=e2e_ms + data_load_ms + preprocess_ms,
                    h2d_ms=float(h2d_start.elapsed_time(h2d_end)),
                    d2h_ms=float(kern_end.elapsed_time(d2h_end)),
                )

            t0 = time.perf_counter_ns()
            x = batch_tensor.to(dtype=self._dtype)
            out = self._model(x)
            t1 = time.perf_counter_ns()
            logits_np = out.detach().numpy().astype(np.float32, copy=False)
            model_ms = (t1 - t0) / 1_000_000.0
            return BatchExecResult(
                logits=logits_np,
                model_only_ms=model_ms,
                end_to_end_ms=model_ms + data_load_ms + preprocess_ms,
            )

    def get_peak_memory_mib(self) -> tuple[float | None, float | None]:
        if self._device != "cuda":
            return None, None
        import torch

        alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        res = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
        return alloc, res

    def unload(self) -> None:
        self._model = None
        if self._device == "cuda":
            import torch

            torch.cuda.empty_cache()
