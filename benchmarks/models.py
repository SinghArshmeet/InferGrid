"""Deterministic benchmark models, weights management, and input generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchmarks.config import ModelName


@dataclass(frozen=True)
class ModelSpec:
    """Loaded PyTorch model along with exact provenance and size metadata."""

    name: ModelName
    weights_id: str
    pretrained_loaded: bool
    warning: str | None
    parameter_count: int
    weight_size_mib: float
    model: Any


def _compute_model_sizes(model: Any) -> tuple[int, float]:
    param_count = sum(int(p.numel()) for p in model.parameters())
    param_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    buffer_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
    total_mib = (param_bytes + buffer_bytes) / (1024.0 * 1024.0)
    return param_count, round(total_mib, 3)


def build_tiny_conv_net(seed: int = 42, num_classes: int = 10) -> Any:
    """Construct a small deterministic CNN for fast unit and smoke tests."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(inplace=False),
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=False),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, num_classes),
    )
    model.eval()
    return model


def build_model(
    model_name: ModelName,
    use_pretrained: bool = True,
    seed: int = 42,
) -> ModelSpec:
    """Instantiate a benchmark model with identical weights across device runs.

    Official torchvision weight identifiers are recorded explicitly. If a
    pretrained weight download fails, a clearly flagged randomly initialized
    fallback is used (with a deterministic seed) and a warning is attached.
    """
    import torch

    if model_name is ModelName.TINY_CONV:
        model = build_tiny_conv_net(seed=seed)
        params, size_mib = _compute_model_sizes(model)
        return ModelSpec(
            name=model_name,
            weights_id=f"deterministic_init_seed_{seed}",
            pretrained_loaded=False,
            warning=None,
            parameter_count=params,
            weight_size_mib=size_mib,
            model=model,
        )

    import torchvision.models as tv_models

    if model_name is ModelName.RESNET18:
        weights_enum = tv_models.ResNet18_Weights.DEFAULT
        builder = tv_models.resnet18
    elif model_name is ModelName.RESNET50:
        weights_enum = tv_models.ResNet50_Weights.DEFAULT
        builder = tv_models.resnet50
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    weights_id = str(weights_enum)
    pretrained_loaded = False
    warning: str | None = None

    if use_pretrained:
        try:
            model = builder(weights=weights_enum)
            pretrained_loaded = True
        except Exception as exc:
            torch.manual_seed(seed)
            model = builder(weights=None)
            weights_id = f"random_fallback_seed_{seed} (failed: {weights_enum})"
            warning = (
                f"Failed to download pretrained weights {weights_enum}: {exc}. "
                "Using deterministic random initialization for performance-only run."
            )
    else:
        torch.manual_seed(seed)
        model = builder(weights=None)
        weights_id = f"random_init_seed_{seed}"

    model.eval()
    params, size_mib = _compute_model_sizes(model)
    return ModelSpec(
        name=model_name,
        weights_id=weights_id,
        pretrained_loaded=pretrained_loaded,
        warning=warning,
        parameter_count=params,
        weight_size_mib=size_mib,
        model=model,
    )


def generate_input_batch(
    batch_size: int,
    input_shape: tuple[int, int, int] = (3, 224, 224),
    seed: int = 42,
) -> Any:
    """Generate a reproducible NCHW FP32 CPU tensor for inference benchmarks."""
    import torch

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    c, h, w = input_shape
    return torch.randn((batch_size, c, h, w), generator=generator, dtype=torch.float32)


def estimate_activation_memory_mib(
    model_name: ModelName,
    batch_size: int,
    weight_size_mib: float,
    dtype_bytes: int,
) -> float:
    """Conservatively estimate peak VRAM needed before launching a GPU config.

    Combines model weights, input/output tensors, and an architecture-scaled
    activation/cuDNN workspace margin (never used as a measured result).
    """
    dtype_scale = dtype_bytes / 4.0
    model_mib = weight_size_mib * dtype_scale
    input_mib = (batch_size * 3 * 224 * 224 * dtype_bytes) / (1024.0 * 1024.0)
    per_sample_act_mib = {
        ModelName.TINY_CONV: 2.0,
        ModelName.RESNET18: 22.0,
        ModelName.RESNET50: 70.0,
    }[model_name]
    workspace_mib = 256.0
    return model_mib + input_mib + (batch_size * per_sample_act_mib * dtype_scale) + workspace_mib
