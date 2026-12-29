"""Pure-Python discovery for the optional ``_infergrid_cuda`` native extension.

Never initializes CUDA or calls ``cudaGetDeviceCount`` during import or discovery,
preserving CPU-only CI environments and the zero-CUDA-in-parent invariant.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NATIVE_BUILD_PYTHON_DIR = REPO_ROOT / "native" / "build" / "python"


@dataclass(frozen=True)
class NativeExtensionStatus:
    """Immutable availability summary for the optional compiled CUDA extension."""

    available: bool
    module_path: str | None
    build_info: dict[str, object] | None
    reason: str | None


def _find_built_extension(search_dir: Path | None = None) -> Path | None:
    target = search_dir if search_dir is not None else DEFAULT_NATIVE_BUILD_PYTHON_DIR
    if not target.is_dir():
        return None
    matches = sorted(target.glob("_infergrid_cuda*.so"))
    return matches[0] if matches else None


def load_native_module(*, search_dir: Path | None = None) -> ModuleType | None:
    """Load ``_infergrid_cuda`` if installed or built locally; return ``None`` otherwise."""
    try:
        return importlib.import_module("_infergrid_cuda")
    except ImportError:
        pass

    candidate = _find_built_extension(search_dir)
    if candidate is None:
        return None

    spec = importlib.util.spec_from_file_location("_infergrid_cuda", candidate)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_native_extension_status(*, search_dir: Path | None = None) -> NativeExtensionStatus:
    """Inspect whether the optional native extension can be loaded (zero CUDA init)."""
    try:
        mod = load_native_module(search_dir=search_dir)
    except Exception as exc:
        return NativeExtensionStatus(
            available=False,
            module_path=None,
            build_info=None,
            reason=f"Failed to load _infergrid_cuda: {type(exc).__name__}: {exc}",
        )

    if mod is None:
        return NativeExtensionStatus(
            available=False,
            module_path=None,
            build_info=None,
            reason=(
                "Optional _infergrid_cuda extension is not built. "
                "Run `python scripts/build_native.py` with CUDA Toolkit 13.2."
            ),
        )

    info: dict[str, object] | None = None
    build_info_fn = getattr(mod, "build_info", None)
    if callable(build_info_fn):
        raw = build_info_fn()
        if isinstance(raw, dict):
            info = dict(raw)

    mod_file = getattr(mod, "__file__", None)
    return NativeExtensionStatus(
        available=True,
        module_path=str(mod_file) if mod_file is not None else None,
        build_info=info,
        reason=None,
    )
