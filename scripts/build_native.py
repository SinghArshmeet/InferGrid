"""Build helper for InferGrid's optional C++17 / CUDA native extension.

Never modifies global ``PATH``, ``LD_LIBRARY_PATH``, or GCC alternatives.
Selects an isolated user-local CUDA Toolkit (``$HOME/opt/cuda-13.2``) and
version-specific host compiler (``g++-14`` / ``g++-15``) cleanly per build.
Limits parallel Ninja jobs based on available WSL memory to avoid OOM pressure.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_SRC_DIR = REPO_ROOT / "native"
DEFAULT_BUILD_DIR = NATIVE_SRC_DIR / "build"
DEFAULT_USER_CUDA_HOME = Path.home() / "opt" / "cuda-13.2"


def _detect_cuda_home(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home:
        candidates.append(Path(env_home))
    candidates.append(DEFAULT_USER_CUDA_HOME)
    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path:
        candidates.append(Path(nvcc_on_path).resolve().parent.parent)

    for cand in candidates:
        if (cand / "bin" / "nvcc").is_file():
            return cand
    raise SystemExit(
        "CUDA Toolkit (nvcc) not found. Checked: "
        + ", ".join(str(c) for c in candidates)
        + ". Install CUDA Toolkit 13.2 to $HOME/opt/cuda-13.2 or pass --cuda-home."
    )


def _detect_host_compiler(explicit: str | None) -> tuple[Path, Path]:
    if explicit:
        cxx = shutil.which(explicit)
        if not cxx:
            raise SystemExit(f"Specified host compiler '{explicit}' not found on PATH.")
        cxx_path = Path(cxx)
        cc_name = cxx_path.name.replace("g++", "gcc")
        cc = shutil.which(cc_name)
        return (Path(cc) if cc else cxx_path), cxx_path

    for ver in ("14", "15", "13"):
        gxx = shutil.which(f"g++-{ver}")
        gcc = shutil.which(f"gcc-{ver}")
        if gxx and gcc:
            return Path(gcc), Path(gxx)
    gxx_def = shutil.which("g++")
    gcc_def = shutil.which("gcc")
    if gxx_def and gcc_def:
        return Path(gcc_def), Path(gxx_def)
    raise SystemExit("No compatible gcc/g++ compiler found. Install gcc-14 g++-14.")


def _detect_pybind11_cmakedir() -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "pybind11", "--cmakedir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise SystemExit(
            "pybind11 not installed in active Python environment. "
            "Run via `uv run --group gpu --group cuda-dev python scripts/build_native.py`."
        )
    return proc.stdout.strip()


def _safe_parallel_jobs(explicit: int | None) -> int:
    if explicit is not None:
        return max(1, explicit)
    avail_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
                break
    except OSError:
        pass
    avail_gib = avail_kb / (1024.0 * 1024.0) if avail_kb > 0 else 4.0
    cpu_count = os.cpu_count() or 2
    # Budget ~2 GiB per nvcc/g++ compile job, capped at 4 for responsive WSL2 memory headroom.
    return max(1, min(4, cpu_count, int(avail_gib // 2.0)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build InferGrid optional CUDA extension")
    parser.add_argument("--cuda-home", default=None)
    parser.add_argument("--host-compiler", default=None)
    parser.add_argument("--arch", default="89")
    parser.add_argument(
        "--build-type",
        default="Release",
        choices=["Release", "RelWithDebInfo", "Debug"],
    )
    parser.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR))
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--no-python", action="store_true")
    parser.add_argument("--no-cpp-tests", action="store_true")
    args = parser.parse_args(argv)

    cuda_home = _detect_cuda_home(args.cuda_home)
    cc_path, cxx_path = _detect_host_compiler(args.host_compiler)
    cmake_bin = shutil.which("cmake")
    ninja_bin = shutil.which("ninja")
    if not cmake_bin:
        raise SystemExit("cmake not found. Install cmake.")
    if not ninja_bin:
        raise SystemExit("ninja not found. Install ninja-build.")

    jobs = _safe_parallel_jobs(args.jobs)
    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    cmake_args = [
        cmake_bin,
        "-S",
        str(NATIVE_SRC_DIR),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        f"-DCMAKE_C_COMPILER={cc_path}",
        f"-DCMAKE_CXX_COMPILER={cxx_path}",
        f"-DCMAKE_CUDA_COMPILER={cuda_home / 'bin' / 'nvcc'}",
        f"-DCMAKE_CUDA_HOST_COMPILER={cxx_path}",
        f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}",
        f"-DCUDAToolkit_ROOT={cuda_home}",
        f"-DINFERGRID_BUILD_PYTHON_BINDINGS={'OFF' if args.no_python else 'ON'}",
        f"-DINFERGRID_BUILD_CPP_TESTS={'OFF' if args.no_cpp_tests else 'ON'}",
    ]
    if not args.no_python:
        pb_dir = _detect_pybind11_cmakedir()
        cmake_args.append(f"-DPython_EXECUTABLE={sys.executable}")
        cmake_args.append(f"-Dpybind11_DIR={pb_dir}")

    env = os.environ.copy()
    # Build-process-scoped PATH only; global shell env untouched.
    env["CUDA_HOME"] = str(cuda_home)
    env["PATH"] = f"{cuda_home / 'bin'}:{env.get('PATH', '')}"

    print(f"CUDA_HOME={cuda_home}")
    print(f"CC={cc_path} CXX={cxx_path}")
    print(f"ARCH=sm_{args.arch} BUILD_TYPE={args.build_type} JOBS={jobs}")
    print(f"BUILD_DIR={build_dir}")

    cfg = subprocess.run(cmake_args, env=env, check=False)  # noqa: S603
    if cfg.returncode != 0:
        return cfg.returncode

    bld = subprocess.run(  # noqa: S603
        [cmake_bin, "--build", str(build_dir), "--parallel", str(jobs)],
        env=env,
        check=False,
    )
    return bld.returncode


if __name__ == "__main__":
    raise SystemExit(main())
