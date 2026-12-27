"""Generate 15 reproducible PNG + SVG charts for Phase 11.3 strictly from measured JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-3"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-3"

# RTX 4060 Laptop GPU datasheet reference constants (labeled explicitly as theoretical curves).
RTX4060_DRAM_GBPS = 256.0
RTX4060_FP32_GFLOPS = 14746.0  # ~3072 CUDA cores * 2 FMA * ~2.40 GHz boost (theoretical)


def _save(fig: Any, name: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{name}.png", dpi=140)
    fig.savefig(CHART_DIR / f"{name}.svg")
    plt.close(fig)


def plot_reductions(data: dict[str, Any]) -> None:
    rows = data["sizes"]
    ns = np.array([r["n"] for r in rows], dtype=float)

    # 01 Latency
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for nm, lbl, ls in [
        ("naive", "Naive (global atomic/tree)", "--"),
        ("shared_tree", "Shared-Mem Tree", "-."),
        ("warp_shuffle", "Warp Shuffle", "-"),
        ("hierarchical", "Hierarchical Grid-Stride", "-"),
        ("pytorch_cuda_sum", "PyTorch CUDA sum", ":"),
        ("numpy_sum", "NumPy CPU sum", "--"),
        ("cpu_f64_sum", "CPU FP64 sum", ":"),
    ]:
        ys = [r["stats_ms"][nm]["p50_ms"] for r in rows]
        ax.loglog(ns, ys, marker="o", linestyle=ls, label=lbl, linewidth=1.7)
    ax.set_xlabel("Input Elements N (FP32)")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("Phase 11.3 — Reduction Sum Latency vs Input Size (Warm Clock)")
    ax.legend(fontsize=8)
    _save(fig, "01_reduction_latency")

    # 02 Effective Bandwidth
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for nm, lbl in [
        ("naive", "Naive"),
        ("shared_tree", "Shared-Mem Tree"),
        ("warp_shuffle", "Warp Shuffle"),
        ("hierarchical", "Hierarchical"),
        ("pytorch_cuda_sum", "PyTorch CUDA sum"),
    ]:
        ys = [r["effective_bw_gbps"][nm] for r in rows]
        ax.semilogx(ns, ys, marker="o", label=lbl, linewidth=1.7)
    ax.axhline(
        RTX4060_DRAM_GBPS,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label="Datasheet DRAM (~256 GB/s)",
    )
    ax.axvline(
        24 * 1024 * 1024 / 4,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        label="L2 Cache (24 MB = 6M FP32)",
    )
    ax.set_xlabel("Input Elements N (FP32)")
    ax.set_ylabel("Effective Read Bandwidth (GB/s)")
    ax.set_title("Phase 11.3 — Reduction Effective Bandwidth (L2-Aware)")
    ax.legend(fontsize=8)
    _save(fig, "02_reduction_bandwidth")

    # 03 Block-size sweep
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    sweep = data["block_sweep"]
    for n, ls in [(1_000_000, "--"), (25_000_000, "-")]:
        for var, col in [("hierarchical", "#1f77b4"), ("warp_shuffle", "#ff7f0e")]:
            sub = [s for s in sweep if s["n"] == n and s["variant"] == var]
            xs = [s["block_size"] for s in sub]
            ys = [s["effective_bw_gbps"] for s in sub]
            ax.plot(
                xs, ys, marker="o", linestyle=ls, color=col, label=f"{var} (N={n // 1_000_000}M)"
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512, 1024])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Threads per Block")
    ax.set_ylabel("Effective Read Bandwidth (GB/s)")
    ax.set_title("Phase 11.3 — Reduction Block-Size Sensitivity Sweep")
    ax.legend(fontsize=8.5)
    _save(fig, "03_reduction_block_sweep")

    # 04 Numerical error vs FP64
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for nm, lbl in [
        ("naive", "Naive"),
        ("shared_tree", "Shared-Mem Tree"),
        ("warp_shuffle", "Warp Shuffle"),
        ("hierarchical", "Hierarchical"),
    ]:
        ys = [max(1e-12, r["errors"][nm]["sum_rel_err"]) for r in rows]
        ax.loglog(ns, ys, marker="s", label=lbl)
    ax.set_xlabel("Input Elements N (FP32)")
    ax.set_ylabel("Relative Sum Error vs CPU FP64")
    ax.set_title("Phase 11.3 — Reduction Numerical Accuracy vs CPU FP64")
    ax.legend(fontsize=8.5)
    _save(fig, "04_reduction_error")


def plot_gemm(gemm_data: dict[str, Any], red_data: dict[str, Any]) -> None:
    shapes = gemm_data["shapes"]
    sq = [r for r in shapes if r["label"] == "square"]
    rect = [r for r in shapes if r["label"] != "square"]

    # 05 Square GEMM GFLOP/s
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    xs = [r["m"] for r in sq]
    for nm, lbl, ls in [
        ("naive", "Naive (global mem)", "--"),
        ("tiled_8", "Tiled 8x8", ":"),
        ("tiled_16", "Tiled 16x16", "-."),
        ("tiled_32", "Tiled 32x32", "-."),
        ("reg_blocked", "Reg-Blocked 64x64 (4x4/thr)", "-"),
        ("cublas_pedantic_fp32", "cuBLAS Pedantic FP32 (TF32 OFF)", "-"),
        ("pytorch_cuda_fp32", "PyTorch CUDA FP32 (TF32 OFF)", "--"),
        ("numpy_cpu", "NumPy CPU", ":"),
        ("pytorch_cpu", "PyTorch CPU", ":"),
    ]:
        px, py = [], []
        for x, r in zip(xs, sq, strict=True):
            if nm in r["gflops"] and r["gflops"][nm] > 0:
                px.append(x)
                py.append(r["gflops"][nm])
        if px:
            ax.loglog(px, py, marker="o", linestyle=ls, label=lbl, linewidth=1.7)
    ax.set_xlabel("Square Matrix Dimension N (M=N=K)")
    ax.set_ylabel("Throughput (GFLOP/s, Strict FP32)")
    ax.set_title("Phase 11.3 — Square FP32 GEMM Throughput (TF32 OFF)")
    ax.legend(fontsize=7.8, ncol=2)
    _save(fig, "05_gemm_gflops_square")

    # 06 Tile & register-blocking speedup vs naive
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x_pos = np.arange(len(sq))
    w = 0.2
    for idx, (nm, lbl) in enumerate(
        [
            ("tiled_8", "Tiled 8"),
            ("tiled_16", "Tiled 16"),
            ("tiled_32", "Tiled 32"),
            ("reg_blocked", "Reg-Blocked"),
        ]
    ):
        vals = [r["gflops"][nm] / max(1e-9, r["gflops"]["naive"]) for r in sq]
        ax.bar(x_pos + (idx - 1.5) * w, vals, width=w, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(r["m"]) for r in sq])
    ax.set_xlabel("Square Matrix Dimension N")
    ax.set_ylabel("Speedup vs Naive GEMM (x)")
    ax.set_title("Phase 11.3 — GEMM Optimization Speedup Over Naive Baseline")
    ax.legend(fontsize=8.5)
    _save(fig, "06_gemm_tile_sensitivity")

    # 07 Rectangular inference-like shapes
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    x_pos = np.arange(len(rect))
    w = 0.16
    impls = [
        ("naive", "Naive"),
        ("tiled_16", "Tiled 16"),
        ("reg_blocked", "Reg-Blocked"),
        ("cublas_pedantic_fp32", "cuBLAS Pedantic"),
        ("pytorch_cuda_fp32", "PyTorch CUDA"),
    ]
    for i, (nm, lbl) in enumerate(impls):
        vals = [r["gflops"].get(nm, 0.0) for r in rect]
        ax.bar(x_pos + (i - 2) * w, vals, width=w, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{r['label']}\n({r['m']}x{r['n']}x{r['k']})" for r in rect], fontsize=8.5)
    ax.set_ylabel("Throughput (GFLOP/s)")
    ax.set_title("Phase 11.3 — Rectangular Inference-Like FP32 GEMM Shapes")
    ax.legend(fontsize=8)
    _save(fig, "07_gemm_rectangular")

    # 08 Empirical Roofline (datasheet ceiling curves labeled explicitly)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ai_grid = np.logspace(-1.0, 3.3, 200)
    roof = np.minimum(RTX4060_FP32_GFLOPS, RTX4060_DRAM_GBPS * ai_grid)
    ax.loglog(
        ai_grid,
        roof,
        color="black",
        linewidth=2.0,
        label="Datasheet Ceiling (256 GB/s, 14.7 TFLOP/s FP32*)",
    )

    # Plot Reduction (N=25M, AI = 0.25 FLOP/byte)
    r25 = next(r for r in red_data["sizes"] if r["n"] == 25_000_000)
    red_gflops = (25_000_000.0 / (r25["stats_ms"]["hierarchical"]["p50_ms"] * 1e-3)) / 1e9
    ax.scatter(
        [0.25],
        [red_gflops],
        s=80,
        marker="D",
        color="#d62728",
        zorder=5,
        label="Reduction Hier (N=25M)",
    )

    # Plot GEMM square points
    for nm, lbl, mk in [
        ("naive", "GEMM Naive", "x"),
        ("tiled_16", "GEMM Tiled 16", "^"),
        ("reg_blocked", "GEMM Reg-Blocked", "s"),
        ("cublas_pedantic_fp32", "cuBLAS Pedantic FP32", "o"),
    ]:
        ais = [r["arithmetic_intensity_min"] for r in sq]
        gfs = [r["gflops"][nm] for r in sq if nm in r["gflops"]]
        ax.scatter(ais[: len(gfs)], gfs, s=55, marker=mk, label=lbl, zorder=4)
    ax.set_xlabel("Theoretical Min Arithmetic Intensity (FLOP / Byte)")
    ax.set_ylabel("Achieved Throughput (GFLOP/s)")
    ax.set_title("Phase 11.3 — Empirical Roofline (*Datasheet Theoretical Reference)")
    ax.legend(fontsize=7.8, loc="lower right")
    _save(fig, "08_gemm_roofline")


def plot_postprocess(pp_data: dict[str, Any]) -> None:
    sm_rows = pp_data["softmax"]
    tk_rows = pp_data["topk_fused"]

    # 09 Softmax vs C (B=32)
    b32 = sorted([r for r in sm_rows if r["batch"] == 32], key=lambda x: x["classes"])
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    cs = [r["classes"] for r in b32]
    for nm, lbl in [
        ("multi_stage", "Multi-Stage (3 launches)"),
        ("shared_mem", "Shared-Mem Tree"),
        ("warp_shuffle", "Warp Shuffle"),
        ("fused_online", "Fused Online (1 pass)"),
        ("pytorch_cuda", "PyTorch CUDA softmax"),
    ]:
        ax.loglog(cs, [r["stats_ms"][nm]["p50_ms"] for r in b32], marker="o", label=lbl)
    ax.set_xlabel("Classes C (Batch B=32)")
    ax.set_ylabel("Median Kernel Latency (ms)")
    ax.set_title("Phase 11.3 — Batched Softmax Latency vs Class Count (B=32)")
    ax.legend(fontsize=8.2)
    _save(fig, "09_softmax_latency_by_c")

    # 10 Softmax vs B (C=1000)
    c1k = sorted([r for r in sm_rows if r["classes"] == 1000], key=lambda x: x["batch"])
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bs = [r["batch"] for r in c1k]
    for nm, lbl in [
        ("multi_stage", "Multi-Stage"),
        ("shared_mem", "Shared-Mem Tree"),
        ("warp_shuffle", "Warp Shuffle"),
        ("fused_online", "Fused Online"),
        ("pytorch_cuda", "PyTorch CUDA softmax"),
    ]:
        ax.plot(bs, [r["stats_ms"][nm]["p50_ms"] for r in c1k], marker="o", label=lbl)
    ax.set_xlabel("Batch Size B (Classes C=1,000)")
    ax.set_ylabel("Median Kernel Latency (ms)")
    ax.set_title("Phase 11.3 — Batched Softmax Latency vs Batch Size (C=1,000)")
    ax.legend(fontsize=8.2)
    _save(fig, "10_softmax_latency_by_b")

    # 11 Softmax numerical error vs FP64 (B=32)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for nm, lbl in [
        ("multi_stage", "Multi-Stage"),
        ("shared_mem", "Shared-Mem Tree"),
        ("warp_shuffle", "Warp Shuffle"),
        ("fused_online", "Fused Online"),
    ]:
        ys = [max(1e-10, r["errors"][nm]["max_abs_err"]) for r in b32]
        ax.loglog(cs, ys, marker="s", label=lbl)
    ax.set_xlabel("Classes C (Batch B=32)")
    ax.set_ylabel("Max Absolute Error vs CPU FP64")
    ax.set_title("Phase 11.3 — Softmax Numerical Accuracy vs FP64 Reference")
    ax.legend(fontsize=8.5)
    _save(fig, "11_softmax_error")

    # 12 Top-K / Fused vs Separate vs PyTorch at B=32, C=1000, K=1,5,10
    sub_tk = sorted(
        [r for r in tk_rows if r["batch"] == 32 and r["classes"] == 1000], key=lambda x: x["k"]
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xp = np.arange(len(sub_tk))
    w = 0.2
    for idx, (nm, lbl) in enumerate(
        [
            ("pytorch_softmax_topk", "PyTorch Softmax+TopK"),
            ("separate_cuda", "Separate CUDA (2 launches)"),
            ("fused_cuda", "Fused CUDA (1 launch)"),
            ("topk_logits_only", "Top-K Logits Only"),
        ]
    ):
        ys = [r["resident_stats_ms"][nm]["p50_ms"] for r in sub_tk]
        ax.bar(xp + (idx - 1.5) * w, ys, width=w, label=lbl)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"K={r['k']}" for r in sub_tk])
    ax.set_ylabel("Median Resident Latency (ms)")
    ax.set_title("Phase 11.3 — Fused vs Separate Softmax+Top-K (B=32, C=1,000)")
    ax.legend(fontsize=8.2)
    _save(fig, "12_topk_fused_vs_separate")

    # 13 Launches, intermediate bytes & D2H bytes (B=32, C=1000, K=5)
    r_ref = next(r for r in tk_rows if r["batch"] == 32 and r["classes"] == 1000 and r["k"] == 5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.5))
    cats = ["Full Softmax\n(D2H all probs)", "Separate CUDA\n(Top-5)", "Fused CUDA\n(Top-5)"]
    inter_kb = [0.0, r_ref["intermediate_bytes"]["separate_cuda"] / 1024.0, 0.0]
    d2h_kb = [
        r_ref["host_output_bytes"]["full_softmax_fp32"] / 1024.0,
        r_ref["host_output_bytes"]["topk_probs_idx"] / 1024.0,
        r_ref["host_output_bytes"]["topk_probs_idx"] / 1024.0,
    ]
    xp2 = np.arange(len(cats))
    ax1.bar(xp2 - 0.18, inter_kb, width=0.35, label="VRAM Intermediate (KiB)")
    ax1.bar(xp2 + 0.18, d2h_kb, width=0.35, label="D2H Output Bytes (KiB)")
    ax1.set_xticks(xp2)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylabel("Bytes (KiB, B=32, C=1,000, K=5)")
    ax1.set_title("Memory & PCIe Transfer Footprint")
    ax1.legend(fontsize=8)

    launches_cats = [
        "PyTorch\nSoftmax+TopK",
        "Separate CUDA\n(2 kernels)",
        "Fused CUDA\n(1 kernel)",
        "Top-K Logits\nOnly",
    ]
    l_vals = [
        r_ref["launches"]["pytorch_softmax_topk"],
        r_ref["launches"]["separate_cuda"],
        r_ref["launches"]["fused_cuda"],
        r_ref["launches"]["topk_logits_only"],
    ]
    ax2.bar(
        np.arange(len(launches_cats)), l_vals, color=["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]
    )
    ax2.set_xticks(np.arange(len(launches_cats)))
    ax2.set_xticklabels(launches_cats, fontsize=8.2)
    ax2.set_ylabel("Kernel Launches per Batch")
    ax2.set_title("Kernel Launch Count")
    ax2.set_yticks([0, 1, 2, 3])
    _save(fig, "13_topk_traffic_and_launches")


def plot_imagenetv2(ev_data: dict[str, Any]) -> None:
    models = ev_data["models"]
    methods = [
        ("pytorch_softmax_topk", "PyTorch\nSM+Top5"),
        ("custom_cuda_softmax", "CUDA SM\n+CPU Top5"),
        ("separate_cuda_postproc", "Separate\nCUDA"),
        ("fused_cuda_postproc", "Fused\nCUDA"),
        ("topk_logits_only", "Top-5\nLogits Only"),
    ]

    # 14 Postprocessing latency (total incl D2H + overhead)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    xp = np.arange(len(methods))
    w = 0.36
    for i, mobj in enumerate(models):
        ys = [mobj["methods"][k]["total_ms_p50"] for k, _ in methods]
        ax.bar(xp + (i - 0.5) * w, ys, width=w, label=f"{mobj['model']} (1,000 samples)")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in methods], fontsize=8.5)
    ax.set_ylabel("Median Total Postprocessing Time (ms / 1,000 samples)")
    ax.set_title("Phase 11.3 — Paired ImageNetV2 Postprocessing Latency (5 Alternating Trials)")
    ax.legend(fontsize=8.5)
    _save(fig, "14_imagenetv2_postproc_latency")

    # 15 Accuracy & exact agreement
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.6))
    for _i, mobj in enumerate(models):
        t1 = [mobj["methods"][k]["top1_acc"] * 100.0 for k, _ in methods]
        t5 = [mobj["methods"][k]["top5_acc"] * 100.0 for k, _ in methods]
        ax1.plot(xp, t1, marker="o", label=f"{mobj['model']} Top-1")
        ax1.plot(xp, t5, marker="s", linestyle="--", label=f"{mobj['model']} Top-5")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lbl for _, lbl in methods], fontsize=7.5)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("ImageNetV2 Top-1 / Top-5 Accuracy (1,000 Samples)")
    ax1.legend(fontsize=7.8)

    for i, mobj in enumerate(models):
        ag = [mobj["methods"][k]["top5_exact_agree_vs_f64_ref"] * 100.0 for k, _ in methods]
        ax2.bar(xp + (i - 0.5) * w, ag, width=w, label=mobj["model"])
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, lbl in methods], fontsize=7.5)
    ax2.set_ylim(95.0, 100.5)
    ax2.set_ylabel("Exact Top-5 Agreement vs FP64 Ref (%)")
    ax2.set_title("Exact Top-5 Prediction Agreement")
    ax2.legend(fontsize=8.2)
    _save(fig, "15_imagenetv2_agreement_accuracy")


def main() -> None:
    kernels = json.loads((RES_DIR / "kernels_bench.json").read_text(encoding="utf-8"))
    ev = json.loads((RES_DIR / "imagenetv2_postprocess.json").read_text(encoding="utf-8"))
    plot_reductions(kernels["reductions"])
    plot_gemm(kernels["gemm"], kernels["reductions"])
    plot_postprocess(kernels["postprocess"])
    plot_imagenetv2(ev)
    pngs = sorted(CHART_DIR.glob("*.png"))
    svgs = sorted(CHART_DIR.glob("*.svg"))
    print(f"Generated {len(pngs)} PNG + {len(svgs)} SVG charts in {CHART_DIR}")


if __name__ == "__main__":
    main()
