"""Generate Phase 9.5 API & DB performance charts (PNG + SVG).

Reads raw JSON outputs from ``benchmarks/results/phase-09-5/`` and writes
publication-grade PNG and SVG figures to ``docs/benchmarks/charts/phase-09-5/``.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("benchmarks/results/phase-09-5")
OUT_DIR = Path("docs/benchmarks/charts/phase-09-5")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=150)
    fig.savefig(OUT_DIR / f"{stem}.svg")
    plt.close(fig)


def _group_mean(rows: list[dict[str, Any]], model: str, key: str) -> tuple[list[int], list[float]]:
    by_c: dict[int, list[float]] = {}
    for r in rows:
        if r.get("model") != model:
            continue
        c = int(r["concurrency"])
        val: float
        if key == "db_p95":
            val = float(r.get("server", {}).get("pool", {}).get("acquire_p95_ms", 0.0))
        elif key == "peak":
            val = float(r.get("server", {}).get("pool", {}).get("peak_checked_out", 0.0))
        elif key == "sql":
            val = float(
                r.get("server", {}).get("profiler", {}).get("sql_queries_per_req_mean", 0.0)
            )
        elif key == "cpu":
            v = r.get("system", {}).get("server_cpu_mean_pct")
            val = float(v) if v is not None else 0.0
        elif key == "gpu":
            v = r.get("system", {}).get("gpu_util_mean_pct")
            val = float(v) if v is not None else 0.0
        else:
            val = float(r.get(key, 0.0))
        by_c.setdefault(c, []).append(val)
    cs = sorted(by_c)
    return cs, [statistics.fmean(by_c[c]) for c in cs]


def _plot_throughput(
    base: dict[str, Any], opt: dict[str, Any], opt_np: dict[str, Any] | None
) -> None:
    models = [
        ("resnet18_pytorch", "ResNet-18 PyTorch CUDA FP32"),
        ("resnet18_onnxruntime", "ResNet-18 ORT CUDA FP32"),
        ("resnet50_pytorch", "ResNet-50 PyTorch CUDA FP32"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, (mk, title) in zip(axes, models, strict=True):
        bc, by = _group_mean(base["closed_loop"], mk, "rps")
        oc, oy = _group_mean(opt["closed_loop"], mk, "rps")
        ax.plot(bc, by, "o--", color="#c0392b", lw=2, label="Baseline (5+10, ORM)")
        ax.plot(oc, oy, "s-", color="#1f77b4", lw=2.2, label="Optimized (16+16, pre_ping=True)")
        if opt_np is not None:
            nc, ny = _group_mean(opt_np["closed_loop"], mk, "rps")
            if nc:
                ax.plot(
                    nc, ny, "^-", color="#27ae60", lw=2, label="Optimized (16+16, pre_ping=False)"
                )
        ax.set_title(title)
        ax.set_xlabel("Concurrency")
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    axes[0].set_ylabel("Throughput (RPS)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Phase 9.5 — Authenticated Binary HTTP Throughput vs Concurrency", fontweight="bold"
    )
    _save(fig, "throughput_vs_concurrency")


def _plot_latency(base: dict[str, Any], opt: dict[str, Any]) -> None:
    mk = "resnet18_pytorch"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (key, title) in zip(
        axes,
        (
            ("p50_ms", "P50 Latency (ms)"),
            ("p95_ms", "P95 Latency (ms)"),
            ("p99_ms", "P99 Latency (ms)"),
        ),
        strict=True,
    ):
        bc, by = _group_mean(base["closed_loop"], mk, key)
        oc, oy = _group_mean(opt["closed_loop"], mk, key)
        ax.plot(bc, by, "o--", color="#c0392b", lw=2, label="Baseline")
        ax.plot(oc, oy, "s-", color="#1f77b4", lw=2.2, label="Optimized")
        ax.set_title(title)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("Latency (ms)")
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.legend(fontsize=8)
    fig.suptitle("ResNet-18 PyTorch CUDA FP32 — End-to-End Latency Percentiles", fontweight="bold")
    _save(fig, "latency_percentiles")


def _plot_stage_breakdown(base: dict[str, Any], opt: dict[str, Any]) -> None:
    stages = [
        ("auth_total_ms", "Auth DB", "#e74c3c"),
        ("meta_db_total_ms", "Metadata + Validation DB", "#e67e22"),
        ("rate_limit_api_ms", "Redis Rate Limit (API)", "#f1c40f"),
        ("rate_limit_inference_ms", "Redis Rate Limit (Inf)", "#d4ac0d"),
        ("body_read_ms", "Body Read", "#9b59b6"),
        ("input_validate_ms", "Finite Validate", "#8e44ad"),
        ("scheduler_queue_ms", "Scheduler Queue", "#16a085"),
        ("worker_total_ms", "Worker + GPU", "#2980b9"),
        ("worker_ipc_overhead_ms", "Worker IPC / Host", "#34495e"),
        ("response_serialize_ms", "Response Serialize", "#7f8c8d"),
    ]

    def _get_p50(rows: list[dict[str, Any]], c: int) -> dict[str, float]:
        hits = [
            r for r in rows if r.get("model") == "resnet18_pytorch" and int(r["concurrency"]) == c
        ]
        if not hits:
            return {}
        st = hits[0].get("server", {}).get("profiler", {}).get("stages", {})
        return {k: float(v.get("p50_ms", 0.0)) for k, v in st.items()}

    labels = ["Baseline c=1", "Optimized c=1", "Baseline c=32", "Optimized c=32"]
    dicts = [
        _get_p50(base["closed_loop"], 1),
        _get_p50(opt["closed_loop"], 1),
        _get_p50(base["closed_loop"], 32),
        _get_p50(opt["closed_loop"], 32),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for sk, slabel, color in stages:
        vals = np.array([d.get(sk, 0.0) for d in dicts])
        if vals.max() < 0.01:
            continue
        ax.bar(x, vals, bottom=bottom, label=slabel, color=color, width=0.58)
        bottom += vals
    for i, tot in enumerate(bottom):
        ax.text(
            i,
            tot + max(bottom) * 0.015,
            f"{tot:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Sum of Stage P50s (ms, mutually exclusive)")
    ax.set_title(
        "Phase 9.5 — Exclusive Request-Stage Breakdown (ResNet-18 PyTorch)", fontweight="bold"
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    _save(fig, "stage_breakdown_stacked")


def _plot_db_and_pool(
    base: dict[str, Any], opt: dict[str, Any], pool_sweep: dict[str, Any] | None
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    bc, by = _group_mean(base["closed_loop"], "resnet18_pytorch", "db_p95")
    oc, oy = _group_mean(opt["closed_loop"], "resnet18_pytorch", "db_p95")
    axes[0].plot(bc, by, "o--", color="#c0392b", lw=2, label="Baseline (5+10)")
    axes[0].plot(oc, oy, "s-", color="#1f77b4", lw=2.2, label="Optimized (16+16)")
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set_title("DB Pool Acquire P95 (ms)")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Latency (ms, symlog)")
    axes[0].legend(fontsize=8)

    bc, bs = _group_mean(base["closed_loop"], "resnet18_pytorch", "sql")
    oc, osql = _group_mean(opt["closed_loop"], "resnet18_pytorch", "sql")
    axes[1].bar(
        ["Baseline\n(ORM, 2 checkouts)", "Optimized\n(Core, 1 checkout)"],
        [bs[0], osql[0]],
        color=["#c0392b", "#27ae60"],
        width=0.52,
    )
    axes[1].text(0, bs[0] + 0.3, f"{bs[0]:.1f}", ha="center", fontweight="bold")
    axes[1].text(1, osql[0] + 0.3, f"{osql[0]:.1f}", ha="center", fontweight="bold")
    axes[1].set_title("SQL Queries per Request")
    axes[1].set_ylabel("Queries / Request")
    axes[1].set_ylim(0, max(bs[0], 14) + 2)

    if pool_sweep is not None and pool_sweep.get("pool_sweep"):
        cfg_map: dict[str, list[float]] = {}
        for r in pool_sweep["pool_sweep"]:
            if int(r["concurrency"]) == 32:
                lbl = f"{r['pool_size']}+{r['max_overflow']}"
                cfg_map.setdefault(lbl, []).append(float(r["server"]["pool"]["acquire_p95_ms"]))
        lbls = list(cfg_map.keys())
        vals = [statistics.fmean(cfg_map[k]) for k in lbls]
        axes[2].bar(lbls, vals, color="#2980b9", width=0.55)
        for i, v in enumerate(vals):
            axes[2].text(i, v + max(vals) * 0.03 + 0.5, f"{v:.2f} ms", ha="center", fontsize=8)
        axes[2].set_title("Pool Sweep Acquire P95 @ c=32")
        axes[2].set_xlabel("pool_size + max_overflow")
        axes[2].set_ylabel("Acquire P95 (ms)")
    else:
        bc, bp = _group_mean(base["closed_loop"], "resnet18_pytorch", "peak")
        oc, op = _group_mean(opt["closed_loop"], "resnet18_pytorch", "peak")
        axes[2].plot(bc, bp, "o--", color="#c0392b", label="Baseline")
        axes[2].plot(oc, op, "s-", color="#1f77b4", label="Optimized")
        axes[2].set_title("Peak Checked-Out Connections")
        axes[2].set_xlabel("Concurrency")
        axes[2].legend(fontsize=8)
    fig.suptitle("Phase 9.5 — Database Efficiency & Connection Pool Scaling", fontweight="bold")
    _save(fig, "db_pool_and_sql")


def _plot_resources_and_batching(base: dict[str, Any], opt: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    bc, bcpu = _group_mean(base["closed_loop"], "resnet18_pytorch", "cpu")
    oc, ocpu = _group_mean(opt["closed_loop"], "resnet18_pytorch", "cpu")
    axes[0].plot(bc, bcpu, "o--", color="#c0392b", lw=2, label="Baseline")
    axes[0].plot(oc, ocpu, "s-", color="#1f77b4", lw=2.2, label="Optimized")
    axes[0].set_title("Server Process CPU (%)")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("CPU % (1 core = 100%)")
    axes[0].legend(fontsize=8)

    bc, bgpu = _group_mean(base["closed_loop"], "resnet18_pytorch", "gpu")
    oc, ogpu = _group_mean(opt["closed_loop"], "resnet18_pytorch", "gpu")
    axes[1].plot(bc, bgpu, "o--", color="#c0392b", lw=2, label="Baseline")
    axes[1].plot(oc, ogpu, "s-", color="#27ae60", lw=2.2, label="Optimized")
    axes[1].set_title("GPU Utilization (%)")
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("GPU Util (%)")
    axes[1].legend(fontsize=8)

    bc, bbs = _group_mean(base["closed_loop"], "resnet18_pytorch", "avg_bs")
    oc, obs = _group_mean(opt["closed_loop"], "resnet18_pytorch", "avg_bs")
    axes[2].plot(bc, bbs, "o--", color="#c0392b", lw=2, label="Baseline")
    axes[2].plot(oc, obs, "s-", color="#8e44ad", lw=2.2, label="Optimized")
    axes[2].set_title("Mean Effective Batch Size")
    axes[2].set_xlabel("Concurrency")
    axes[2].set_ylabel("Mean Batch Size")
    axes[2].legend(fontsize=8)
    fig.suptitle("Phase 9.5 — CPU/GPU Utilization & Dynamic Batching Effect", fontweight="bold")
    _save(fig, "resource_utilization_and_batching")


def _plot_auth_compare(base: dict[str, Any], opt: dict[str, Any]) -> None:
    modes = [
        ("jwt", "JWT"),
        ("single_api_key", "Single API Key"),
        ("multi_api_key_8", "8 API Keys"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, c in zip(axes, (32, 64), strict=True):
        bvals, ovals = [], []
        for mk, _ in modes:
            bh = [
                float(r["rps"])
                for r in base["auth_mode_compare"]
                if r["auth_mode"] == mk and int(r["concurrency"]) == c
            ]
            oh = [
                float(r["rps"])
                for r in opt["auth_mode_compare"]
                if r["auth_mode"] == mk and int(r["concurrency"]) == c
            ]
            bvals.append(statistics.fmean(bh) if bh else 0.0)
            ovals.append(statistics.fmean(oh) if oh else 0.0)
        x = np.arange(len(modes))
        w = 0.35
        ax.bar(x - w / 2, bvals, w, color="#c0392b", label="Baseline")
        ax.bar(x + w / 2, ovals, w, color="#1f77b4", label="Optimized")
        for i in range(len(modes)):
            ax.text(i - w / 2, bvals[i] + 1.5, f"{bvals[i]:.0f}", ha="center", fontsize=8)
            ax.text(i + w / 2, ovals[i] + 1.5, f"{ovals[i]:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in modes])
        ax.set_title(f"Auth Mode Comparison @ c={c}")
        ax.set_ylabel("Throughput (RPS)")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Phase 9.5 — Auth Mode Throughput (JWT vs Single Key vs Multi Key)", fontweight="bold"
    )
    _save(fig, "auth_overhead_compare")


def _plot_open_loop(base: dict[str, Any], opt: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for data, lbl, color, fmt in (
        (base, "Baseline", "#c0392b", "o--"),
        (opt, "Optimized", "#1f77b4", "s-"),
    ):
        rows = sorted(data.get("open_loop", []), key=lambda r: float(r["offered_rps"]))
        if not rows:
            continue
        xs = [float(r["offered_rps"]) for r in rows]
        gp = [float(r["goodput_rps"]) for r in rows]
        p99 = [float(r["p99_ms"]) for r in rows]
        drp = [
            float(r["dropped_client_cap"]) + float(r["errors"]) + float(r["rejections"])
            for r in rows
        ]
        axes[0].plot(xs, gp, fmt, color=color, lw=2, label=lbl)
        axes[1].plot(xs, p99, fmt, color=color, lw=2, label=lbl)
        axes[2].plot(xs, drp, fmt, color=color, lw=2, label=lbl)
    axes[0].plot([0, 250], [0, 250], ":", color="gray", label="Ideal (y=x)")
    axes[0].set_title("Offered Load vs Goodput")
    axes[0].set_xlabel("Offered Rate (RPS)")
    axes[0].set_ylabel("Goodput (RPS)")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Open-Loop P99 Latency (incl. queue)")
    axes[1].set_xlabel("Offered Rate (RPS)")
    axes[1].set_ylabel("P99 Latency (ms)")
    axes[1].legend(fontsize=8)
    axes[2].set_title("Dropped + Errors + Rejections")
    axes[2].set_xlabel("Offered Rate (RPS)")
    axes[2].set_ylabel("Count (8s window)")
    axes[2].legend(fontsize=8)
    fig.suptitle(
        "Phase 9.5 — Open-Loop Overload Behavior (Coordinated-Omission Resistant)",
        fontweight="bold",
    )
    _save(fig, "open_loop_goodput_and_errors")


def _plot_headline(base: dict[str, Any], opt: dict[str, Any]) -> None:
    def _m(rows: list[dict[str, Any]], c: int, fn: Any) -> float:
        hits = [
            r for r in rows if r.get("model") == "resnet18_pytorch" and int(r["concurrency"]) == c
        ]
        return statistics.fmean([fn(r) for r in hits]) if hits else 0.0

    b_rps = _m(base["closed_loop"], 32, lambda r: float(r["rps"]))
    o_rps = _m(opt["closed_loop"], 32, lambda r: float(r["rps"]))
    b_db = _m(base["closed_loop"], 64, lambda r: float(r["server"]["pool"]["acquire_p95_ms"]))
    o_db = _m(opt["closed_loop"], 64, lambda r: float(r["server"]["pool"]["acquire_p95_ms"]))
    b_sql = _m(
        base["closed_loop"],
        32,
        lambda r: float(r["server"]["profiler"]["sql_queries_per_req_mean"]),
    )
    o_sql = _m(
        opt["closed_loop"], 32, lambda r: float(r["server"]["profiler"]["sql_queries_per_req_mean"])
    )
    b_hold = _m(
        base["closed_loop"],
        32,
        lambda r: float(r["server"]["profiler"]["stages"]["db_hold_ms"]["p50_ms"]),
    )
    o_hold = _m(
        opt["closed_loop"],
        32,
        lambda r: float(r["server"]["profiler"]["stages"]["db_hold_ms"]["p50_ms"]),
    )

    metrics = [
        ("Throughput @ c=32 (RPS)", b_rps, o_rps, "higher"),
        ("DB Pool Acquire P95 @ c=64 (ms)", b_db, o_db, "lower"),
        ("SQL Queries / Req", b_sql, o_sql, "lower"),
        ("DB Hold P50 @ c=32 (ms)", b_hold, o_hold, "lower"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8))
    for ax, (title, bv, ov, _dir) in zip(axes, metrics, strict=True):
        ax.bar(["Baseline", "Optimized"], [bv, ov], color=["#c0392b", "#27ae60"], width=0.52)
        ax.set_title(title, fontsize=9)
        ax.text(
            0, bv + max(bv, ov) * 0.03, f"{bv:.2f}", ha="center", fontsize=8.5, fontweight="bold"
        )
        ax.text(
            1, ov + max(bv, ov) * 0.03, f"{ov:.2f}", ha="center", fontsize=8.5, fontweight="bold"
        )
        ax.set_ylim(0, max(bv, ov) * 1.2 + 0.1)
    fig.suptitle(
        "Phase 9.5 — Headline Before vs After (ResNet-18 PyTorch CUDA FP32)", fontweight="bold"
    )
    _save(fig, "headline_before_after")


def main() -> None:
    base = json.loads((RES_DIR / "baseline.json").read_text(encoding="utf-8"))
    opt = json.loads((RES_DIR / "optimized.json").read_text(encoding="utf-8"))
    opt_np_path = RES_DIR / "optimized_nopreping.json"
    opt_np = json.loads(opt_np_path.read_text(encoding="utf-8")) if opt_np_path.exists() else None
    sweep_path = RES_DIR / "optimized_pool_sweep.json"
    pool_sweep = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else None

    _plot_throughput(base, opt, opt_np)
    _plot_latency(base, opt)
    _plot_stage_breakdown(base, opt)
    _plot_db_and_pool(base, opt, pool_sweep)
    _plot_resources_and_batching(base, opt)
    _plot_auth_compare(base, opt)
    _plot_open_loop(base, opt)
    _plot_headline(base, opt)
    print(f"Generated 8 chart pairs (PNG + SVG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
