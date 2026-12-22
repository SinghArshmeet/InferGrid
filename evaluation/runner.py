"""Streaming evaluation runner with checkpoint/resume and immutable artifact directories."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from benchmarks.hardware import collect_hardware_environment
from PIL import Image

from evaluation.adapters.base import EvaluationBackendAdapter
from evaluation.config import DEFAULT_QUALITY_POLICY_V1, DEFAULT_RESULTS_ROOT
from evaluation.contracts import (
    AgreementReport,
    DatasetManifest,
    EvaluationConfig,
    EvaluationRunResult,
    QualityThresholdPolicy,
    SampleRecord,
)
from evaluation.datasets.base import select_profile_samples
from evaluation.metrics.agreement import (
    compare_predictions,
    compute_batch_logit_errors,
    topk_from_logits,
)
from evaluation.metrics.calibration import CalibrationAccumulator
from evaluation.metrics.classification import ClassificationAccumulator
from evaluation.metrics.efficiency import compute_efficiency_metrics
from evaluation.metrics.statistics import wilson_confidence_interval
from evaluation.reporting import write_run_report
from evaluation.scorecard import build_scorecard


def _git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 — trusted git invocation
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _safe_load_hardware() -> dict[str, Any]:
    try:
        snap = collect_hardware_environment()
        return snap.to_dict() if hasattr(snap, "to_dict") else dict(vars(snap))
    except Exception as exc:
        return {"error": str(exc)}


def _load_predictions_csv(
    path: Path,
) -> tuple[list[str], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    ids: list[str] = []
    labels: list[int] = []
    top5_rows: list[list[int]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(row["sample_id"])
            labels.append(int(row["label"]))
            top5_rows.append([int(x) for x in row["top5_indices"].split("|") if x != ""])
    return (
        ids,
        np.asarray(labels, dtype=np.int64),
        np.asarray(top5_rows, dtype=np.int64),
    )


def _load_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done[str(rec["sample_id"])] = rec
    return done


def _validate_resume_compatibility(
    run_dir: Path,
    *,
    config: EvaluationConfig,
    manifest: DatasetManifest,
    preprocessing_dict: dict[str, Any],
) -> None:
    """Reject resuming into a directory with incompatible config, dataset, or preprocessing."""
    cfg_path = run_dir / "configuration.json"
    if cfg_path.exists():
        old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        new_cfg = config.to_dict()
        keys = (
            "model_name",
            "backend",
            "device",
            "precision",
            "batch_size",
            "profile",
            "seed",
            "dataset_name",
            "dataset_variant",
            "num_classes",
            "max_samples",
            "allow_tf32",
        )
        mismatches = [k for k in keys if old_cfg.get(k) != new_cfg.get(k)]
        if mismatches:
            raise ValueError(
                f"Cannot resume '{config.run_id}': incompatible configuration fields {mismatches}"
            )

    man_path = run_dir / "manifest.json"
    if man_path.exists():
        old_man = json.loads(man_path.read_text(encoding="utf-8"))
        new_man = manifest.to_summary_dict()
        m_keys = ("dataset_name", "variant", "num_classes", "total_samples", "manifest_sha256")
        m_mismatches = [k for k in m_keys if old_man.get(k) != new_man.get(k)]
        if m_mismatches:
            raise ValueError(
                f"Cannot resume '{config.run_id}': incompatible dataset manifest {m_mismatches}"
            )

    prep_path = run_dir / "preprocessing.json"
    if prep_path.exists():
        old_prep = json.loads(prep_path.read_text(encoding="utf-8"))
        p_keys = (
            "weight_enum",
            "weight_sha256",
            "resize_size",
            "crop_size",
            "rgb_conversion",
            "mean",
            "std",
            "interpolation",
            "input_resolution",
            "tensor_dtype",
            "tensor_layout",
            "normalize_in_adapter",
        )

        def _norm(val: Any) -> Any:
            return list(val) if isinstance(val, tuple) else val

        p_mismatches = [
            k for k in p_keys if _norm(old_prep.get(k)) != _norm(preprocessing_dict.get(k))
        ]
        if p_mismatches:
            raise ValueError(
                f"Cannot resume '{config.run_id}': incompatible preprocessing {p_mismatches}"
            )


def _save_run_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def run_evaluation(
    *,
    config: EvaluationConfig,
    manifest: DatasetManifest,
    adapter: EvaluationBackendAdapter,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    resume: bool = False,
    save_logits_npz: bool = False,
    reference_logits_path: Path | None = None,
    reference_run_dir: Path | None = None,
    policy: QualityThresholdPolicy = DEFAULT_QUALITY_POLICY_V1,
    include_absent_in_macro: bool = False,
) -> tuple[EvaluationRunResult, AgreementReport | None]:
    """Execute one streaming evaluation run and write immutable experiment outputs.

    Historical run directories are never overwritten unless ``resume=True`` is
    explicitly requested on an incomplete checkpointed directory.
    """
    import torch

    run_dir = results_root / config.run_id
    if run_dir.exists() and not resume:
        raise FileExistsError(
            f"Evaluation run directory already exists: {run_dir}. "
            "Use a new run_id or pass resume=True for an interrupted run."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "charts").mkdir(exist_ok=True)

    samples: list[SampleRecord] = select_profile_samples(
        manifest,
        config.profile,
        seed=config.seed,
        max_samples=config.max_samples,
    )
    if not samples:
        raise ValueError("Selected evaluation sample list is empty")

    dataset_dir = Path(manifest.dataset_root)
    ckpt_path = run_dir / "checkpoint.jsonl"
    prior_records = _load_checkpoint(ckpt_path) if resume else {}

    # Validate compatibility against any persisted headers BEFORE overwriting or resuming.
    if resume:
        _validate_resume_compatibility(
            run_dir,
            config=config,
            manifest=manifest,
            preprocessing_dict=adapter.preprocessing.to_dict(),
        )

    # Persist provenance headers immediately so interrupted runs stay traceable.
    _save_run_json(run_dir / "manifest.json", manifest.to_summary_dict())
    _save_run_json(run_dir / "configuration.json", config.to_dict())
    _save_run_json(run_dir / "preprocessing.json", adapter.preprocessing.to_dict())
    hardware = _safe_load_hardware()
    _save_run_json(run_dir / "hardware.json", hardware)

    adapter.load()
    try:
        # Optional warmup on first available image (excluded from steady-state timing).
        if config.warmup_batches > 0:
            first_img_path = dataset_dir / samples[0].relative_path
            with Image.open(first_img_path) as im:
                t_sample = adapter.preprocess_image(im)
            warmup_batch = torch.stack([t_sample] * max(1, min(config.batch_size, len(samples))))
            for _ in range(config.warmup_batches):
                adapter.execute_batch(warmup_batch)

        cls_acc = ClassificationAccumulator(num_classes=config.num_classes)
        cal_acc = CalibrationAccumulator(
            num_classes=config.num_classes,
            num_bins=config.calibration_bins,
        )

        # Replay any completed checkpoint rows without re-executing them.
        pred_rows: list[dict[str, Any]] = []
        ref_logits_map: dict[str, np.ndarray[Any, Any]] | None = None
        if reference_logits_path is not None and reference_logits_path.exists():
            ref_npz = np.load(reference_logits_path, allow_pickle=False)
            ref_sids = ref_npz["sample_ids"].tolist()
            ref_arr = ref_npz["logits"]
            ref_logits_map = {str(s): ref_arr[i] for i, s in enumerate(ref_sids)}

        logits_to_save: list[np.ndarray[Any, Any]] = []
        logits_ids: list[str] = []

        err_abs_sum = 0.0
        err_elem_count = 0
        err_max_abs = 0.0
        cos_sum = 0.0
        cos_count = 0

        model_only_ms: list[float] = []
        end_to_end_ms: list[float] = []
        data_load_ms_list: list[float] = []
        preprocess_ms_list: list[float] = []
        h2d_ms_list: list[float] = []
        d2h_ms_list: list[float] = []

        pending: list[SampleRecord] = []
        for s in samples:
            if s.sample_id in prior_records:
                rec = prior_records[s.sample_id]
                pred_rows.append(rec)
                # Update confusion/Top-K totals faithfully from checkpoint.
                top5_arr = np.asarray([rec["top5_indices"]], dtype=np.int64)
                lbl = int(rec["label"])
                pred_lbl = int(top5_arr[0, 0])
                cls_acc.confusion_matrix[lbl, pred_lbl] += 1
                cls_acc.num_samples += 1
                if pred_lbl == lbl:
                    cls_acc.top1_correct += 1
                if lbl in top5_arr[0]:
                    cls_acc.top5_correct += 1
            else:
                pending.append(s)

        steady_start = time.perf_counter_ns()
        ckpt_mode = "a" if resume and ckpt_path.exists() else "w"
        with ckpt_path.open(ckpt_mode, encoding="utf-8") as ckpt_file:
            for start in range(0, len(pending), config.batch_size):
                batch_samples = pending[start : start + config.batch_size]
                tensors: list[Any] = []
                batch_labels: list[int] = []
                t_load_0 = time.perf_counter_ns()
                pil_images: list[Image.Image] = []
                for s in batch_samples:
                    with Image.open(dataset_dir / s.relative_path) as im:
                        pil_images.append(im.convert("RGB"))
                        batch_labels.append(s.label)
                t_load_1 = time.perf_counter_ns()
                for pil_im in pil_images:
                    tensors.append(adapter.preprocess_image(pil_im))
                t_prep_1 = time.perf_counter_ns()

                load_ms = (t_load_1 - t_load_0) / 1_000_000.0
                prep_ms = (t_prep_1 - t_load_1) / 1_000_000.0
                batch_tensor = torch.stack(tensors)

                exec_res = adapter.execute_batch(
                    batch_tensor,
                    data_load_ms=load_ms,
                    preprocess_ms=prep_ms,
                )
                logits = exec_res.logits
                labels_np = np.asarray(batch_labels, dtype=np.int64)

                cls_acc.update(logits, labels_np)
                cal_acc.update(logits, labels_np)

                model_only_ms.append(exec_res.model_only_ms)
                end_to_end_ms.append(exec_res.end_to_end_ms)
                data_load_ms_list.append(load_ms)
                preprocess_ms_list.append(prep_ms)
                h2d_ms_list.append(exec_res.h2d_ms)
                d2h_ms_list.append(exec_res.d2h_ms)

                topk = topk_from_logits(logits, k=5)
                # Compute stable softmax top-1 confidence in FP64 for predictions.csv.
                x64 = logits.astype(np.float64, copy=False)
                shifted = x64 - np.max(x64, axis=1, keepdims=True)
                exp_x = np.exp(shifted)
                probs = exp_x / np.sum(exp_x, axis=1, keepdims=True)

                if ref_logits_map is not None:
                    ref_batch = np.stack([ref_logits_map[s.sample_id] for s in batch_samples])
                    s_abs, m_abs, s_cos = compute_batch_logit_errors(ref_batch, logits)
                    err_abs_sum += s_abs
                    err_elem_count += int(logits.size)
                    err_max_abs = max(err_max_abs, m_abs)
                    cos_sum += s_cos
                    cos_count += int(logits.shape[0])

                for i, s in enumerate(batch_samples):
                    top5_list = [int(v) for v in topk[i].tolist()]
                    pred_idx = top5_list[0]
                    conf = float(probs[i, pred_idx])
                    rec = {
                        "sample_id": s.sample_id,
                        "label": int(s.label),
                        "pred_top1": pred_idx,
                        "top1_correct": int(pred_idx == s.label),
                        "top5_correct": int(s.label in top5_list),
                        "top1_confidence": round(conf, 6),
                        "top5_indices": top5_list,
                    }
                    pred_rows.append(rec)
                    ckpt_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    if save_logits_npz:
                        logits_to_save.append(logits[i].astype(np.float32))
                        logits_ids.append(s.sample_id)
                ckpt_file.flush()

        steady_elapsed_s = (time.perf_counter_ns() - steady_start) / 1_000_000_000.0
        peak_alloc_mib, peak_res_mib = adapter.get_peak_memory_mib()
    finally:
        adapter.unload()

    cls_metrics = cls_acc.finalize(include_absent_in_macro=include_absent_in_macro)
    cal_metrics = cal_acc.finalize() if cal_acc.num_samples > 0 else None
    if cal_metrics is None:
        raise ValueError(
            "Calibration metrics unavailable (resumed run had no uncheckpointed batches)"
        )

    eff_metrics = compute_efficiency_metrics(
        model_load_time_s=adapter.model_load_time_s,
        steady_state_elapsed_s=steady_elapsed_s,
        num_samples=cls_metrics.num_samples,
        top1_correct=cls_metrics.top1_correct,
        batch_size=config.batch_size,
        timing_method=adapter.timing_method,
        model_only_batch_ms=model_only_ms,
        end_to_end_batch_ms=end_to_end_ms,
        data_load_batch_ms=data_load_ms_list,
        preprocess_batch_ms=preprocess_ms_list,
        h2d_batch_ms=h2d_ms_list,
        d2h_batch_ms=d2h_ms_list,
        peak_gpu_allocated_mib=peak_alloc_mib,
        peak_gpu_reserved_mib=peak_res_mib,
        mean_cpu_util_pct=hardware.get("cpu_utilization_pct"),
        mean_gpu_util_pct=hardware.get("gpu_utilization_pct"),
    )

    w1_lo, w1_hi = wilson_confidence_interval(cls_metrics.top1_correct, cls_metrics.num_samples)
    w5_lo, w5_hi = wilson_confidence_interval(cls_metrics.top5_correct, cls_metrics.num_samples)
    from evaluation.contracts import StatisticalReport

    stats = StatisticalReport(
        num_samples=cls_metrics.num_samples,
        top1_wilson_95_low=w1_lo,
        top1_wilson_95_high=w1_hi,
        top5_wilson_95_low=w5_lo,
        top5_wilson_95_high=w5_hi,
    )

    elig_note = (
        "RESEARCH_DIAGNOSTIC_ONLY — Does NOT grant STANDARD deployment eligibility "
        "(Phase 2.5 numerical policy remains authoritative)."
        if config.research_diagnostic_only or config.precision == "fp16"
        else "REFERENCE_EVALUATION — Distinct from Phase 2.5 numerical deployment approval."
    )

    result = EvaluationRunResult(
        run_id=config.run_id,
        status="completed",
        timestamp_utc=datetime.now(tz=UTC).isoformat(),
        git_revision=_git_revision(),
        config=config,
        preprocessing=adapter.preprocessing,
        dataset_summary=manifest.to_summary_dict(),
        hardware=hardware,
        backend_version=adapter.backend_version,
        classification=cls_metrics,
        calibration=cal_metrics,
        efficiency=eff_metrics,
        statistics=stats,
        deployment_eligibility_note=elig_note,
        run_dir=str(run_dir),
    )

    # Persist all structured outputs.
    _save_run_json(run_dir / "preprocessing.json", adapter.preprocessing.to_dict())
    _save_run_json(run_dir / "metrics.json", result.to_metrics_dict())

    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_id",
                "label",
                "pred_top1",
                "top1_correct",
                "top5_correct",
                "top1_confidence",
                "top5_indices",
            ]
        )
        for rec in sorted(pred_rows, key=lambda r: str(r["sample_id"])):
            writer.writerow(
                [
                    rec["sample_id"],
                    rec["label"],
                    rec["pred_top1"],
                    rec["top1_correct"],
                    rec["top5_correct"],
                    rec["top1_confidence"],
                    "|".join(str(x) for x in rec["top5_indices"]),
                ]
            )

    with (run_dir / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_idx", "support", "accuracy", "precision", "recall", "f1"])
        for c in range(config.num_classes):
            writer.writerow(
                [
                    c,
                    cls_metrics.per_class_support[c],
                    round(cls_metrics.per_class_accuracy[c], 6),
                    round(cls_metrics.per_class_precision[c], 6),
                    round(cls_metrics.per_class_recall[c], 6),
                    round(cls_metrics.per_class_f1[c], 6),
                ]
            )

    np.savez_compressed(
        run_dir / "confusion_matrix.npz",
        confusion_matrix=cls_acc.confusion_matrix,
    )

    if save_logits_npz and logits_to_save:
        np.savez_compressed(
            run_dir / "logits.npz",
            sample_ids=np.asarray(logits_ids),
            logits=np.stack(logits_to_save, axis=0),
        )

    comparison: AgreementReport | None = None
    if reference_run_dir is not None and (reference_run_dir / "predictions.csv").exists():
        ref_ids, ref_labels, ref_top5 = _load_predictions_csv(reference_run_dir / "predictions.csv")
        cand_ids, _cand_labels, cand_top5 = _load_predictions_csv(run_dir / "predictions.csv")
        ref_metrics_raw = json.loads(
            (reference_run_dir / "metrics.json").read_text(encoding="utf-8")
        )
        from evaluation.contracts import EfficiencyMetrics

        ref_eff = EfficiencyMetrics(**ref_metrics_raw["efficiency"])
        mean_abs_err = (err_abs_sum / err_elem_count) if err_elem_count > 0 else 0.0
        mean_cos = (cos_sum / cos_count) if cos_count > 0 else 1.0
        comparison = compare_predictions(
            reference_run_id=str(ref_metrics_raw["run_id"]),
            candidate_run_id=config.run_id,
            ref_sample_ids=ref_ids,
            cand_sample_ids=cand_ids,
            labels=ref_labels,
            ref_top5=ref_top5,
            cand_top5=cand_top5,
            mean_abs_logit_error=mean_abs_err,
            max_abs_logit_error=err_max_abs,
            mean_cosine_similarity=mean_cos,
            policy=policy,
            ref_efficiency=ref_eff,
            cand_efficiency=eff_metrics,
            bootstrap_iterations=config.bootstrap_iterations,
            bootstrap_seed=config.bootstrap_seed,
        )
        _save_run_json(run_dir / "comparison.json", comparison.to_dict())

    scorecard = build_scorecard(result, comparison=comparison)
    _save_run_json(run_dir / "scorecard.json", scorecard.to_dict())
    write_run_report(result, run_dir / "report.md", comparison=comparison)
    return result, comparison
