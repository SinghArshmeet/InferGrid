"""Streaming evaluation runner with complete batch checkpoint/resume and immutable outputs."""

from __future__ import annotations

import csv
import json
import os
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
    EfficiencyMetrics,
    EvaluationConfig,
    EvaluationRunResult,
    QualityThresholdPolicy,
    SampleRecord,
    StatisticalReport,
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
from evaluation.reporting import render_run_report
from evaluation.scorecard import build_scorecard

_CHECKPOINT_SCHEMA_VERSION = 1
_REQUIRED_CKPT_KEYS = frozenset(
    {
        "sample_id",
        "label",
        "pred_top1",
        "top1_correct",
        "top5_correct",
        "top1_confidence",
        "top5_indices",
    }
)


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


def _load_checkpoint(
    ckpt_path: Path,
    valid_samples: dict[str, SampleRecord],
    *,
    max_bytes: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and strictly validate committed prefix ``[0, max_bytes)`` of ``checkpoint.jsonl``."""
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        if max_bytes is not None and max_bytes > 0:
            raise ValueError(
                f"Committed checkpoint file missing: {ckpt_path} (expected {max_bytes} bytes)"
            )
        return done
    file_size = ckpt_path.stat().st_size
    if max_bytes is not None:
        if file_size < max_bytes:
            raise ValueError(
                f"Committed checkpoint truncated at {ckpt_path}: "
                f"size={file_size} < committed_ckpt_bytes={max_bytes}"
            )
        with ckpt_path.open("rb") as fb:
            raw_bytes = fb.read(max_bytes)
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Corrupted UTF-8 in committed checkpoint {ckpt_path}: {exc}") from exc
        lines = text.splitlines()
    else:
        lines = ckpt_path.read_text(encoding="utf-8").splitlines()

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Corrupted checkpoint JSON at {ckpt_path}:{line_no}: {exc.msg}"
            ) from exc
        if not isinstance(rec, dict) or not _REQUIRED_CKPT_KEYS.issubset(rec.keys()):
            raise ValueError(
                f"Incomplete checkpoint record at {ckpt_path}:{line_no}; "
                f"required keys: {sorted(_REQUIRED_CKPT_KEYS)}"
            )
        sid = str(rec["sample_id"])
        if sid in done:
            raise ValueError(f"Duplicate checkpoint sample_id '{sid}' at {ckpt_path}:{line_no}")
        if sid not in valid_samples:
            raise ValueError(
                f"Checkpoint sample_id '{sid}' at {ckpt_path}:{line_no} "
                "does not belong to current evaluation profile"
            )
        expected_label = valid_samples[sid].label
        if int(rec["label"]) != expected_label:
            raise ValueError(
                f"Checkpoint label mismatch for '{sid}': "
                f"got {rec['label']}, expected {expected_label}"
            )
        top5 = rec["top5_indices"]
        if not isinstance(top5, list) or not top5:
            raise ValueError(f"Invalid top5_indices for checkpoint sample '{sid}'")
        done[sid] = rec
    return done


def _save_run_json(path: Path, data: Any) -> None:
    """Atomically write JSON via temp file + ``fsync`` + ``os.replace``."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _save_run_text(path: Path, content: str) -> None:
    """Atomically write text via temp file + ``fsync`` + ``os.replace``."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _save_run_npz(path: Path, **arrays: Any) -> None:
    """Atomically write compressed NPZ via temp file + ``fsync`` + ``os.replace``."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _cleanup_uncommitted_chunks(chunks_dir: Path, committed_chunk_count: int) -> None:
    """Remove temporary or uncommitted logit chunks above ``committed_chunk_count``."""
    if not chunks_dir.exists():
        return
    for tmp_file in chunks_dir.glob("*.tmp*"):
        tmp_file.unlink(missing_ok=True)
    for chunk_file in chunks_dir.glob("chunk_*.npz"):
        stem = chunk_file.stem  # chunk_000000
        parts = stem.split("_", 1)
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= committed_chunk_count:
            chunk_file.unlink(missing_ok=True)


def _serialize_calibration_state(cal_acc: CalibrationAccumulator) -> dict[str, Any]:
    return {
        "num_classes": cal_acc.num_classes,
        "num_bins": cal_acc.num_bins,
        "bin_counts": [int(x) for x in cal_acc.bin_counts.tolist()],
        "bin_conf_sum": [float(x) for x in cal_acc.bin_conf_sum.tolist()],
        "bin_acc_sum": [float(x) for x in cal_acc.bin_acc_sum.tolist()],
        "nll_sum": float(cal_acc.nll_sum),
        "brier_sum": float(cal_acc.brier_sum),
        "conf_sum": float(cal_acc.conf_sum),
        "correct_sum": int(cal_acc.correct_sum),
        "num_samples": int(cal_acc.num_samples),
    }


def _restore_calibration_state(
    cal_acc: CalibrationAccumulator,
    raw: dict[str, Any],
) -> None:
    if int(raw["num_classes"]) != cal_acc.num_classes or int(raw["num_bins"]) != cal_acc.num_bins:
        raise ValueError("Checkpoint calibration dimensions do not match evaluation config")
    cal_acc.bin_counts = np.asarray(raw["bin_counts"], dtype=np.int64)
    cal_acc.bin_conf_sum = np.asarray(raw["bin_conf_sum"], dtype=np.float64)
    cal_acc.bin_acc_sum = np.asarray(raw["bin_acc_sum"], dtype=np.float64)
    cal_acc.nll_sum = float(raw["nll_sum"])
    cal_acc.brier_sum = float(raw["brier_sum"])
    cal_acc.conf_sum = float(raw["conf_sum"])
    cal_acc.correct_sum = int(raw["correct_sum"])
    cal_acc.num_samples = int(raw["num_samples"])


def _load_checkpoint_logits(
    chunks_dir: Path,
    *,
    committed_chunk_count: int,
) -> dict[str, np.ndarray[Any, Any]]:
    logits_map: dict[str, np.ndarray[Any, Any]] = {}
    for idx in range(committed_chunk_count):
        chunk_path = chunks_dir / f"chunk_{idx:06d}.npz"
        if not chunk_path.exists():
            raise ValueError(f"Missing committed logit chunk: {chunk_path}")
        data = np.load(chunk_path, allow_pickle=False)
        sids = data["sample_ids"].tolist()
        arr = data["logits"]
        for i, sid in enumerate(sids):
            key = str(sid)
            if key in logits_map:
                raise ValueError(f"Duplicate sample_id '{key}' in saved logit chunks")
            logits_map[key] = arr[i].astype(np.float32, copy=False)
    return logits_map


def _max_optional(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _validate_resume_compatibility(
    run_dir: Path,
    *,
    config: EvaluationConfig,
    manifest: DatasetManifest,
    preprocessing_dict: dict[str, Any],
) -> None:
    """Reject resuming completed runs or directories with incompatible metadata."""
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing_metrics.get("status") == "completed":
            raise FileExistsError(
                f"Cannot resume completed evaluation run '{config.run_id}'; "
                "completed historical directories are immutable."
            )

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
            "calibration_bins",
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

    Historical completed directories are always protected. Resuming requires
    matching configuration, dataset manifest, preprocessing metadata, and a
    consistent ``checkpoint_state.json`` alongside ``checkpoint.jsonl``.
    """
    import torch

    run_dir = results_root / config.run_id
    if run_dir.exists() and not resume:
        raise FileExistsError(
            f"Evaluation run directory already exists: {run_dir}. "
            "Use a new run_id or pass resume=True for an interrupted run."
        )

    samples: list[SampleRecord] = select_profile_samples(
        manifest,
        config.profile,
        seed=config.seed,
        max_samples=config.max_samples,
    )
    if not samples:
        raise ValueError("Selected evaluation sample list is empty")
    valid_samples = {s.sample_id: s for s in samples}

    ckpt_path = run_dir / "checkpoint.jsonl"
    state_path = run_dir / "checkpoint_state.json"
    logits_chunks_dir = run_dir / "checkpoint_logits"

    prior_records: dict[str, dict[str, Any]] = {}
    prior_state: dict[str, Any] | None = None
    prior_logits_map: dict[str, np.ndarray[Any, Any]] = {}
    committed_ckpt_bytes = 0

    if resume and run_dir.exists():
        # Validate BEFORE creating/overwriting any header file or appending records.
        _validate_resume_compatibility(
            run_dir,
            config=config,
            manifest=manifest,
            preprocessing_dict=adapter.preprocessing.to_dict(),
        )
        if state_path.exists():
            try:
                prior_state = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupted checkpoint_state.json for '{config.run_id}': {exc.msg}"
                ) from exc
            if prior_state.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint schema_version={prior_state.get('schema_version')}"
                )
            if "committed_ckpt_bytes" not in prior_state:
                raise ValueError(
                    f"Incomplete checkpoint_state.json for '{config.run_id}': "
                    "missing 'committed_ckpt_bytes'."
                )
            committed_ckpt_bytes = int(prior_state["committed_ckpt_bytes"])
            committed_chunks = int(prior_state.get("next_chunk_idx", 0))
            prior_records = _load_checkpoint(
                ckpt_path, valid_samples, max_bytes=committed_ckpt_bytes
            )
            if int(prior_state["calibration"]["num_samples"]) != len(prior_records):
                raise ValueError(
                    "Checkpoint metadata mismatch: calibration num_samples="
                    f"{prior_state['calibration']['num_samples']} != "
                    f"committed checkpoint.jsonl records={len(prior_records)}"
                )
            # Safely discard uncommitted trailing bytes and uncommitted/temp logit chunks.
            if ckpt_path.exists() and ckpt_path.stat().st_size > committed_ckpt_bytes:
                with ckpt_path.open("r+b") as fb:
                    fb.truncate(committed_ckpt_bytes)
                    fb.flush()
                    os.fsync(fb.fileno())
            _cleanup_uncommitted_chunks(logits_chunks_dir, committed_chunks)
            if save_logits_npz and prior_records:
                if not prior_state.get("save_logits_npz", False):
                    raise ValueError(
                        f"Cannot resume '{config.run_id}' with save_logits_npz=True: "
                        "original checkpoint did not persist logits."
                    )
                prior_logits_map = _load_checkpoint_logits(
                    logits_chunks_dir, committed_chunk_count=committed_chunks
                )
                missing_logits = set(prior_records.keys()) - set(prior_logits_map.keys())
                if missing_logits:
                    raise ValueError(
                        f"Cannot resume '{config.run_id}': missing saved logits for "
                        f"{len(missing_logits)} checkpointed sample(s)."
                    )
        elif ckpt_path.exists() and ckpt_path.stat().st_size > 0:
            raise ValueError(
                f"Cannot resume '{config.run_id}': checkpoint.jsonl is non-empty "
                "but checkpoint_state.json is missing."
            )
        else:
            _cleanup_uncommitted_chunks(logits_chunks_dir, 0)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "charts").mkdir(exist_ok=True)
    dataset_dir = Path(manifest.dataset_root)

    # Persist provenance headers immediately so interrupted runs stay traceable.
    _save_run_json(run_dir / "manifest.json", manifest.to_summary_dict())
    _save_run_json(run_dir / "configuration.json", config.to_dict())
    _save_run_json(run_dir / "preprocessing.json", adapter.preprocessing.to_dict())
    hardware = _safe_load_hardware()
    _save_run_json(run_dir / "hardware.json", hardware)

    cls_acc = ClassificationAccumulator(num_classes=config.num_classes)
    cal_acc = CalibrationAccumulator(
        num_classes=config.num_classes,
        num_bins=config.calibration_bins,
    )

    pred_rows: list[dict[str, Any]] = []
    logits_map: dict[str, np.ndarray[Any, Any]] = dict(prior_logits_map)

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
    accumulated_active_s = 0.0
    prior_peak_alloc: float | None = None
    prior_peak_res: float | None = None
    next_chunk_idx = 0

    pending: list[SampleRecord] = []
    for s in samples:
        if s.sample_id in prior_records:
            rec = prior_records[s.sample_id]
            pred_rows.append(rec)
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

    if prior_state is not None:
        _restore_calibration_state(cal_acc, prior_state["calibration"])
        lc = prior_state["logit_comparison"]
        err_abs_sum = float(lc["err_abs_sum"])
        err_elem_count = int(lc["err_elem_count"])
        err_max_abs = float(lc["err_max_abs"])
        cos_sum = float(lc["cos_sum"])
        cos_count = int(lc["cos_count"])
        tm = prior_state["timings"]
        model_only_ms = [float(x) for x in tm["model_only_ms"]]
        end_to_end_ms = [float(x) for x in tm["end_to_end_ms"]]
        data_load_ms_list = [float(x) for x in tm["data_load_ms"]]
        preprocess_ms_list = [float(x) for x in tm["preprocess_ms"]]
        h2d_ms_list = [float(x) for x in tm["h2d_ms"]]
        d2h_ms_list = [float(x) for x in tm["d2h_ms"]]
        accumulated_active_s = float(tm["active_elapsed_s"])
        prior_peak_alloc = prior_state.get("peak_gpu_allocated_mib")
        prior_peak_res = prior_state.get("peak_gpu_reserved_mib")
        next_chunk_idx = int(prior_state.get("next_chunk_idx", 0))

    ref_logits_map: dict[str, np.ndarray[Any, Any]] | None = None
    if pending and reference_logits_path is not None and reference_logits_path.exists():
        ref_npz = np.load(reference_logits_path, allow_pickle=False)
        ref_sids = ref_npz["sample_ids"].tolist()
        ref_arr = ref_npz["logits"]
        ref_logits_map = {str(s): ref_arr[i] for i, s in enumerate(ref_sids)}

    peak_alloc_mib: float | None = prior_peak_alloc
    peak_res_mib: float | None = prior_peak_res
    model_load_time_s = float(prior_state.get("model_load_time_s", 0.0)) if prior_state else 0.0

    # Only load model and run when uncheckpointed samples remain (handles post-final-batch resume).
    if pending:
        adapter.load()
        try:
            model_load_time_s = adapter.model_load_time_s
            if config.warmup_batches > 0:
                first_img_path = dataset_dir / pending[0].relative_path
                with Image.open(first_img_path) as im:
                    t_sample = adapter.preprocess_image(im)
                warmup_batch = torch.stack(
                    [t_sample] * max(1, min(config.batch_size, len(pending)))
                )
                for _ in range(config.warmup_batches):
                    adapter.execute_batch(warmup_batch)

            if save_logits_npz:
                logits_chunks_dir.mkdir(parents=True, exist_ok=True)

            # Establish initial empty commit anchor before batch 0 so mid-batch-0 crashes recover.
            if prior_state is None:
                _save_run_json(
                    state_path,
                    {
                        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
                        "save_logits_npz": save_logits_npz,
                        "committed_ckpt_bytes": 0,
                        "committed_samples": 0,
                        "next_chunk_idx": 0,
                        "model_load_time_s": model_load_time_s,
                        "peak_gpu_allocated_mib": None,
                        "peak_gpu_reserved_mib": None,
                        "calibration": _serialize_calibration_state(cal_acc),
                        "logit_comparison": {
                            "err_abs_sum": 0.0,
                            "err_elem_count": 0,
                            "err_max_abs": 0.0,
                            "cos_sum": 0.0,
                            "cos_count": 0,
                        },
                        "timings": {
                            "model_only_ms": [],
                            "end_to_end_ms": [],
                            "data_load_ms": [],
                            "preprocess_ms": [],
                            "h2d_ms": [],
                            "d2h_ms": [],
                            "active_elapsed_s": 0.0,
                        },
                    },
                )

            ckpt_mode = "ab" if prior_state is not None and ckpt_path.exists() else "wb"
            with ckpt_path.open(ckpt_mode) as ckpt_file:
                for start in range(0, len(pending), config.batch_size):
                    batch_t0 = time.perf_counter_ns()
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

                    chunk_ids: list[str] = []
                    chunk_logits: list[np.ndarray[Any, Any]] = []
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
                        ckpt_file.write(
                            (json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
                        )
                        if save_logits_npz:
                            vec = logits[i].astype(np.float32)
                            logits_map[s.sample_id] = vec
                            chunk_ids.append(s.sample_id)
                            chunk_logits.append(vec)
                    ckpt_file.flush()
                    os.fsync(ckpt_file.fileno())
                    committed_ckpt_bytes = ckpt_file.tell()

                    if save_logits_npz and chunk_logits:
                        chunk_tmp = logits_chunks_dir / f"chunk_{next_chunk_idx:06d}.tmp.npz"
                        chunk_dst = logits_chunks_dir / f"chunk_{next_chunk_idx:06d}.npz"
                        with chunk_tmp.open("wb") as cf:
                            np.savez_compressed(
                                cf,
                                sample_ids=np.asarray(chunk_ids),
                                logits=np.stack(chunk_logits, axis=0),
                            )
                            cf.flush()
                            os.fsync(cf.fileno())
                        os.replace(chunk_tmp, chunk_dst)
                        next_chunk_idx += 1

                    # Exclude interruption downtime: measure ONLY completed active batch work.
                    accumulated_active_s += (time.perf_counter_ns() - batch_t0) / 1_000_000_000.0
                    cur_alloc, cur_res = adapter.get_peak_memory_mib()
                    peak_alloc_mib = _max_optional(prior_peak_alloc, cur_alloc)
                    peak_res_mib = _max_optional(prior_peak_res, cur_res)

                    # Authoritative atomic commit point for the completed batch.
                    _save_run_json(
                        state_path,
                        {
                            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
                            "save_logits_npz": save_logits_npz,
                            "committed_ckpt_bytes": committed_ckpt_bytes,
                            "committed_samples": len(pred_rows),
                            "next_chunk_idx": next_chunk_idx,
                            "model_load_time_s": model_load_time_s,
                            "peak_gpu_allocated_mib": peak_alloc_mib,
                            "peak_gpu_reserved_mib": peak_res_mib,
                            "calibration": _serialize_calibration_state(cal_acc),
                            "logit_comparison": {
                                "err_abs_sum": err_abs_sum,
                                "err_elem_count": err_elem_count,
                                "err_max_abs": err_max_abs,
                                "cos_sum": cos_sum,
                                "cos_count": cos_count,
                            },
                            "timings": {
                                "model_only_ms": model_only_ms,
                                "end_to_end_ms": end_to_end_ms,
                                "data_load_ms": data_load_ms_list,
                                "preprocess_ms": preprocess_ms_list,
                                "h2d_ms": h2d_ms_list,
                                "d2h_ms": d2h_ms_list,
                                "active_elapsed_s": accumulated_active_s,
                            },
                        },
                    )
        finally:
            adapter.unload()

    cls_metrics = cls_acc.finalize(include_absent_in_macro=include_absent_in_macro)
    cal_metrics = cal_acc.finalize()

    eff_metrics = compute_efficiency_metrics(
        model_load_time_s=model_load_time_s,
        steady_state_elapsed_s=accumulated_active_s,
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

    # Persist all structured outputs atomically FIRST; publish completed metrics.json LAST.
    _save_run_json(run_dir / "preprocessing.json", adapter.preprocessing.to_dict())

    preds_tmp = run_dir / "predictions.csv.tmp"
    with preds_tmp.open("w", encoding="utf-8", newline="") as f:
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
        f.flush()
        os.fsync(f.fileno())
    os.replace(preds_tmp, run_dir / "predictions.csv")

    pc_tmp = run_dir / "per_class_metrics.csv.tmp"
    with pc_tmp.open("w", encoding="utf-8", newline="") as f:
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
        f.flush()
        os.fsync(f.fileno())
    os.replace(pc_tmp, run_dir / "per_class_metrics.csv")

    _save_run_npz(run_dir / "confusion_matrix.npz", confusion_matrix=cls_acc.confusion_matrix)

    if save_logits_npz:
        ordered_ids = [s.sample_id for s in samples]
        ordered_logits = np.stack([logits_map[sid] for sid in ordered_ids], axis=0)
        _save_run_npz(
            run_dir / "logits.npz",
            sample_ids=np.asarray(ordered_ids),
            logits=ordered_logits,
        )

    comparison: AgreementReport | None = None
    if reference_run_dir is not None and (reference_run_dir / "predictions.csv").exists():
        ref_ids, ref_labels, ref_top5 = _load_predictions_csv(reference_run_dir / "predictions.csv")
        cand_ids, _cand_labels, cand_top5 = _load_predictions_csv(run_dir / "predictions.csv")
        ref_metrics_raw = json.loads(
            (reference_run_dir / "metrics.json").read_text(encoding="utf-8")
        )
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

    _save_run_text(run_dir / "report.md", render_run_report(result, comparison=comparison))

    # Completion marker published LAST after every required artifact is durably on disk.
    _save_run_json(run_dir / "metrics.json", result.to_metrics_dict())
    return result, comparison
