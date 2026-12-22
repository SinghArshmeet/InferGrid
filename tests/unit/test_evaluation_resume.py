"""Deterministic regression tests for Phase 6.6 checkpoint resume correctness."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from evaluation.adapters.base import BatchExecResult, EvaluationBackendAdapter  # noqa: E402
from evaluation.contracts import (  # noqa: E402
    EvaluationConfig,
    EvaluationProfile,
    PreprocessingConfig,
)
from evaluation.datasets.fixtures import build_synthetic_image_fixture  # noqa: E402
from evaluation.runner import run_evaluation  # noqa: E402

pytestmark = pytest.mark.unit


class _SimulatedCrash(RuntimeError):
    """Deterministic exception injected after N executed batches."""


class _DeterministicAdapter(EvaluationBackendAdapter):
    """Deterministic adapter with optional crash injection and controllable timings."""

    def __init__(
        self,
        *,
        num_classes: int = 5,
        crash_after_batches: int | None = None,
        logit_offset: float = 0.0,
        fixed_model_ms: float = 10.0,
        fixed_e2e_ms: float = 15.0,
        peak_alloc_mib: float | None = 128.0,
    ) -> None:
        self._num_classes = num_classes
        self._crash_after_batches = crash_after_batches
        self._logit_offset = logit_offset
        self._fixed_model_ms = fixed_model_ms
        self._fixed_e2e_ms = fixed_e2e_ms
        self._peak_alloc_mib = peak_alloc_mib
        self.batches_executed = 0
        self.load_called = False
        self._prep = PreprocessingConfig(
            weight_enum="deterministic_test",
            weight_url="local://test",
            weight_sha256="a" * 64,
            resize_size=(8, 8),
            crop_size=(8, 8),
            rgb_conversion=True,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            interpolation="bilinear",
            input_resolution=(8, 8),
            tensor_dtype="fp32",
            tensor_layout="NCHW",
            normalize_in_adapter=False,
        )

    @property
    def backend_name(self) -> str:
        return "deterministic_stub"

    @property
    def backend_version(self) -> str:
        return "1.0.0"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def precision(self) -> str:
        return "fp32"

    @property
    def timing_method(self) -> str:
        return "synthetic_fixed"

    @property
    def preprocessing(self) -> PreprocessingConfig:
        return self._prep

    @property
    def model_load_time_s(self) -> float:
        return 0.05

    def load(self) -> None:
        self.load_called = True

    def preprocess_image(self, image: Any) -> Any:
        import torch

        arr = np.asarray(image.resize((8, 8)), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def execute_batch(
        self,
        batch_tensor: Any,
        *,
        data_load_ms: float = 0.0,
        preprocess_ms: float = 0.0,
    ) -> BatchExecResult:
        if (
            self._crash_after_batches is not None
            and self.batches_executed >= self._crash_after_batches
        ):
            raise _SimulatedCrash(f"Simulated crash after {self.batches_executed} batches")
        bs = int(batch_tensor.shape[0])
        # Derive deterministic logits directly from pixel content so order/alignment are verified.
        means = batch_tensor.numpy().mean(axis=(1, 2, 3))
        logits = np.zeros((bs, self._num_classes), dtype=np.float32)
        for i in range(bs):
            base = float(means[i])
            for c in range(self._num_classes):
                logits[i, c] = (base * (c + 1)) + (0.2 * c) + self._logit_offset
        self.batches_executed += 1
        return BatchExecResult(
            logits=logits,
            model_only_ms=self._fixed_model_ms,
            end_to_end_ms=self._fixed_e2e_ms,
            h2d_ms=1.0,
            d2h_ms=0.5,
        )

    def get_peak_memory_mib(self) -> tuple[float | None, float | None]:
        return self._peak_alloc_mib, (self._peak_alloc_mib * 1.2 if self._peak_alloc_mib else None)

    def unload(self) -> None:
        return None


def _make_cfg(run_id: str, manifest: Any, *, batch_size: int = 4) -> EvaluationConfig:
    return EvaluationConfig(
        run_id=run_id,
        model_name="tiny_conv",
        backend="deterministic_stub",
        device="cpu",
        precision="fp32",
        batch_size=batch_size,
        profile=EvaluationProfile.FULL,
        seed=42,
        dataset_name=manifest.dataset_name,
        dataset_variant=manifest.variant,
        num_classes=manifest.num_classes,
        warmup_batches=0,
        calibration_bins=5,
        bootstrap_iterations=50,
    )


@pytest.mark.parametrize("crash_after_batches", [1, 2])
def test_resume_matches_uninterrupted_across_all_metrics_and_logits(
    tmp_path: Path, crash_after_batches: int
) -> None:
    """10 samples with bs=4 (batches: 4, 4, 2) -> crash after 1st or before final partial batch."""
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=5, samples_per_class=2)
    root = tmp_path / "results"

    # Reference run for paired comparison error accumulation.
    ref_cfg = _make_cfg("ref", manifest, batch_size=4)
    run_evaluation(
        config=ref_cfg,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5, logit_offset=0.0),
        results_root=root,
        save_logits_npz=True,
    )
    ref_dir = root / "ref"

    # Uninterrupted candidate run.
    full_cfg = _make_cfg("full_cand", manifest, batch_size=4)
    full_res, full_cmp = run_evaluation(
        config=full_cfg,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5, logit_offset=0.1),
        results_root=root,
        save_logits_npz=True,
        reference_run_dir=ref_dir,
        reference_logits_path=ref_dir / "logits.npz",
    )

    # Interrupted + resumed candidate run with artificial downtime between segments.
    res_cfg = _make_cfg(f"resumed_b{crash_after_batches}", manifest, batch_size=4)
    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=res_cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(
                num_classes=5, logit_offset=0.1, crash_after_batches=crash_after_batches
            ),
            results_root=root,
            save_logits_npz=True,
            reference_run_dir=ref_dir,
            reference_logits_path=ref_dir / "logits.npz",
        )

    # Simulate interruption downtime — MUST NOT be included in steady_state_elapsed_s!
    time.sleep(0.35)

    res_adapter = _DeterministicAdapter(num_classes=5, logit_offset=0.1)
    res_res, res_cmp = run_evaluation(
        config=res_cfg,
        manifest=manifest,
        adapter=res_adapter,
        results_root=root,
        resume=True,
        save_logits_npz=True,
        reference_run_dir=ref_dir,
        reference_logits_path=ref_dir / "logits.npz",
    )

    # Exact batch count saved (only remaining batches executed).
    assert res_adapter.batches_executed == 3 - crash_after_batches

    # Exact classification & calibration equivalence.
    assert res_res.classification.num_samples == full_res.classification.num_samples == 10
    assert res_res.classification.top1_correct == full_res.classification.top1_correct
    assert res_res.classification.top5_correct == full_res.classification.top5_correct
    assert math.isclose(
        res_res.calibration.negative_log_likelihood,
        full_res.calibration.negative_log_likelihood,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        res_res.calibration.expected_calibration_error,
        full_res.calibration.expected_calibration_error,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        res_res.calibration.brier_score,
        full_res.calibration.brier_score,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert res_res.calibration.num_samples == 10

    # Exact paired comparison & logit errors preserved across crash.
    assert full_cmp is not None and res_cmp is not None
    assert math.isclose(res_cmp.mean_abs_logit_error, full_cmp.mean_abs_logit_error, rel_tol=1e-9)
    assert math.isclose(res_cmp.max_abs_logit_error, full_cmp.max_abs_logit_error, rel_tol=1e-9)
    assert math.isclose(
        res_cmp.mean_cosine_similarity, full_cmp.mean_cosine_similarity, rel_tol=1e-12
    )

    # Exact sample-aligned logits preserved across interruption.
    full_npz = np.load(root / "full_cand" / "logits.npz", allow_pickle=False)
    res_npz = np.load(root / res_cfg.run_id / "logits.npz", allow_pickle=False)
    assert full_npz["sample_ids"].tolist() == res_npz["sample_ids"].tolist()
    assert np.allclose(full_npz["logits"], res_npz["logits"], atol=1e-6)

    # Batch timings reconstructed identically & downtime excluded (< 0.25s active vs 0.35s sleep).
    assert math.isclose(res_res.efficiency.model_only_p50_ms, 10.0)
    assert math.isclose(res_res.efficiency.end_to_end_p50_ms, 15.0)
    assert res_res.efficiency.steady_state_elapsed_s < 0.25
    expected_ips = 10.0 / res_res.efficiency.steady_state_elapsed_s
    assert math.isclose(res_res.efficiency.images_per_sec, expected_ips, rel_tol=1e-9)


def test_resume_after_all_batches_skips_inference_and_protects_completed(tmp_path: Path) -> None:
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=5, samples_per_class=2)
    root = tmp_path / "results"
    cfg = _make_cfg("post_final", manifest, batch_size=4)

    # Run all batches, then delete final metrics.json to simulate crash right before report write.
    run_evaluation(
        config=cfg,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5),
        results_root=root,
        save_logits_npz=True,
    )
    run_dir = root / "post_final"
    original_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    # First verify completed directory CANNOT be resumed/overwritten.
    with pytest.raises(FileExistsError, match="completed"):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )

    # Now simulate crash after final batch but before metrics.json persisted.
    (run_dir / "metrics.json").unlink()
    no_op_adapter = _DeterministicAdapter(num_classes=5)
    res, _ = run_evaluation(
        config=cfg,
        manifest=manifest,
        adapter=no_op_adapter,
        results_root=root,
        resume=True,
        save_logits_npz=True,
    )
    assert no_op_adapter.load_called is False
    assert no_op_adapter.batches_executed == 0
    assert res.classification.num_samples == 10
    assert res.calibration.num_samples == 10
    assert math.isclose(
        res.calibration.negative_log_likelihood,
        original_metrics["calibration"]["negative_log_likelihood"],
        rel_tol=1e-12,
    )
    assert math.isclose(
        res.efficiency.steady_state_elapsed_s,
        original_metrics["efficiency"]["steady_state_elapsed_s"],
        rel_tol=1e-12,
    )


def test_resume_rejects_corrupted_duplicate_and_missing_metadata(tmp_path: Path) -> None:
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=5, samples_per_class=2)
    root = tmp_path / "results"
    cfg = _make_cfg("bad_ckpt", manifest, batch_size=4)

    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5, crash_after_batches=1),
            results_root=root,
            save_logits_npz=True,
        )
    run_dir = root / "bad_ckpt"
    ckpt = run_dir / "checkpoint.jsonl"
    orig_ckpt = ckpt.read_text(encoding="utf-8")
    state = run_dir / "checkpoint_state.json"
    orig_state = state.read_text(encoding="utf-8")

    # 1. Duplicate record INSIDE the committed prefix
    first_line = orig_ckpt.splitlines()[0]
    dup_bytes = (orig_ckpt + first_line + "\n").encode("utf-8")
    ckpt.write_bytes(dup_bytes)
    dup_state = json.loads(orig_state)
    dup_state["committed_ckpt_bytes"] = len(dup_bytes)
    state.write_text(json.dumps(dup_state), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )

    # 2. Corrupted JSON line INSIDE the committed prefix
    corrupt_bytes = (orig_ckpt + "{not-json\n").encode("utf-8")
    ckpt.write_bytes(corrupt_bytes)
    corrupt_state = json.loads(orig_state)
    corrupt_state["committed_ckpt_bytes"] = len(corrupt_bytes)
    state.write_text(json.dumps(corrupt_state), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )
    ckpt.write_text(orig_ckpt, encoding="utf-8")
    state.write_text(orig_state, encoding="utf-8")

    # 3. Missing checkpoint_state.json
    state.unlink()
    with pytest.raises(ValueError, match=r"checkpoint_state\.json is missing"):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )

    # 4. Missing committed logit chunk when save_logits_npz=True
    state.write_text(orig_state, encoding="utf-8")
    chunk_file = next((run_dir / "checkpoint_logits").glob("chunk_*.npz"))
    chunk_file.unlink()
    with pytest.raises(ValueError, match="Missing committed logit chunk"):
        run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )


def test_fault_injection_crash_consistent_recovery_and_atomic_completion(tmp_path: Path) -> None:
    """Covers all 5 Phase 6.7 fault-injection scenarios against an uninterrupted baseline."""
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=5, samples_per_class=2)
    root = tmp_path / "results"
    base_res, _ = run_evaluation(
        config=_make_cfg("baseline", manifest, batch_size=4),
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5),
        results_root=root,
        save_logits_npz=True,
    )
    base_npz = np.load(root / "baseline" / "logits.npz", allow_pickle=False)

    # Fault 1: interruption during JSONL append (partial truncated line beyond committed_bytes).
    cfg1 = _make_cfg("fault_partial_jsonl", manifest, batch_size=4)
    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=cfg1,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5, crash_after_batches=1),
            results_root=root,
            save_logits_npz=True,
        )
    d1 = root / cfg1.run_id
    ckpt1 = d1 / "checkpoint.jsonl"
    committed_bytes = json.loads((d1 / "checkpoint_state.json").read_text())["committed_ckpt_bytes"]
    with ckpt1.open("ab") as f:
        f.write(b'{"sample_id":"partial_uncommitted')
    res1, _ = run_evaluation(
        config=cfg1,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5),
        results_root=root,
        resume=True,
        save_logits_npz=True,
    )
    assert res1.classification.num_samples == 10
    assert res1.calibration.num_samples == 10
    assert res1.classification.top1_correct == base_res.classification.top1_correct
    assert math.isclose(
        res1.calibration.negative_log_likelihood,
        base_res.calibration.negative_log_likelihood,
        rel_tol=1e-12,
    )
    npz1 = np.load(d1 / "logits.npz", allow_pickle=False)
    assert npz1["sample_ids"].tolist() == base_npz["sample_ids"].tolist()
    assert np.allclose(npz1["logits"], base_npz["logits"], atol=1e-6)
    assert committed_bytes > 0

    # Fault 2: uncommitted complete JSONL line appended BEFORE state commit.
    cfg2 = _make_cfg("fault_uncommitted_line", manifest, batch_size=4)
    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=cfg2,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5, crash_after_batches=1),
            results_root=root,
            save_logits_npz=True,
        )
    d2 = root / cfg2.run_id
    ckpt2 = d2 / "checkpoint.jsonl"
    with ckpt2.open("ab") as f:
        f.write(
            b'{"sample_id":"0002/img_00.png","label":2,"pred_top1":0,'
            b'"top1_correct":0,"top5_correct":1,"top1_confidence":0.5,"top5_indices":[0,1,2,3,4]}\n'
        )
    res2, _ = run_evaluation(
        config=cfg2,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5),
        results_root=root,
        resume=True,
        save_logits_npz=True,
    )
    assert res2.classification.num_samples == 10
    assert res2.classification.top1_correct == base_res.classification.top1_correct

    # Fault 3: orphan logits chunk + .tmp chunk written BEFORE checkpoint_state commit.
    cfg3 = _make_cfg("fault_orphan_chunk", manifest, batch_size=4)
    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=cfg3,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5, crash_after_batches=1),
            results_root=root,
            save_logits_npz=True,
        )
    d3 = root / cfg3.run_id
    chunks3 = d3 / "checkpoint_logits"
    orphan = chunks3 / "chunk_000001.npz"
    tmp_orphan = chunks3 / "chunk_000002.tmp.npz"
    np.savez_compressed(
        orphan,
        sample_ids=np.asarray(["orphan"]),
        logits=np.zeros((1, 5), dtype=np.float32),
    )
    tmp_orphan.write_bytes(b"partial")
    res3, _ = run_evaluation(
        config=cfg3,
        manifest=manifest,
        adapter=_DeterministicAdapter(num_classes=5),
        results_root=root,
        resume=True,
        save_logits_npz=True,
    )
    assert not tmp_orphan.exists()
    assert res3.classification.num_samples == 10
    npz3 = np.load(d3 / "logits.npz", allow_pickle=False)
    assert np.allclose(npz3["logits"], base_npz["logits"], atol=1e-6)

    # Fault 4: genuine corruption INSIDE committed prefix MUST be rejected.
    cfg4 = _make_cfg("fault_committed_corrupt", manifest, batch_size=4)
    with pytest.raises(_SimulatedCrash):
        run_evaluation(
            config=cfg4,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5, crash_after_batches=1),
            results_root=root,
            save_logits_npz=True,
        )
    d4 = root / cfg4.run_id
    ckpt4 = d4 / "checkpoint.jsonl"
    raw4 = ckpt4.read_bytes()
    ckpt4.write_bytes(b"X" + raw4[1:])  # corrupt byte 0 inside committed prefix
    with pytest.raises(ValueError, match="Corrupted checkpoint JSON"):
        run_evaluation(
            config=cfg4,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            resume=True,
            save_logits_npz=True,
        )

    # Fault 5: crash during report generation -> metrics.json NOT published yet, resumable cleanly.
    cfg5 = _make_cfg("fault_report_write", manifest, batch_size=4)
    with (
        patch("evaluation.runner.build_scorecard", side_effect=RuntimeError("disk full")),
        pytest.raises(RuntimeError, match="disk full"),
    ):
        run_evaluation(
            config=cfg5,
            manifest=manifest,
            adapter=_DeterministicAdapter(num_classes=5),
            results_root=root,
            save_logits_npz=True,
        )
    d5 = root / cfg5.run_id
    assert not (d5 / "metrics.json").exists()  # completion marker MUST NOT be published yet!
    no_op = _DeterministicAdapter(num_classes=5)
    res5, _ = run_evaluation(
        config=cfg5,
        manifest=manifest,
        adapter=no_op,
        results_root=root,
        resume=True,
        save_logits_npz=True,
    )
    assert no_op.load_called is False
    assert no_op.batches_executed == 0
    assert (d5 / "metrics.json").exists()
    assert (d5 / "report.md").exists()
    assert (d5 / "scorecard.json").exists()
    assert res5.classification.num_samples == 10
    assert math.isclose(
        res5.calibration.expected_calibration_error,
        base_res.calibration.expected_calibration_error,
        rel_tol=1e-12,
    )
