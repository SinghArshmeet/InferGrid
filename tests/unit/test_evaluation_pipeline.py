"""Tests for evaluation datasets, safe extraction, runner, resume, charts, and runtime parity."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

from evaluation.adapters.pytorch import (
    PyTorchEvaluationAdapter,
    extract_preprocessing_config,
)
from evaluation.adapters.runtime import InferGridRuntimeAdapter
from evaluation.contracts import EvaluationConfig, EvaluationProfile
from evaluation.datasets.base import (
    select_profile_samples,
    validate_numeric_class_mapping,
)
from evaluation.datasets.fixtures import build_synthetic_image_fixture
from evaluation.datasets.imagenet_v2 import (
    build_imagenet_v2_manifest,
    extract_tar_safely,
)
from evaluation.runner import run_evaluation
from evaluation.scorecard import build_scorecard
from evaluation.visualization import generate_evaluation_charts
from PIL import Image

pytestmark = pytest.mark.unit


def test_numeric_class_mapping_prevents_lexicographic_bug() -> None:
    dirs = ["10", "2", "0", "1", "11", "3", "4", "5", "6", "7", "8", "9"]
    ordered = validate_numeric_class_mapping(dirs, expected_num_classes=12)
    assert [idx for idx, _ in ordered] == list(range(12))
    assert ordered[2] == (2, "2")
    assert ordered[10] == (10, "10")

    with pytest.raises(ValueError, match="Non-numeric"):
        validate_numeric_class_mapping(["n01440764", "1"], expected_num_classes=2)
    with pytest.raises(ValueError, match="Missing"):
        validate_numeric_class_mapping(["0", "2"], expected_num_classes=3)
    with pytest.raises(ValueError, match="out of range"):
        validate_numeric_class_mapping(["0", "5"], expected_num_classes=2)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_numeric_class_mapping(["0", "00"], expected_num_classes=1)


def test_safe_tar_extraction_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"pwned"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="path-traversal"):
        extract_tar_safely(bad_tar, tmp_path / "out1")

    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="link/device"):
        extract_tar_safely(sym_tar, tmp_path / "out2")


def test_imagenet_v2_manifest_detects_corrupted_images(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    for c in range(2):
        (ds_dir / str(c)).mkdir(parents=True)
        Image.new("RGB", (8, 8), color=(c * 40, 10, 20)).save(ds_dir / str(c) / "ok.png")
    (ds_dir / "0" / "broken.jpg").write_bytes(b"not-an-image")

    meta = {
        "dataset_name": "imagenet_v2_test",
        "variant": "test",
        "download_url": "https://example.invalid/ds.tar.gz",
        "source_revision": "test",
        "lfs_oid_sha256": "0" * 64,
        "num_classes": 2,
        "expected_samples": 2,
        "expected_per_class": 1,
        "license_note": "test",
    }
    with pytest.raises(ValueError, match="corrupted"):
        build_imagenet_v2_manifest(ds_dir, meta=meta, verify_images=True, strict_counts=True)

    manifest = build_imagenet_v2_manifest(
        ds_dir, meta=meta, verify_images=True, strict_counts=False
    )
    assert manifest.total_samples == 2
    assert manifest.corrupted_files == ("0/broken.jpg",)


def test_deterministic_profile_sampling_and_preprocessing_specs(tmp_path: Path) -> None:
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=10, samples_per_class=3)
    s1 = select_profile_samples(manifest, EvaluationProfile.SMOKE, seed=7, max_samples=5)
    s2 = select_profile_samples(manifest, EvaluationProfile.SMOKE, seed=7, max_samples=5)
    assert [s.sample_id for s in s1] == [s.sample_id for s in s2]
    assert len(s1) == 5

    # Verify ResNet-18 (256) vs ResNet-50 V2 (232) exact resize dimensions are preserved.
    p18 = extract_preprocessing_config("resnet18", precision="fp32")
    p50 = extract_preprocessing_config("resnet50", precision="fp32")
    assert p18.resize_size == (256,)
    assert p50.resize_size == (232,)
    assert p18.crop_size == (224,)
    assert p50.crop_size == (224,)


def test_end_to_end_evaluation_runner_resume_charts_and_runtime_parity(tmp_path: Path) -> None:
    from engine.contracts.configuration import (
        BackendConfig,
        BackendType,
        DeviceKind,
        ModelIdentity,
        ModelSpec,
        PrecisionKind,
        PrecisionPolicy,
        TensorDType,
        TensorSpec,
    )
    from engine.runtime.manager import RuntimeManager

    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=10, samples_per_class=2)
    results_root = tmp_path / "results"

    # 1. Direct PyTorch CPU FP32 reference run (saving logits for parity check).
    ref_cfg = EvaluationConfig(
        run_id="tiny_ref",
        model_name="tiny_conv",
        backend="pytorch",
        device="cpu",
        precision="fp32",
        batch_size=4,
        profile=EvaluationProfile.FULL,
        seed=42,
        dataset_name=manifest.dataset_name,
        dataset_variant=manifest.variant,
        num_classes=10,
        warmup_batches=1,
        calibration_bins=5,
        bootstrap_iterations=50,
    )
    ref_adapter = PyTorchEvaluationAdapter(model_name="tiny_conv", device="cpu", precision="fp32")
    ref_res, ref_cmp = run_evaluation(
        config=ref_cfg,
        manifest=manifest,
        adapter=ref_adapter,
        results_root=results_root,
        save_logits_npz=True,
    )
    assert ref_cmp is None
    assert ref_res.classification.num_samples == 20
    ref_dir = results_root / "tiny_ref"
    for fname in (
        "manifest.json",
        "configuration.json",
        "hardware.json",
        "metrics.json",
        "predictions.csv",
        "per_class_metrics.csv",
        "confusion_matrix.npz",
        "scorecard.json",
        "report.md",
        "logits.npz",
    ):
        assert (ref_dir / fname).is_file(), f"Missing {fname}"

    # Verify scorecard explicitly declines arbitrary composite scoring.
    sc = build_scorecard(ref_res)
    assert sc.composite_score_defined is False

    # 2. Isolated InferGrid worker runtime parity run (normalize_input=False!).
    rt = RuntimeManager()
    rt.start()
    try:
        spec = ModelSpec(
            identity=ModelIdentity(model_id="tiny_conv", version="1.0.0"),
            architecture="tiny_conv",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=8,
            normalize_input=False,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CPU,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            ),
        )
        rt.load_model(spec)
        rt_cfg = EvaluationConfig(
            run_id="tiny_runtime",
            model_name="tiny_conv",
            backend="infergrid_runtime",
            device="cpu",
            precision="fp32",
            batch_size=4,
            profile=EvaluationProfile.FULL,
            seed=42,
            dataset_name=manifest.dataset_name,
            dataset_variant=manifest.variant,
            num_classes=10,
            warmup_batches=1,
            calibration_bins=5,
            bootstrap_iterations=50,
        )
        rt_adapter = InferGridRuntimeAdapter(
            runtime=rt,
            model_id="tiny_conv",
            version="1.0.0",
            model_name="tiny_conv",
            device="cpu",
            precision="fp32",
        )
        _rt_res, rt_cmp = run_evaluation(
            config=rt_cfg,
            manifest=manifest,
            adapter=rt_adapter,
            results_root=results_root,
            reference_run_dir=ref_dir,
            reference_logits_path=ref_dir / "logits.npz",
        )
        assert rt_cmp is not None
        assert rt_cmp.top1_prediction_agreement == 1.0
        assert rt_cmp.max_abs_logit_error < 1e-5
    finally:
        rt.shutdown()

    # 3. Verify legacy/incomplete checkpoint (missing checkpoint_state.json) is rejected.
    res_dir = results_root / "tiny_resume"
    res_dir.mkdir(parents=True)
    first_sample = manifest.samples[0]
    (res_dir / "checkpoint.jsonl").write_text(
        json.dumps(
            {
                "sample_id": first_sample.sample_id,
                "label": first_sample.label,
                "pred_top1": 0,
                "top1_correct": int(first_sample.label == 0),
                "top5_correct": int(first_sample.label in [0, 1, 2, 3, 4]),
                "top1_confidence": 0.5,
                "top5_indices": [0, 1, 2, 3, 4],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    resume_cfg = EvaluationConfig(
        run_id="tiny_resume",
        model_name="tiny_conv",
        backend="pytorch",
        device="cpu",
        precision="fp32",
        batch_size=4,
        profile=EvaluationProfile.FULL,
        seed=42,
        dataset_name=manifest.dataset_name,
        dataset_variant=manifest.variant,
        num_classes=10,
        warmup_batches=0,
        calibration_bins=5,
    )
    with pytest.raises(ValueError, match=r"checkpoint_state\.json is missing"):
        run_evaluation(
            config=resume_cfg,
            manifest=manifest,
            adapter=PyTorchEvaluationAdapter(
                model_name="tiny_conv", device="cpu", precision="fp32"
            ),
            results_root=results_root,
            resume=True,
        )

    # 4. Generate PNG & SVG charts.
    chart_paths = generate_evaluation_charts(
        [ref_dir, results_root / "tiny_runtime"],
        tmp_path / "charts",
        category_names=[f"cls_{i}" for i in range(10)],
    )
    assert any(p.suffix == ".png" for p in chart_paths)
    assert any(p.suffix == ".svg" for p in chart_paths)
    assert len(chart_paths) >= 24  # 12+ charts (excluding VRAM since CPU-only) x 2 formats


def test_resume_rejects_incompatible_config_manifest_and_preprocessing(tmp_path: Path) -> None:
    manifest = build_synthetic_image_fixture(tmp_path / "fx", num_classes=10, samples_per_class=2)
    results_root = tmp_path / "results"
    base_cfg = EvaluationConfig(
        run_id="resume_guard",
        model_name="tiny_conv",
        backend="pytorch",
        device="cpu",
        precision="fp32",
        batch_size=4,
        profile=EvaluationProfile.FULL,
        seed=42,
        dataset_name=manifest.dataset_name,
        dataset_variant=manifest.variant,
        num_classes=10,
        warmup_batches=0,
        calibration_bins=5,
    )
    run_dir = results_root / "resume_guard"
    run_dir.mkdir(parents=True)
    adapter = PyTorchEvaluationAdapter(model_name="tiny_conv", device="cpu", precision="fp32")
    (run_dir / "configuration.json").write_text(json.dumps(base_cfg.to_dict()), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest.to_summary_dict()), encoding="utf-8")
    (run_dir / "preprocessing.json").write_text(
        json.dumps(adapter.preprocessing.to_dict()), encoding="utf-8"
    )

    # 1. Mismatched configuration (batch_size changed)
    bad_cfg = EvaluationConfig(
        **{**base_cfg.to_dict(), "profile": EvaluationProfile.FULL, "batch_size": 8}
    )
    with pytest.raises(ValueError, match="incompatible configuration"):
        run_evaluation(
            config=bad_cfg,
            manifest=manifest,
            adapter=adapter,
            results_root=results_root,
            resume=True,
        )

    # 2. Mismatched dataset manifest digest
    bad_man_dict = manifest.to_summary_dict()
    bad_man_dict["manifest_sha256"] = "0" * 64
    (run_dir / "manifest.json").write_text(json.dumps(bad_man_dict), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible dataset manifest"):
        run_evaluation(
            config=base_cfg,
            manifest=manifest,
            adapter=adapter,
            results_root=results_root,
            resume=True,
        )
    (run_dir / "manifest.json").write_text(json.dumps(manifest.to_summary_dict()), encoding="utf-8")

    # 3. Mismatched model weight digest / preprocessing
    bad_prep = adapter.preprocessing.to_dict()
    bad_prep["weight_sha256"] = "f" * 64
    (run_dir / "preprocessing.json").write_text(json.dumps(bad_prep), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible preprocessing"):
        run_evaluation(
            config=base_cfg,
            manifest=manifest,
            adapter=adapter,
            results_root=results_root,
            resume=True,
        )
