"""Markdown report generator for real-world accuracy and performance evaluations."""

from __future__ import annotations

from pathlib import Path

from evaluation.contracts import AgreementReport, EvaluationRunResult


def render_run_report(
    result: EvaluationRunResult,
    *,
    comparison: AgreementReport | None = None,
) -> str:
    """Render a concise, evidence-based Markdown report for one evaluation run."""
    c = result.classification
    cal = result.calibration
    eff = result.efficiency
    st = result.statistics
    cfg = result.config
    prep = result.preprocessing

    vram_alloc = (
        f"{eff.peak_gpu_allocated_mib:.2f}" if eff.peak_gpu_allocated_mib is not None else "N/A"
    )
    vram_res = (
        f"{eff.peak_gpu_reserved_mib:.2f}" if eff.peak_gpu_reserved_mib is not None else "N/A"
    )

    lines = [
        f"# Evaluation Report — `{result.run_id}`",
        "",
        f"> **Eligibility Notice:** {result.deployment_eligibility_note}",
        "",
        "## 1. Provenance & Configuration",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run ID | `{result.run_id}` |",
        f"| Timestamp (UTC) | `{result.timestamp_utc}` |",
        f"| Git Revision | `{result.git_revision}` |",
        f"| Model | `{cfg.model_name}` |",
        f"| Backend / Version | `{cfg.backend}` (`{result.backend_version}`) |",
        f"| Device / Precision | `{cfg.device}` / `{cfg.precision}` |",
        f"| Profile / Samples | `{cfg.profile.value}` / `{c.num_samples}` |",
        f"| Batch Size | `{cfg.batch_size}` |",
        f"| Dataset | `{cfg.dataset_name}` (`{cfg.dataset_variant}`) |",
        f"| Weight Enum | `{prep.weight_enum}` |",
        f"| Weight SHA-256 | `{prep.weight_sha256 or 'not cached'}` |",
        (
            f"| Preprocessing | resize=`{prep.resize_size}`, "
            f"crop=`{prep.crop_size}`, interp=`{prep.interpolation}` |"
        ),
        f"| Normalization | mean=`{prep.mean}`, std=`{prep.std}` |",
        "",
        "## 2. Classification Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Top-1 Accuracy | {c.top1_accuracy * 100:.2f}% ({c.top1_correct}/{c.num_samples}) |",
        (
            f"| Top-1 95% Wilson CI | "
            f"[{st.top1_wilson_95_low * 100:.2f}%, {st.top1_wilson_95_high * 100:.2f}%] |"
        ),
        f"| Top-5 Accuracy | {c.top5_accuracy * 100:.2f}% ({c.top5_correct}/{c.num_samples}) |",
        (
            f"| Top-5 95% Wilson CI | "
            f"[{st.top5_wilson_95_low * 100:.2f}%, {st.top5_wilson_95_high * 100:.2f}%] |"
        ),
        (
            f"| Macro Precision / Recall / F1 | "
            f"{c.macro_precision:.4f} / {c.macro_recall:.4f} / {c.macro_f1:.4f} |"
        ),
        (
            f"| Weighted Precision / Recall / F1 | "
            f"{c.weighted_precision:.4f} / {c.weighted_recall:.4f} / {c.weighted_f1:.4f} |"
        ),
        f"| Balanced Accuracy | {c.balanced_accuracy:.4f} |",
        (
            f"| Classes Present / Total | {c.num_classes_present} / {c.num_classes_total} "
            f"(absent in macro={c.absent_classes_included_in_macro}) |"
        ),
        "",
        "## 3. Confidence & Calibration",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Mean Prediction Confidence | {cal.mean_confidence:.4f} |",
        f"| Negative Log-Likelihood (NLL) | {cal.negative_log_likelihood:.4f} |",
        f"| Expected Calibration Error (ECE, {cal.num_bins} bins) | "
        f"{cal.expected_calibration_error:.4f} |",
        f"| Multiclass Brier Score | {cal.brier_score:.4f} |",
        "",
        "## 4. Performance & Efficiency",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Model Load Time | {eff.model_load_time_s:.3f} s |",
        f"| Steady-State Elapsed | {eff.steady_state_elapsed_s:.3f} s |",
        f"| Throughput | {eff.images_per_sec:.2f} img/s |",
        f"| Correct Predictions / sec | {eff.correct_predictions_per_sec:.2f} |",
        (
            f"| Model-Only Latency (P50 / P95 / P99) | "
            f"{eff.model_only_p50_ms:.2f} / {eff.model_only_p95_ms:.2f} / "
            f"{eff.model_only_p99_ms:.2f} ms/batch |"
        ),
        (
            f"| End-to-End Latency (P50 / P95 / P99) | "
            f"{eff.end_to_end_p50_ms:.2f} / {eff.end_to_end_p95_ms:.2f} / "
            f"{eff.end_to_end_p99_ms:.2f} ms/batch |"
        ),
        (
            f"| Mean Load / Preprocess / H2D / D2H | "
            f"{eff.mean_data_load_ms:.2f} / {eff.mean_preprocess_ms:.2f} / "
            f"{eff.mean_h2d_ms:.2f} / {eff.mean_d2h_ms:.2f} ms/batch |"
        ),
        f"| Peak GPU Allocated / Reserved | {vram_alloc} / {vram_res} MiB |",
        "",
    ]

    if comparison is not None:
        lines.extend(
            [
                "## 5. Paired Accuracy Preservation vs Reference",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Reference Run | `{comparison.reference_run_id}` |",
                f"| Paired Samples | {comparison.paired_sample_count} |",
                (
                    f"| Top-1 Diff / Retention | "
                    f"{comparison.top1_diff_pp:+.3f} pp / {comparison.top1_retention_pct:.3f}% |"
                ),
                (
                    f"| Top-5 Diff / Retention | "
                    f"{comparison.top5_diff_pp:+.3f} pp / {comparison.top5_retention_pct:.3f}% |"
                ),
                (
                    f"| Top-1 Prediction Agreement | "
                    f"{comparison.top1_prediction_agreement * 100:.2f}% |"
                ),
                f"| Top-5 Mean Overlap | {comparison.top5_mean_overlap * 100:.2f}% |",
                (
                    f"| Changed (C->I / I->C / I->I') | {comparison.changed_predictions} "
                    f"({comparison.correct_to_incorrect} / {comparison.incorrect_to_correct} / "
                    f"{comparison.incorrect_to_different_incorrect}) |"
                ),
                (
                    f"| Mean / Max Abs Logit Error | "
                    f"{comparison.mean_abs_logit_error:.6f} / "
                    f"{comparison.max_abs_logit_error:.6f} |"
                ),
                f"| Mean Cosine Similarity | {comparison.mean_cosine_similarity:.6f} |",
                (
                    f"| Provisional Policy Verdict (`{comparison.policy.policy_version}`) | "
                    f"**{comparison.verdict.value.upper()}** |"
                ),
                "",
            ]
        )
        if comparison.statistics is not None and comparison.statistics.mcnemar_p_value is not None:
            cs = comparison.statistics
            lines.append(
                f"- **McNemar ({cs.mcnemar_method}):** b={cs.mcnemar_b_ref_only}, "
                f"c={cs.mcnemar_c_cand_only}, stat={cs.mcnemar_statistic:.4f}, "
                f"p={cs.mcnemar_p_value:.4g}"
            )
            if (
                cs.top1_diff_bootstrap_95_low is not None
                and cs.top1_diff_bootstrap_95_high is not None
            ):
                lines.append(
                    f"- **Paired Stratified Bootstrap 95% CI (Top-1 diff):** "
                    f"[{cs.top1_diff_bootstrap_95_low * 100:+.3f} pp, "
                    f"{cs.top1_diff_bootstrap_95_high * 100:+.3f} pp] "
                    f"({cs.bootstrap_iterations} iterations, seed={cs.bootstrap_seed})"
                )
            lines.append("")

    return "\n".join(lines)


def write_run_report(
    result: EvaluationRunResult,
    output_path: Path,
    *,
    comparison: AgreementReport | None = None,
) -> Path:
    output_path.write_text(render_run_report(result, comparison=comparison), encoding="utf-8")
    return output_path
