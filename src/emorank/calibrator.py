"""Axis calibration pipeline, validation suite, and Markdown report generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from emorank.bundle import bundle_stem, load_bundle, save_bundle
from emorank.config_loader import load_all_axes, load_background_neutral
from emorank.extractor import HiddenStateExtractor
from emorank.preprocessing import (
    apply_background_preprocessor,
    compute_pair_accuracy,
    compute_pairwise_cosine_matrix,
    compute_roc_auc,
    evaluate_axis_cv,
    evaluate_random_unit_control,
    fit_background_preprocessor,
    fit_contrastive_axis,
)
from emorank.types import AxisDefinition, AxisMetrics, AxisRecord, CalibrationBundle


@dataclass(frozen=True)
class CalibrationResult:
    """Outputs produced by a calibration run."""

    bundle: CalibrationBundle
    npz_path: Path
    meta_path: Path
    report_path: Path


def _calibrate_single_axis(
    axis_def: AxisDefinition,
    extractor: HiddenStateExtractor,
    bg_mean: np.ndarray,
    bg_pcs: np.ndarray,
    seed: int = 42,
    cv_splits: int = 5,
    random_trials: int = 200,
) -> tuple[np.ndarray, AxisRecord]:
    """Fit and validate a single contrastive axis against a fixed neutral-background preprocessor."""
    train_neg_texts = [p.negative for p in axis_def.train_pairs]
    train_pos_texts = [p.positive for p in axis_def.train_pairs]
    held_neg_texts = [p.negative for p in axis_def.held_out_pairs]
    held_pos_texts = [p.positive for p in axis_def.held_out_pairs]

    raw_train_neg = extractor.extract(train_neg_texts)
    raw_train_pos = extractor.extract(train_pos_texts)
    raw_held_neg = extractor.extract(held_neg_texts)
    raw_held_pos = extractor.extract(held_pos_texts)

    prep_train_neg = apply_background_preprocessor(raw_train_neg, bg_mean, bg_pcs)
    prep_train_pos = apply_background_preprocessor(raw_train_pos, bg_mean, bg_pcs)
    prep_held_neg = apply_background_preprocessor(raw_held_neg, bg_mean, bg_pcs)
    prep_held_pos = apply_background_preprocessor(raw_held_pos, bg_mean, bg_pcs)

    v_axis = fit_contrastive_axis(prep_train_neg, prep_train_pos, bg_pcs=bg_pcs)

    held_neg_scores = prep_held_neg.astype(np.float64) @ v_axis.astype(np.float64)
    held_pos_scores = prep_held_pos.astype(np.float64) @ v_axis.astype(np.float64)

    held_roc_auc = compute_roc_auc(held_neg_scores, held_pos_scores)
    held_pair_acc = compute_pair_accuracy(held_neg_scores, held_pos_scores)
    pos_mean = float(np.mean(held_pos_scores))
    neg_mean = float(np.mean(held_neg_scores))
    mean_gap = pos_mean - neg_mean

    cv_mean, cv_std = evaluate_axis_cv(
        prep_train_neg,
        prep_train_pos,
        bg_pcs=bg_pcs,
        n_splits=cv_splits,
        seed=seed,
    )
    ctrl_auc_mean, ctrl_auc_std, ctrl_gap = evaluate_random_unit_control(
        prep_held_neg,
        prep_held_pos,
        bg_pcs=bg_pcs,
        n_trials=random_trials,
        seed=seed,
    )

    metrics = AxisMetrics(
        held_out_roc_auc=held_roc_auc,
        held_out_pair_accuracy=held_pair_acc,
        cv_5fold_roc_auc_mean=cv_mean,
        cv_5fold_roc_auc_std=cv_std,
        held_out_mean_gap=mean_gap,
        held_out_pos_mean=pos_mean,
        held_out_neg_mean=neg_mean,
        random_control_roc_auc_mean=ctrl_auc_mean,
        random_control_roc_auc_std=ctrl_auc_std,
        random_control_mean_gap=ctrl_gap,
    )
    record = AxisRecord(
        name=axis_def.name,
        description=axis_def.description,
        negative_label=axis_def.negative_label,
        positive_label=axis_def.positive_label,
        train_pair_count=len(axis_def.train_pairs),
        held_out_pair_count=len(axis_def.held_out_pairs),
        metrics=metrics,
    )
    return v_axis, record


def render_calibration_report(bundle: CalibrationBundle, npz_path: Path) -> str:
    """Render a concise Markdown validation report for a CalibrationBundle."""
    evr_str = (
        ", ".join(f"PC{i + 1}={v * 100:.2f}%" for i, v in enumerate(bundle.background_explained_variance_ratio))
        if bundle.background_explained_variance_ratio
        else "none"
    )
    lines: list[str] = [
        "# EmoRank Calibration Report",
        "",
        "## Bundle Summary",
        "",
        f"- **Bundle Artifact:** `{npz_path.name}`",
        f"- **Model:** `{bundle.model_id}`",
        f"- **Layer Index:** `{bundle.layer}` (hidden size: `{bundle.hidden_size}`)",
        f"- **Calibration Version:** `{bundle.calibration_version}`",
        f"- **Neutral Background Sentences:** `{bundle.background_count}`",
        f"- **Stripped Background PCs (`K`):** `{bundle.strip_top_pcs}` ({evr_str})",
        f"- **Calibrated At (UTC):** `{bundle.created_at}`",
        "",
        "## Axis Validation Metrics",
        "",
        "| Axis | Polarity (`-` ↔ `+`) | Pairs (Train / Held) | Held-Out ROC-AUC | Pair Acc | 5-Fold CV AUC | Held-Out Gap (`+` − `-`) | Random Unit Control AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name in sorted(bundle.axes.keys()):
        rec = bundle.axes[name]
        m = rec.metrics
        lines.append(
            f"| `{rec.name}` | {rec.negative_label} ↔ {rec.positive_label} | "
            f"{rec.train_pair_count} / {rec.held_out_pair_count} | "
            f"**{m.held_out_roc_auc:.4f}** | "
            f"{m.held_out_pair_accuracy * 100:.1f}% | "
            f"{m.cv_5fold_roc_auc_mean:.4f} ± {m.cv_5fold_roc_auc_std:.4f} | "
            f"+{m.held_out_mean_gap:.4f} ({m.held_out_neg_mean:+.3f} → {m.held_out_pos_mean:+.3f}) | "
            f"{m.random_control_roc_auc_mean:.4f} ± {m.random_control_roc_auc_std:.4f} |"
        )

    axis_names = sorted(bundle.axes.keys())
    lines.extend(
        [
            "",
            "## Pairwise Axis Cosine Similarity (Orthogonality Check)",
            "",
            "| Axis | " + " | ".join(f"`{n}`" for n in axis_names) + " |",
            "| :--- | " + " | ".join(":---:" for _ in axis_names) + " |",
        ]
    )
    for name_a in axis_names:
        row_vals = [f"{bundle.pairwise_cosine_similarity[name_a][name_b]:+.4f}" for name_b in axis_names]
        lines.append(f"| `{name_a}` | " + " | ".join(row_vals) + " |")

    off_diag = [
        abs(bundle.pairwise_cosine_similarity[a][b])
        for i, a in enumerate(axis_names)
        for b in axis_names[i + 1 :]
    ]
    if off_diag:
        lines.extend(
            [
                "",
                f"- **Max off-diagonal |cosine|:** `{max(off_diag):.4f}`",
                f"- **Mean off-diagonal |cosine|:** `{float(np.mean(off_diag)):.4f}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Methodology Notes",
            "",
            "1. **Neutral-Background Preprocessor:** `bg_mean` and the top-`K` principal components are fitted exclusively on `config/background_neutral.json` so tonal axis variance is never absorbed by PCA.",
            "2. **Strict Train / Held-Out Split:** Axis vectors are computed as unit-normalized difference-in-means solely from `train_pairs`, then evaluated on disjoint topic-matched `held_out_pairs`.",
            "3. **Null Control:** Each axis is benchmarked against 200 norm-matched random unit vectors projected into the same orthogonal complement of `bg_pcs`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_calibration(
    extractor: HiddenStateExtractor,
    axes_dir: Path,
    background_path: Path,
    output_dir: Path,
    report_path: Path,
    strip_top_pcs: int = 2,
    calibration_version: str = "v1",
    axis_name: str | None = None,
    existing_bundle_path: Path | None = None,
    seed: int = 42,
) -> CalibrationResult:
    """Run full calibration or single-axis incremental calibration against saved background PCs."""
    all_axis_defs = load_all_axes(axes_dir)
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    if axis_name is not None:
        if axis_name not in all_axis_defs:
            available = ", ".join(sorted(all_axis_defs.keys()))
            raise ValueError(
                f"Requested --axis '{axis_name}' not found in {axes_dir}. Available: {available}"
            )
        target_npz = (
            Path(existing_bundle_path)
            if existing_bundle_path is not None
            else Path(output_dir) / f"{bundle_stem(extractor.model_id, extractor.layer_idx, calibration_version)}.npz"
        )
        if not target_npz.exists():
            raise FileNotFoundError(
                f"Existing bundle not found at {target_npz}. Run full calibration first or pass --bundle."
            )
        bundle = load_bundle(target_npz)
        if bundle.model_id != extractor.model_id:
            raise ValueError(
                f"Existing bundle model '{bundle.model_id}' does not match extractor '{extractor.model_id}'."
            )
        if bundle.layer != extractor.layer_idx:
            raise ValueError(
                f"Existing bundle layer {bundle.layer} does not match extractor layer {extractor.layer_idx}."
            )
        if bundle.hidden_size != extractor.hidden_size:
            raise ValueError(
                f"Existing bundle hidden_size {bundle.hidden_size} does not match extractor {extractor.hidden_size}."
            )

        v_axis, record = _calibrate_single_axis(
            axis_def=all_axis_defs[axis_name],
            extractor=extractor,
            bg_mean=bundle.bg_mean,
            bg_pcs=bundle.bg_pcs,
            seed=seed,
        )
        bundle.axis_vectors[axis_name] = v_axis
        bundle.axes[axis_name] = record
        bundle.calibration_version = calibration_version
        bundle.created_at = created_at
        bundle.pairwise_cosine_similarity = compute_pairwise_cosine_matrix(bundle.axis_vectors)
    else:
        bg_sentences = load_background_neutral(background_path)
        raw_bg = extractor.extract(bg_sentences)
        bg_mean, bg_pcs, evr = fit_background_preprocessor(raw_bg, strip_top_pcs=strip_top_pcs)

        axis_vectors: dict[str, np.ndarray] = {}
        axis_records: dict[str, AxisRecord] = {}
        for name in sorted(all_axis_defs.keys()):
            v_axis, record = _calibrate_single_axis(
                axis_def=all_axis_defs[name],
                extractor=extractor,
                bg_mean=bg_mean,
                bg_pcs=bg_pcs,
                seed=seed,
            )
            axis_vectors[name] = v_axis
            axis_records[name] = record

        pairwise = compute_pairwise_cosine_matrix(axis_vectors)
        bundle = CalibrationBundle(
            model_id=extractor.model_id,
            layer=extractor.layer_idx,
            hidden_size=extractor.hidden_size,
            strip_top_pcs=strip_top_pcs,
            calibration_version=calibration_version,
            created_at=created_at,
            background_count=len(bg_sentences),
            background_explained_variance_ratio=evr,
            bg_mean=bg_mean,
            bg_pcs=bg_pcs,
            axis_vectors=axis_vectors,
            axes=axis_records,
            pairwise_cosine_similarity=pairwise,
        )
        target_npz = (
            Path(existing_bundle_path)
            if existing_bundle_path is not None
            else Path(output_dir) / f"{bundle_stem(extractor.model_id, extractor.layer_idx, calibration_version)}.npz"
        )

    saved_npz, saved_meta = save_bundle(bundle, target_npz)

    report_md = render_calibration_report(bundle, saved_npz)
    target_report = Path(report_path)
    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(report_md, encoding="utf-8")

    return CalibrationResult(
        bundle=bundle,
        npz_path=saved_npz,
        meta_path=saved_meta,
        report_path=target_report,
    )
