"""End-to-end calibrator tests (full build and single-axis --axis update) using mock extractor."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from emorank.bundle import load_bundle
from emorank.calibrator import run_calibration
from emorank.extractor import HiddenStateExtractor


def test_full_calibration_and_incremental_axis_addition(
    tmp_path: Path,
    mock_extractor: HiddenStateExtractor,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    axes_dir = tmp_path / "axes"
    shutil.copytree(repo_root / "config" / "axes", axes_dir)
    bg_path = repo_root / "config" / "background_neutral.json"
    out_dir = tmp_path / "artifacts"
    report_path = out_dir / "calibration_report.md"

    # 1. Full calibration of initial three axes
    res = run_calibration(
        extractor=mock_extractor,
        axes_dir=axes_dir,
        background_path=bg_path,
        output_dir=out_dir,
        report_path=report_path,
        strip_top_pcs=2,
        calibration_version="v1",
    )

    assert res.npz_path.exists()
    assert res.meta_path.exists()
    assert res.report_path.exists()
    assert set(res.bundle.axes.keys()) == {"frustration", "urgency", "refusal"}

    for name, rec in res.bundle.axes.items():
        assert rec.metrics.held_out_roc_auc > 0.90, f"{name} AUC too low"
        assert rec.metrics.held_out_mean_gap > 0.30, f"{name} gap too small"
        assert 0.35 <= rec.metrics.random_control_roc_auc_mean <= 0.65

    # Verify pairwise orthogonality on synthetic orthogonal signals
    cos = res.bundle.pairwise_cosine_similarity
    assert abs(cos["frustration"]["urgency"]) < 0.2
    assert abs(cos["frustration"]["refusal"]) < 0.2
    assert abs(cos["urgency"]["refusal"]) < 0.2

    saved_bg_mean = res.bundle.bg_mean.copy()
    saved_bg_pcs = res.bundle.bg_pcs.copy()

    # 2. Drop a new declarative YAML file and calibrate ONLY that axis against existing background PCs
    (axes_dir / "sarcasm.yaml").write_text(
        """
name: sarcasm
description: Genuine sincerity vs sarcastic remarks.
negative_label: sincere / genuine
positive_label: sarcastic / ironic
train_pairs:
  - negative: "That was genuinely helpful for the launch."
    positive: "Oh great, another broken build right before launch."
  - negative: "I sincerely appreciate the clear update."
    positive: "Shocking that nobody tested the script again."
  - negative: "This checklist is honestly helpful for everyone."
    positive: "What a surprise, the server crashed right on cue."
  - negative: "Genuinely grateful for the thoughtful review."
    positive: "Surely ignoring the logs will make the bug disappear."
  - negative: "Sincerely impressed by how smoothly that went."
    positive: "Oh great, what a surprise that the form timed out."
held_out_pairs:
  - negative: "That guide was genuinely helpful to our new engineers."
    positive: "Oh great, shocking that the printer jammed again."
  - negative: "I sincerely thank you for keeping the docs accurate."
    positive: "What a surprise, surely this hotfix needs no testing."
""",
        encoding="utf-8",
    )

    inc = run_calibration(
        extractor=mock_extractor,
        axes_dir=axes_dir,
        background_path=bg_path,
        output_dir=out_dir,
        report_path=report_path,
        strip_top_pcs=2,
        calibration_version="v1",
        axis_name="sarcasm",
        existing_bundle_path=res.npz_path,
    )

    reloaded = load_bundle(inc.npz_path)
    assert set(reloaded.axes.keys()) == {"frustration", "urgency", "refusal", "sarcasm"}
    # Saved background mean & PCs must be completely preserved!
    np.testing.assert_array_equal(reloaded.bg_mean, saved_bg_mean)
    np.testing.assert_array_equal(reloaded.bg_pcs, saved_bg_pcs)
    assert reloaded.axes["sarcasm"].metrics.held_out_roc_auc == 1.0
    assert "sarcasm" in reloaded.pairwise_cosine_similarity
    assert "`sarcasm`" in report_path.read_text(encoding="utf-8")
