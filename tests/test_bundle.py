"""Unit tests for versioned calibration bundle serialization and config loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from emorank.bundle import bundle_stem, find_default_bundle, load_bundle, save_bundle
from emorank.config_loader import load_all_axes, load_axis_file, load_background_neutral
from emorank.types import CalibrationBundle


def test_bundle_round_trip(tmp_path: Path, mock_bundle: CalibrationBundle) -> None:
    stem = bundle_stem("Qwen/Qwen2.5-0.5B", layer=12, calibration_version="v1")
    assert stem == "emorank_qwen2.5-0.5b_L12_v1"

    npz_path, meta_path = save_bundle(mock_bundle, tmp_path / f"{stem}.npz")
    assert npz_path.exists()
    assert meta_path.exists()
    assert meta_path.name == f"{stem}.meta.json"

    loaded = load_bundle(npz_path)
    assert loaded.model_id == mock_bundle.model_id
    assert loaded.layer == mock_bundle.layer
    assert loaded.strip_top_pcs == mock_bundle.strip_top_pcs
    assert loaded.calibration_version == mock_bundle.calibration_version
    assert set(loaded.axis_vectors.keys()) == {"frustration", "urgency", "refusal"}
    np.testing.assert_allclose(loaded.bg_mean, mock_bundle.bg_mean, atol=1e-6)
    np.testing.assert_allclose(loaded.bg_pcs, mock_bundle.bg_pcs, atol=1e-6)
    for name, vec in mock_bundle.axis_vectors.items():
        np.testing.assert_allclose(loaded.axis_vectors[name], vec, atol=1e-6)

    found = find_default_bundle(tmp_path)
    assert found == npz_path


def test_save_bundle_rejects_non_unit_axis(tmp_path: Path, mock_bundle: CalibrationBundle) -> None:
    mock_bundle.axis_vectors["frustration"] = mock_bundle.axis_vectors["frustration"] * 3.0
    with pytest.raises(ValueError, match="not unit-normalized"):
        save_bundle(mock_bundle, tmp_path / "bad.npz")


def test_shipped_config_files_are_valid_and_leak_free() -> None:
    root = Path(__file__).resolve().parents[1]
    bg = load_background_neutral(root / "config" / "background_neutral.json")
    assert len(bg) >= 40

    axes = load_all_axes(root / "config" / "axes")
    assert set(axes.keys()) == {"frustration", "urgency", "refusal"}
    for axis in axes.values():
        assert len(axis.train_pairs) >= 20
        assert len(axis.held_out_pairs) >= 10


def test_axis_loader_detects_train_held_out_leakage(tmp_path: Path) -> None:
    leaky = tmp_path / "leaky.yaml"
    leaky.write_text(
        """
name: leaky
description: Test leakage detection
negative_label: neg
positive_label: pos
train_pairs:
  - negative: "Duplicate sentence."
    positive: "Positive sentence."
held_out_pairs:
  - negative: "Duplicate sentence."
    positive: "Another positive sentence."
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leakage"):
        load_axis_file(leaky)
