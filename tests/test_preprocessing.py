"""Unit tests for neutral-background preprocessing, dot-product math, and validation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from emorank.preprocessing import (
    aggregate_chunk_scores,
    apply_background_preprocessor,
    compute_pair_accuracy,
    compute_pairwise_cosine_matrix,
    compute_roc_auc,
    evaluate_axis_cv,
    evaluate_random_unit_control,
    fit_background_preprocessor,
    fit_contrastive_axis,
    score_vectors,
)


def test_background_preprocessor_strips_top_pcs_and_unit_normalizes() -> None:
    rng = np.random.default_rng(7)
    n, d = 80, 16
    raw_bg = rng.normal(0.0, 0.2, size=(n, d))
    raw_bg += 5.0  # non-zero mean
    raw_bg[:, 0] += rng.normal(0.0, 12.0, size=n)  # dominant PC1
    raw_bg[:, 1] += rng.normal(0.0, 6.0, size=n)  # dominant PC2

    bg_mean, bg_pcs, evr = fit_background_preprocessor(raw_bg, strip_top_pcs=2)
    assert bg_mean.shape == (d,)
    assert bg_pcs.shape == (2, d)
    assert len(evr) == 2
    assert sum(evr) > 0.90

    # Rows of bg_pcs are orthonormal
    gram = bg_pcs @ bg_pcs.T
    np.testing.assert_allclose(gram, np.eye(2), atol=1e-5)

    # Applying preprocessor yields unit vectors orthogonal to bg_pcs
    transformed = apply_background_preprocessor(raw_bg[:10], bg_mean, bg_pcs)
    assert transformed.shape == (10, d)
    norms = np.linalg.norm(transformed, axis=1)
    np.testing.assert_allclose(norms, np.ones(10), atol=1e-5)
    projections = transformed @ bg_pcs.T
    np.testing.assert_allclose(projections, np.zeros((10, 2)), atol=1e-5)


def test_background_preprocessor_with_zero_pcs() -> None:
    raw = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [2.0, 6.0, 4.0]], dtype=np.float32)
    bg_mean, bg_pcs, evr = fit_background_preprocessor(raw, strip_top_pcs=0)
    assert bg_pcs.shape == (0, 3)
    assert evr == []
    out = apply_background_preprocessor(np.array([4.0, 4.0, 4.0], dtype=np.float32), bg_mean, bg_pcs)
    assert out.shape == (3,)
    assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-5)


def test_fit_contrastive_axis_and_dot_product_scoring() -> None:
    d = 8
    neg = np.tile(np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (6, 1))
    pos = np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (6, 1))
    v = fit_contrastive_axis(neg, pos)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-6)
    assert np.isclose(v[2], 1.0, atol=1e-6)

    v_other = np.zeros(d, dtype=np.float32)
    v_other[5] = 1.0
    probes = np.array(
        [
            [0.0, 0.0, 0.8, 0.0, 0.0, 0.6, 0.0, 0.0],
            [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    scores = score_vectors(probes, {"axis_a": v, "axis_b": v_other})
    np.testing.assert_allclose(scores["axis_a"], [0.8, -0.5], atol=1e-6)
    np.testing.assert_allclose(scores["axis_b"], [0.6, 0.0], atol=1e-6)


def test_fit_contrastive_axis_unit_normalizes_pair_differences() -> None:
    # 3 clean pairs pointing along +dim0 (norm ~0.2), plus 1 huge outlier pointing along +dim1 (norm 20.0)
    neg = np.zeros((4, 4), dtype=np.float32)
    pos = np.array(
        [
            [0.2, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
            [0.0, 20.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    v_normed = fit_contrastive_axis(neg, pos, normalize_pairs=True)
    v_raw = fit_contrastive_axis(neg, pos, normalize_pairs=False)
    # With per-pair normalization, 3 majority pairs along dim0 dominate over 1 outlier along dim1
    assert v_normed[0] > v_normed[1]
    assert np.isclose(v_normed[0] / v_normed[1], 3.0, atol=1e-5)
    # Without per-pair normalization, the single 20.0 outlier dominates dim1
    assert v_raw[1] > v_raw[0]


def test_aggregate_chunk_scores() -> None:
    scores = np.array([-0.2, 0.1, 0.85, 0.4], dtype=np.float64)
    chunks = ["c0", "c1", "c2", "c3"]
    agg = aggregate_chunk_scores(scores, chunks)
    assert agg["max"] == pytest.approx(0.85, abs=1e-6)
    assert agg["mean"] == pytest.approx(np.mean(scores), abs=1e-6)
    assert agg["p90"] == pytest.approx(np.percentile(scores, 90), abs=1e-6)
    assert agg["top_chunk_index"] == 2
    assert agg["top_chunk"] == "c2"


def test_roc_auc_cv_and_random_control() -> None:
    assert compute_roc_auc(np.array([-1.0, -0.5]), np.array([0.5, 1.0])) == pytest.approx(1.0)
    assert compute_roc_auc(np.array([1.0, 2.0]), np.array([-2.0, -1.0])) == pytest.approx(0.0)
    assert compute_roc_auc(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == pytest.approx(0.5)
    assert compute_pair_accuracy(np.array([0.1, 0.5]), np.array([0.9, 0.2])) == pytest.approx(0.5)

    rng = np.random.default_rng(123)
    d = 32
    neg = rng.normal(0.0, 0.3, size=(20, d))
    pos = rng.normal(0.0, 0.3, size=(20, d))
    neg[:, 4] -= 1.5
    pos[:, 4] += 1.5
    neg /= np.linalg.norm(neg, axis=1, keepdims=True)
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)

    cv_mean, cv_std = evaluate_axis_cv(neg, pos, n_splits=5, seed=42)
    assert cv_mean > 0.95
    assert cv_std >= 0.0

    ctrl_mean, ctrl_std, ctrl_gap = evaluate_random_unit_control(neg, pos, n_trials=200, seed=42)
    assert 0.35 <= ctrl_mean <= 0.65
    assert abs(ctrl_gap) < 0.2


def test_pairwise_cosine_matrix() -> None:
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v3 = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    mat = compute_pairwise_cosine_matrix({"a": v1, "b": v2, "c": v3})
    assert mat["a"]["a"] == pytest.approx(1.0)
    assert mat["a"]["b"] == pytest.approx(0.0)
    assert mat["a"]["c"] == pytest.approx(0.6)
    assert mat["b"]["c"] == pytest.approx(0.8)
