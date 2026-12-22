"""Shared lightweight mock fixtures for fast deterministic tests."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from emorank.engine import EmoRankEngine
from emorank.preprocessing import compute_pairwise_cosine_matrix
from emorank.types import AxisMetrics, AxisRecord, CalibrationBundle


class MockHiddenStateExtractor:
    """Fast deterministic synthetic hidden-state extractor for unit and API tests.

    Encodes orthogonal semantic signals into dedicated dimensions plus a strong
    2D shared background subspace (dims 0 and 1) and deterministic per-text hash
    noise so background PC stripping and directional axis projection behave
    realistically without loading a real LLM.
    """

    def __init__(
        self,
        hidden_size: int = 32,
        model_id: str = "mock/tiny-lm",
        layer_idx: int = 12,
        device_name: str = "cpu",
    ) -> None:
        self._hidden_size = hidden_size
        self._model_id = model_id
        self._layer_idx = layer_idx
        self._device_name = device_name
        self.extract_calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def layer_idx(self) -> int:
        return self._layer_idx

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def device_name(self) -> str:
        return self._device_name

    def _encode_one(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)

        # Constant offset + small isotropic noise
        vec = np.full(self._hidden_size, 1.5, dtype=np.float64)
        vec += rng.normal(0.0, 0.15, size=self._hidden_size)

        # Strong nuisance background variance in dims 0 and 1 (to be stripped by top-2 PCs)
        vec[0] += rng.normal(0.0, 8.0)
        vec[1] += rng.normal(0.0, 5.0)

        lower = text.lower()
        # Axis 1 signal (frustration) on dim 2
        if any(w in lower for w in ("frustrat", "ridiculous", "annoy", "curt", "tired", "sick", "broken", "disaster", "fed up", "unacceptable")):
            vec[2] += 3.0
        if any(w in lower for w in ("thanks", "thank you", "appreciate", "grateful", "wonderful", "glad", "lovely", "pleasure")):
            vec[2] -= 3.0

        # Axis 2 signal (urgency) on dim 3
        if any(w in lower for w in ("urgent", "asap", "immediately", "critical", "deadline", "p0", "escalat", "right now", "emergency")):
            vec[3] += 3.0
        if any(w in lower for w in ("fyi", "no rush", "no hurry", "whenever", "low-priority", "optional", "casual", "next month")):
            vec[3] -= 3.0

        # Axis 3 signal (refusal) on dim 4
        if any(w in lower for w in ("cannot", "unable", "decline", "reject", "denied", "not approved", "refuse", "won't be able")):
            vec[4] += 3.0
        if any(w in lower for w in ("approved", "happy to", "glad to", "certainly accommodate", "accept", "agree", "granted")):
            vec[4] -= 3.0

        # Axis 4 signal (sarcasm / extra axis for incremental tests) on dim 5
        if any(w in lower for w in ("oh great", "shocking", "surely", "what a surprise")):
            vec[5] += 3.0
        if any(w in lower for w in ("genuinely", "sincerely", "honestly helpful")):
            vec[5] -= 3.0

        return vec.astype(np.float32)

    def extract(self, texts: list[str]) -> np.ndarray:
        self.extract_calls.append(list(texts))
        if not texts:
            return np.zeros((0, self._hidden_size), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)

    def close(self) -> None:
        return None


@pytest.fixture
def mock_extractor() -> MockHiddenStateExtractor:
    return MockHiddenStateExtractor(hidden_size=32)


@pytest.fixture
def mock_bundle() -> CalibrationBundle:
    dim = 32
    bg_mean = np.full(dim, 1.5, dtype=np.float32)
    bg_pcs = np.zeros((2, dim), dtype=np.float32)
    bg_pcs[0, 0] = 1.0
    bg_pcs[1, 1] = 1.0

    v_frust = np.zeros(dim, dtype=np.float32)
    v_frust[2] = 1.0
    v_urg = np.zeros(dim, dtype=np.float32)
    v_urg[3] = 1.0
    v_ref = np.zeros(dim, dtype=np.float32)
    v_ref[4] = 1.0

    axis_vectors = {
        "frustration": v_frust,
        "urgency": v_urg,
        "refusal": v_ref,
    }
    dummy_metrics = AxisMetrics(
        held_out_roc_auc=0.98,
        held_out_pair_accuracy=1.0,
        cv_5fold_roc_auc_mean=0.97,
        cv_5fold_roc_auc_std=0.02,
        held_out_mean_gap=0.85,
        held_out_pos_mean=0.43,
        held_out_neg_mean=-0.42,
        random_control_roc_auc_mean=0.50,
        random_control_roc_auc_std=0.05,
        random_control_mean_gap=0.0,
    )
    axes = {
        "frustration": AxisRecord(
            name="frustration",
            description="Cooperative/warm vs frustrated/curt.",
            negative_label="cooperative / warm",
            positive_label="frustrated / curt",
            train_pair_count=10,
            held_out_pair_count=5,
            metrics=dummy_metrics,
        ),
        "urgency": AxisRecord(
            name="urgency",
            description="Casual FYI vs urgent/escalating.",
            negative_label="casual FYI / no rush",
            positive_label="urgent / escalating",
            train_pair_count=10,
            held_out_pair_count=5,
            metrics=dummy_metrics,
        ),
        "refusal": AxisRecord(
            name="refusal",
            description="Approval/agreement vs refusal/rejection.",
            negative_label="approval / agreement",
            positive_label="refusal / rejection",
            train_pair_count=10,
            held_out_pair_count=5,
            metrics=dummy_metrics,
        ),
    }
    return CalibrationBundle(
        model_id="mock/tiny-lm",
        layer=12,
        hidden_size=dim,
        strip_top_pcs=2,
        calibration_version="v1-test",
        created_at="2026-12-22T00:00:00+00:00",
        background_count=40,
        background_explained_variance_ratio=[0.65, 0.25],
        bg_mean=bg_mean,
        bg_pcs=bg_pcs,
        axis_vectors=axis_vectors,
        axes=axes,
        pairwise_cosine_similarity=compute_pairwise_cosine_matrix(axis_vectors),
    )


@pytest.fixture
def mock_engine(mock_bundle: CalibrationBundle, mock_extractor: MockHiddenStateExtractor) -> EmoRankEngine:
    return EmoRankEngine(bundle=mock_bundle, extractor=mock_extractor)
