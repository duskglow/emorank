"""Shared data structures and API schemas for EmoRank."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Internal configuration & calibration bundle dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContrastivePair:
    """A topic-matched contrastive sentence pair along a single axis."""

    negative: str
    positive: str


@dataclass(frozen=True)
class AxisDefinition:
    """Declarative definition loaded from config/axes/<name>.(yaml|json)."""

    name: str
    description: str
    negative_label: str
    positive_label: str
    train_pairs: list[ContrastivePair]
    held_out_pairs: list[ContrastivePair]


@dataclass(frozen=True)
class AxisMetrics:
    """Validation metrics computed during axis calibration."""

    held_out_roc_auc: float
    held_out_pair_accuracy: float
    cv_5fold_roc_auc_mean: float
    cv_5fold_roc_auc_std: float
    held_out_mean_gap: float
    held_out_pos_mean: float
    held_out_neg_mean: float
    random_control_roc_auc_mean: float
    random_control_roc_auc_std: float
    random_control_mean_gap: float

    def to_dict(self) -> dict[str, float]:
        return {
            "held_out_roc_auc": round(self.held_out_roc_auc, 6),
            "held_out_pair_accuracy": round(self.held_out_pair_accuracy, 6),
            "cv_5fold_roc_auc_mean": round(self.cv_5fold_roc_auc_mean, 6),
            "cv_5fold_roc_auc_std": round(self.cv_5fold_roc_auc_std, 6),
            "held_out_mean_gap": round(self.held_out_mean_gap, 6),
            "held_out_pos_mean": round(self.held_out_pos_mean, 6),
            "held_out_neg_mean": round(self.held_out_neg_mean, 6),
            "random_control_roc_auc_mean": round(self.random_control_roc_auc_mean, 6),
            "random_control_roc_auc_std": round(self.random_control_roc_auc_std, 6),
            "random_control_mean_gap": round(self.random_control_mean_gap, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AxisMetrics:
        return cls(
            held_out_roc_auc=float(data["held_out_roc_auc"]),
            held_out_pair_accuracy=float(data["held_out_pair_accuracy"]),
            cv_5fold_roc_auc_mean=float(data["cv_5fold_roc_auc_mean"]),
            cv_5fold_roc_auc_std=float(data["cv_5fold_roc_auc_std"]),
            held_out_mean_gap=float(data["held_out_mean_gap"]),
            held_out_pos_mean=float(data["held_out_pos_mean"]),
            held_out_neg_mean=float(data["held_out_neg_mean"]),
            random_control_roc_auc_mean=float(data["random_control_roc_auc_mean"]),
            random_control_roc_auc_std=float(data["random_control_roc_auc_std"]),
            random_control_mean_gap=float(data["random_control_mean_gap"]),
        )


@dataclass(frozen=True)
class AxisRecord:
    """Calibrated axis metadata stored inside a CalibrationBundle."""

    name: str
    description: str
    negative_label: str
    positive_label: str
    train_pair_count: int
    held_out_pair_count: int
    metrics: AxisMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "negative_label": self.negative_label,
            "positive_label": self.positive_label,
            "train_pair_count": self.train_pair_count,
            "held_out_pair_count": self.held_out_pair_count,
            "metrics": self.metrics.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AxisRecord:
        return cls(
            name=str(data["name"]),
            description=str(data["description"]),
            negative_label=str(data["negative_label"]),
            positive_label=str(data["positive_label"]),
            train_pair_count=int(data["train_pair_count"]),
            held_out_pair_count=int(data["held_out_pair_count"]),
            metrics=AxisMetrics.from_dict(data["metrics"]),
        )


@dataclass
class CalibrationBundle:
    """Versioned calibration artifact containing background preprocessor and axis bank."""

    model_id: str
    layer: int
    hidden_size: int
    strip_top_pcs: int
    calibration_version: str
    created_at: str
    background_count: int
    background_explained_variance_ratio: list[float]
    bg_mean: np.ndarray  # float32, shape (D,)
    bg_pcs: np.ndarray  # float32, shape (K, D)
    axis_vectors: dict[str, np.ndarray]  # name -> float32 unit vector, shape (D,)
    axes: dict[str, AxisRecord]
    pairwise_cosine_similarity: dict[str, dict[str, float]] = field(default_factory=dict)
    schema_version: int = 1


# ---------------------------------------------------------------------------
# HTTP JSON API schemas (FastAPI / Pydantic v2)
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    model: str
    layer: int
    device: str
    calibration_version: str
    strip_top_pcs: int
    axes_count: int


class AxisMetricsResponse(BaseModel):
    held_out_roc_auc: float
    held_out_pair_accuracy: float
    cv_5fold_roc_auc_mean: float
    cv_5fold_roc_auc_std: float
    held_out_mean_gap: float
    held_out_pos_mean: float
    held_out_neg_mean: float
    random_control_roc_auc_mean: float
    random_control_roc_auc_std: float
    random_control_mean_gap: float


class AxisInfoResponse(BaseModel):
    name: str
    description: str
    negative_label: str
    positive_label: str
    train_pair_count: int
    held_out_pair_count: int
    metrics: AxisMetricsResponse


class AxesListResponse(BaseModel):
    model: str
    layer: int
    calibration_version: str
    strip_top_pcs: int
    axes: list[AxisInfoResponse]
    pairwise_cosine_similarity: dict[str, dict[str, float]]


class AxisScoreSummary(BaseModel):
    max: float
    p90: float
    mean: float
    top_chunk_index: int
    top_chunk: str


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(
        default=None,
        description="Raw text to split into paragraph/sentence chunks and score.",
    )
    chunks: list[str] | None = Field(
        default=None,
        description="Pre-split list of text chunks to score directly.",
    )
    axes: list[str] | None = Field(
        default=None,
        description="Subset of calibrated axis names to score (defaults to all loaded axes).",
    )
    include_chunk_scores: bool = Field(
        default=False,
        description="When true, include per-chunk scores and chunk strings for UI highlighting.",
    )
    strip_quotes: bool = Field(
        default=False,
        description="When true, strip '>' quoted replies, forwarded email headers, and signatures before chunking.",
    )
    allow_empty: bool = Field(
        default=False,
        description="When true, return chunk_count=0 and scores={} instead of HTTP 422 if no scoreable text remains.",
    )

    @model_validator(mode="after")
    def _validate_input(self) -> ScoreRequest:
        has_text = self.text is not None
        has_chunks = self.chunks is not None
        if has_text == has_chunks:
            raise ValueError("Provide exactly one of 'text' or 'chunks'.")
        if not self.allow_empty:
            if has_text and not self.text.strip():  # type: ignore[union-attr]
                raise ValueError("'text' must not be empty or whitespace-only.")
            if has_chunks:
                cleaned = [c.strip() for c in self.chunks if isinstance(c, str) and c.strip()]  # type: ignore[union-attr]
                if not cleaned:
                    raise ValueError("'chunks' must contain at least one non-empty string.")
        return self


class ScoreResponse(BaseModel):
    model: str
    layer: int
    calibration_version: str
    chunk_count: int
    scores: dict[str, AxisScoreSummary]
    chunks: list[str] | None = None
    chunk_scores: dict[str, list[float]] | None = None


class BatchScoreItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, description="Optional caller-supplied document identifier.")
    text: str | None = Field(default=None, description="Raw document text.")
    chunks: list[str] | None = Field(default=None, description="Pre-split chunks.")
    strip_quotes: bool | None = Field(
        default=None,
        description="Per-item override for strip_quotes (inherits top-level setting if omitted).",
    )

    @model_validator(mode="after")
    def _validate_item(self) -> BatchScoreItem:
        has_text = self.text is not None
        has_chunks = self.chunks is not None
        if has_text == has_chunks:
            raise ValueError("Each batch item must provide exactly one of 'text' or 'chunks'.")
        return self


class BatchScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[BatchScoreItem] = Field(
        ...,
        min_length=1,
        description="List of documents or pre-split chunk arrays to score in a single batch.",
    )
    axes: list[str] | None = Field(
        default=None,
        description="Subset of calibrated axis names to score (defaults to all loaded axes).",
    )
    include_chunk_scores: bool = Field(
        default=False,
        description="When true, include per-chunk scores and chunk strings in each result.",
    )
    strip_quotes: bool = Field(
        default=False,
        description="Default strip_quotes setting applied to items that do not specify their own.",
    )
    allow_empty: bool = Field(
        default=False,
        description=(
            "When true, empty/whitespace/quote-only items return chunk_count=0 and scores={} "
            "instead of failing the entire batch with HTTP 422."
        ),
    )

    @model_validator(mode="after")
    def _validate_batch_items(self) -> BatchScoreRequest:
        if self.allow_empty:
            return self
        for idx, item in enumerate(self.items):
            if item.text is not None and not item.text.strip():
                raise ValueError(f"Batch item at index {idx} has empty or whitespace-only 'text'.")
            if item.chunks is not None:
                cleaned = [c.strip() for c in item.chunks if isinstance(c, str) and c.strip()]
                if not cleaned:
                    raise ValueError(
                        f"Batch item at index {idx} 'chunks' must contain at least one non-empty string."
                    )
        return self


class BatchScoreItemResponse(BaseModel):
    id: str | None = None
    chunk_count: int
    scores: dict[str, AxisScoreSummary]
    chunks: list[str] | None = None
    chunk_scores: dict[str, list[float]] | None = None


class BatchScoreResponse(BaseModel):
    model: str
    layer: int
    calibration_version: str
    results: list[BatchScoreItemResponse]
