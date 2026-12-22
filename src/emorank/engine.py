"""Scoring engine combining a HiddenStateExtractor and a CalibrationBundle."""

from __future__ import annotations

from emorank.chunking import split_into_chunks
from emorank.extractor import HiddenStateExtractor
from emorank.preprocessing import (
    aggregate_chunk_scores,
    apply_background_preprocessor,
    score_vectors,
)
from emorank.types import (
    AxesListResponse,
    AxisInfoResponse,
    AxisMetricsResponse,
    AxisScoreSummary,
    BatchScoreItemResponse,
    BatchScoreRequest,
    BatchScoreResponse,
    CalibrationBundle,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)

DEFAULT_MAX_CHUNKS_PER_ITEM = 64


class UnknownAxisError(ValueError):
    """Raised when a caller requests one or more axes not present in the loaded bundle."""


class EmptyInputError(ValueError):
    """Raised when no scoreable chunks remain after chunking/quote stripping."""


class EmoRankEngine:
    """Deterministic Directional Axis Projection scoring engine."""

    def __init__(
        self,
        bundle: CalibrationBundle,
        extractor: HiddenStateExtractor,
        max_chunks_per_item: int | None = DEFAULT_MAX_CHUNKS_PER_ITEM,
    ) -> None:
        if bundle.hidden_size != extractor.hidden_size:
            raise ValueError(
                f"Bundle hidden_size ({bundle.hidden_size}) does not match extractor "
                f"hidden_size ({extractor.hidden_size})."
            )
        if max_chunks_per_item is not None and max_chunks_per_item < 0:
            raise ValueError(f"max_chunks_per_item must be >= 0 or None; got {max_chunks_per_item}.")
        self.bundle = bundle
        self.extractor = extractor
        # 0 or None disables the per-item chunk cap
        self.max_chunks_per_item: int | None = (
            None if not max_chunks_per_item else int(max_chunks_per_item)
        )

    def _resolve_axes(self, requested: list[str] | None) -> list[str]:
        available = sorted(self.bundle.axis_vectors.keys())
        if requested is None:
            return available
        if len(requested) == 0:
            raise UnknownAxisError(
                f"Requested 'axes' list cannot be empty. Available axes: {available}"
            )
        unknown = [name for name in requested if name not in self.bundle.axis_vectors]
        if unknown:
            raise UnknownAxisError(
                f"Unknown axis name(s): {unknown}. Available axes: {available}"
            )
        # Preserve caller order without duplicates
        seen: set[str] = set()
        ordered: list[str] = []
        for name in requested:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    def _resolve_chunks(
        self,
        text: str | None,
        chunks: list[str] | None,
        strip_quotes: bool,
        allow_empty: bool = False,
    ) -> list[str]:
        if chunks is not None:
            resolved = [c.strip() for c in chunks if c.strip()]
        else:
            resolved = split_into_chunks(text or "", strip_quotes=strip_quotes)
        if self.max_chunks_per_item is not None and len(resolved) > self.max_chunks_per_item:
            resolved = resolved[: self.max_chunks_per_item]
        if not resolved and not allow_empty:
            raise EmptyInputError(
                "No scoreable text chunks remained after preprocessing/quote stripping."
            )
        return resolved

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=self.bundle.model_id,
            layer=self.bundle.layer,
            device=self.extractor.device_name,
            calibration_version=self.bundle.calibration_version,
            strip_top_pcs=self.bundle.strip_top_pcs,
            axes_count=len(self.bundle.axes),
        )

    def list_axes(self) -> AxesListResponse:
        axes_info = []
        for name in sorted(self.bundle.axes.keys()):
            rec = self.bundle.axes[name]
            axes_info.append(
                AxisInfoResponse(
                    name=rec.name,
                    description=rec.description,
                    negative_label=rec.negative_label,
                    positive_label=rec.positive_label,
                    train_pair_count=rec.train_pair_count,
                    held_out_pair_count=rec.held_out_pair_count,
                    metrics=AxisMetricsResponse(**rec.metrics.to_dict()),
                )
            )
        return AxesListResponse(
            model=self.bundle.model_id,
            layer=self.bundle.layer,
            calibration_version=self.bundle.calibration_version,
            strip_top_pcs=self.bundle.strip_top_pcs,
            axes=axes_info,
            pairwise_cosine_similarity=self.bundle.pairwise_cosine_similarity,
        )

    def score(self, request: ScoreRequest) -> ScoreResponse:
        axis_names = self._resolve_axes(request.axes)
        chunks = self._resolve_chunks(
            request.text,
            request.chunks,
            request.strip_quotes,
            allow_empty=request.allow_empty,
        )

        if not chunks:
            return ScoreResponse(
                model=self.bundle.model_id,
                layer=self.bundle.layer,
                calibration_version=self.bundle.calibration_version,
                chunk_count=0,
                scores={},
                chunks=[] if request.include_chunk_scores else None,
                chunk_scores=(
                    {name: [] for name in axis_names} if request.include_chunk_scores else None
                ),
            )

        raw_states = self.extractor.extract(chunks)
        preprocessed = apply_background_preprocessor(
            raw_states, self.bundle.bg_mean, self.bundle.bg_pcs
        )
        per_axis = score_vectors(preprocessed, self.bundle.axis_vectors, axis_names=axis_names)

        summaries = {
            name: AxisScoreSummary(**aggregate_chunk_scores(per_axis[name], chunks))
            for name in axis_names
        }
        chunk_scores_out = (
            {name: [round(float(v), 6) for v in per_axis[name]] for name in axis_names}
            if request.include_chunk_scores
            else None
        )
        return ScoreResponse(
            model=self.bundle.model_id,
            layer=self.bundle.layer,
            calibration_version=self.bundle.calibration_version,
            chunk_count=len(chunks),
            scores=summaries,
            chunks=chunks if request.include_chunk_scores else None,
            chunk_scores=chunk_scores_out,
        )

    def score_batch(self, request: BatchScoreRequest) -> BatchScoreResponse:
        axis_names = self._resolve_axes(request.axes)

        item_chunks: list[list[str]] = []
        flat_chunks: list[str] = []
        slices: list[tuple[int, int]] = []

        for idx, item in enumerate(request.items):
            strip = request.strip_quotes if item.strip_quotes is None else item.strip_quotes
            try:
                chunks = self._resolve_chunks(
                    item.text,
                    item.chunks,
                    strip,
                    allow_empty=request.allow_empty,
                )
            except EmptyInputError as exc:
                label = item.id if item.id is not None else f"index {idx}"
                raise EmptyInputError(
                    f"Batch item ({label}) produced no scoreable chunks after preprocessing."
                ) from exc
            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            slices.append((start, len(flat_chunks)))
            item_chunks.append(chunks)

        # Single batched forward pass across all non-empty chunks
        if flat_chunks:
            raw_states = self.extractor.extract(flat_chunks)
            preprocessed = apply_background_preprocessor(
                raw_states, self.bundle.bg_mean, self.bundle.bg_pcs
            )
            per_axis_all = score_vectors(
                preprocessed, self.bundle.axis_vectors, axis_names=axis_names
            )
        else:
            per_axis_all = {}

        results: list[BatchScoreItemResponse] = []
        for item, chunks, (start, end) in zip(request.items, item_chunks, slices):
            if not chunks:
                results.append(
                    BatchScoreItemResponse(
                        id=item.id,
                        chunk_count=0,
                        scores={},
                        chunks=[] if request.include_chunk_scores else None,
                        chunk_scores=(
                            {name: [] for name in axis_names}
                            if request.include_chunk_scores
                            else None
                        ),
                    )
                )
                continue

            summaries: dict[str, AxisScoreSummary] = {}
            chunk_scores_out: dict[str, list[float]] | None = (
                {} if request.include_chunk_scores else None
            )
            for name in axis_names:
                sliced_scores = per_axis_all[name][start:end]
                summaries[name] = AxisScoreSummary(**aggregate_chunk_scores(sliced_scores, chunks))
                if chunk_scores_out is not None:
                    chunk_scores_out[name] = [round(float(v), 6) for v in sliced_scores]
            results.append(
                BatchScoreItemResponse(
                    id=item.id,
                    chunk_count=len(chunks),
                    scores=summaries,
                    chunks=chunks if request.include_chunk_scores else None,
                    chunk_scores=chunk_scores_out,
                )
            )

        return BatchScoreResponse(
            model=self.bundle.model_id,
            layer=self.bundle.layer,
            calibration_version=self.bundle.calibration_version,
            results=results,
        )

    def close(self) -> None:
        self.extractor.close()
