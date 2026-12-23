"""FastAPI HTTP JSON microservice for EmoRank."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from emorank import __version__
from emorank.bundle import find_default_bundle, load_bundle
from emorank.engine import (
    DEFAULT_MAX_CHUNKS_PER_ITEM,
    EmoRankEngine,
    EmptyInputError,
    UnknownAxisError,
)
from emorank.extractor import TransformerHiddenStateExtractor
from emorank.types import (
    AxesListResponse,
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def create_app(
    *,
    engine: EmoRankEngine | None = None,
    bundle_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    device: str | None = None,
    dtype: str | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    max_chunks_per_item: int | None = None,
    local_files_only: bool | None = None,
) -> FastAPI:
    """Create a FastAPI EmoRank application.

    If `engine` is provided (e.g., in tests), it is used directly without loading
    a Hugging Face model. Otherwise the calibration bundle and model are loaded once
    during ASGI lifespan startup.
    """
    owns_engine = engine is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is not None:
            app.state.engine = engine
            yield
            return

        resolved_bundle_str = (
            str(bundle_path) if bundle_path is not None else os.environ.get("EMORANK_BUNDLE")
        )
        if resolved_bundle_str:
            resolved_bundle_path = Path(resolved_bundle_str)
        else:
            resolved_dir = Path(
                artifacts_dir
                if artifacts_dir is not None
                else os.environ.get("EMORANK_ARTIFACTS_DIR", "artifacts")
            )
            resolved_bundle_path = find_default_bundle(resolved_dir)

        bundle = load_bundle(resolved_bundle_path)
        extractor = TransformerHiddenStateExtractor(
            model_id=bundle.model_id,
            layer_idx=bundle.layer,
            device=device if device is not None else os.environ.get("EMORANK_DEVICE", "auto"),
            dtype=dtype if dtype is not None else os.environ.get("EMORANK_DTYPE", "float32"),
            batch_size=(
                batch_size if batch_size is not None else int(os.environ.get("EMORANK_BATCH_SIZE", "16"))
            ),
            max_length=(
                max_length if max_length is not None else int(os.environ.get("EMORANK_MAX_LENGTH", "512"))
            ),
            local_files_only=(
                local_files_only
                if local_files_only is not None
                else _env_bool("EMORANK_LOCAL_FILES_ONLY", default=False)
            ),
        )
        resolved_max_chunks = (
            max_chunks_per_item
            if max_chunks_per_item is not None
            else int(os.environ.get("EMORANK_MAX_CHUNKS_PER_ITEM", str(DEFAULT_MAX_CHUNKS_PER_ITEM)))
        )
        app.state.engine = EmoRankEngine(
            bundle=bundle,
            extractor=extractor,
            max_chunks_per_item=resolved_max_chunks,
        )
        try:
            yield
        finally:
            if owns_engine and hasattr(app.state, "engine"):
                app.state.engine.close()

    app = FastAPI(
        title="EmoRank",
        description="Local, deterministic Directional Axis Projection (tone, mood, and stance scoring) microservice.",
        version=__version__,
        lifespan=lifespan,
    )

    if engine is not None:
        app.state.engine = engine

    def _get_engine() -> EmoRankEngine:
        eng = getattr(app.state, "engine", None)
        if eng is None:
            raise HTTPException(status_code=503, detail="EmoRank engine is not initialized.")
        return eng

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def get_health() -> HealthResponse:
        return _get_engine().health()

    @app.get("/axes", response_model=AxesListResponse, tags=["axes"])
    async def get_axes() -> AxesListResponse:
        return _get_engine().list_axes()

    @app.post(
        "/score",
        response_model=ScoreResponse,
        response_model_exclude_none=True,
        tags=["scoring"],
    )
    def post_score(payload: ScoreRequest) -> ScoreResponse:
        try:
            return _get_engine().score(payload)
        except UnknownAxisError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EmptyInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post(
        "/score/batch",
        response_model=BatchScoreResponse,
        response_model_exclude_none=True,
        tags=["scoring"],
    )
    def post_score_batch(payload: BatchScoreRequest) -> BatchScoreResponse:
        try:
            return _get_engine().score_batch(payload)
        except UnknownAxisError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EmptyInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
