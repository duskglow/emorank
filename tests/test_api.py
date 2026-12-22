"""FastAPI endpoint tests for /health, /axes, /score, and /score/batch."""

from __future__ import annotations

from fastapi.testclient import TestClient

from emorank.engine import EmoRankEngine
from emorank.server import create_app


def test_health_and_axes_endpoints(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health == {
            "status": "ok",
            "model": "mock/tiny-lm",
            "layer": 12,
            "device": "cpu",
            "calibration_version": "v1-test",
            "strip_top_pcs": 2,
            "axes_count": 3,
        }

        r_axes = client.get("/axes")
        assert r_axes.status_code == 200
        axes_data = r_axes.json()
        assert axes_data["model"] == "mock/tiny-lm"
        assert axes_data["layer"] == 12
        assert axes_data["calibration_version"] == "v1-test"
        assert [a["name"] for a in axes_data["axes"]] == ["frustration", "refusal", "urgency"]
        assert "pairwise_cosine_similarity" in axes_data
        assert axes_data["pairwise_cosine_similarity"]["frustration"]["urgency"] == 0.0


def test_score_text_with_chunk_scores_and_axes_filter(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    with TestClient(app) as client:
        resp = client.post(
            "/score",
            json={
                "text": (
                    "Thanks so much for sending the notes. "
                    "This is ridiculous and frustrating because the pipeline is still broken! "
                    "URGENT: Please deploy the critical hotfix immediately."
                ),
                "axes": ["frustration", "urgency"],
                "include_chunk_scores": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model"] == "mock/tiny-lm"
        assert body["layer"] == 12
        assert body["calibration_version"] == "v1-test"
        assert body["chunk_count"] == 3
        assert set(body["scores"].keys()) == {"frustration", "urgency"}
        assert body["scores"]["frustration"]["top_chunk_index"] == 1
        assert "frustrating" in body["scores"]["frustration"]["top_chunk"]
        assert body["scores"]["urgency"]["top_chunk_index"] == 2
        assert "URGENT" in body["scores"]["urgency"]["top_chunk"]
        assert len(body["chunks"]) == 3
        assert len(body["chunk_scores"]["frustration"]) == 3
        assert len(body["chunk_scores"]["urgency"]) == 3


def test_score_chunks_and_omits_chunk_scores_by_default(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    with TestClient(app) as client:
        resp = client.post(
            "/score",
            json={
                "chunks": [
                    "We are happy to approve your travel budget.",
                    "Unfortunately, we cannot approve the budget and must decline.",
                ]
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["chunk_count"] == 2
        assert set(body["scores"].keys()) == {"frustration", "refusal", "urgency"}
        assert "chunks" not in body
        assert "chunk_scores" not in body
        assert body["scores"]["refusal"]["top_chunk_index"] == 1
        assert body["scores"]["refusal"]["max"] > 0.5


def test_score_strip_quotes(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    email = (
        "Thanks so much, appreciate your help!\n\n"
        "On Mon, Dec 21, 2026 Alice wrote:\n"
        "> This is ridiculous and unacceptable! URGENT fix immediately!"
    )
    with TestClient(app) as client:
        with_quotes = client.post("/score", json={"text": email, "strip_quotes": False}).json()
        without_quotes = client.post("/score", json={"text": email, "strip_quotes": True}).json()
        assert without_quotes["chunk_count"] == 1
        assert without_quotes["scores"]["frustration"]["max"] < 0.0
        assert with_quotes["scores"]["frustration"]["max"] > without_quotes["scores"]["frustration"]["max"]


def test_score_validation_and_error_cases(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    with TestClient(app) as client:
        # Neither text nor chunks
        assert client.post("/score", json={}).status_code == 422
        # Both text and chunks
        assert client.post("/score", json={"text": "hi", "chunks": ["hi"]}).status_code == 422
        # Unknown axis
        r_unknown = client.post("/score", json={"text": "hello", "axes": ["nonexistent"]})
        assert r_unknown.status_code == 400
        assert "nonexistent" in r_unknown.json()["detail"]
        # Strip quotes removes everything
        r_empty = client.post("/score", json={"text": "> only quote", "strip_quotes": True})
        assert r_empty.status_code == 422


def test_score_batch_endpoint_batches_single_extractor_call(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    mock_engine.extractor.extract_calls.clear()  # type: ignore[attr-defined]
    with TestClient(app) as client:
        resp = client.post(
            "/score/batch",
            json={
                "axes": ["frustration", "refusal"],
                "include_chunk_scores": True,
                "items": [
                    {
                        "id": "msg-1",
                        "text": "Thanks so much for your help! Happy to approve your request.",
                    },
                    {
                        "id": "msg-2",
                        "chunks": [
                            "This is ridiculous and frustrating.",
                            "We must decline and cannot accommodate this.",
                        ],
                    },
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model"] == "mock/tiny-lm"
        assert len(body["results"]) == 2
        assert body["results"][0]["id"] == "msg-1"
        assert body["results"][0]["scores"]["frustration"]["max"] < 0.0
        assert body["results"][1]["id"] == "msg-2"
        assert body["results"][1]["scores"]["frustration"]["top_chunk_index"] == 0
        assert body["results"][1]["scores"]["refusal"]["top_chunk_index"] == 1
        # Verify all chunks across all batch items were extracted in ONE single batched call!
        assert len(mock_engine.extractor.extract_calls) == 1  # type: ignore[attr-defined]
        assert len(mock_engine.extractor.extract_calls[0]) == 4  # type: ignore[attr-defined]


def test_score_batch_allow_empty_and_backwards_compat(mock_engine: EmoRankEngine) -> None:
    app = create_app(engine=mock_engine)
    with TestClient(app) as client:
        # Backwards-compatible default (allow_empty=False) fails batch on quote-only item
        strict = client.post(
            "/score/batch",
            json={
                "strip_quotes": True,
                "items": [
                    {"id": "ok-1", "text": "Thanks so much for sending the report over!"},
                    {"id": "quote-only", "text": "> Only quoted text\n-- \nSent from my iPhone"},
                ],
            },
        )
        assert strict.status_code == 422

        # With allow_empty=True, empty / whitespace / quote-only / signature-only items return chunk_count=0, scores={}
        mock_engine.extractor.extract_calls.clear()  # type: ignore[attr-defined]
        resilient = client.post(
            "/score/batch",
            json={
                "strip_quotes": True,
                "allow_empty": True,
                "include_chunk_scores": True,
                "axes": ["frustration", "urgency"],
                "items": [
                    {"id": "empty-str", "text": ""},
                    {"id": "whitespace", "text": "   \n  "},
                    {"id": "quote-sig", "text": "> quoted\n-- \nSent from my iPhone"},
                    {"id": "empty-chunks", "chunks": []},
                    {"id": "real-msg", "text": "URGENT: Please deploy the critical fix immediately!"},
                ],
            },
        )
        assert resilient.status_code == 200
        body = resilient.json()
        assert len(body["results"]) == 5
        for empty_res in body["results"][:4]:
            assert empty_res["chunk_count"] == 0
            assert empty_res["scores"] == {}
            assert empty_res["chunks"] == []
            assert empty_res["chunk_scores"] == {"frustration": [], "urgency": []}
        assert body["results"][4]["id"] == "real-msg"
        assert body["results"][4]["chunk_count"] == 1
        assert body["results"][4]["scores"]["urgency"]["max"] > 0.5
        # Only the 1 non-empty chunk was sent to the model
        assert len(mock_engine.extractor.extract_calls) == 1  # type: ignore[attr-defined]
        assert len(mock_engine.extractor.extract_calls[0]) == 1  # type: ignore[attr-defined]

        # Batch of ALL empty items succeeds without calling extractor at all
        mock_engine.extractor.extract_calls.clear()  # type: ignore[attr-defined]
        all_empty = client.post(
            "/score/batch",
            json={
                "allow_empty": True,
                "items": [{"id": "e1", "text": ""}, {"id": "e2", "chunks": []}],
            },
        )
        assert all_empty.status_code == 200
        assert [r["chunk_count"] for r in all_empty.json()["results"]] == [0, 0]
        assert len(mock_engine.extractor.extract_calls) == 0  # type: ignore[attr-defined]


def test_max_chunks_per_item_guardrail_and_async_health(mock_bundle, mock_extractor) -> None:
    import inspect

    capped_engine = EmoRankEngine(
        bundle=mock_bundle,
        extractor=mock_extractor,
        max_chunks_per_item=3,
    )
    app = create_app(engine=capped_engine)

    # Confirm /health and /axes routes are async def (do not block on sync threadpool)
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    assert inspect.iscoroutinefunction(routes["/health"])
    assert inspect.iscoroutinefunction(routes["/axes"])

    with TestClient(app) as client:
        many_chunks = [f"This is substantive sentence number {i} in a long log dump." for i in range(10)]
        resp = client.post("/score", json={"chunks": many_chunks, "include_chunk_scores": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["chunk_count"] == 3
        assert len(body["chunks"]) == 3
        assert body["chunks"] == many_chunks[:3]

        # Single /score with allow_empty=True
        empty_single = client.post(
            "/score",
            json={"text": "-- \nSent from my iPhone", "strip_quotes": True, "allow_empty": True},
        )
        assert empty_single.status_code == 200
        assert empty_single.json()["chunk_count"] == 0
        assert empty_single.json()["scores"] == {}
