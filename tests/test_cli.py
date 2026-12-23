"""Exercise the serve command without loading weights or opening a socket."""
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from emorank.cli import main


@pytest.mark.parametrize(
    ("env_value", "flags", "expected"),
    [
        (None, [], False),
        ("1", [], True),
        ("0", [], False),
        ("0", ["--local-files-only"], True),
    ],
)
def test_serve_local_files_only(monkeypatch, mock_bundle, mock_extractor, env_value, flags, expected):
    if env_value is None:
        monkeypatch.delenv("EMORANK_LOCAL_FILES_ONLY", raising=False)
    else:
        monkeypatch.setenv("EMORANK_LOCAL_FILES_ONLY", env_value)
    monkeypatch.setattr("emorank.server.load_bundle", lambda path: mock_bundle)

    def run(app, **kwargs):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

    monkeypatch.setattr("uvicorn.run", run)
    with patch("emorank.server.TransformerHiddenStateExtractor", return_value=mock_extractor) as load:
        assert main(["serve", "--bundle", "synthetic.npz", *flags]) == 0
    assert load.call_args.kwargs["local_files_only"] is expected


def test_serve_honors_all_env_vars_when_flags_omitted(monkeypatch, mock_bundle, mock_extractor):
    monkeypatch.delenv("EMORANK_BUNDLE", raising=False)
    monkeypatch.setenv("EMORANK_ARTIFACTS_DIR", "custom_artifacts")
    monkeypatch.setenv("EMORANK_DEVICE", "cpu")
    monkeypatch.setenv("EMORANK_DTYPE", "bfloat16")
    monkeypatch.setenv("EMORANK_BATCH_SIZE", "8")
    monkeypatch.setenv("EMORANK_MAX_LENGTH", "256")
    monkeypatch.setenv("EMORANK_MAX_CHUNKS_PER_ITEM", "32")
    monkeypatch.setenv("EMORANK_LOCAL_FILES_ONLY", "1")

    seen_dirs: list[Path] = []
    seen_max_chunks: list[int | None] = []

    def fake_find_default_bundle(directory: Path) -> Path:
        seen_dirs.append(Path(directory))
        return Path(directory) / "synthetic.npz"

    monkeypatch.setattr("emorank.server.find_default_bundle", fake_find_default_bundle)
    monkeypatch.setattr("emorank.server.load_bundle", lambda path: mock_bundle)

    def run(app, **kwargs):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            seen_max_chunks.append(app.state.engine.max_chunks_per_item)

    monkeypatch.setattr("uvicorn.run", run)
    with patch("emorank.server.TransformerHiddenStateExtractor", return_value=mock_extractor) as load:
        assert main(["serve"]) == 0

    assert seen_dirs == [Path("custom_artifacts")]
    assert load.call_args.kwargs["device"] == "cpu"
    assert load.call_args.kwargs["dtype"] == "bfloat16"
    assert load.call_args.kwargs["batch_size"] == 8
    assert load.call_args.kwargs["max_length"] == 256
    assert load.call_args.kwargs["local_files_only"] is True
    assert seen_max_chunks == [32]


def test_serve_cli_flags_override_env_vars(monkeypatch, mock_bundle, mock_extractor):
    monkeypatch.delenv("EMORANK_BUNDLE", raising=False)
    monkeypatch.setenv("EMORANK_ARTIFACTS_DIR", "env_artifacts")
    monkeypatch.setenv("EMORANK_DEVICE", "cpu")
    monkeypatch.setenv("EMORANK_DTYPE", "bfloat16")
    monkeypatch.setenv("EMORANK_BATCH_SIZE", "8")
    monkeypatch.setenv("EMORANK_MAX_LENGTH", "256")
    monkeypatch.setenv("EMORANK_MAX_CHUNKS_PER_ITEM", "32")

    seen_dirs: list[Path] = []
    seen_max_chunks: list[int | None] = []

    def fake_find_default_bundle(directory: Path) -> Path:
        seen_dirs.append(Path(directory))
        return Path(directory) / "synthetic.npz"

    monkeypatch.setattr("emorank.server.find_default_bundle", fake_find_default_bundle)
    monkeypatch.setattr("emorank.server.load_bundle", lambda path: mock_bundle)

    def run(app, **kwargs):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            seen_max_chunks.append(app.state.engine.max_chunks_per_item)

    monkeypatch.setattr("uvicorn.run", run)
    with patch("emorank.server.TransformerHiddenStateExtractor", return_value=mock_extractor) as load:
        assert (
            main(
                [
                    "serve",
                    "--artifacts-dir",
                    "cli_artifacts",
                    "--device",
                    "auto",
                    "--dtype",
                    "float32",
                    "--batch-size",
                    "32",
                    "--max-length",
                    "1024",
                    "--max-chunks-per-item",
                    "0",
                ]
            )
            == 0
        )

    assert seen_dirs == [Path("cli_artifacts")]
    assert load.call_args.kwargs["device"] == "auto"
    assert load.call_args.kwargs["dtype"] == "float32"
    assert load.call_args.kwargs["batch_size"] == 32
    assert load.call_args.kwargs["max_length"] == 1024
    # 0 disables per-item chunk cap (stored as None on EmoRankEngine)
    assert seen_max_chunks == [None]
