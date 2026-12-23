"""Exercise the serve command without loading weights or opening a socket."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from emorank.cli import main


@pytest.mark.parametrize(
    ("env_value", "flags", "expected"),
    [("1", [], True), ("0", [], False), ("0", ["--local-files-only"], True)],
)
def test_serve_local_files_only(monkeypatch, mock_bundle, mock_extractor, env_value, flags, expected):
    monkeypatch.setenv("EMORANK_LOCAL_FILES_ONLY", env_value)
    monkeypatch.setattr("emorank.server.load_bundle", lambda path: mock_bundle)

    def run(app, **kwargs):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200

    monkeypatch.setattr("uvicorn.run", run)
    with patch("emorank.server.TransformerHiddenStateExtractor", return_value=mock_extractor) as load:
        assert main(["serve", "--bundle", "synthetic.npz", *flags]) == 0
    assert load.call_args.kwargs["local_files_only"] is expected
