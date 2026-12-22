# Contributing

Thanks for helping. EmoRank is a small, focused service—clean fixes, strong tests, and
well-calibrated declarative axes are always welcome.

## Project status

EmoRank is developed by one maintainer, who reviews pull requests and answers issues. Bug
fixes with tests and well-validated axis definitions are the most likely to be merged. For
larger features or API changes, open an issue first to check that it fits before you build
it.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
pytest -v                                                     # fast unit & API tests (mock extractor)
emorank calibrate --model Qwen/Qwen2.5-0.5B --layer 12        # full calibration on cached model
emorank serve --host 127.0.0.1 --port 8000 --local-files-only # run the HTTP service locally
```

## Conduct

Be professional, keep discussions technical, and keep politics out of the project entirely.
See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Using AI tools

AI-assisted contributions are welcome. You remain responsible for everything you submit:
test it, review it, and keep commit messages factual. See [AI_POLICY.md](AI_POLICY.md).

## Ground rules

EmoRank is designed to run deterministically in local production pipelines, so these rules
come before convenience:

* **Stay local and deterministic.** Once a model is cached locally, inference and calibration
  must make zero external network calls. Preserve batch-invariant right-padding and
  deterministic scoring; if you touch `extractor.py` or `preprocessing.py`, verify that
  outputs stay bit-identical (within float32 tolerance) against single-item extraction.
* **Keep axes declarative.** Adding a new axis must require zero changes to server code.
  Define axes in `config/axes/<name>.yaml` (or `.json`) with topic-matched contrastive pairs
  that hold unrelated tones constant.
* **Respect calibration hygiene.** Neutral-background mean and top-$K$ PCs are fitted
  strictly on `config/background_neutral.json` so tonal variance is never absorbed by PCA.
  Keep `train_pairs` and `held_out_pairs` strictly disjoint, and include the updated
  `artifacts/calibration_report.md` metrics (held-out ROC-AUC, 5-fold CV AUC, random
  unit-vector control, and pairwise cosine similarity) when proposing axis changes.
* **Use synthetic, non-sensitive data only.** Axis pair definitions, neutral background
  sentences, and test fixtures must be synthetic. Never commit real private emails, customer
  messages, credentials, or internal logs.
* **Add tests for what you change.** Use the mock extractor fixture in `tests/conftest.py`
  so the unit and API suite stays fast and runs without downloading a model.

## Reporting a bug

Please include:
* your EmoRank version, Python version, PyTorch/transformers versions, and OS;
* the output of `emorank info` (if the issue involves a calibration bundle);
* a minimal synthetic text or JSON request to reproduce the issue, and what you expected
  instead.

Do not paste real private emails, customer messages, tokens, or internal host names into
public issues.

## License

By contributing, you agree that your contributions are licensed under the
[MIT License](LICENSE), like the rest of the project.
