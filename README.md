# EmoRank

**EmoRank** is a standalone, local, deterministic HTTP JSON microservice for **Directional Axis Projection** — scoring text chunks along calibrated tone, mood, and stance axes using middle-layer residual-stream activations from a small local LLM (`Qwen/Qwen2.5-0.5B` by default).

Instead of prompting a generative LLM or relying on pooled embedding cosine similarity, EmoRank:

1. Registers a single PyTorch forward hook on a middle transformer layer (`L // 2`, default layer `12` on `Qwen/Qwen2.5-0.5B`) under `torch.inference_mode()`, prunes upper layers above `L // 2` at startup, and **early-exits immediately after layer `L // 2`** (skipping upper layers, final norm, and the `lm_head` projection).
2. Extracts the last non-padding token hidden state $h \in \mathbb{R}^D$ for each sentence/paragraph chunk using right-padding and **length-sorted micro-batching** (minimizing padding overhead while remaining bit-identical to single-item inference).
3. Applies a **neutral-background preprocessor** fitted strictly on tonally neutral sentences (`config/background_neutral.json`):
   $$h_{\text{norm}} = \frac{(I - P^\top P)(h - \mu_{\text{bg}})}{\|(I - P^\top P)(h - \mu_{\text{bg}})\|_2}$$
   where $\mu_{\text{bg}}$ is the neutral background mean and $P \in \mathbb{R}^{K \times D}$ holds the top-$K$ neutral background principal components (`strip_top_pcs=2` by default). Fitting PCA strictly on neutral text ensures tonal axis variance is never swallowed by PCA.
4. Scores each chunk via dot product $s_a = h_{\text{norm}} \cdot v_a \in [-1, 1]$ against unit-normalized contrastive axis vectors $v_a$.

Adding new scoring axes is purely declarative and requires **zero changes to server code**.

---

## Shipped Calibrated Axes (`Qwen/Qwen2.5-0.5B`, Layer 12, `strip_top_pcs=2`)

The repository ships with a pre-calibrated v1 bundle (`artifacts/emorank_qwen2.5-0.5b_L12_v1.npz` + `.meta.json`) and validation report (`artifacts/calibration_report.md`):

| Axis | Negative Polarity (`-`) ↔ Positive Polarity (`+`) | Held-Out ROC-AUC | 5-Fold CV AUC | Held-Out Gap (`+` − `-`) | Random Unit Control AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `frustration` | cooperative / warm / appreciative ↔ frustrated / curt / annoyed | **1.0000** | 1.0000 ± 0.0000 | +0.5994 | 0.5061 ± 0.2544 |
| `refusal` | approval / agreement / happy to help ↔ refusal / rejection / cannot accommodate | **1.0000** | 1.0000 ± 0.0000 | +0.4935 | 0.4948 ± 0.2041 |
| `urgency` | casual FYI / no rush ↔ urgent / deadline-critical / escalating | **1.0000** | 1.0000 ± 0.0000 | +0.6009 | 0.5083 ± 0.2372 |

**Pairwise Axis Cosine Similarity:** `frustration ↔ urgency = +0.0453`, `refusal ↔ urgency = +0.2282`, `frustration ↔ refusal = +0.4828`.

---

## Installation

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

> **Offline Operation:** Once `Qwen/Qwen2.5-0.5B` is in your local Hugging Face cache, EmoRank automatically loads from local files first and makes **zero external network calls**. Pass `--local-files-only` (or set `EMORANK_LOCAL_FILES_ONLY=1`) to strictly fail if the model is not cached locally.

---

## Quickstart: Start the HTTP Service

```bash
emorank serve --host 127.0.0.1 --port 8000
```

You can also run via Uvicorn directly using environment variables:

```bash
EMORANK_BUNDLE=artifacts/emorank_qwen2.5-0.5b_L12_v1.npz \
EMORANK_DEVICE=auto \
EMORANK_LOCAL_FILES_ONLY=1 \
uvicorn emorank.server:app --host 127.0.0.1 --port 8000
```

---

## Querying the API (`curl` Examples)

### 1. Health check (`GET /health`)

```bash
curl -s http://127.0.0.1:8000/health | jq
```

```json
{
  "status": "ok",
  "model": "Qwen/Qwen2.5-0.5B",
  "layer": 12,
  "device": "cpu",
  "calibration_version": "v1",
  "strip_top_pcs": 2,
  "axes_count": 3
}
```

### 2. List loaded axes & validation metadata (`GET /axes`)

```bash
curl -s http://127.0.0.1:8000/axes | jq
```

### 3. Score raw text (`POST /score`)

EmoRank splits `text` into paragraph/sentence chunks automatically, aggregates per-axis `{ max, p90, mean, top_chunk_index, top_chunk }`, and optionally returns per-chunk scores for UI highlighting (`include_chunk_scores: true`) or strips email reply quotes/forwards (`strip_quotes: true`).

```bash
curl -s -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hi team, here is the weekly summary. Honestly I am fed up with this deployment failing for the fourth time. URGENT: Customer checkout is down and we need a rollback immediately!",
    "axes": ["frustration", "urgency"],
    "include_chunk_scores": true
  }' | jq
```

### 4. Score pre-split chunks (`POST /score`)

```bash
curl -s -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "chunks": [
      "Thank you for submitting the proposal.",
      "Unfortunately, we cannot approve the budget request and must decline at this time."
    ]
  }' | jq
```

### 5. Strip quoted email replies & signatures (`strip_quotes: true`)

Strips `>` quoted blocks, `On ... wrote:` attributions, forwarded headers, RFC 3676 `-- ` / `___` signature blocks, and mobile footers (`Sent from my iPhone`, `Get Outlook for iOS`). Bare greetings/sign-offs (`Hi Jordan,`, `Best, Morgan`, `Kind regards, Leasing Office`) are automatically filtered when substantive chunks exist (falling back to all chunks for tiny messages like `"Thanks!"`).

```bash
curl -s -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hi Jordan,\n\nThanks so much for sending this over!\n\n-- \nSent from my iPhone\n\nOn Mon, Dec 21, 2026 Bob wrote:\n> This is completely broken! Fix it immediately!",
    "strip_quotes": true
  }' | jq
```

### 6. Batch score multiple documents (`POST /score/batch`)

Flattens all chunks across all items into a single length-sorted batched forward pass for high throughput. Pass `"allow_empty": true` in worker pipelines so quote-only or image-only emails return `{ "chunk_count": 0, "scores": {} }` instead of failing the batch with HTTP 422:

```bash
curl -s -X POST http://127.0.0.1:8000/score/batch \
  -H "Content-Type: application/json" \
  -d '{
    "axes": ["frustration", "urgency", "refusal"],
    "strip_quotes": true,
    "allow_empty": true,
    "items": [
      { "id": "msg-1", "text": "Thanks so much! Happy to approve your request—no rush." },
      { "id": "msg-2", "text": "CRITICAL P0: Production logins are failing and need immediate attention." },
      { "id": "msg-3", "text": "Unfortunately we cannot accommodate that exception under current policy." },
      { "id": "msg-4", "text": "> Quote-only reply\n-- \nSent from my iPhone" }
    ]
  }' | jq
```

---

## Calibration CLI

Both `emorank calibrate` and `python calibrate.py` invoke the exact same calibrator.

### Full Bundle Calibration

Recomputes the neutral-background mean & top-$K$ PCs from `config/background_neutral.json` and calibrates every axis in `config/axes/`:

```bash
emorank calibrate \
  --model Qwen/Qwen2.5-0.5B \
  --layer 12 \
  --strip-top-pcs 2 \
  --device auto \
  --version v1
```

Or via the standalone script wrapper:

```bash
python calibrate.py --model Qwen/Qwen2.5-0.5B --layer 12 --strip-top-pcs 2 --device auto
```

Inspect a saved calibration bundle at any time:

```bash
emorank info
```

---

## How to Add a New Axis (Zero Server Code Changes)

1. **Create a declarative axis file** in `config/axes/<your_axis>.yaml` (`.yml` and `.json` are also supported):

   ```yaml
   name: formality
   description: Measures writing register from casual/colloquial to formal/legalistic.
   negative_label: casual / conversational
   positive_label: formal / official

   train_pairs:
     - negative: "Hey, just pinged you about the deck—looks pretty solid!"
       positive: "Please be advised that the presentation deck has been reviewed and deemed satisfactory."
     # Add 20-30 diverse, topic-matched pairs (hold other tones like urgency/frustration constant!)

   held_out_pairs:
     - negative: "No worries, we can totally push the call to Friday."
       positive: "We hereby confirm that the scheduled conference shall be deferred to Friday."
     # Add 10-15 disjoint topic-matched pairs (calibrator enforces zero overlap with train_pairs)
   ```

2. **Calibrate the new axis** into the existing bundle against the saved neutral-background PCs (no need to re-extract background sentences or other axes):

   ```bash
   emorank calibrate --axis formality --bundle artifacts/emorank_qwen2.5-0.5b_L12_v1.npz
   ```

   *(Or run a full rebuild with `emorank calibrate --version v2` to emit a fresh versioned bundle.)*

3. **Review `artifacts/calibration_report.md`** to check held-out ROC-AUC, 5-fold CV AUC, score gap vs. the random unit-vector control, and pairwise cosine similarity against existing axes.

4. **Restart the server** (`emorank serve`). The new axis automatically appears in `GET /axes` and is immediately scoreable via `POST /score` and `POST /score/batch`.

---

## Repository Layout

```text
emorank/
├── artifacts/
│   ├── calibration_report.md               # Generated validation report
│   ├── emorank_qwen2.5-0.5b_L12_v1.npz     # Background mean, top-K PCs, unit axis vectors
│   └── emorank_qwen2.5-0.5b_L12_v1.meta.json
├── config/
│   ├── background_neutral.json             # 54 tonally neutral sentences for PCA fitting
│   └── axes/
│       ├── frustration.yaml
│       ├── refusal.yaml
│       └── urgency.yaml
├── src/emorank/
│   ├── bundle.py                           # Versioned .npz + .meta.json persistence
│   ├── calibrator.py                       # Full & --axis calibration + Markdown reporting
│   ├── chunking.py                         # Paragraph/sentence splitting + quote stripping
│   ├── cli.py                              # `emorank calibrate|serve|info` CLI
│   ├── config_loader.py                    # Declarative axis & background loaders + leakage guard
│   ├── engine.py                           # Core EmoRankEngine (single & batch scoring)
│   ├── extractor.py                        # Forward-hook residual-stream hidden state extractor
│   ├── preprocessing.py                    # Background PCA, DiffMean, dot products, CV, ROC-AUC
│   ├── server.py                           # FastAPI application & endpoints
│   └── types.py                            # Dataclasses and Pydantic API schemas
├── tests/                                  # Fast unit & API tests using mock extractor fixtures
├── calibrate.py                            # Root convenience wrapper for `emorank calibrate`
├── LICENSE
└── pyproject.toml
```

---

## Running Tests

Unit and FastAPI endpoint tests use a deterministic synthetic extractor fixture and run in under a second without loading a full LLM:

```bash
pytest -v
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `EMORANK_BUNDLE` | *(latest in `artifacts/`)* | Explicit path to `.npz` calibration bundle |
| `EMORANK_ARTIFACTS_DIR` | `artifacts` | Directory searched when `EMORANK_BUNDLE` is unset |
| `EMORANK_DEVICE` | `auto` | PyTorch device (`auto`, `cpu`, `cuda`, `cuda:0`, `mps`) |
| `EMORANK_DTYPE` | `float32` | Model dtype (`float32`, `float16`, `bfloat16`, `auto`) |
| `EMORANK_BATCH_SIZE` | `16` | Tokenization & inference batch size |
| `EMORANK_MAX_LENGTH` | `512` | Max tokens per chunk |
| `EMORANK_MAX_CHUNKS_PER_ITEM` | `64` | Per-document chunk cap (`0` disables cap) |
| `EMORANK_LOCAL_FILES_ONLY` | `false` | Require local cache only (`true`/`1` disables Hub network calls) |

## Contributing & Policies

- [Contributing Guide](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [AI Use Policy](AI_POLICY.md)

## License

MIT — see [LICENSE](LICENSE).
