# AI use policy

## How this project was made

EmoRank was written with Google Antigravity under the direction of a human maintainer. The
maintainer:

* set the goals;
* made the design decisions;
* reviewed the calibration, architecture, and production suitability;
* tested the service and reviewed the results.

Commits co-written with AI carry a `Co-Authored-By` trailer that says so.

## AI-assisted contributions are welcome

You may use AI tools to write code, tests, axis datasets or documentation for EmoRank. We
care about the quality of a contribution, not about which tools produced it.

## Your contribution is your responsibility

* **You are the author.** Whatever you submit, you are accountable for it: its correctness,
  its licensing, and its consequences. "The AI wrote it" is not an explanation for a bug, a
  hallucinated API, or a broken test. Low-quality contributions will be treated as
  low-quality contributions, whatever tool produced them.
* **Test it and review it yourself before you submit it.** Run the test suite (`pytest -v`).
  If your change touches hidden-state extraction, preprocessing, chunking or calibration, run
  `emorank calibrate` and `emorank serve` against a real cached model (such as
  `Qwen/Qwen2.5-0.5B`) and check the actual output. Read every line. If you cannot explain
  what a change does and why it is correct, it is not ready.
* **Check the facts.** Anything that depends on how PyTorch, Hugging Face `transformers`,
  FastAPI, Pydantic or NumPy behaves—or any claim about calibration metrics, ROC-AUC,
  orthogonality or inference latency—must be checked against real documentation and actual
  runs. Do not trust a model's description alone.

## Commit messages and pull requests

* **Descriptive and to the point.** Say what changed and why. Skip the boilerplate,
  filler and marketing tone.
* **Free of hallucinations.** Describe only what the change actually does, how you actually
  tested it, and what you actually observed. Do not claim tests pass that you did not run,
  cite issues that do not exist, or report calibration numbers you did not actually measure.
* **Disclose substantial AI help.** Add a trailer such as
  `Co-Authored-By: <model or tool>` or `Assisted-by: <tool>` to the commit message. It is not
  a penalty. It helps reviewers know where to look harder.

## This project's own rules still apply

AI assistance changes nothing in [CONTRIBUTING.md](CONTRIBUTING.md). In particular:

* inference stays local and deterministic, with zero external network calls once a model is
  cached;
* neutral-background PCA is fitted strictly on neutral sentences, and `train_pairs` and
  `held_out_pairs` remain strictly disjoint;
* new axes remain declarative in `config/axes/` with zero server code changes;
* **never paste real private emails, customer messages, credentials or internal transcripts
  into an AI service** that you do not control while working on EmoRank or curating axis
  pairs. Use synthetic, topic-matched examples instead.

Maintainers may ask how a change was produced and tested. They may decline contributions
that show signs of unreviewed generation, such as code that does not match its description,
tests that do not test anything, synthetic axis pairs with train/test leakage, or
confidently wrong explanations.
