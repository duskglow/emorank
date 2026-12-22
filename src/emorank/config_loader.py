"""Declarative axis registry and neutral background configuration loaders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from emorank.types import AxisDefinition, ContrastivePair

AXIS_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


def load_background_neutral(path: Path) -> list[str]:
    """Load tonally neutral sentences from config/background_neutral.json."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Neutral background file not found: {target}")

    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        sentences = raw.get("sentences")
    elif isinstance(raw, list):
        sentences = raw
    else:
        raise ValueError(f"Unsupported background file structure in {target}.")

    if not isinstance(sentences, list) or len(sentences) < 10:
        raise ValueError(
            f"Neutral background file {target} must contain a list of at least 10 sentences."
        )

    cleaned: list[str] = []
    for idx, item in enumerate(sentences):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Background sentence at index {idx} in {target} is empty or non-string.")
        cleaned.append(item.strip())
    return cleaned


def _parse_pairs(raw_pairs: Any, field_name: str, source: Path) -> list[ContrastivePair]:
    if not isinstance(raw_pairs, list) or len(raw_pairs) == 0:
        raise ValueError(f"'{field_name}' in {source} must be a non-empty list of pairs.")
    pairs: list[ContrastivePair] = []
    for idx, entry in enumerate(raw_pairs):
        if not isinstance(entry, dict) or "negative" not in entry or "positive" not in entry:
            raise ValueError(
                f"Entry {idx} of '{field_name}' in {source} must contain 'negative' and 'positive' strings."
            )
        neg = str(entry["negative"]).strip()
        pos = str(entry["positive"]).strip()
        if not neg or not pos:
            raise ValueError(f"Entry {idx} of '{field_name}' in {source} contains empty text.")
        pairs.append(ContrastivePair(negative=neg, positive=pos))
    return pairs


def load_axis_file(path: Path) -> AxisDefinition:
    """Load and validate a single declarative axis file (.yaml, .yml, or .json)."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Axis definition file not found: {target}")

    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".json":
        data = json.loads(text)
    elif target.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported axis file extension: {target.suffix}")

    if not isinstance(data, dict):
        raise ValueError(f"Axis file {target} must deserialize to a mapping.")

    for required in ("name", "description", "negative_label", "positive_label", "train_pairs", "held_out_pairs"):
        if required not in data:
            raise ValueError(f"Axis file {target} is missing required field '{required}'.")

    name = str(data["name"]).strip()
    if not AXIS_NAME_RE.match(name):
        raise ValueError(
            f"Invalid axis name '{name}' in {target}. Must match {AXIS_NAME_RE.pattern}."
        )

    description = " ".join(str(data["description"]).split())
    negative_label = str(data["negative_label"]).strip()
    positive_label = str(data["positive_label"]).strip()
    if not description or not negative_label or not positive_label:
        raise ValueError(f"Axis file {target} has empty description or polarity labels.")

    train_pairs = _parse_pairs(data["train_pairs"], "train_pairs", target)
    held_out_pairs = _parse_pairs(data["held_out_pairs"], "held_out_pairs", target)

    # Enforce strict train/held-out separation (no exact text leakage)
    train_texts = {
        s.lower() for p in train_pairs for s in (p.negative, p.positive)
    }
    held_texts = {
        s.lower() for p in held_out_pairs for s in (p.negative, p.positive)
    }
    overlap = train_texts & held_texts
    if overlap:
        raise ValueError(
            f"Train/held-out leakage detected in axis '{name}' ({target}): "
            f"{len(overlap)} overlapping sentence(s)."
        )

    return AxisDefinition(
        name=name,
        description=description,
        negative_label=negative_label,
        positive_label=positive_label,
        train_pairs=train_pairs,
        held_out_pairs=held_out_pairs,
    )


def load_all_axes(axes_dir: Path) -> dict[str, AxisDefinition]:
    """Load all declarative axis files (.yaml, .yml, .json) in axes_dir."""
    directory = Path(axes_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Axes directory not found: {directory}")

    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"} and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No axis definition files (.yaml/.yml/.json) found in {directory}.")

    registry: dict[str, AxisDefinition] = {}
    for file_path in files:
        axis_def = load_axis_file(file_path)
        if axis_def.name in registry:
            raise ValueError(f"Duplicate axis name '{axis_def.name}' found in {file_path}.")
        registry[axis_def.name] = axis_def

    return dict(sorted(registry.items()))
