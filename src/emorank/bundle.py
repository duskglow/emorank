"""Versioned calibration bundle persistence (.npz + .meta.json)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from emorank.types import AxisRecord, CalibrationBundle

AXIS_KEY_PREFIX = "axis__"


def model_slug(model_id: str) -> str:
    """Convert a Hugging Face model ID into a clean filesystem slug."""
    short = model_id.rstrip("/").split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9._-]+", "-", short).strip("-")
    return slug or "model"


def bundle_stem(model_id: str, layer: int, calibration_version: str) -> str:
    """Build standard versioned bundle filename stem, e.g. emorank_qwen2.5-0.5b_L12_v1."""
    version_clean = re.sub(r"[^a-zA-Z0-9._-]+", "-", calibration_version.strip()).strip("-")
    return f"emorank_{model_slug(model_id)}_L{layer}_{version_clean}"


def meta_path_for_bundle(npz_path: Path) -> Path:
    """Return the companion .meta.json path for a .npz bundle path."""
    path = Path(npz_path)
    if path.suffix == ".npz":
        return path.with_suffix(".meta.json")
    return Path(f"{path}.meta.json")


def save_bundle(bundle: CalibrationBundle, npz_path: Path) -> tuple[Path, Path]:
    """Save a CalibrationBundle as a paired .npz weights archive and .meta.json manifest."""
    target_npz = Path(npz_path)
    if target_npz.suffix != ".npz":
        target_npz = target_npz.with_suffix(".npz")
    target_meta = meta_path_for_bundle(target_npz)
    target_npz.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "bg_mean": np.asarray(bundle.bg_mean, dtype=np.float32),
        "bg_pcs": np.asarray(bundle.bg_pcs, dtype=np.float32),
    }
    for axis_name in sorted(bundle.axis_vectors.keys()):
        vec = np.asarray(bundle.axis_vectors[axis_name], dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != bundle.hidden_size:
            raise ValueError(
                f"Axis '{axis_name}' has invalid shape {vec.shape}; expected ({bundle.hidden_size},)."
            )
        norm = float(np.linalg.norm(vec))
        if not np.isclose(norm, 1.0, atol=1e-3):
            raise ValueError(f"Axis '{axis_name}' is not unit-normalized (norm={norm:.6f}).")
        arrays[f"{AXIS_KEY_PREFIX}{axis_name}"] = vec

    np.savez(target_npz, **arrays)

    meta = {
        "schema_version": bundle.schema_version,
        "model_id": bundle.model_id,
        "layer": bundle.layer,
        "hidden_size": bundle.hidden_size,
        "strip_top_pcs": bundle.strip_top_pcs,
        "calibration_version": bundle.calibration_version,
        "created_at": bundle.created_at,
        "background_count": bundle.background_count,
        "background_explained_variance_ratio": [
            round(float(v), 6) for v in bundle.background_explained_variance_ratio
        ],
        "axes": {name: bundle.axes[name].to_dict() for name in sorted(bundle.axes.keys())},
        "pairwise_cosine_similarity": bundle.pairwise_cosine_similarity,
    }
    target_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return target_npz, target_meta


def load_bundle(npz_path: Path) -> CalibrationBundle:
    """Load and validate a versioned CalibrationBundle from .npz and companion .meta.json."""
    target_npz = Path(npz_path)
    target_meta = meta_path_for_bundle(target_npz)
    if not target_npz.exists():
        raise FileNotFoundError(f"Calibration bundle weights not found: {target_npz}")
    if not target_meta.exists():
        raise FileNotFoundError(f"Calibration bundle metadata not found: {target_meta}")

    meta = json.loads(target_meta.read_text(encoding="utf-8"))
    hidden_size = int(meta["hidden_size"])
    strip_top_pcs = int(meta["strip_top_pcs"])

    with np.load(target_npz, allow_pickle=False) as data:
        if "bg_mean" not in data or "bg_pcs" not in data:
            raise ValueError(f"Bundle {target_npz} is missing required 'bg_mean' or 'bg_pcs'.")
        bg_mean = np.asarray(data["bg_mean"], dtype=np.float32)
        bg_pcs = np.asarray(data["bg_pcs"], dtype=np.float32)

        if bg_mean.shape != (hidden_size,):
            raise ValueError(
                f"bg_mean shape {bg_mean.shape} does not match hidden_size={hidden_size}."
            )
        if bg_pcs.shape != (strip_top_pcs, hidden_size):
            raise ValueError(
                f"bg_pcs shape {bg_pcs.shape} does not match ({strip_top_pcs}, {hidden_size})."
            )

        axes_meta = meta.get("axes", {})
        axis_records: dict[str, AxisRecord] = {}
        axis_vectors: dict[str, np.ndarray] = {}

        for axis_name, record_dict in axes_meta.items():
            key = f"{AXIS_KEY_PREFIX}{axis_name}"
            if key not in data:
                raise ValueError(
                    f"Axis '{axis_name}' listed in {target_meta} is missing array '{key}' in {target_npz}."
                )
            vec = np.asarray(data[key], dtype=np.float32)
            if vec.shape != (hidden_size,):
                raise ValueError(
                    f"Axis '{axis_name}' vector shape {vec.shape} does not match ({hidden_size},)."
                )
            norm = float(np.linalg.norm(vec))
            if not np.isclose(norm, 1.0, atol=1e-3):
                raise ValueError(
                    f"Axis '{axis_name}' vector in {target_npz} is not unit-normalized (norm={norm:.6f})."
                )
            axis_records[axis_name] = AxisRecord.from_dict(record_dict)
            axis_vectors[axis_name] = vec

    return CalibrationBundle(
        schema_version=int(meta.get("schema_version", 1)),
        model_id=str(meta["model_id"]),
        layer=int(meta["layer"]),
        hidden_size=hidden_size,
        strip_top_pcs=strip_top_pcs,
        calibration_version=str(meta["calibration_version"]),
        created_at=str(meta["created_at"]),
        background_count=int(meta["background_count"]),
        background_explained_variance_ratio=[
            float(v) for v in meta.get("background_explained_variance_ratio", [])
        ],
        bg_mean=bg_mean,
        bg_pcs=bg_pcs,
        axis_vectors=axis_vectors,
        axes=axis_records,
        pairwise_cosine_similarity={
            k: {k2: float(v2) for k2, v2 in row.items()}
            for k, row in meta.get("pairwise_cosine_similarity", {}).items()
        },
    )


def find_default_bundle(artifacts_dir: Path) -> Path:
    """Locate the default calibration bundle (.npz) inside artifacts_dir."""
    directory = Path(artifacts_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Artifacts directory does not exist: {directory}")
    candidates = sorted(directory.glob("emorank_*.npz"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        candidates = sorted(directory.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(
            f"No calibration bundle (.npz) found in {directory}. Run 'emorank calibrate' first."
        )
    return candidates[-1]
