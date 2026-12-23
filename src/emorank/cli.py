"""Command-line interface for EmoRank (`emorank calibrate`, `emorank serve`, `emorank info`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from emorank import __version__
from emorank.bundle import find_default_bundle, load_bundle
from emorank.calibrator import run_calibration
from emorank.extractor import TransformerHiddenStateExtractor
from emorank.server import create_app


def _add_calibrate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B",
        help="Hugging Face model ID or local model path (default: Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument(
        "--layer",
        default="12",
        help="Transformer layer index (0-based) or 'auto' for L // 2 (default: 12).",
    )
    parser.add_argument(
        "--strip-top-pcs",
        type=int,
        default=2,
        help="Number of top neutral-background principal components to strip (default: 2).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device: 'auto', 'cpu', 'cuda', 'cuda:0', or 'mps' (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16", "auto"],
        help="Model weights dtype for extraction (default: float32 for determinism).",
    )
    parser.add_argument(
        "--axes-dir",
        type=Path,
        default=Path("config/axes"),
        help="Directory containing declarative axis YAML/JSON files (default: config/axes).",
    )
    parser.add_argument(
        "--background",
        type=Path,
        default=Path("config/background_neutral.json"),
        help="Neutral background sentence JSON file (default: config/background_neutral.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Output directory for versioned calibration bundles (default: artifacts).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Explicit .npz bundle path to write to (or update when --axis is given).",
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="Calibration version tag embedded in bundle name and metadata (default: v1).",
    )
    parser.add_argument(
        "--axis",
        default=None,
        help="Calibrate/add/update only this single axis against an existing bundle's background PCs.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("artifacts/calibration_report.md"),
        help="Path for the Markdown calibration validation report (default: artifacts/calibration_report.md).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tokenization/inference batch size (default: 16).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length in tokens (default: 512).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for 5-fold CV splits and random unit-vector controls (default: 42).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fail immediately if the model is not already cached locally (no network calls).",
    )


def _parse_layer(value: str) -> int | None:
    cleaned = value.strip().lower()
    if cleaned == "auto":
        return None
    return int(cleaned)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    layer_idx = _parse_layer(args.layer)
    extractor = TransformerHiddenStateExtractor(
        model_id=args.model,
        layer_idx=layer_idx,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        local_files_only=args.local_files_only,
    )
    try:
        result = run_calibration(
            extractor=extractor,
            axes_dir=args.axes_dir,
            background_path=args.background,
            output_dir=args.output_dir,
            report_path=args.report,
            strip_top_pcs=args.strip_top_pcs,
            calibration_version=args.version,
            axis_name=args.axis,
            existing_bundle_path=args.bundle,
            seed=args.seed,
        )
    finally:
        extractor.close()

    print(f"Saved bundle weights : {result.npz_path}")
    print(f"Saved bundle metadata: {result.meta_path}")
    print(f"Saved report         : {result.report_path}")
    print()
    for name in sorted(result.bundle.axes.keys()):
        m = result.bundle.axes[name].metrics
        print(
            f"  [{name:14s}] held_out_auc={m.held_out_roc_auc:.4f} | "
            f"cv5_auc={m.cv_5fold_roc_auc_mean:.4f}±{m.cv_5fold_roc_auc_std:.4f} | "
            f"gap=+{m.held_out_mean_gap:.4f} | "
            f"ctrl_auc={m.random_control_roc_auc_mean:.4f}±{m.random_control_roc_auc_std:.4f}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    app = create_app(
        bundle_path=args.bundle,
        artifacts_dir=args.artifacts_dir,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_chunks_per_item=args.max_chunks_per_item,
        local_files_only=args.local_files_only,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    bundle_path = args.bundle if args.bundle is not None else find_default_bundle(args.artifacts_dir)
    bundle = load_bundle(bundle_path)
    summary = {
        "bundle_path": str(bundle_path),
        "model_id": bundle.model_id,
        "layer": bundle.layer,
        "hidden_size": bundle.hidden_size,
        "strip_top_pcs": bundle.strip_top_pcs,
        "calibration_version": bundle.calibration_version,
        "created_at": bundle.created_at,
        "axes": sorted(bundle.axes.keys()),
        "pairwise_cosine_similarity": bundle.pairwise_cosine_similarity,
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emorank",
        description="EmoRank: Local deterministic Directional Axis Projection microservice.",
    )
    parser.add_argument("--version", action="version", version=f"emorank {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cal_parser = subparsers.add_parser(
        "calibrate",
        help="Calibrate neutral-background PCs and contrastive axis vectors.",
    )
    _add_calibrate_args(cal_parser)
    cal_parser.set_defaults(func=_cmd_calibrate)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI + Uvicorn HTTP JSON scoring microservice.",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    serve_parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Path to calibration bundle .npz (defaults to latest in --artifacts-dir).",
    )
    serve_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Directory searched for default bundle when --bundle is omitted (default: EMORANK_ARTIFACTS_DIR or artifacts).",
    )
    serve_parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device (default: EMORANK_DEVICE or auto).",
    )
    serve_parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "float16", "bfloat16", "auto"],
        help="Model weights dtype (default: EMORANK_DTYPE or float32).",
    )
    serve_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Inference batch size (default: EMORANK_BATCH_SIZE or 16).",
    )
    serve_parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Max sequence length (default: EMORANK_MAX_LENGTH or 512).",
    )
    serve_parser.add_argument(
        "--max-chunks-per-item",
        type=int,
        default=None,
        help="Maximum chunks scored per document/item (0 disables cap; default: EMORANK_MAX_CHUNKS_PER_ITEM or 64).",
    )
    serve_parser.add_argument(
        "--local-files-only",
        action="store_true",
        default=None,
        help="Require cached local model files only (never contact network).",
    )
    serve_parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
        help="Uvicorn log level (default: info).",
    )
    serve_parser.set_defaults(func=_cmd_serve)

    info_parser = subparsers.add_parser("info", help="Inspect a saved calibration bundle.")
    info_parser.add_argument("--bundle", type=Path, default=None, help="Path to .npz bundle.")
    info_parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    info_parser.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def calibrate_main(argv: list[str] | None = None) -> int:
    """Direct entrypoint for standalone `python calibrate.py ...` invocation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="calibrate.py",
        description="Calibrate EmoRank neutral-background preprocessor and contrastive axes.",
    )
    _add_calibrate_args(parser)
    args = parser.parse_args(argv)
    return _cmd_calibrate(args)


if __name__ == "__main__":
    sys.exit(main())
