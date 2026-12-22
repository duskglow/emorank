#!/usr/bin/env python3
"""Convenience wrapper for running EmoRank calibration directly via `python calibrate.py`."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from a source checkout before `pip install -e .`
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from emorank.cli import calibrate_main

if __name__ == "__main__":
    sys.exit(calibrate_main())
