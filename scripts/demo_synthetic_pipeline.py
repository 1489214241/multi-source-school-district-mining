"""Minimal Self-Contained Synthetic End-to-End Demo (`demo_synthetic_pipeline.py`).

Verifies the modular `PolicySpatialCompiler` -> `SetTabMScorer` -> `ConstrainedExpectedJaccardDecoder`
pipeline (`PolicySpatialPipeline`) on synthetic multi-district spatial + policy data.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

_SCRIPT_REPO = Path(__file__).resolve().parents[1]
_SRC_DIR = _SCRIPT_REPO / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from multisource_zoning.cli import demo_main as main  # noqa: E402


if __name__ == "__main__":
    main()
