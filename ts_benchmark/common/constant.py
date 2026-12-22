"""Filesystem locations used by the command-line entry point."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_PATH = Path(__file__).resolve().parents[1]
ROOT_PATH = PACKAGE_PATH.parent

CONFIG_PATH = PACKAGE_PATH / "config"
FORECASTING_DATASET_PATH = Path(
    os.environ.get("SPADETS_DATASET_DIR", ROOT_PATH / "dataset" / "forecasting")
).resolve()
RESULT_PATH = Path(os.environ.get("SPADETS_OUTPUT_DIR", Path.cwd() / "result")).resolve()
