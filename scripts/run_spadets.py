#!/usr/bin/env python3
"""Source-tree wrapper for ``python -m ts_benchmark``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))


def main() -> None:
    from ts_benchmark.cli import cli

    cli()


if __name__ == "__main__":
    main()
