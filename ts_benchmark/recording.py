"""Read and write benchmark result records."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Iterable
from io import StringIO
from pathlib import Path

import pandas as pd
from pandas.errors import ParserError

from ts_benchmark.common.constant import RESULT_PATH
from ts_benchmark.utils.compress import (
    compress,
    decompress,
    get_compress_file_ext,
    get_compress_method_from_ext,
)
from ts_benchmark.utils.get_file_name import get_unique_file_suffix

logger = logging.getLogger(__name__)


def read_record_file(path: str | Path) -> pd.DataFrame:
    """Read one CSV record file, optionally stored inside a ``tar.gz`` archive."""
    path = Path(path)
    compress_method = get_compress_method_from_ext(path.suffix)
    if compress_method is None:
        return pd.read_csv(path)

    with path.open("rb") as file:
        data = decompress(file.read(), method=compress_method)
    frames = [pd.read_csv(StringIO(content)) for content in data.values()]
    if not frames:
        raise ParserError(f"No CSV records found in {path}")
    return pd.concat(frames, axis=0)


def write_record_file(
    result_df: pd.DataFrame,
    file_path: str | Path,
    compress_method: str | None = None,
) -> str:
    """Write one result file and return the path that was created."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if compress_method is None:
        result_df.to_csv(path, index=False)
        return str(path)

    buffer = StringIO()
    result_df.to_csv(buffer, index=False)
    payload = compress({path.name: buffer.getvalue()}, method=compress_method)
    archive_path = path.with_suffix(path.suffix + f".{get_compress_file_ext(compress_method)}")
    with archive_path.open("wb") as file:
        file.write(payload)
    return str(archive_path)


def load_record_data(
    record_files: Iterable[str | Path], drop_columns: list[str] | None = None
) -> pd.DataFrame:
    """Load all CSV records from files and directories."""
    paths: list[Path] = []
    for value in record_files:
        path = Path(value)
        paths.extend(sorted(path.rglob("*.csv")) if path.is_dir() else [path])
        paths.extend(sorted(path.rglob("*.tar.gz")) if path.is_dir() else [])

    frames = []
    for path in dict.fromkeys(paths):
        try:
            frame = read_record_file(path)
        except (FileNotFoundError, PermissionError, KeyError, ParserError):
            logger.info("Skipping unrecognized record file: %s", path)
            continue
        if drop_columns:
            frame = frame.drop(columns=[c for c in drop_columns if c in frame.columns])
        frames.append(frame)

    if not frames:
        raise ValueError("No readable benchmark record files were found.")
    return pd.concat(frames, axis=0, ignore_index=True)


def find_record_files(directory: str | Path) -> list[str]:
    """Return CSV and tar.gz record files under a directory."""
    root = Path(directory)
    files = sorted(
        [*root.rglob("*.csv"), *root.rglob("*.tar.gz")],
        key=lambda path: str(path),
    )
    return [str(path) for path in files]


def save_log(
    result_df: pd.DataFrame,
    save_path: str | Path | None,
    file_prefix: str,
    compress_method: str = "gz",
) -> str:
    """Persist one result frame under ``RESULT_PATH``."""
    if "log_info" in result_df and result_df["log_info"].any():
        errors = filter(None, result_df["log_info"])
        for error in itertools.islice(errors, 3):
            logger.info(error)

    result_path = RESULT_PATH / save_path if save_path is not None else RESULT_PATH
    result_path.mkdir(parents=True, exist_ok=True)
    file_path = result_path / f"{file_prefix}{get_unique_file_suffix()}"
    return write_record_file(result_df, file_path, compress_method)
