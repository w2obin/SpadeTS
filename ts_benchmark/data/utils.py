"""Dataset parsing utilities for the TFB long-table format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FREQ_MAP = {
    "Y": "yearly",
    "A": "yearly",
    "Q": "quarterly",
    "M": "monthly",
    "W": "weekly",
    "D": "daily",
    "B": "daily",
    "H": "hourly",
    "h": "hourly",
    "T": "minutely",
    "min": "minutely",
    "S": "secondly",
    "s": "secondly",
    "UNKNOWN": "other",
}


def _coerce_dates(values):
    """Convert numeric date indices to day offsets and other values to timestamps."""
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, unit="D", origin="1970-01-01")
    return pd.to_datetime(values)


def read_data(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read a TFB long-table CSV into a wide timestamp-indexed DataFrame."""
    path = Path(path)
    data = pd.read_csv(path)
    required = {"data", "cols"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s): {', '.join(sorted(missing))}")

    label_exists = "label" in data["cols"].values
    all_points = len(data)
    if all_points == 0:
        raise ValueError(f"{path} contains no rows.")

    first_column = data.columns[0]
    count_column = data.iloc[:, 2] if first_column == "date" else data.iloc[:, 1]
    n_points = int(count_column.value_counts().max())
    if n_points <= 0:
        raise ValueError(f"Could not determine the series length in {path}.")

    is_univariate = n_points == all_points
    n_cols = all_points // n_points
    if n_cols * n_points != all_points:
        raise ValueError(f"Inconsistent long-table blocks in {path}.")

    column_names = data["cols"].unique()

    if first_column == "date" and not is_univariate:
        values = {
            column_names[index]: data.iloc[index * n_points : (index + 1) * n_points, 1].to_numpy()
            for index in range(n_cols)
        }
        frame = pd.DataFrame(values)
        frame.insert(0, "date", _coerce_dates(data.iloc[:n_points, 0]))
        frame = frame.set_index("date")
    elif first_column != "date" and not is_univariate:
        values = {
            column_names[index]: data.iloc[index * n_points : (index + 1) * n_points, 0].to_numpy()
            for index in range(n_cols)
        }
        frame = pd.DataFrame(values)
    elif first_column == "date":
        frame = pd.DataFrame(
            {
                "date": _coerce_dates(data.iloc[:, 0]),
                column_names[0]: data.iloc[:, 1],
            }
        ).set_index("date")
    else:
        frame = pd.DataFrame({column_names[0]: data.iloc[:, 0]})

    if label_exists and len(frame.columns):
        frame.rename(columns={frame.columns[-1]: "label"}, inplace=True, errors="ignore")

    if nrows is not None:
        if nrows <= 0:
            raise ValueError("nrows must be a positive integer.")
        frame = frame.iloc[:nrows]
    return frame


def load_series_info(file_path: str | Path) -> dict:
    """Build one metadata row for a local CSV dataset."""
    path = Path(file_path)
    data = read_data(path)
    freq = pd.infer_freq(data.index) if isinstance(data.index, pd.DatetimeIndex) else None
    return {
        "file_name": path.name,
        "freq": FREQ_MAP.get(freq, "other") if freq is not None else "other",
        "if_univariate": data.shape[1] == 1,
        "size": "user",
        "length": data.shape[0],
        "trend": "",
        "seasonal": "",
        "stationary": "",
        "transition": "",
        "shifting": "",
        "correlation": "",
    }
