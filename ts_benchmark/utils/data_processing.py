"""Dataset splitting and target-channel helpers."""

from __future__ import annotations

import pandas as pd


def _parse_target_channel(target_channel: list | int | None, num_columns: int) -> list[int]:
    """Resolve integer indices and ``[start, end)`` slices to column indices."""
    if target_channel is None:
        return list(range(num_columns))
    if isinstance(target_channel, int):
        target_channel = [target_channel]

    columns: list[int] = []
    for item in target_channel:
        if isinstance(item, int):
            index = item if item >= 0 else num_columns + item
            if not 0 <= index < num_columns:
                raise IndexError(
                    f"target_channel index {item} is out of range for {num_columns} columns."
                )
            columns.append(index)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = item
            start = start if start >= 0 else num_columns + start
            end = end if end >= 0 else num_columns + end
            if not 0 <= start < num_columns:
                raise IndexError(f"target_channel slice start {item[0]} is out of range.")
            if not 0 <= end <= num_columns:
                raise IndexError(f"target_channel slice end {item[1]} is out of range.")
            if start > end:
                raise ValueError("target_channel slice start must not exceed end.")
            columns.extend(range(start, end))
        else:
            raise ValueError(f"Invalid target_channel item: {item!r}.")
    return list(dict.fromkeys(columns))


def split_channel(
    df: pd.DataFrame, target_channel: list | None = None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Split a frame into target columns and remaining exogenous columns."""
    target_columns = _parse_target_channel(target_channel, df.shape[1])
    exog_columns = sorted(set(range(df.shape[1])) - set(target_columns))
    target = df.iloc[:, target_columns]
    exog = df.iloc[:, exog_columns] if exog_columns else None
    return target, exog


def split_time(data: pd.DataFrame, index: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a frame chronologically at ``index``."""
    return data.iloc[:index, :], data.iloc[index:, :]
