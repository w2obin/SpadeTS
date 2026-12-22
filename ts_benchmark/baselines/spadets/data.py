"""Dataset and time-feature utilities for SpadeTS."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ts_benchmark.baselines.spadets.timefeatures import time_features
from ts_benchmark.utils.data_processing import split_time


def train_val_split(
    train_data: pd.DataFrame, ratio: float, seq_len: int
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Split a chronological series into train and validation segments."""
    if ratio == 1:
        return train_data, None
    if not 0 < ratio < 1:
        raise ValueError("train_ratio_in_tv must be in (0, 1].")

    border = int(train_data.shape[0] * ratio)
    train_data_value, _ = split_time(train_data, border)
    if seq_len is None:
        return train_data_value, train_data[border:]
    _, valid_data = split_time(train_data, border - seq_len)
    return train_data_value, valid_data


def get_time_mark(time_stamp: np.ndarray, freq: str) -> np.ndarray:
    """Convert timestamps to the feature layout consumed by the model."""
    origin_size = time_stamp.shape
    values = time_features(pd.to_datetime(time_stamp.flatten()), freq=freq)
    return values.transpose(1, 0).reshape((*origin_size, -1)).astype(np.float32)


def forecasting_data_provider(
    data: pd.DataFrame,
    config,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
) -> tuple[DatasetForTransformer, DataLoader]:
    dataset = DatasetForTransformer(
        dataset=data,
        history_len=config.seq_len,
        prediction_len=config.pred_len,
        label_len=config.label_len,
        freq=config.freq,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        drop_last=drop_last,
    )
    return dataset, loader


class DatasetForTransformer:
    """Fixed-window tensors for the SpadeTS training objective."""

    def __init__(
        self,
        dataset: pd.DataFrame,
        history_len: int = 10,
        prediction_len: int = 2,
        label_len: int = 5,
        freq: str = "h",
    ):
        if history_len <= 0 or prediction_len <= 0:
            raise ValueError("history_len and prediction_len must be positive.")
        self.dataset = dataset
        self.history_length = history_len
        self.prediction_length = prediction_len
        self.label_length = label_len
        self.freq = freq
        self._read_data()

    def __len__(self) -> int:
        return len(self.dataset) - self.history_length - self.prediction_length + 1

    def _read_data(self) -> None:
        if "date" not in self.dataset.index.names:
            raise ValueError("The series index must be named 'date'.")
        timestamps = self.dataset.reset_index()[["date"]].to_numpy().T
        self.data_stamp = get_time_mark(timestamps, self.freq)[0]

    def __getitem__(self, index: int):
        history_begin = index
        history_end = history_begin + self.history_length
        target_begin = history_end - self.label_length
        target_end = target_begin + self.label_length + self.prediction_length

        return (
            torch.tensor(
                self.dataset.iloc[history_begin:history_end].to_numpy(),
                dtype=torch.float32,
            ),
            torch.tensor(
                self.dataset.iloc[target_begin:target_end].to_numpy(),
                dtype=torch.float32,
            ),
            torch.tensor(self.data_stamp[history_begin:history_end], dtype=torch.float32),
            torch.tensor(self.data_stamp[target_begin:target_end], dtype=torch.float32),
        )
