# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ts_benchmark.baselines.spadets.timefeatures import time_features
from ts_benchmark.utils.data_processing import split_time


def train_val_split(train_data: pd.DataFrame, ratio: float, seq_len: int):
    """Split a chronological series into train and validation segments."""
    if ratio == 1:
        return train_data, None

    border = int(train_data.shape[0] * ratio)
    train_data_value, _ = split_time(train_data, border)
    if seq_len is None:
        return train_data_value, train_data[border:]
    _, valid_data = split_time(train_data, border - seq_len)
    return train_data_value, valid_data


def get_time_mark(time_stamp: np.ndarray, freq: str) -> np.ndarray:
    """Convert a batch of timestamps to the time-feature layout used by SpadeTS."""
    origin_size = time_stamp.shape
    data_stamp = time_features(pd.to_datetime(time_stamp.flatten()), freq=freq)
    data_stamp = data_stamp.transpose(1, 0)
    data_stamp = data_stamp.reshape(origin_size + (-1,))
    return data_stamp.astype(np.float32)


def forecasting_data_provider(data, config, batch_size, shuffle, drop_last):
    dataset = DatasetForTransformer(
        dataset=data,
        history_len=config.seq_len,
        prediction_len=config.pred_len,
        label_len=config.label_len,
        freq=config.freq,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        drop_last=drop_last,
    )
    return dataset, data_loader


class DatasetForTransformer:
    """Tensor windows for the fixed-horizon SpadeTS objective."""

    def __init__(
        self,
        dataset: pd.DataFrame,
        history_len: int = 10,
        prediction_len: int = 2,
        label_len: int = 5,
        freq: str = "h",
    ):
        self.dataset = dataset
        self.history_length = history_len
        self.prediction_length = prediction_len
        self.label_length = label_len
        self.freq = freq
        self.__read_data__()

    def __len__(self) -> int:
        return len(self.dataset) - self.history_length - self.prediction_length + 1

    def __read_data__(self):
        df_stamp = self.dataset.reset_index()[["date"]].values.transpose(1, 0)
        self.data_stamp = get_time_mark(df_stamp, self.freq)[0]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.history_length
        r_begin = s_end - self.label_length
        r_end = r_begin + self.label_length + self.prediction_length

        seq_x = self.dataset[s_begin:s_end]
        seq_y = self.dataset[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return (
            torch.tensor(seq_x.values, dtype=torch.float32),
            torch.tensor(seq_y.values, dtype=torch.float32),
            torch.tensor(seq_x_mark, dtype=torch.float32),
            torch.tensor(seq_y_mark, dtype=torch.float32),
        )
