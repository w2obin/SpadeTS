import math
import time
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pandas.tseries.frequencies import to_offset
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ts_benchmark.baselines.spadets.data import (
    forecasting_data_provider,
    get_time_mark,
    train_val_split,
)
from ts_benchmark.baselines.spadets.utils import (
    EarlyStopping,
    adjust_learning_rate,
)
from ts_benchmark.models.model_base import BatchMaker, ModelBase

DEFAULT_HYPER_PARAMS = {
    "enc_in": 1,
    "d_model": 512,
    "d_layers": 1,
    "periodic": 24,
    "head": 4,
    "bias": 1,
    "bias_init_scale": 0.02,
    "cias": 1,
    "batch_size": 32,
    "lr": 0.02,
    "num_epochs": 100,
    "num_workers": 0,
    "patience": 10,
    "norm": True,
    "freq": "h",
    "lradj": "type1",
    "parallel_strategy": "DP",
    "use_gnn": False,
    "num_groups_list": [3],
    "top_k_lags": 5,
    "d_e": 16,
    "d_a": 16,
    "gnn_dropout": 0.1,
    "gnn_num_layers": 1,
    "gnn_use_prenorm": False,
    "periodic_reshape": True,
    "fixed_phase": False,
}


class SpadeTSConfig:
    def __init__(self, **kwargs):
        for key, value in DEFAULT_HYPER_PARAMS.items():
            setattr(self, key, value)

        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.parallel_strategy not in [None, "DP"]:
            raise ValueError(
                "Invalid value for parallel_strategy. Supported values are 'DP' and None."
            )

    @property
    def pred_len(self):
        return self.horizon


class _SingleWindowBatchMaker(BatchMaker):
    """Adapt a history buffer to the batch forecasting interface."""

    def __init__(self, series: pd.DataFrame, covariates: Optional[dict] = None):
        self.series = series
        self.covariates = covariates or {}

    def make_batch(self, batch_size: int, win_size: int) -> dict:
        if len(self.series) < win_size:
            raise ValueError(
                f"History length {len(self.series)} is shorter than look-back {win_size}."
            )
        exog = self.covariates.get("exog")
        covariates = {}
        if exog is not None:
            exog_values = np.asarray(exog, dtype=np.float32)
            if len(exog_values) < win_size:
                raise ValueError("Exogenous history is shorter than the look-back window.")
            covariates["exog"] = exog_values[-win_size:][None, ...]
        return {
            "input": self.series.to_numpy(dtype=np.float32)[-win_size:][None, ...],
            "time_stamps": self.series.index[-win_size:].to_numpy()[None, ...],
            "covariates": covariates,
        }


class SpadeTSAdapter(ModelBase):
    def __init__(self, model_name, model_class, **kwargs):
        super(SpadeTSAdapter, self).__init__()
        self.config = SpadeTSConfig(**kwargs)
        self._model_name = model_name
        self.model_class = model_class
        self.scaler = StandardScaler()
        self.model = None
        self.early_stopping = None

    @staticmethod
    def required_hyper_params() -> dict:
        """
        Return the hyperparameters required by model.

        :return: An empty dictionary indicating that model does not require additional hyperparameters.
        """
        return {}

    @property
    def model_name(self):
        """
        Returns the name of the model.
        """

        return self._model_name

    @staticmethod
    def _normalize_freq(freq: str) -> str:
        """Return a canonical pandas frequency while preserving multipliers.

        ``pd.infer_freq`` may return ``5min``, ``10min``, or ``15min``; these
        multipliers matter both for timestamp padding and for the inferred
        time-feature layout.  Old pandas aliases (``5T``, ``H``, ``M``) are
        mapped to their modern equivalents before canonicalization.
        """
        raw = str(getattr(freq, "freqstr", freq)).strip()
        try:
            return to_offset(raw).freqstr
        except ValueError:
            value = raw.lower()
            prefix_len = len(value) - len(value.lstrip("0123456789"))
            prefix, base = value[:prefix_len], value[prefix_len:]
            base = {
                "t": "min", "min": "min", "minute": "min", "minutes": "min",
                "s": "s", "sec": "s", "second": "s", "seconds": "s",
                "h": "h", "hour": "h", "hours": "h",
                "d": "D", "day": "D", "days": "D",
                "b": "B", "business": "B", "businessday": "B",
                "w": "W-SUN", "week": "W-SUN", "weeks": "W-SUN",
                "m": "ME", "me": "ME", "month": "ME", "months": "ME",
            }.get(base, "s")
            return to_offset(prefix + base).freqstr

    def multi_forecasting_hyper_param_tune(self, train_data: pd.DataFrame):
        freq = pd.infer_freq(train_data.index)
        if freq is None:
            raise ValueError("Irregular time intervals")
        self.config.freq = self._normalize_freq(freq)

        column_num = train_data.shape[1]
        self.config.enc_in = column_num
        self.config.label_len = self.config.seq_len // 2

    def single_forecasting_hyper_param_tune(self, train_data: pd.DataFrame):
        freq = pd.infer_freq(train_data.index)
        if freq is None:
            raise ValueError("Irregular time intervals")
        self.config.freq = self._normalize_freq(freq)

        column_num = train_data.shape[1]
        self.config.enc_in = column_num
        self.config.label_len = self.config.horizon

    def _padding_time_stamp_mark(
        self, time_stamps_list: np.ndarray, padding_len: int
    ) -> np.ndarray:
        """
        Padding time stamp mark for prediction.

        :param time_stamps_list: A batch of time stamps.
        :param padding_len: The len of time stamp need to be padded.
        :return: The padded time stamp mark.
        """
        padding_time_stamp = []
        for time_stamps in time_stamps_list:
            start = time_stamps[-1]
            expand_time_stamp = pd.date_range(
                start=start,
                periods=padding_len + 1,
                freq=self.config.freq,
            )
            padding_time_stamp.append(expand_time_stamp.to_numpy()[-padding_len:])
        padding_time_stamp = np.stack(padding_time_stamp)
        whole_time_stamp = np.concatenate(
            (time_stamps_list, padding_time_stamp), axis=1
        )
        padding_mark = get_time_mark(whole_time_stamp, self.config.freq)
        return padding_mark

    def validate(
        self, valid_data_loader: DataLoader, series_dim: int, criterion: torch.nn.Module
    ) -> float:
        """
        Validates the model performance on the provided validation dataset.

        :param valid_data_loader: A PyTorch DataLoader for the validation dataset.
        :param series_dim : The number of series data‘s dimensions.
        :param criterion : The loss function to compute the loss between model predictions and ground truth.
        :returns:The mean loss computed over the validation dataset.
        """
        config = self.config
        total_loss = []
        self.model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for input, target, input_mark, target_mark in valid_data_loader:
            input, target, input_mark, target_mark = (
                input.to(device),
                target.to(device),
                input_mark.to(device),
                target_mark.to(device),
            )
            output = self.model(input, input_mark)

            target = target[:, -config.horizon :, :series_dim]
            output = output[:, -config.horizon :, :series_dim]


            
            loss = criterion(output, target).detach().cpu().numpy()
            total_loss.append(loss)

        total_loss = np.mean(total_loss)
        self.model.train()
        return total_loss

    def forecast_fit(
        self,
        train_valid_data: pd.DataFrame,
        *,
        covariates: Optional[dict] = None,
        train_ratio_in_tv: float = 1.0,
        **kwargs,
    ) -> "ModelBase":
        """
        Train the model.

        :param train_valid_data: Time series data used for training and validation.
        :param covariates: Additional external variables.
        :param train_ratio_in_tv: Represents the splitting ratio of the training set validation set. If it is equal to 1, it means that the validation set is not partitioned.
        :return: The fitted model object.
        """
        if covariates is None:
            covariates = {}
        series_dim = train_valid_data.shape[-1]
        exog_data = covariates.get("exog", None)
        if exog_data is not None:
            train_valid_data = pd.concat([train_valid_data, exog_data], axis=1)

        if train_valid_data.shape[1] == 1:
            train_drop_last = False
            self.single_forecasting_hyper_param_tune(train_valid_data)
        else:
            train_drop_last = True
            self.multi_forecasting_hyper_param_tune(train_valid_data)

        self.model = self.model_class(self.config)

        device_ids = np.arange(torch.cuda.device_count()).tolist()
        if len(device_ids) > 1 and self.config.parallel_strategy == "DP":
            self.model = nn.DataParallel(self.model, device_ids=device_ids)
        print(
            "----------------------------------------------------------",
            self.model_name,
        )
        config = self.config
        train_data, valid_data = train_val_split(
            train_valid_data, train_ratio_in_tv, config.seq_len
        )

        self.scaler.fit(train_data.values)

        if config.norm:
            train_data = pd.DataFrame(
                self.scaler.transform(train_data.values),
                columns=train_data.columns,
                index=train_data.index,
            )

        if train_ratio_in_tv != 1:
            if config.norm:
                valid_data = pd.DataFrame(
                    self.scaler.transform(valid_data.values),
                    columns=valid_data.columns,
                    index=valid_data.index,
                )
            _, valid_data_loader = forecasting_data_provider(
                valid_data,
                config,
                batch_size=config.batch_size,
                shuffle=True,
                drop_last=False,
            )

        _, train_data_loader = forecasting_data_provider(
            train_data,
            config,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=train_drop_last,
        )

        # Training uses the reference implementation's FFT-amplitude loss.
        # MSE is retained below for validation and early stopping only.
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=config.lr)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.early_stopping = EarlyStopping(patience=config.patience)
        self.model.to(device)
        total_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        print(f"Total trainable parameters: {total_params}")

        times = []
        _iter_ms = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(config.num_epochs):
            time1 = time.time()
            self.model.train()
            # for input, target, input_mark, target_mark in train_data_loader:
            for i, (input, target, input_mark, target_mark) in enumerate(
                train_data_loader
            ):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _t0 = time.perf_counter()
                optimizer.zero_grad()
                input, target, input_mark, target_mark = (
                    input.to(device),
                    target.to(device),
                    input_mark.to(device),
                    target_mark.to(device),
                )
                output = self.model(input, input_mark)

                target = target[:, -config.horizon :, :series_dim]
                output = output[:, -config.horizon :, :series_dim]

                # Reference objective: scale-normalized FFT-amplitude loss.
                fft_output = torch.fft.rfft(output, dim=1)
                fft_target = torch.fft.rfft(target, dim=1)
                amp_loss = torch.mean(
                    (fft_output - fft_target).abs(), dim=(0, 1)
                )
                amp_scale = amp_loss.detach().clamp_min(1e-8)
                loss = torch.sum((amp_loss / amp_scale) * amp_scale.max())

                loss.backward()
                optimizer.step()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                _iter_ms.append((time.perf_counter() - _t0) * 1000)
            time2 = time.time()
            times.append(time2 - time1)
            if train_ratio_in_tv != 1:
                valid_loss = self.validate(valid_data_loader, series_dim, criterion)
                self.early_stopping(valid_loss, self.model)
                if self.early_stopping.early_stop:
                    break

            adjust_learning_rate(optimizer, epoch + 1, config)
        print('Training speed mean {}, std {}'.format(np.mean(times), np.std(times)))
        try:
            _peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else float("nan")
            print(f"[INSTRUMENT] model=SpadeTS ms_per_iter_mean={float(np.mean(_iter_ms)):.3f} "
                  f"n_iter={len(_iter_ms)} peak_gpu_mem_GB={_peak:.3f}", flush=True)
        except Exception as _e:
            print(f"[INSTRUMENT] emit failed: {_e}", flush=True)
        return self

    def forecast(
        self,
        horizon: int,
        series: pd.DataFrame,
        *,
        covariates: Optional[dict] = None,
    ) -> np.ndarray:
        """Forecast a single history window through the shared batch path."""
        batch_maker = _SingleWindowBatchMaker(series, covariates)
        return self.batch_forecast(horizon, batch_maker)[0]

    def batch_forecast(
        self, horizon: int, batch_maker: BatchMaker, **kwargs
    ) -> np.ndarray:
        """
        Make predictions by batch.

        :param horizon: The length of each prediction.
        :param batch_maker: Make batch data used for prediction.
        :return: An array of predicted results.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call forecast_fit() first.")
        if self.early_stopping is not None and self.early_stopping.check_point is not None:
            self.model.load_state_dict(self.early_stopping.check_point)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.eval()

        input_data = batch_maker.make_batch(self.config.batch_size, self.config.seq_len)
        input_np = input_data["input"]
        series_dim = input_np.shape[-1]

        if input_data["covariates"] is None:
            covariates = {}
        else:
            covariates = input_data["covariates"]
        exog_data = covariates.get("exog")
        if exog_data is not None:
            input_np = np.concatenate((input_np, exog_data), axis=2)
            if (
                hasattr(self.config, "output_chunk_length")
                and horizon != self.config.output_chunk_length
            ):
                raise ValueError(
                    f"Error: 'exog' is enabled during training, but horizon ({horizon}) != output_chunk_length ({self.config.output_chunk_length}) during forecast."
                )

        if self.config.norm:
            origin_shape = input_np.shape
            flattened_data = input_np.reshape((-1, input_np.shape[-1]))
            input_np = self.scaler.transform(flattened_data).reshape(origin_shape)

        input_index = input_data["time_stamps"]
        padding_len = (
            math.ceil(horizon / self.config.horizon) + 1
        ) * self.config.horizon
        all_mark = self._padding_time_stamp_mark(input_index, padding_len)

        answers = self._perform_rolling_predictions(horizon, input_np, all_mark, device)

        if self.config.norm:
            flattened_data = answers.reshape((-1, answers.shape[-1]))
            answers = self.scaler.inverse_transform(flattened_data).reshape(
                answers.shape
            )

        return answers[..., :series_dim]

    def _perform_rolling_predictions(
        self,
        horizon: int,
        input_np: np.ndarray,
        all_mark: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        """Roll a fixed-horizon model until the requested horizon is covered."""
        horizon_step = self.config.horizon
        current_input = input_np
        answers: List[np.ndarray] = []
        rolling_time = 0
        with torch.no_grad():
            while sum(chunk.shape[1] for chunk in answers) < horizon:
                start = rolling_time * horizon_step
                input_mark_np = all_mark[
                    :, start : start + self.config.seq_len, :
                ]
                output = self.model(
                    torch.as_tensor(current_input, dtype=torch.float32, device=device),
                    torch.as_tensor(input_mark_np, dtype=torch.float32, device=device),
                )
                chunk = output[:, -horizon_step:, :].cpu().numpy()
                answers.append(chunk)
                if sum(item.shape[1] for item in answers) >= horizon:
                    break
                current_input = np.concatenate((current_input, chunk), axis=1)
                current_input = current_input[:, -self.config.seq_len :, :]
                rolling_time += 1

        return np.concatenate(answers, axis=1)[:, -horizon:, :]


def generate_model_factory(
    model_name: str, model_class: type, required_args: dict
) -> Dict:
    """
    Generate model factory information for creating SpadeTS model adapters.

    :param model_name: Model name.
    :param model_class: Model class.
    :param required_args: The required parameters for model initialization.
    :return: A dictionary containing model factories and required parameters.
    """

    def model_factory(**kwargs) -> SpadeTSAdapter:
        """
        Model factory used to create SpadeTS adapter objects.

        :param kwargs: Model initialization parameters.
        :return:  Model adapter object.
        """
        return SpadeTSAdapter(model_name, model_class, **kwargs)

    return {
        "model_factory": model_factory,
        "required_hyper_params": required_args,
    }


def spade_ts_adapter(model_info: Type[object]) -> Dict:
    if not isinstance(model_info, type):
        raise ValueError("the model_info does not exist")

    return generate_model_factory(
        model_name=model_info.__name__,
        model_class=model_info,
        required_args={
            "seq_len": "input_chunk_length",
            "horizon": "output_chunk_length",
            "norm": "norm",
        },
    )
