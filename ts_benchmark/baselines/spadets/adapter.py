"""Training and inference adapter for the SpadeTS model."""

from __future__ import annotations

import logging
import math
import time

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
from ts_benchmark.baselines.spadets.utils import EarlyStopping, adjust_learning_rate
from ts_benchmark.models.model_base import BatchMaker, ModelBase

logger = logging.getLogger(__name__)

DEFAULT_HYPER_PARAMS = {
    "enc_in": 1,
    "seq_len": 96,
    "horizon": 96,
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
    "gnn_variant": "group",
    "gnn_residual_init": 0.0,
    "gnn_residual_scale": 1.0,
    "num_scales": 2,
    "gnn_use_patch_pe": False,
    "periodic_reshape": True,
    "phase_mode": "calendar",
    "phase_tokenization": "calendar",
    "patch_len": 0,
    "fixed_phase": False,
    "loss_type": "mse_fft",
    "fft_weight": 0.05,
    "mse_weight": 1.0,
    "mse_norm_loss": True,
    "fft_aux_mode": "amplitude",
    "fft_aux_norm": True,
    "last_value_residual": False,
    "last_value_base": False,
    "output_mlp": False,
    "output_hidden": None,
    "output_dropout": 0.1,
    "loss_norm": False,
    "ffn_dropout": 0.3,
    "weight_decay": 0.0,
    "grad_clip": 0.0,
}


def _complex_spectral_loss(fft_output: torch.Tensor, fft_target: torch.Tensor) -> torch.Tensor:
    """Scale-normalized complex-spectrum loss used by the spectral objective."""
    bin_error = torch.mean((fft_output - fft_target).abs(), dim=(0, 1))
    return torch.sum((bin_error / bin_error.detach().clamp_min(1e-8)) * bin_error.detach().max())


def _fft_amplitude_loss(
    amp_out: torch.Tensor, amp_tgt: torch.Tensor, normalized: bool = True
) -> torch.Tensor:
    """Phase-invariant FFT-amplitude auxiliary loss."""
    loss = torch.mean((amp_out - amp_tgt).abs())
    if normalized:
        loss = loss / amp_tgt.mean().detach().clamp_min(1e-6)
    return loss


class SpadeTSConfig:
    """Validated model and training configuration."""

    def __init__(self, **kwargs):
        for key, value in DEFAULT_HYPER_PARAMS.items():
            setattr(self, key, value)
        for key, value in kwargs.items():
            setattr(self, key, value)
        self._validate()

    def _validate(self) -> None:
        if self.parallel_strategy not in {None, "DP"}:
            raise ValueError("parallel_strategy must be 'DP' or None.")
        if self.loss_type not in {"mse", "fft", "mse_fft"}:
            raise ValueError("loss_type must be one of 'mse', 'fft', or 'mse_fft'.")
        if self.fft_aux_mode not in {"spectral", "amplitude"}:
            raise ValueError("fft_aux_mode must be 'spectral' or 'amplitude'.")
        if self.gnn_variant not in {"group", "legacy"}:
            raise ValueError("gnn_variant must be 'group' or 'legacy'.")
        if self.phase_mode not in {"calendar", "legacy", "zero"}:
            raise ValueError("phase_mode must be 'calendar', 'legacy', or 'zero'.")
        if self.phase_tokenization not in {"calendar", "legacy", "hybrid"}:
            raise ValueError("phase_tokenization must be 'calendar', 'legacy', or 'hybrid'.")

        positive_ints = (
            "seq_len",
            "horizon",
            "d_model",
            "head",
            "periodic",
            "batch_size",
            "num_epochs",
            "patience",
        )
        for name in positive_ints:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.d_model % self.head:
            raise ValueError("d_model must be divisible by head.")
        if self.seq_len <= 0 or self.horizon <= 0:
            raise ValueError("seq_len and horizon must be positive.")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if self.fft_weight < 0 or self.mse_weight < 0:
            raise ValueError("fft_weight and mse_weight must be non-negative.")

    @property
    def pred_len(self) -> int:
        return self.horizon

    @property
    def output_chunk_length(self) -> int:
        return self.horizon


class _SingleWindowBatchMaker(BatchMaker):
    """Adapt one history buffer to the batch forecasting interface."""

    def __init__(self, series: pd.DataFrame, covariates: dict | None = None):
        self.series = series
        self.covariates = covariates or {}

    def make_batch(self, batch_size: int, win_size: int) -> dict:
        if len(self.series) < win_size:
            raise ValueError(
                f"History length {len(self.series)} is shorter than "
                f"the look-back window {win_size}."
            )
        covariates = {}
        exog = self.covariates.get("exog")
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
    """ModelBase-compatible training and rolling-forecast wrapper."""

    def __init__(self, model_name: str, model_class: type, **kwargs):
        super().__init__()
        self.config = SpadeTSConfig(**kwargs)
        self._model_name = model_name
        self.model_class = model_class
        self.scaler = StandardScaler()
        self.model: nn.Module | None = None
        self.early_stopping: EarlyStopping | None = None

    @staticmethod
    def required_hyper_params() -> dict:
        return {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _normalize_freq(freq: str) -> str:
        """Return a canonical pandas frequency while preserving multipliers."""
        raw = str(getattr(freq, "freqstr", freq)).strip()
        try:
            return to_offset(raw).freqstr
        except ValueError:
            value = raw.lower()
            prefix_len = len(value) - len(value.lstrip("0123456789"))
            prefix, base = value[:prefix_len], value[prefix_len:]
            aliases = {
                "t": "min",
                "min": "min",
                "minute": "min",
                "minutes": "min",
                "s": "s",
                "sec": "s",
                "second": "s",
                "seconds": "s",
                "h": "h",
                "hour": "h",
                "hours": "h",
                "d": "D",
                "day": "D",
                "days": "D",
                "b": "B",
                "business": "B",
                "businessday": "B",
                "w": "W-SUN",
                "week": "W-SUN",
                "weeks": "W-SUN",
                "m": "ME",
                "me": "ME",
                "month": "ME",
                "months": "ME",
            }
            return to_offset(prefix + aliases.get(base, "s")).freqstr

    def _configure_frequency(self, train_data: pd.DataFrame) -> None:
        if not isinstance(train_data.index, pd.DatetimeIndex):
            raise ValueError("Training data must use a DatetimeIndex named 'date'.")
        freq = getattr(train_data.index, "freqstr", None)
        if freq is None:
            freq = pd.infer_freq(train_data.index)
        if freq is None:
            raise ValueError("Training timestamps do not have a regular frequency.")
        self.config.freq = self._normalize_freq(freq)
        self.config.enc_in = train_data.shape[1]

    def multi_forecasting_hyper_param_tune(self, train_data: pd.DataFrame) -> None:
        self._configure_frequency(train_data)
        self.config.label_len = self.config.seq_len // 2

    def single_forecasting_hyper_param_tune(self, train_data: pd.DataFrame) -> None:
        self._configure_frequency(train_data)
        self.config.label_len = self.config.horizon

    def _padding_time_stamp_mark(
        self, time_stamps_list: np.ndarray, padding_len: int
    ) -> np.ndarray:
        padding = []
        for time_stamps in time_stamps_list:
            future = pd.date_range(
                start=time_stamps[-1],
                periods=padding_len + 1,
                freq=self.config.freq,
            )
            padding.append(future.to_numpy()[-padding_len:])
        whole_time_stamps = np.concatenate((time_stamps_list, np.stack(padding)), axis=1)
        return get_time_mark(whole_time_stamps, self.config.freq)

    def validate(
        self,
        valid_data_loader: DataLoader,
        series_dim: int,
        criterion: torch.nn.Module,
    ) -> tuple[float, float]:
        """Return validation MSE and MAE."""
        if self.model is None:
            raise ValueError("Model has not been initialized.")
        total_squared_error = 0.0
        total_absolute_error = 0.0
        total_elements = 0
        device = _resolve_device()
        was_training = self.model.training
        self.model.eval()

        with torch.inference_mode():
            for input, target, input_mark, target_mark in valid_data_loader:
                input = input.to(device)
                target = target.to(device)
                input_mark = input_mark.to(device)
                target_mark = target_mark.to(device)
                output = self.model(input, input_mark)

                target = target[:, -self.config.horizon :, :series_dim]
                output = output[:, -self.config.horizon :, :series_dim]
                elements = output.numel()
                total_squared_error += criterion(output, target).item() * elements
                total_absolute_error += torch.mean(torch.abs(output - target)).item() * elements
                total_elements += elements

        if was_training:
            self.model.train()
        if total_elements == 0:
            raise ValueError("Validation loader produced no elements.")
        return (
            total_squared_error / total_elements,
            total_absolute_error / total_elements,
        )

    def _compute_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        input_data: torch.Tensor,
        criterion: torch.nn.Module,
    ) -> torch.Tensor:
        if self.config.loss_norm:
            mean = input_data.mean(dim=1, keepdim=True)
            std = input_data.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
            output = (output - mean) / std
            target = (target - mean) / std

        fft_loss = None
        if self.config.loss_type in {"fft", "mse_fft"}:
            fft_output = torch.fft.rfft(output, dim=1)
            fft_target = torch.fft.rfft(target, dim=1)
            if self.config.fft_aux_mode == "amplitude":
                fft_loss = _fft_amplitude_loss(
                    fft_output.abs(),
                    fft_target.abs(),
                    normalized=self.config.fft_aux_norm,
                )
            else:
                fft_loss = _complex_spectral_loss(fft_output, fft_target)

        if self.config.loss_type == "fft":
            return fft_loss

        if self.config.mse_norm_loss:
            scale = target.detach().std().clamp_min(1e-5)
            mse = criterion(output / scale, target / scale)
        else:
            mse = criterion(output, target)

        if self.config.loss_type == "mse":
            return mse
        return self.config.mse_weight * mse + self.config.fft_weight * fft_loss

    def forecast_fit(
        self,
        train_valid_data: pd.DataFrame,
        *,
        covariates: dict | None = None,
        train_ratio_in_tv: float = 1.0,
        **kwargs,
    ) -> SpadeTSAdapter:
        """Fit the model on one target series and optional exogenous columns."""
        covariates = covariates or {}
        series_dim = train_valid_data.shape[-1]
        exog_data = covariates.get("exog")
        if exog_data is not None:
            train_valid_data = pd.concat([train_valid_data, exog_data], axis=1)

        train_drop_last = train_valid_data.shape[1] > 1
        if train_drop_last:
            self.multi_forecasting_hyper_param_tune(train_valid_data)
        else:
            self.single_forecasting_hyper_param_tune(train_valid_data)

        self.model = self.model_class(self.config)
        device_ids = np.arange(torch.cuda.device_count()).tolist()
        if len(device_ids) > 1 and self.config.parallel_strategy == "DP":
            self.model = nn.DataParallel(self.model, device_ids=device_ids)
        logger.info("Training %s", self.model_name)

        config = self.config
        train_data, valid_data = train_val_split(
            train_valid_data, train_ratio_in_tv, config.seq_len
        )
        self.scaler.fit(train_data.values)
        if config.norm:
            train_data = _transform_frame(train_data, self.scaler)
            if valid_data is not None:
                valid_data = _transform_frame(valid_data, self.scaler)

        valid_data_loader = None
        if train_ratio_in_tv != 1:
            _, valid_data_loader = forecasting_data_provider(
                valid_data,
                config,
                batch_size=config.batch_size,
                shuffle=False,
                drop_last=False,
            )

        _, train_data_loader = forecasting_data_provider(
            train_data,
            config,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=train_drop_last,
        )
        if len(train_data_loader) == 0:
            raise ValueError(
                "Training data does not contain a full window; provide more data or "
                "reduce seq_len/batch_size."
            )
        if valid_data_loader is not None and len(valid_data_loader) == 0:
            raise ValueError(
                "Validation data does not contain a full window; provide more data or "
                "reduce seq_len/batch_size."
            )

        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        device = _resolve_device()
        self.early_stopping = EarlyStopping(patience=config.patience)
        self.model.to(device)
        total_params = sum(
            parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad
        )
        logger.info("Trainable parameters: %d", total_params)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        epoch_times = []
        for epoch in range(config.num_epochs):
            epoch_start = time.perf_counter()
            self.model.train()
            for input_data, target, input_mark, _ in train_data_loader:
                input_data = input_data.to(device)
                target = target.to(device)
                input_mark = input_mark.to(device)

                optimizer.zero_grad(set_to_none=True)
                output = self.model(input_data, input_mark)
                target = target[:, -config.horizon :, :series_dim]
                output = output[:, -config.horizon :, :series_dim]
                loss = self._compute_loss(output, target, input_data, criterion)
                loss.backward()
                if config.grad_clip:
                    nn.utils.clip_grad_norm_(self.model.parameters(), config.grad_clip)
                optimizer.step()

            epoch_times.append(time.perf_counter() - epoch_start)
            if valid_data_loader is not None:
                valid_mse, valid_mae = self.validate(valid_data_loader, series_dim, criterion)
                self.early_stopping(valid_mse, self.model, valid_mae)
                if self.early_stopping.early_stop:
                    logger.info("Early stopping at epoch %d.", epoch + 1)
                    break
            adjust_learning_rate(optimizer, epoch + 1, config)

        logger.info(
            "Training finished: %.2f +/- %.2f s/epoch.",
            float(np.mean(epoch_times)),
            float(np.std(epoch_times)),
        )
        return self

    def forecast(
        self,
        horizon: int,
        series: pd.DataFrame,
        *,
        covariates: dict | None = None,
    ) -> np.ndarray:
        """Forecast one history window."""
        batch_maker = _SingleWindowBatchMaker(series, covariates)
        return self.batch_forecast(horizon, batch_maker)[0]

    def batch_forecast(self, horizon: int, batch_maker: BatchMaker, **kwargs) -> np.ndarray:
        """Forecast a batch of history windows."""
        if self.model is None:
            raise ValueError("Model not trained. Call forecast_fit() first.")
        if self.early_stopping is not None and self.early_stopping.check_point is not None:
            self.model.load_state_dict(self.early_stopping.check_point)

        device = _resolve_device()
        self.model.to(device)
        self.model.eval()

        input_data = batch_maker.make_batch(self.config.batch_size, self.config.seq_len)
        input_np = np.asarray(input_data["input"], dtype=np.float32)
        if input_np.ndim != 3 or input_np.shape[0] == 0:
            raise ValueError("Batch input must have shape [batch, time, channels].")
        series_dim = input_np.shape[-1]

        covariates = input_data.get("covariates") or {}
        exog_data = covariates.get("exog")
        if exog_data is not None:
            exog_data = np.asarray(exog_data, dtype=np.float32)
            input_np = np.concatenate((input_np, exog_data), axis=2)
            if horizon != self.config.output_chunk_length:
                raise ValueError(
                    "Exogenous forecasts require horizon == output_chunk_length, "
                    f"got {horizon} and {self.config.output_chunk_length}."
                )

        if self.config.norm:
            flattened = input_np.reshape(-1, input_np.shape[-1])
            input_np = self.scaler.transform(flattened).reshape(input_np.shape)

        padding_len = (math.ceil(horizon / self.config.horizon) + 1) * self.config.horizon
        all_marks = self._padding_time_stamp_mark(input_data["time_stamps"], padding_len)
        answers = self._perform_rolling_predictions(horizon, input_np, all_marks, device)

        if self.config.norm:
            flattened = answers.reshape(-1, answers.shape[-1])
            answers = self.scaler.inverse_transform(flattened).reshape(answers.shape)
        return answers[..., :series_dim]

    def _perform_rolling_predictions(
        self,
        horizon: int,
        input_np: np.ndarray,
        all_mark: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        """Roll the fixed-horizon model until the requested horizon is covered."""
        if self.model is None:
            raise ValueError("Model has not been initialized.")
        horizon_step = self.config.horizon
        current_input = input_np
        answers = []
        produced = 0
        rolling_time = 0
        with torch.inference_mode():
            while produced < horizon:
                start = rolling_time * horizon_step
                mark = all_mark[:, start : start + self.config.seq_len, :]
                output = self.model(
                    torch.as_tensor(current_input, dtype=torch.float32, device=device),
                    torch.as_tensor(mark, dtype=torch.float32, device=device),
                )
                chunk = output[:, -horizon_step:, :].cpu().numpy()
                answers.append(chunk)
                produced += chunk.shape[1]
                if produced >= horizon:
                    break
                current_input = np.concatenate((current_input, chunk), axis=1)
                current_input = current_input[:, -self.config.seq_len :, :]
                rolling_time += 1
        return np.concatenate(answers, axis=1)[:, -horizon:, :]


def _resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _transform_frame(frame: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    return pd.DataFrame(
        scaler.transform(frame.values),
        columns=frame.columns,
        index=frame.index,
    )


def generate_model_factory(model_name: str, model_class: type, required_args: dict) -> dict:
    """Build the model-factory descriptor consumed by the benchmark loader."""

    def model_factory(**kwargs) -> SpadeTSAdapter:
        return SpadeTSAdapter(model_name, model_class, **kwargs)

    return {
        "model_factory": model_factory,
        "required_hyper_params": required_args,
    }


def spade_ts_adapter(model_info: type[object]) -> dict:
    if not isinstance(model_info, type):
        raise ValueError("model_info must be a class.")
    return generate_model_factory(
        model_name=model_info.__name__,
        model_class=model_info,
        required_args={
            "seq_len": "input_chunk_length",
            "horizon": "output_chunk_length",
            "norm": "norm",
        },
    )
