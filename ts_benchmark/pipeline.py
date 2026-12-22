"""Benchmark pipeline: load data, evaluate models, and persist result logs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import and_

import pandas as pd

from ts_benchmark.data.data_source import LocalForecastingDataSource
from ts_benchmark.data.suites.global_storage import GlobalStorageDataServer
from ts_benchmark.evaluation.evaluate_model import eval_model
from ts_benchmark.models import get_models
from ts_benchmark.recording import save_log
from ts_benchmark.utils.parallel import ParallelBackend


@dataclass(frozen=True)
class DatasetInfo:
    size_value: list[str]
    datasrc_class: type


PREDEFINED_DATASETS = {
    "large_forecast": DatasetInfo(["large", "small"], LocalForecastingDataSource),
    "small_forecast": DatasetInfo(["small"], LocalForecastingDataSource),
    "user_forecast": DatasetInfo(["user"], LocalForecastingDataSource),
}


def filter_data(
    metadata: pd.DataFrame,
    size_value: list[str],
    feature_dict: dict | None = None,
) -> list[str]:
    """Select dataset file names matching size and feature filters."""
    filtered = metadata
    filters = {key: value for key, value in (feature_dict or {}).items() if value is not None}
    if filters:
        filtered = filtered[
            reduce(and_, (filtered[key] == value for key, value in filters.items()))
        ]
    filtered = filtered[filtered["size"].isin(size_value)]
    return filtered["file_name"].tolist()


def _get_model_names(model_names: list[str]) -> list[str]:
    """Disambiguate repeated model names with stable numeric suffixes."""
    counts: dict[str, int] = {}
    result = []
    for name in model_names:
        index = counts.get(name, 0)
        result.append(name if index == 0 else f"{name}_{index}")
        counts[name] = index + 1
    return result


def pipeline(data_config: dict, model_config: dict, evaluation_config: dict) -> list[str]:
    """Execute data loading, evaluation, and result recording."""
    dataset_names = data_config.get("data_set_name", ["small_forecast"])
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
    if not dataset_names:
        dataset_names = ["small_forecast"]

    unknown = sorted(set(dataset_names) - set(PREDEFINED_DATASETS))
    if unknown:
        raise ValueError(f"Unknown dataset type(s): {', '.join(unknown)}")

    datasrc_class = PREDEFINED_DATASETS[dataset_names[0]].datasrc_class
    if any(PREDEFINED_DATASETS[name].datasrc_class is not datasrc_class for name in dataset_names):
        raise ValueError("Different data source types cannot be mixed in one pipeline run.")

    data_source = datasrc_class()
    data_names = data_config.get("data_name_list") or []
    if not data_names:
        for dataset_name in dataset_names:
            data_names.extend(
                filter_data(
                    data_source.dataset.metadata,
                    PREDEFINED_DATASETS[dataset_name].size_value,
                    data_config.get("feature_dict"),
                )
            )
    data_names = list(dict.fromkeys(data_names))
    if not data_names:
        raise ValueError("No dataset specified.")

    data_source.load_series_list(data_names)
    backend = ParallelBackend()
    if backend.backend is None:
        backend.init()
    data_server = GlobalStorageDataServer(data_source, backend)
    data_server.start_async()

    model_factories = get_models(model_config)
    results = [eval_model(factory, data_names, evaluation_config) for factory in model_factories]
    save_names = _get_model_names([factory.model_name for factory in model_factories])

    log_files = []
    for _factory, result_iterator, save_name in zip(
        model_factories, results, save_names, strict=False
    ):
        for index, result_df in enumerate(result_iterator.collect()):
            suffix = save_name if index == 0 else f"{save_name}-{index}"
            log_files.append(save_log(result_df, evaluation_config["save_path"], suffix))
    return log_files
