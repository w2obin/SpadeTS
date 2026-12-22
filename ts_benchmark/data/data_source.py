"""Local data-source implementations."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar

import pandas as pd

from ts_benchmark.common.constant import FORECASTING_DATASET_PATH
from ts_benchmark.data.dataset import Dataset
from ts_benchmark.data.utils import load_series_info, read_data

logger = logging.getLogger(__name__)


class DataSource:
    """Manage a collection of time-series frames and their metadata."""

    DATASET_CLASS = Dataset

    def __init__(
        self,
        data_dict: dict[str, pd.DataFrame] | None = None,
        metadata: pd.DataFrame | None = None,
    ):
        self._dataset = self.DATASET_CLASS()
        self._dataset.set_data(data_dict, metadata)

    @property
    def dataset(self) -> Dataset:
        return self._dataset

    def load_series_list(self, series_list: list[str]) -> None:
        raise NotImplementedError(f"{self.__class__.__name__} does not support runtime loading.")


class LocalDataSource(DataSource):
    """Data source backed by CSV files in one directory."""

    _INDEX_COL = "file_name"
    _META_COLUMNS: ClassVar[list[str]] = [
        "file_name",
        "freq",
        "if_univariate",
        "size",
        "length",
        "trend",
        "seasonal",
        "stationary",
        "transition",
        "shifting",
        "correlation",
    ]

    def __init__(self, local_data_path: str | Path, metadata_file_name: str):
        self.local_data_path = Path(local_data_path)
        self.metadata_path = self.local_data_path / metadata_file_name
        if not self.local_data_path.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.local_data_path}. "
                "Set SPADETS_DATASET_DIR or place CSV files under dataset/forecasting/."
            )
        metadata = self.update_meta_index()
        super().__init__({}, metadata)

    def update_meta_index(self) -> pd.DataFrame:
        """Register CSV files that are not present in the metadata table."""
        metadata = self._load_metadata()
        csv_files = {
            path.name
            for path in self.local_data_path.glob("*.csv")
            if path.name != self.metadata_path.name
        }
        new_files = sorted(csv_files - set(metadata.index))
        if not new_files:
            return metadata

        rows = []
        for filename in new_files:
            try:
                rows.append(load_series_info(self.local_data_path / filename))
            except Exception as error:
                raise RuntimeError(f"Error loading series info from {filename}: {error}") from error

        new_metadata = pd.DataFrame(rows).set_index(self._INDEX_COL, drop=False)
        metadata = pd.concat([metadata, new_metadata])
        metadata.to_csv(self.metadata_path, index=False)
        logger.info("Registered %d new dataset file(s).", len(new_files))
        return metadata

    def load_series_list(self, series_list: list[str]) -> None:
        logger.info("Loading %d series.", len(series_list))
        with ThreadPoolExecutor() as executor:
            frames = list(executor.map(self._load_series, series_list))
        self.dataset.update_data(dict(zip(series_list, frames, strict=False)))
        logger.info("Data loading finished.")

    def _load_metadata(self) -> pd.DataFrame:
        if not self.metadata_path.exists():
            metadata = pd.DataFrame(columns=self._META_COLUMNS)
        else:
            metadata = pd.read_csv(self.metadata_path)
            if self._INDEX_COL not in metadata.columns:
                metadata[self._INDEX_COL] = metadata.index.astype(str)
        metadata.set_index(self._INDEX_COL, drop=False, inplace=True)
        return metadata

    def _load_series(self, series_name: str) -> pd.DataFrame:
        return read_data(self.local_data_path / series_name)


class LocalForecastingDataSource(LocalDataSource):
    """Forecasting data source using the repository's dataset directory."""

    def __init__(self):
        super().__init__(FORECASTING_DATASET_PATH, "FORECAST_META.csv")
