"""Aggregate result records into a CSV leaderboard."""

from __future__ import annotations

import pandas as pd

from ts_benchmark.common.constant import RESULT_PATH
from ts_benchmark.evaluation.strategy.constants import FieldNames
from ts_benchmark.recording import load_record_data
from ts_benchmark.report.utils.leaderboard import get_leaderboard

ARTIFACT_COLUMNS = [
    FieldNames.ACTUAL_DATA,
    FieldNames.INFERENCE_DATA,
    FieldNames.LOG_INFO,
]


def report(report_config: dict) -> None:
    """Aggregate evaluation logs and write the configured leaderboard CSV."""
    log_files = report_config.get("log_files_list")
    if log_files is None or (not isinstance(log_files, pd.DataFrame) and not log_files):
        raise ValueError("No log files to report")

    log_data = (
        log_files
        if isinstance(log_files, pd.DataFrame)
        else load_record_data(log_files, drop_columns=ARTIFACT_COLUMNS)
    )

    leaderboard = get_leaderboard(
        log_data,
        report_config["report_metrics"],
        report_config.get("aggregate_type", "mean"),
        report_config.get("fill_type", "mean_value"),
        report_config.get("null_value_threshold", 0.3),
    )
    leaderboard.insert(
        0,
        "strategy_args",
        log_data["strategy_args"].iloc[0],
    )

    save_path = report_config.get("save_path")
    output_dir = RESULT_PATH / save_path if save_path is not None else RESULT_PATH
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(
        output_dir / report_config["leaderboard_file_name"],
        index=False,
    )
