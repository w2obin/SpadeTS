#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single entry point for SpadeTS training and rolling evaluation."""

import argparse
import copy
import json
import logging
import os
import sys
from typing import Dict, Iterable, List, Tuple

import torch

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from ts_benchmark.common.constant import CONFIG_PATH, FORECASTING_DATASET_PATH
from ts_benchmark.pipeline import pipeline
from ts_benchmark.report import report
from ts_benchmark.utils.parallel import ParallelBackend

CONFIG_FILE = os.path.join(CONFIG_PATH, "spadets.json")
MODEL_NAME = "spadets.SpadeTS"
ADAPTER_NAME = "SpadeTS_adapter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate SpadeTS with the paper protocol."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        help="Dataset names from config/spadets.json, or 'all'.",
    )
    parser.add_argument(
        "--horizon",
        nargs="+",
        type=int,
        default=None,
        help="Forecast horizons. Defaults to every horizon configured for each dataset.",
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=None,
        help="GPU ids exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional training-epoch override for debugging.",
    )
    parser.add_argument(
        "--num-rollings",
        type=int,
        default=None,
        help="Optional rolling-window override for debugging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected dataset/horizon plan without running.",
    )
    return parser.parse_args()


def load_config() -> Dict:
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def resolve_datasets(config: Dict, names: Iterable[str]) -> List[str]:
    configured = list(config["datasets"])
    requested = list(names)
    if "all" in requested:
        if len(requested) > 1:
            raise ValueError("'all' cannot be combined with explicit dataset names.")
        return configured

    unknown = sorted(set(requested) - set(configured))
    if unknown:
        raise ValueError(
            f"Unknown dataset(s): {', '.join(unknown)}. "
            f"Available: {', '.join(configured)}"
        )
    return requested


def resolve_horizons(config: Dict, dataset: str, requested: List[int]) -> List[int]:
    configured = list(config["datasets"][dataset]["horizons"])
    if requested is None:
        return configured

    return [horizon for horizon in requested if horizon in configured]


def validate_dataset_files(config: Dict, datasets: Iterable[str]) -> None:
    missing = [
        config["datasets"][dataset]["file"]
        for dataset in datasets
        if not os.path.isfile(
            os.path.join(FORECASTING_DATASET_PATH, config["datasets"][dataset]["file"])
        )
    ]
    if missing:
        raise FileNotFoundError(
            "Missing dataset file(s) under dataset/forecasting/: "
            + ", ".join(missing)
        )


def build_run_configs(
    config: Dict,
    dataset: str,
    horizon: int,
    epochs: int = None,
    num_rollings: int = None,
) -> Tuple[Dict, Dict, Dict, Dict]:
    dataset_config = config["datasets"][dataset]
    evaluation = config["evaluation"]

    data_config = copy.deepcopy(config["data"])
    data_config["data_name_list"] = [dataset_config["file"]]

    hyper_params = copy.deepcopy(dataset_config["model_hyper_params"])
    hyper_params["horizon"] = horizon
    if epochs is not None:
        hyper_params["num_epochs"] = epochs

    model_config = {
        "models": [
            {
                "adapter": ADAPTER_NAME,
                "model_name": MODEL_NAME,
                "model_hyper_params": hyper_params,
            }
        ],
        "recommend_model_hyper_params": {
            "input_chunk_length": hyper_params["seq_len"],
            "output_chunk_length": horizon,
            "norm": hyper_params["norm"],
        },
    }

    save_path = os.path.join(dataset, "SpadeTS", f"H{horizon}")
    strategy_args = {
        "strategy_name": "rolling_forecast",
        "horizon": horizon,
        "tv_ratio": evaluation["tv_ratio"],
        "train_ratio_in_tv": evaluation["train_ratio_in_tv"],
        "stride": evaluation["stride"],
        "num_rollings": (
            num_rollings
            if num_rollings is not None
            else evaluation["num_rollings"]
        ),
        "seed": evaluation["seeds"],
        "deterministic": evaluation["deterministic"],
        "save_true_pred": evaluation["save_true_pred"],
        "target_channel": evaluation["target_channel"],
    }
    evaluation_config = {
        "metrics": evaluation["metrics"],
        "strategy_args": strategy_args,
        "save_path": save_path,
    }

    report_config = copy.deepcopy(config["report"])
    report_config["save_path"] = save_path
    report_config["leaderboard_file_name"] = "test_report.csv"
    return data_config, model_config, evaluation_config, report_config


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s(%(lineno)d): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    config = load_config()
    datasets = resolve_datasets(config, args.dataset)

    plan = []
    datasets_to_run = []
    for dataset in datasets:
        horizons = resolve_horizons(config, dataset, args.horizon)
        if not horizons:
            logging.warning("Skipping %s: no requested horizon is configured.", dataset)
            continue
        datasets_to_run.append(dataset)
        for horizon in horizons:
            plan.append((dataset, horizon))

    if not plan:
        raise ValueError("No dataset/horizon pairs selected.")

    if args.dry_run:
        for dataset, horizon in plan:
            print(f"{dataset}: H{horizon}")
        return

    validate_dataset_files(config, datasets_to_run)
    torch.set_num_threads(3)
    backend = ParallelBackend()
    backend.init(gpu_devices=args.gpus)
    try:
        for dataset, horizon in plan:
            data_config, model_config, evaluation_config, report_config = (
                build_run_configs(
                    config,
                    dataset,
                    horizon,
                    epochs=args.epochs,
                    num_rollings=args.num_rollings,
                )
            )
            logging.info("Running %s H%d", dataset, horizon)
            log_files = pipeline(data_config, model_config, evaluation_config)
            report_config["log_files_list"] = log_files
            report(report_config)
            logging.info(
                "Finished %s H%d; report: %s",
                dataset,
                horizon,
                os.path.join(ROOT_PATH, "result", report_config["save_path"], "test_report.csv"),
            )
    finally:
        backend.close(force=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
