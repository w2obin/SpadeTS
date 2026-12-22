"""Command-line interface for SpadeTS training and evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from collections.abc import Iterable
from pathlib import Path

import torch

from ts_benchmark.common.constant import CONFIG_PATH, FORECASTING_DATASET_PATH
from ts_benchmark.pipeline import pipeline
from ts_benchmark.report import report
from ts_benchmark.utils.parallel import ParallelBackend

CONFIG_FILE = CONFIG_PATH / "spadets.json"
MODEL_NAME = "spadets.SpadeTS"
ADAPTER_NAME = "SpadeTS_adapter"

logger = logging.getLogger("spadets")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate SpadeTS with the configured protocol."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        help="Dataset names from the configuration, or 'all'.",
    )
    parser.add_argument(
        "--horizon",
        nargs="+",
        type=int,
        default=None,
        help="Forecast horizons. Defaults to all horizons configured per dataset.",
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
        help="Optional training-epoch override.",
    )
    parser.add_argument(
        "--num-rollings",
        type=int,
        default=None,
        help="Optional rolling-window override.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_FILE,
        help="Path to a SpadeTS JSON configuration file.",
    )
    parser.add_argument(
        "--override",
        default=None,
        help="JSON object merged into every selected model configuration.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional random-seed override.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional output subdirectory name. Defaults to SpadeTS.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=3,
        help="Number of CPU threads used by PyTorch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected dataset/horizon plan without running.",
    )
    return parser.parse_args(argv)


def load_config(path: str | Path = CONFIG_FILE) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("The configuration root must be a JSON object.")
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    required_sections = {"data", "evaluation", "report", "datasets"}
    missing_sections = required_sections - set(config)
    if missing_sections:
        raise ValueError("Missing configuration section(s): " + ", ".join(sorted(missing_sections)))

    required_evaluation = {
        "metrics",
        "tv_ratio",
        "train_ratio_in_tv",
        "stride",
        "num_rollings",
        "seeds",
        "deterministic",
        "save_true_pred",
        "target_channel",
    }
    missing_evaluation = required_evaluation - set(config["evaluation"])
    if missing_evaluation:
        raise ValueError("Missing evaluation option(s): " + ", ".join(sorted(missing_evaluation)))

    if not config["datasets"]:
        raise ValueError("No datasets are configured.")

    for name, dataset in config["datasets"].items():
        missing = {"file", "horizons", "model_hyper_params"} - set(dataset)
        if missing:
            raise ValueError(f"Dataset {name} is missing option(s): {', '.join(sorted(missing))}")
        if not dataset["horizons"]:
            raise ValueError(f"Dataset {name} has no horizons.")

        per_horizon = dataset.get("model_hyper_params_by_horizon", {})
        unknown_horizons = set(per_horizon) - {str(horizon) for horizon in dataset["horizons"]}
        if unknown_horizons:
            raise ValueError(
                f"Dataset {name} has per-horizon overrides for unconfigured "
                f"horizons: {', '.join(sorted(unknown_horizons))}"
            )


def resolve_datasets(config: dict, names: Iterable[str]) -> list[str]:
    configured = list(config["datasets"])
    requested = list(names)
    if "all" in requested:
        if len(requested) > 1:
            raise ValueError("'all' cannot be combined with explicit dataset names.")
        return configured

    unknown = sorted(set(requested) - set(configured))
    if unknown:
        raise ValueError(
            f"Unknown dataset(s): {', '.join(unknown)}. Available: {', '.join(configured)}"
        )
    return requested


def resolve_horizons(config: dict, dataset: str, requested: list[int] | None) -> list[int]:
    configured = list(config["datasets"][dataset]["horizons"])
    if requested is None:
        return configured

    selected = [horizon for horizon in requested if horizon in configured]
    skipped = [horizon for horizon in requested if horizon not in configured]
    if skipped:
        logger.warning(
            "Skipping unconfigured horizon(s) for %s: %s",
            dataset,
            ", ".join(map(str, skipped)),
        )
    return selected


def validate_dataset_files(config: dict, datasets: Iterable[str]) -> None:
    missing = [
        str(FORECASTING_DATASET_PATH / config["datasets"][dataset]["file"])
        for dataset in datasets
        if not (FORECASTING_DATASET_PATH / config["datasets"][dataset]["file"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset file(s) under {FORECASTING_DATASET_PATH}: " + ", ".join(missing)
        )


def build_run_configs(
    config: dict,
    dataset: str,
    horizon: int,
    *,
    epochs: int | None = None,
    num_rollings: int | None = None,
    override: dict | None = None,
    seeds: list[int] | None = None,
    tag: str | None = None,
) -> tuple[dict, dict, dict, dict]:
    dataset_config = config["datasets"][dataset]
    evaluation = config["evaluation"]

    data_config = copy.deepcopy(config["data"])
    data_config["data_name_list"] = [dataset_config["file"]]

    hyper_params = copy.deepcopy(dataset_config["model_hyper_params"])
    per_horizon = dataset_config.get("model_hyper_params_by_horizon", {})
    hyper_params.update(copy.deepcopy(per_horizon.get(str(horizon), {})))
    if override:
        hyper_params.update(copy.deepcopy(override))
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

    save_path = str(Path(dataset) / (tag or "SpadeTS") / f"H{horizon}")
    strategy_args = {
        "strategy_name": "rolling_forecast",
        "horizon": horizon,
        "tv_ratio": evaluation["tv_ratio"],
        "train_ratio_in_tv": evaluation["train_ratio_in_tv"],
        "stride": evaluation["stride"],
        "num_rollings": (num_rollings if num_rollings is not None else evaluation["num_rollings"]),
        "seed": seeds if seeds is not None else evaluation["seeds"],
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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if args.threads <= 0:
        raise ValueError("--threads must be a positive integer.")

    config = load_config(args.config)
    datasets = resolve_datasets(config, args.dataset)
    override = None
    if args.override:
        override = json.loads(args.override)
        if not isinstance(override, dict):
            raise ValueError("--override must be a JSON object.")

    plan: list[tuple[str, int]] = []
    datasets_to_run: list[str] = []
    for dataset in datasets:
        horizons = resolve_horizons(config, dataset, args.horizon)
        if not horizons:
            logger.warning("Skipping %s: no requested horizon is configured.", dataset)
            continue
        datasets_to_run.append(dataset)
        plan.extend((dataset, horizon) for horizon in horizons)

    if not plan:
        raise ValueError("No dataset/horizon pairs selected.")

    if args.dry_run:
        for dataset, horizon in plan:
            print(f"{dataset}: H{horizon}")
        return

    validate_dataset_files(config, datasets_to_run)
    torch.set_num_threads(args.threads)
    backend = ParallelBackend()
    backend.init(gpu_devices=args.gpus)
    try:
        for dataset, horizon in plan:
            (
                data_config,
                model_config,
                evaluation_config,
                report_config,
            ) = build_run_configs(
                config,
                dataset,
                horizon,
                epochs=args.epochs,
                num_rollings=args.num_rollings,
                override=override,
                seeds=args.seeds,
                tag=args.tag,
            )
            logger.info("Running %s H%d", dataset, horizon)
            log_files = pipeline(data_config, model_config, evaluation_config)
            report_config["log_files_list"] = log_files
            report(report_config)
            logger.info("Finished %s H%d", dataset, horizon)
    finally:
        backend.close(force=True)


def cli() -> None:
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
