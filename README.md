# SpadeTS

SpadeTS is a multivariate time-series forecasting model built on a
Propagation Delay Graph over latent variable groups and a Periodic Delay Bias
over phase-aligned intra-variable tokens.

The repository has one execution path: `scripts/run_spadets.py`. Dataset
hyperparameters and the evaluation protocol are kept in `config/spadets.json`.

## Layout

```text
.
├── config/spadets.json                 # datasets, hyperparameters, evaluation protocol
├── scripts/run_spadets.py              # single training/evaluation entry point
├── ts_benchmark/
│   ├── baselines/spadets/              # model, adapter, data utilities
│   ├── data/                           # dataset loading
│   ├── evaluation/                     # rolling forecast and metrics
│   ├── models/                         # model factory interfaces
│   ├── report/                         # CSV report generation
│   └── utils/                          # shared runtime utilities
└── requirements.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place each benchmark CSV under `dataset/forecasting/`, for example:

```text
dataset/forecasting/ETTh1.csv
```

The files use the TFB long-table format:

```text
date,data,cols
```

`FORECAST_META.csv` is created automatically on first use.

## Run

Run one dataset:

```bash
python3 scripts/run_spadets.py --dataset ETTh1
```

Run all configured datasets:

```bash
python3 scripts/run_spadets.py --dataset all
```

Select horizons:

```bash
python3 scripts/run_spadets.py --dataset ETTh1 PEMS08 --horizon 96
```

Expose specific GPUs:

```bash
python3 scripts/run_spadets.py --dataset all --gpus 0 1
```

For a quick execution check, override the training budget:

```bash
python3 scripts/run_spadets.py --dataset ETTh1 --horizon 96 --epochs 1 --num-rollings 1
```

## Outputs

Results are written under:

```text
result/<Dataset>/SpadeTS/H<horizon>/
├── SpadeTS*.csv.tar.gz   # per-run records
└── test_report.csv       # aggregated report
```

## Evaluation protocol

- Training objective: scale-normalized FFT-amplitude loss.
- Validation MSE: checkpoint selection and early stopping only.
- Test metrics: MSE and MAE, plus the configured normalized metrics.
- Seeds: `2021, 2022, 2023, 2024`, trained independently and averaged.
- ETT datasets use a 6:2:2 chronological split; the remaining datasets use
  7:1:2.

## Datasets

The configured main-table datasets are ETTh1, ETTh2, ETTm1, ETTm2,
Electricity, Exchange, ILI, NASDAQ, PEMS08, and Weather. Their horizons and
model hyperparameters are defined in `config/spadets.json`.
