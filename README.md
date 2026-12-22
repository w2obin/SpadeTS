# SpadeTS

Official implementation of **SpadeTS: Stable Pattern-Guided Delay Estimation
for Multivariate Time Series Forecasting**.

SpadeTS combines phase-aligned tokenization, a propagation-delay graph over
latent variable groups, and a periodic delay bias in intra-variable attention.

## Requirements

- Python 3.10 or newer
- PyTorch 1.11 or newer
- NumPy, pandas, scikit-learn, and tqdm

Install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place the TFB long-table CSVs under `dataset/forecasting/`:

```text
dataset/forecasting/ETTh1.csv
dataset/forecasting/ETTh2.csv
dataset/forecasting/ETTm1.csv
dataset/forecasting/ETTm2.csv
dataset/forecasting/Exchange.csv
dataset/forecasting/ILI.csv
dataset/forecasting/NASDAQ.csv
dataset/forecasting/Electricity.csv
dataset/forecasting/Weather.csv
dataset/forecasting/PEMS08.csv
```

Each file uses the `date,data,cols` long-table format. The metadata index is
created automatically on first use. To keep data elsewhere, set:

```bash
export SPADETS_DATASET_DIR=/path/to/forecasting
```

Generated logs and reports are written to `./result` by default. Override this
with `SPADETS_OUTPUT_DIR`.

## Usage

Dataset settings, per-horizon hyperparameters, and the evaluation protocol are
stored in [`ts_benchmark/config/spadets.json`](ts_benchmark/config/spadets.json).

```bash
# All configured datasets and horizons
python3 scripts/run_spadets.py --dataset all --gpus 0 1 2 3

# One dataset or one horizon
python3 scripts/run_spadets.py --dataset ETTh1 --gpus 0
python3 scripts/run_spadets.py --dataset ETTh1 --horizon 96 --gpus 0

# Short smoke run
python3 scripts/run_spadets.py --dataset ETTh1 --horizon 96 --epochs 1 --num-rollings 1 --gpus 0
```

The module entry point is equivalent:

```bash
python3 -m ts_benchmark --dry-run
```

Useful options:

- `--seeds 2021 2022` overrides the configured random seeds.
- `--override '{"d_model": 48}'` merges a JSON object into each selected model config.
- `--tag smoke` isolates an output directory.
- `--dry-run` prints the resolved dataset/horizon plan without training.
- `--config path/to/config.json` uses an alternative configuration file.

## Model

- **Phase-aligned input:** each variable is rearranged into calendar-phase
  tokens, with RevIN normalization.
- **Inter-variable branch:** soft variable grouping, FFT cross-correlation lag
  selection, signed delay decay, and delay-aware graph message passing.
- **Intra-variable branch:** self-attention with a learnable periodic delay
  bias.
- **Forecast head:** a shared linear projection over phase tokens.

The `legacy` graph/tokenization variant used by selected cells is included in
`ts_benchmark/baselines/spadets/legacy_gnn.py`.

## Repository layout

```text
ts_benchmark/
├── baselines/spadets/   # model, adapter, data, and time-feature utilities
├── config/spadets.json  # default datasets and per-horizon parameters
├── data/                # TFB data loading
├── evaluation/          # rolling-forecast protocol and metrics
├── models/              # model factory interfaces
├── report/              # CSV report generation
├── cli.py               # command-line entry point
└── pipeline.py          # end-to-end evaluation pipeline
scripts/run_spadets.py   # command-line wrapper
```

## Citation

```bibtex
@misc{wu2026spadetsstablepatternguideddelay,
      title={SpadeTS: Stable Pattern-Guided Delay Estimation for Multivariate Time Series Forecasting}, 
      author={Binqing Wu and Wanghui Qiu and Xinyi Fu and Yu Cheng and Xiangfei Qiu},
      year={2026},
      eprint={2612.29960},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.29960}, 
}
```

## License

MIT. See [LICENSE](LICENSE).
