# Project 05 — Stock Return Predictor · Run instructions

## 1. Prerequisites

- Python 3.11
- The unified portfolio environment **`ds_finance_portfolio_env`** activated
  (see `docs/environment_setup.md` at the repo root).
- Internet access on the first run (to download SPY from Yahoo via
  `yfinance` + `curl_cffi`).

This project also pulls `torch` (CPU) for the LSTM and `curl_cffi` to
bypass Yahoo's rate-limiter. If you cloned this repo on its own, install
the project-local requirements:

```bash
pip install -r requirements.txt
```

## 2. Get the dataset

There is nothing to download manually. The very first time the pipeline
runs, it pulls daily SPY OHLCV from Yahoo Finance and writes
`data/raw/SPY_prices.csv`. Subsequent runs read the cache.

If you want to refresh the cache, delete `data/raw/SPY_prices.csv` (or
call `download_prices(refresh=True)` from Python). Yahoo rate-limits
plain Python clients; the loader uses `curl_cffi` to impersonate
Chrome, which is the workaround recommended by the `yfinance`
maintainers.

## 3. Run the master notebook

```bash
cd projects/05_stock_return_predictor
jupyter lab notebook.ipynb
```

The notebook loads the artefacts produced by the pipeline and displays
the story end-to-end. To produce the artefacts the first time, see the
next section.

## 4. Regenerate all artefacts

One command runs the full pipeline (data → features → RF + LSTM →
backtest → Monte Carlo → figures):

```bash
# from projects/05_stock_return_predictor/
python -m stock_return_predictor.pipeline
```

It writes:

- `data/raw/SPY_prices.csv` (cache)
- `data/processed/features.parquet`
- `models/random_forest.joblib`
- `models/lstm.pt`
- `outputs/predictions.csv`, `outputs/backtest.csv`, `outputs/backtest_lstm.csv`
- `outputs/monte_carlo.csv`
- `reports/metrics.json`
- `reports/mc_summary.csv`
- `reports/rf_feature_importance.csv`
- `reports/lstm_training_history.csv`
- `reports/figures/*.png`

On a recent laptop, the whole thing finishes in well under 5 minutes
(LSTM training is the slowest step — ~2 minutes on CPU).

## 5. Folder map

| Path | Content |
|---|---|
| `data/raw/` | downloaded CSVs (not versioned) |
| `data/processed/` | `features.parquet` modeling table (not versioned) |
| `stock_return_predictor/` | importable Python pipeline |
| `notebooks/` | optional step-by-step notebooks |
| `models/` | trained estimators (not versioned) |
| `reports/` | metrics, MC summary, feature importance, figures |
| `outputs/` | predictions, backtest series, MC samples |

## 6. Troubleshooting

- **`YFRateLimitError` on first download** — `curl_cffi` should normally
  bypass this. If it persists, wait a few minutes and retry; Yahoo's
  rate-limit windows are short. As a last resort, paste a CSV with the
  columns `date,open,high,low,close,adj_close,volume` directly into
  `data/raw/SPY_prices.csv`.
- **`No module named torch`** — install `torch` from the CPU wheel
  index: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- **Matplotlib crashes with `0xc06d007f`** on Windows — this is a
  Visual C++ runtime issue with certain matplotlib 3.8+ wheels. Pin
  to `matplotlib==3.7.5` (the value already used in `requirements.txt`
  if shipped, otherwise `pip install matplotlib==3.7.5`).
- **Kernel not found in Jupyter** — register the unified env:
  `python -m ipykernel install --user --name ds_finance_portfolio_env`.

## 7. What NOT to do

- Do **not** use `QPE_QC_env`. The portfolio uses a dedicated env.
- Do **not** commit anything from `data/raw/`, `data/processed/`,
  `models/` or large `outputs/`.
- Do **not** hardcode absolute paths — all paths are relative to the
  project root (`projects/05_stock_return_predictor/`).
