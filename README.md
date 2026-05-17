# 05 — Stock Return Predictor

> **Domain:** Equities · Quantitative trading · Predictive ML
> **Goal:** Predict the next-day return of SPY with a Random Forest and
> a small LSTM, plug the signal into a long/short daily strategy, compare
> against buy-and-hold, and use Monte Carlo to put error bars on the
> measured edge.

---

## 1. Business context

Predicting daily equity returns is hard: the signal-to-noise ratio is
very low and naive ML setups easily leak future information across the
time split without showing it in the metrics.

The methodology here is conservative — chronological split, no
shuffling, features built strictly from past data, realistic
transaction costs — and the conclusions are stated in terms of
statistical significance rather than headline Sharpe.

## 2. Objective

For a single liquid US equity ETF (SPY), build two return-prediction
models, run a long/short backtest with transaction costs on the test
period, compare to buy-and-hold, and quantify the edge with Monte Carlo.

## 3. Dataset

| Attribute | Value |
|---|---|
| Source | Yahoo Finance via `yfinance` |
| Ticker | `SPY` (SPDR S&P 500 ETF Trust) |
| Period | 2005-01-03 to 2024-12-31 (~5 000 trading days) |
| Fields | Daily OHLCV + adjusted close |
| Train / Val / Test | up to 2018-12-31 / 2019–2020 / 2021–2024 |

Data is downloaded the first time you run the pipeline and cached under
`data/raw/SPY_prices.csv`. The cache is not versioned.

Yahoo aggressively rate-limits anonymous Python requests; the data
loader uses [`curl_cffi`](https://pypi.org/project/curl-cffi/) to
impersonate a real browser TLS fingerprint. This is the workaround
recommended by the `yfinance` maintainers themselves.

## 4. Methodology

1. **Data acquisition** — pull adjusted OHLCV via `yfinance` and cache as
   CSV.
2. **Feature engineering** — lagged log-returns (1–21 days), rolling
   volatility (5/21/63 d), moving-average ratios, RSI(14), MACD,
   volume z-score, weekday. All features computed with information
   strictly available at the close of day *t*.
3. **Target** — next-day log-return: `log(close_{t+1} / close_t)`.
4. **Chronological split** — no shuffling. Train ≤ 2018, val 2019-2020,
   test ≥ 2021.
5. **Models** — Random Forest regressor; small LSTM (1 layer, 32 hidden
   units, window of 20 days) with early stopping on the validation MSE.
6. **Backtest** — position at the close of day *t* = sign of the
   predicted return for *t+1*. Transaction cost: 5 bps applied on
   `|Δposition|`. Two strategies are evaluated against buy-and-hold.
7. **Monte Carlo** — (a) block-bootstrap (block size 10) of the daily
   strategy log-returns to get confidence intervals for Sharpe and total
   return; (b) random-signal permutation test to compute a one-sided
   p-value for the realised Sharpe under the null "same positions,
   shuffled".

## 5. Notebook structure

The main entry point is [`notebook.ipynb`](notebook.ipynb): it tells the
full story (~ 12 min read). It loads the artefacts already produced by
`python -m stock_return_predictor.pipeline` and re-displays the figures
and tables.

## 6. Main techniques

- Lagged returns, rolling volatility, RSI, MACD as features
- Random Forest regression
- LSTM regression (PyTorch, early stopping)
- Long/short daily backtest with transaction costs
- Block-bootstrap of strategy returns
- Permutation test against a random-signal null

## 7. Key outputs

- `reports/metrics.json` — full performance summary (RF, LSTM, buy-and-hold, Monte Carlo)
- `reports/mc_summary.csv` — Monte Carlo distribution summary
- `reports/rf_feature_importance.csv` — top drivers learned by the Random Forest
- `reports/figures/equity_rf.png` — equity curves, RF strategy vs buy-and-hold
- `reports/figures/equity_lstm.png` — equity curves, LSTM strategy vs buy-and-hold
- `reports/figures/drawdown_rf.png` — drawdowns
- `reports/figures/mc_distribution_rf.png` — bootstrap Sharpe / total-return
- `reports/figures/mc_permutation_rf.png` — null distribution and realised Sharpe
- `models/random_forest.joblib`, `models/lstm.pt` — trained model artefacts (not versioned)

## 8. How to run

See [`instructions.md`](instructions.md) for the full step-by-step.

```bash
cd projects/05_stock_return_predictor
python -m stock_return_predictor.pipeline
jupyter lab notebook.ipynb
```

The pipeline downloads SPY on first run, trains both models, runs the
backtest, runs Monte Carlo, and writes all artefacts to `reports/`,
`outputs/` and `models/`.

## 9. Results summary

Out-of-sample (2021-01 to 2024-12, 1003 trading days):

| Strategy | Sharpe | Total return | Max drawdown | Hit rate |
|---|---:|---:|---:|---:|
| Random Forest long/short | **1.04** | +98 % | -17.6 % | 54.2 % |
| LSTM long/short | -0.03 | -2 % | -22.7 % | 50.4 % |
| Buy-and-hold SPY | 0.78 | +67 % | -24.5 % | — |

Directional accuracy on the test set: 53.5 % for the Random Forest,
49.2 % for the LSTM. A few percent above the 50 % coin-flip is small
in absolute terms but, compounded over ~1 000 trading days with
disciplined position sizing, it is enough to beat buy-and-hold on this
specific window.

Monte Carlo on the Random Forest strategy:

- Block-bootstrap (block size 10) of the daily strategy log returns
  gives a 95 % interval for the annualised Sharpe of **[0.25, 1.83]**.
  The interval stays above zero — encouraging — but it is *wide*: a
  4-year window simply cannot nail the true Sharpe within tight bounds.
- Permutation test that shuffles the realised position sequence while
  keeping returns intact: realised Sharpe 1.04 vs. null mean 0.03,
  empirical **p-value ≈ 0.007**. Caveat: the permutation preserves
  the *multiset* of positions (same fraction of long/short/flat) but
  not their order, so transaction costs vary across the null and the
  test is informally a sign-information test, not a turnover-matched
  test.

The LSTM is essentially noise on this dataset. Negative result worth
keeping: a single-asset, ~5 000-day series is not enough data to fit
a sequence model that beats a regularised Random Forest on daily
returns.

## 10. Limitations

- One ticker (SPY) and one test window (2021-2024). A 4-year out-of-sample
  is not enough to conclude that the edge is robust across regimes.
- Transaction costs are modelled as a fixed 5 bps on |Δposition|. Real
  costs include slippage, borrow fees for the short leg, financing,
  and they vary by regime.
- The model decides positions at the close and earns the next day's
  return — in practice, executing at the close on every signal is not
  costless either.
- No risk overlay, no position sizing, no stop-loss; the strategy is
  always fully invested ±1.
- The LSTM is small and trained on a single series — it should be seen
  as a baseline, not a serious deep-learning solution.

## 11. Summary

> *Trained a Random Forest and a small LSTM to predict next-day SPY
> returns from price/volatility/momentum features, plugged the
> Random Forest signal into a long/short strategy with 5 bps
> transaction costs, and beat buy-and-hold over 2021-2024 with Sharpe
> 1.04 vs 0.78. Robustness checked with block-bootstrap and a
> permutation test against random signals (p ≈ 0.007). The LSTM came
> out flat — useful negative result on a low signal-to-noise problem.*
