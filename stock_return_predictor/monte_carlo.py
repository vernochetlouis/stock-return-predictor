"""Monte Carlo evaluation of the long/short edge.

Two complementary tests on the *test* segment only:

1. Block bootstrap of strategy daily log-returns -> distribution of Sharpe and
   total return, accounting for autocorrelation via fixed-size blocks.

2. Random-signal Monte Carlo: rebuild the equity curve with shuffled positions
   while keeping realised returns in their original order. Gives an empirical
   p-value: how often does a random strategy of similar turnover beat us?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import performance_metrics
from .config import MC_BLOCK_SIZE, MC_N_PATHS, RANDOM_STATE, TRADING_DAYS


def _block_bootstrap(values: np.ndarray, n_paths: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(values)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n - block_size + 1, size=(n_paths, n_blocks))
    paths = np.empty((n_paths, n), dtype=values.dtype)
    for i in range(n_paths):
        chunks = [values[s : s + block_size] for s in starts[i]]
        paths[i] = np.concatenate(chunks)[:n]
    return paths


def bootstrap_metric_distribution(
    log_returns: pd.Series,
    n_paths: int = MC_N_PATHS,
    block_size: int = MC_BLOCK_SIZE,
    seed: int = RANDOM_STATE,
    periods_per_year: int = TRADING_DAYS,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arr = log_returns.dropna().values.astype(np.float64)
    if len(arr) < block_size * 2:
        raise ValueError("Series too short for the chosen block size")
    paths = _block_bootstrap(arr, n_paths, block_size, rng)

    mu = paths.mean(axis=1) * periods_per_year
    sigma = paths.std(axis=1, ddof=0) * np.sqrt(periods_per_year)
    sharpe = np.where(sigma > 0, mu / sigma, 0.0)
    total = np.exp(paths.sum(axis=1)) - 1.0

    return pd.DataFrame({"sharpe": sharpe, "total_return": total})


def random_signal_pvalue(
    positions: pd.Series,
    realised_returns: pd.Series,
    cost_bps: float,
    n_paths: int = MC_N_PATHS,
    seed: int = RANDOM_STATE,
) -> dict:
    """Empirical p-value of the realised Sharpe under a permutation null.

    Permutes the *order* of the position vector while keeping the realised
    return series intact. The *multiset* of positions is preserved (same
    fraction of long, short, flat), but the order changes, so the turnover
    and transaction-cost path are not held fixed. That is the standard
    weakness of this null: it tests for sign-information, not for a
    turnover-matched competitor.
    """
    rng = np.random.default_rng(seed)
    df = pd.concat({"pos": positions, "ret": realised_returns}, axis=1).dropna()
    pos = df["pos"].values.astype(np.float64)
    ret = df["ret"].shift(-1).values  # realised on the day after

    valid = ~np.isnan(ret)
    pos = pos[valid]
    ret = ret[valid].astype(np.float64)

    def strat_log_returns(p: np.ndarray) -> np.ndarray:
        delta = np.abs(np.diff(p, prepend=0.0))
        cost = delta * (cost_bps / 10_000.0)
        return p * ret - cost

    real_lr = strat_log_returns(pos)
    real_sharpe = real_lr.mean() / real_lr.std(ddof=0) * np.sqrt(TRADING_DAYS) if real_lr.std(ddof=0) > 0 else 0.0

    permuted_sharpes = np.empty(n_paths)
    for i in range(n_paths):
        permuted = rng.permutation(pos)
        lr = strat_log_returns(permuted)
        sd = lr.std(ddof=0)
        permuted_sharpes[i] = (lr.mean() / sd) * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0

    # One-sided p-value: how often does a random permutation beat or tie us?
    p_value = float((permuted_sharpes >= real_sharpe).mean())
    return {
        "real_sharpe": float(real_sharpe),
        "p_value": p_value,
        "n_paths": int(n_paths),
        "null_mean_sharpe": float(permuted_sharpes.mean()),
        "null_q05": float(np.quantile(permuted_sharpes, 0.05)),
        "null_q95": float(np.quantile(permuted_sharpes, 0.95)),
    }


def summarise_distribution(dist: pd.DataFrame, point: dict | None = None) -> pd.DataFrame:
    rows = []
    for col in dist.columns:
        v = dist[col].values
        rows.append(
            {
                "metric": col,
                "mean": float(v.mean()),
                "std": float(v.std(ddof=0)),
                "q05": float(np.quantile(v, 0.05)),
                "q50": float(np.quantile(v, 0.50)),
                "q95": float(np.quantile(v, 0.95)),
                "point_estimate": float(point.get(col, float("nan"))) if point else float("nan"),
            }
        )
    return pd.DataFrame(rows)
