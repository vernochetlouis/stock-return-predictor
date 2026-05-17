"""Smoke tests — they exercise the public API on a tiny synthetic series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_return_predictor.backtest import (
    directional_accuracy,
    performance_metrics,
    run_strategy,
    signal_from_prediction,
)
from stock_return_predictor.feature_engineering import build_features
from stock_return_predictor.monte_carlo import (
    bootstrap_metric_distribution,
    random_signal_pvalue,
)


def _toy_prices(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, size=n)
    close = 100 * np.exp(np.cumsum(rets))
    idx = pd.date_range("2010-01-04", periods=n, freq="B")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1_000_000, 5_000_000, size=n).astype(float),
        },
        index=idx,
    ).rename_axis("date")


def test_build_features_has_no_nan_in_returned_rows():
    prices = _toy_prices()
    feats = build_features(prices)
    assert feats.notna().all().all()
    assert "y" in feats.columns
    # No look-ahead: the last feature row must drop because y is shifted.
    assert feats.index.max() < prices.index.max()


def test_signal_from_prediction_respects_deadband():
    pred = pd.Series([0.01, -0.01, 0.0, 0.0001])
    sig = signal_from_prediction(pred, deadband=0.0)
    assert list(sig.values) == [1.0, -1.0, 0.0, 1.0]
    sig_db = signal_from_prediction(pred, deadband=0.0005)
    assert list(sig_db.values) == [1.0, -1.0, 0.0, 0.0]


def test_run_strategy_matches_buy_and_hold_when_always_long():
    prices = _toy_prices()
    feats = build_features(prices)
    # A constant positive prediction => position +1 every day.
    pred = pd.Series(0.01, index=feats.index)
    bt = run_strategy(pred, feats["y"], cost_bps=0.0, deadband=0.0)
    # Strategy log-returns should equal next-day returns when costs are zero
    # and position is always long.
    np.testing.assert_allclose(bt["strategy_log_ret"].values, bt["bh_log_ret"].values)


def test_performance_metrics_reasonable_on_random_returns():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, size=2000))
    m = performance_metrics(r)
    assert m["n_days"] == 2000
    assert -2 < m["sharpe"] < 2
    assert m["max_drawdown"] <= 0


def test_bootstrap_distribution_shape():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0005, 0.01, size=1000))
    dist = bootstrap_metric_distribution(r, n_paths=50, block_size=5)
    assert dist.shape == (50, 2)


def test_random_signal_pvalue_runs():
    rng = np.random.default_rng(3)
    n = 500
    pos = pd.Series(rng.choice([-1.0, 1.0], size=n))
    ret = pd.Series(rng.normal(0, 0.01, size=n))
    result = random_signal_pvalue(pos, ret, cost_bps=5.0, n_paths=50)
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["n_paths"] == 50


def test_directional_accuracy_is_between_zero_and_one():
    rng = np.random.default_rng(4)
    p = pd.Series(rng.normal(0, 1, size=100))
    r = pd.Series(rng.normal(0, 1, size=100))
    acc = directional_accuracy(p, r)
    assert 0.0 <= acc <= 1.0
