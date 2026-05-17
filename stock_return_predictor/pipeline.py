"""End-to-end pipeline: data -> features -> models -> backtest -> Monte Carlo.

Run with ``python -m stock_return_predictor.pipeline`` from the project root.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import plotting
from .backtest import (
    directional_accuracy,
    performance_metrics,
    run_strategy,
    signal_from_prediction,
)
from .config import MC_N_PATHS, TRANSACTION_COST_BPS, get_paths
from .feature_engineering import load_features
from .monte_carlo import (
    bootstrap_metric_distribution,
    random_signal_pvalue,
    summarise_distribution,
)
from .splits import time_split


def run() -> dict:
    paths = get_paths()
    paths.ensure()

    # 1. Features (loads + builds from cached prices if needed)
    features = load_features()

    # 2. Train RF + LSTM, gather predictions
    from .train_rf import train as train_rf
    from .train_lstm import train as train_lstm

    _, preds_rf = train_rf()
    _, preds_lstm = train_lstm()

    preds = preds_rf.join(preds_lstm[["y_pred_lstm"]], how="left")
    preds.to_csv(paths.predictions_csv())

    # 3. Backtest each model on test set
    train_df, val_df, test_df = time_split(features)
    test_index = test_df.index

    realised = features["y"].rename("realised_next_ret")
    results: dict = {"models": {}, "buy_and_hold_test": {}}

    bt_rf = run_strategy(
        predictions=preds.loc[test_index, "y_pred_rf"],
        realised_returns=realised.loc[test_index],
    )
    bt_rf.to_csv(paths.backtest_csv())

    lstm_test = preds.loc[test_index, "y_pred_lstm"].dropna()
    bt_lstm = run_strategy(
        predictions=lstm_test,
        realised_returns=realised.loc[lstm_test.index],
    )
    bt_lstm.to_csv(paths.outputs_dir / "backtest_lstm.csv")

    metrics_rf = performance_metrics(bt_rf["strategy_log_ret"])
    metrics_lstm = performance_metrics(bt_lstm["strategy_log_ret"])
    metrics_bh = performance_metrics(bt_rf["bh_log_ret"])

    metrics_rf["directional_accuracy"] = directional_accuracy(
        preds.loc[test_index, "y_pred_rf"], realised.loc[test_index]
    )
    metrics_lstm["directional_accuracy"] = directional_accuracy(
        preds.loc[lstm_test.index, "y_pred_lstm"], realised.loc[lstm_test.index]
    )

    results["models"]["random_forest"] = metrics_rf
    results["models"]["lstm"] = metrics_lstm
    results["buy_and_hold_test"] = metrics_bh

    # 4. Plots
    plotting.plot_equity_curves(bt_rf, "Random Forest — test set", "equity_rf")
    plotting.plot_equity_curves(bt_lstm, "LSTM — test set", "equity_lstm")
    plotting.plot_drawdown(bt_rf, "drawdown_rf")
    rf_pred_view = pd.DataFrame(
        {
            "y_pred": preds.loc[test_index, "y_pred_rf"],
            "y_true": preds.loc[test_index, "y_true"],
        }
    )
    plotting.plot_predictions_vs_realised(rf_pred_view, "preds_vs_realised_rf")

    importances = pd.read_csv(paths.reports_dir / "rf_feature_importance.csv", index_col=0)
    plotting.plot_feature_importance(importances["importance"], "rf_feature_importance")

    # 5. Monte Carlo on the RF strategy
    boot = bootstrap_metric_distribution(bt_rf["strategy_log_ret"], n_paths=MC_N_PATHS)
    point = {
        "sharpe": metrics_rf["sharpe"],
        "total_return": metrics_rf["total_return"],
    }
    summary_mc = summarise_distribution(boot, point=point)
    boot.to_csv(paths.mc_csv(), index=False)
    summary_mc.to_csv(paths.reports_dir / "mc_summary.csv", index=False)

    plotting.plot_mc_distribution(boot, point, "mc_distribution_rf")

    signal = signal_from_prediction(preds.loc[test_index, "y_pred_rf"].dropna())
    perm = random_signal_pvalue(
        positions=signal,
        realised_returns=realised.loc[test_index],
        cost_bps=TRANSACTION_COST_BPS,
        n_paths=MC_N_PATHS,
    )
    # Re-run permutation to also collect the null samples for plotting.
    null_samples = _collect_null_samples(
        signal, realised.loc[test_index], TRANSACTION_COST_BPS, MC_N_PATHS
    )
    plotting.plot_null_sharpe(perm, null_samples, "mc_permutation_rf")

    results["monte_carlo"] = {
        "bootstrap_sharpe_q05": summary_mc.loc[summary_mc.metric == "sharpe", "q05"].iloc[0],
        "bootstrap_sharpe_q95": summary_mc.loc[summary_mc.metric == "sharpe", "q95"].iloc[0],
        "permutation": perm,
    }

    with open(paths.metrics_json(), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)

    return results


def _collect_null_samples(positions, realised_returns, cost_bps, n_paths):
    """Replay the permutation Monte Carlo to gather the null Sharpe samples."""
    from .config import RANDOM_STATE, TRADING_DAYS

    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.concat({"pos": positions, "ret": realised_returns}, axis=1).dropna()
    pos = df["pos"].values.astype(np.float64)
    ret = df["ret"].shift(-1).values
    valid = ~np.isnan(ret)
    pos = pos[valid]
    ret = ret[valid].astype(np.float64)

    nulls = np.empty(n_paths)
    for i in range(n_paths):
        p = rng.permutation(pos)
        delta = np.abs(np.diff(p, prepend=0.0))
        cost = delta * (cost_bps / 10_000.0)
        lr = p * ret - cost
        sd = lr.std(ddof=0)
        nulls[i] = (lr.mean() / sd) * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    return nulls


if __name__ == "__main__":  # pragma: no cover
    r = run()
    print(json.dumps(r, indent=2, default=float))
