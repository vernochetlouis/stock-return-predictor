"""Static matplotlib charts saved to ``reports/figures/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend — safe to import inside scripts

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import get_paths


def _save(fig: plt.Figure, name: str) -> Path:
    paths = get_paths()
    paths.ensure()
    out = paths.figures_dir / f"{name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_equity_curves(backtest: pd.DataFrame, title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(backtest.index, backtest["strategy_equity"], label="Long/short strategy", linewidth=1.5)
    ax.plot(backtest.index, backtest["bh_equity"], label="Buy-and-hold", linewidth=1.5, alpha=0.85)
    ax.axhline(1.0, color="grey", linewidth=0.6)
    ax.set_title(title)
    ax.set_ylabel("Equity (start = 1)")
    ax.set_xlabel("Date")
    ax.legend(loc="best")
    return _save(fig, name)


def plot_drawdown(backtest: pd.DataFrame, name: str) -> Path:
    eq_s = backtest["strategy_equity"]
    eq_b = backtest["bh_equity"]
    dd_s = eq_s / eq_s.cummax() - 1.0
    dd_b = eq_b / eq_b.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(dd_s.index, dd_s.values, 0, color="C0", alpha=0.4, label="Strategy")
    ax.fill_between(dd_b.index, dd_b.values, 0, color="C1", alpha=0.4, label="Buy-and-hold")
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.legend()
    return _save(fig, name)


def plot_mc_distribution(dist: pd.DataFrame, point: dict, name: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["sharpe", "total_return"]):
        ax.hist(dist[col], bins=40, alpha=0.7, color="C0")
        ax.axvline(point[col], color="red", linewidth=1.5, label=f"point = {point[col]:.2f}")
        ax.set_title(f"Bootstrap distribution — {col}")
        ax.legend()
    fig.tight_layout()
    return _save(fig, name)


def plot_null_sharpe(mc_result: dict, null_samples: np.ndarray, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(null_samples, bins=40, alpha=0.7, color="grey", label="Random-signal null")
    ax.axvline(mc_result["real_sharpe"], color="red", linewidth=1.5,
               label=f"realised = {mc_result['real_sharpe']:.2f}")
    ax.set_title(f"Permutation test — p-value = {mc_result['p_value']:.3f}")
    ax.set_xlabel("Sharpe (annualised)")
    ax.legend()
    return _save(fig, name)


def plot_predictions_vs_realised(preds: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(preds["y_pred"], preds["y_true"], s=4, alpha=0.4)
    ax.axhline(0, color="grey", linewidth=0.4)
    ax.axvline(0, color="grey", linewidth=0.4)
    ax.set_xlabel("Predicted log return")
    ax.set_ylabel("Realised log return")
    ax.set_title("Predicted vs realised — test set")
    return _save(fig, name)


def plot_feature_importance(importances: pd.Series, name: str, top: int = 15) -> Path:
    top_imp = importances.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_imp.index, top_imp.values)
    ax.set_title(f"Random Forest — top {top} feature importances")
    fig.tight_layout()
    return _save(fig, name)
