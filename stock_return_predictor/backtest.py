"""Long/short daily backtest with transaction costs.

Position at close of day t = sign of model prediction for day t+1 (-1, 0, +1).
Realised P&L on day t+1 = position_t * realised_return_{t+1} - cost_{t+1}.
Cost_{t+1} = |position_t - position_{t-1}| * cost_bps / 10_000.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PREDICTION_DEADBAND, TRADING_DAYS, TRANSACTION_COST_BPS


def signal_from_prediction(pred: pd.Series, deadband: float = PREDICTION_DEADBAND) -> pd.Series:
    pos = np.where(pred > deadband, 1.0, np.where(pred < -deadband, -1.0, 0.0))
    return pd.Series(pos, index=pred.index)


def run_strategy(
    predictions: pd.Series,
    realised_returns: pd.Series,
    cost_bps: float = TRANSACTION_COST_BPS,
    deadband: float = PREDICTION_DEADBAND,
) -> pd.DataFrame:
    """Run a one-step-ahead long/short backtest.

    Parameters
    ----------
    predictions : Series indexed by date t, value = predicted return for t+1.
    realised_returns : Series indexed by date t, value = realised log-return
        from t-1 to t. We align so the position decided at t earns the return
        at t+1.
    """
    df = pd.concat(
        {"pred": predictions, "ret": realised_returns},
        axis=1,
    ).dropna()
    # Position taken at close of t, earning return at t+1.
    df["position"] = signal_from_prediction(df["pred"], deadband)
    df["next_ret"] = df["ret"].shift(-1)
    df = df.dropna(subset=["next_ret"])

    delta_pos = df["position"].diff().abs().fillna(df["position"].abs())
    df["cost"] = delta_pos * (cost_bps / 10_000.0)

    df["strategy_log_ret"] = df["position"] * df["next_ret"] - df["cost"]
    df["bh_log_ret"] = df["next_ret"]  # buy-and-hold

    df["strategy_equity"] = np.exp(df["strategy_log_ret"].cumsum())
    df["bh_equity"] = np.exp(df["bh_log_ret"].cumsum())
    return df


def performance_metrics(log_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> dict:
    r = log_returns.dropna()
    if len(r) == 0:
        return {}
    mu = r.mean() * periods_per_year
    sigma = r.std(ddof=0) * np.sqrt(periods_per_year)
    sharpe = mu / sigma if sigma > 0 else 0.0
    downside = r[r < 0].std(ddof=0) * np.sqrt(periods_per_year)
    sortino = mu / downside if downside > 0 else 0.0
    equity = np.exp(r.cumsum())
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    total_log = float(r.sum())
    return {
        "n_days": int(len(r)),
        "ann_return": float(np.exp(mu) - 1.0),
        "ann_vol": float(np.exp(sigma) - 1.0),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(drawdown.min()),
        "total_return": float(np.exp(total_log) - 1.0),
        "hit_rate": float((r > 0).mean()),
    }


def directional_accuracy(predictions: pd.Series, realised: pd.Series) -> float:
    """Accuracy of the sign of predicted vs realised next-day return."""
    df = pd.concat({"p": predictions, "r": realised}, axis=1).dropna()
    if len(df) == 0:
        return float("nan")
    sign_p = np.sign(df["p"])
    sign_r = np.sign(df["r"])
    # Ignore exact zeros (rare for log returns) to avoid free hits.
    mask = (sign_p != 0) & (sign_r != 0)
    if mask.sum() == 0:
        return float("nan")
    return float((sign_p[mask] == sign_r[mask]).mean())
