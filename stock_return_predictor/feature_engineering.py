"""Build the modeling table from raw OHLCV prices.

Target: next-day log return of the adjusted close.
Features: lagged returns, rolling volatility, MA-to-price ratios, RSI, MACD,
volume z-score, weekday dummy. All computed from data strictly before t to
avoid look-ahead leakage when predicting return at t+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MA_WINDOWS, RETURN_LAGS, RSI_WINDOW, VOL_WINDOWS, get_paths


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(50.0)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "macd_signal": sig, "macd_hist": macd - sig})


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame indexed by date with feature columns + ``y`` target.

    ``y`` is the *next-day* log return: ``log(close_{t+1} / close_t)``. The
    feature row at index t therefore predicts the return realised between
    close_t and close_{t+1}.
    """
    df = prices.copy()
    close = df["adj_close"]

    log_ret = np.log(close).diff()
    df["log_ret"] = log_ret

    out = pd.DataFrame(index=df.index)

    for lag in RETURN_LAGS:
        out[f"ret_lag_{lag}"] = log_ret.shift(lag - 1)  # uses returns up to day t
    # ret_lag_1 = log_ret at t (return from t-1 to t). That's information
    # known at the close of day t, so it's a legitimate predictor for t+1.

    for w in VOL_WINDOWS:
        out[f"vol_{w}"] = log_ret.rolling(w).std()

    for w in MA_WINDOWS:
        ma = close.rolling(w).mean()
        out[f"ma_ratio_{w}"] = close / ma - 1.0

    out[f"rsi_{RSI_WINDOW}"] = _rsi(close, RSI_WINDOW)

    macd_df = _macd(close)
    out["macd"] = macd_df["macd"] / close  # scale-free
    out["macd_signal"] = macd_df["macd_signal"] / close
    out["macd_hist"] = macd_df["macd_hist"] / close

    vol_mean = df["volume"].rolling(21).mean()
    vol_std = df["volume"].rolling(21).std()
    out["volume_z"] = (df["volume"] - vol_mean) / vol_std

    out["weekday"] = df.index.weekday.astype(float)

    # Target: tomorrow's log return
    out["y"] = log_ret.shift(-1)
    out["close"] = close

    out = out.dropna()
    return out


def save_features() -> pd.DataFrame:
    from .data_loading import load_prices

    paths = get_paths()
    paths.ensure()
    prices = load_prices()
    features = build_features(prices)
    features.to_parquet(paths.features_parquet())
    return features


def load_features() -> pd.DataFrame:
    paths = get_paths()
    p = paths.features_parquet()
    if not p.exists():
        return save_features()
    return pd.read_parquet(p)


FEATURE_COLUMNS_EXCLUDE = ("y", "close")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_COLUMNS_EXCLUDE]


if __name__ == "__main__":  # pragma: no cover
    feats = save_features()
    print(f"features: {feats.shape}, cols={list(feats.columns)}")
