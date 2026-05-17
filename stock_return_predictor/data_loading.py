"""Download OHLCV data via yfinance and cache locally as CSV."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from .config import END_DATE, START_DATE, TICKER, get_paths


def _browser_session():
    """Return a curl_cffi session impersonating a real browser.

    Yahoo Finance aggressively rate-limits plain Python requests; impersonating
    Chrome's TLS fingerprint is what yfinance itself recommends for stable
    access. The dependency is optional — if missing, we fall back to the
    library default (which may hit rate limits).
    """
    try:
        from curl_cffi import requests as creq

        return creq.Session(impersonate="chrome")
    except ImportError:
        return None


def download_prices(
    ticker: str = TICKER,
    start: str = START_DATE,
    end: str = END_DATE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return a daily OHLCV DataFrame, caching to ``data/raw/<TICKER>_prices.csv``.

    Columns: open, high, low, close, adj_close, volume. Index: tz-naive
    DatetimeIndex named "date".
    """
    paths = get_paths()
    paths.ensure()
    cache = paths.data_raw / f"{ticker}_prices.csv"

    if cache.exists() and not refresh:
        df = pd.read_csv(cache, parse_dates=["date"]).set_index("date")
        return df

    session = _browser_session()
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        session=session,
    )
    if raw is None or raw.empty:
        raise RuntimeError(
            f"No data returned by yfinance for {ticker}. "
            "Yahoo may be rate-limiting the request — try again in a few minutes."
        )

    # yfinance may return a MultiIndex on columns when given a single ticker.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw.index.name = "date"
    raw = raw[["open", "high", "low", "close", "adj_close", "volume"]].dropna()

    raw.to_csv(cache)
    return raw


def load_prices(refresh: bool = False) -> pd.DataFrame:
    return download_prices(refresh=refresh)


if __name__ == "__main__":  # pragma: no cover
    df = download_prices(refresh=False)
    print(f"{TICKER}: {len(df)} rows, {df.index.min().date()} .. {df.index.max().date()}")
