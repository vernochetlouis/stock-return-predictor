"""Sequential train / val / test splits — no shuffling, no leakage."""

from __future__ import annotations

import pandas as pd

from .config import TRAIN_END, VAL_END


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) by date, in sequence."""
    train = df.loc[df.index <= pd.Timestamp(TRAIN_END)]
    val = df.loc[(df.index > pd.Timestamp(TRAIN_END)) & (df.index <= pd.Timestamp(VAL_END))]
    test = df.loc[df.index > pd.Timestamp(VAL_END)]
    return train, val, test
