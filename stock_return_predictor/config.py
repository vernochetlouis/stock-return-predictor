"""Centralised paths and parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    project_root: Path = field(default_factory=_project_root)
    data_raw: Path = field(default_factory=lambda: _project_root() / "data" / "raw")
    data_processed: Path = field(default_factory=lambda: _project_root() / "data" / "processed")
    data_interim: Path = field(default_factory=lambda: _project_root() / "data" / "interim")
    models_dir: Path = field(default_factory=lambda: _project_root() / "models")
    figures_dir: Path = field(default_factory=lambda: _project_root() / "reports" / "figures")
    reports_dir: Path = field(default_factory=lambda: _project_root() / "reports")
    outputs_dir: Path = field(default_factory=lambda: _project_root() / "outputs")

    def prices_csv(self) -> Path:
        return self.data_raw / f"{TICKER}_prices.csv"

    def features_parquet(self) -> Path:
        return self.data_processed / "features.parquet"

    def predictions_csv(self) -> Path:
        return self.outputs_dir / "predictions.csv"

    def backtest_csv(self) -> Path:
        return self.outputs_dir / "backtest.csv"

    def metrics_json(self) -> Path:
        return self.reports_dir / "metrics.json"

    def mc_csv(self) -> Path:
        return self.outputs_dir / "monte_carlo.csv"

    def ensure(self) -> None:
        for p in (
            self.data_raw,
            self.data_processed,
            self.data_interim,
            self.models_dir,
            self.figures_dir,
            self.reports_dir,
            self.outputs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


# --- Data --------------------------------------------------------------------

TICKER: str = "SPY"
START_DATE: str = "2005-01-01"
END_DATE: str = "2025-01-01"

# --- Time splits (sequential, no shuffle) ------------------------------------

TRAIN_END: str = "2018-12-31"
VAL_END: str = "2020-12-31"
# Test = VAL_END+1 .. END_DATE

# --- Features ---------------------------------------------------------------

RETURN_LAGS: tuple[int, ...] = (1, 2, 3, 5, 10, 21)
VOL_WINDOWS: tuple[int, ...] = (5, 21, 63)
MA_WINDOWS: tuple[int, ...] = (5, 21, 63)
RSI_WINDOW: int = 14
LSTM_WINDOW: int = 20  # sequence length fed to the LSTM

# --- Models -----------------------------------------------------------------

RANDOM_STATE: int = 42

RF_PARAMS: dict = {
    "n_estimators": 400,
    "max_depth": 6,
    "min_samples_leaf": 50,
    "max_features": "sqrt",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

LSTM_PARAMS: dict = {
    "hidden_size": 32,
    "num_layers": 1,
    "dropout": 0.1,
    "lr": 1e-3,
    "epochs": 30,
    "batch_size": 64,
    "patience": 5,
}

# --- Backtest ---------------------------------------------------------------

# Transaction cost charged on each unit of |Δposition|, in basis points.
# 5 bps round-trip ≈ realistic for liquid ETFs incl. spread + commission.
TRANSACTION_COST_BPS: float = 5.0

# Dead-band on the predicted return below which we stay flat (in absolute value).
# Cuts down trading noise; tuned to be small vs. typical daily prediction.
PREDICTION_DEADBAND: float = 0.0  # 0 = always take a side (long if pred>0, short else)

# Annualisation factor for daily returns.
TRADING_DAYS: int = 252

# --- Monte Carlo ------------------------------------------------------------

MC_N_PATHS: int = 1000
MC_BLOCK_SIZE: int = 10  # block bootstrap window (preserves autocorrelation)

# --- Public singleton -------------------------------------------------------

PATHS = Paths()


def get_paths() -> Paths:
    return PATHS


__all__ = [
    "PATHS",
    "Paths",
    "get_paths",
    "TICKER",
    "START_DATE",
    "END_DATE",
    "TRAIN_END",
    "VAL_END",
    "RETURN_LAGS",
    "VOL_WINDOWS",
    "MA_WINDOWS",
    "RSI_WINDOW",
    "LSTM_WINDOW",
    "RANDOM_STATE",
    "RF_PARAMS",
    "LSTM_PARAMS",
    "TRANSACTION_COST_BPS",
    "PREDICTION_DEADBAND",
    "TRADING_DAYS",
    "MC_N_PATHS",
    "MC_BLOCK_SIZE",
]
